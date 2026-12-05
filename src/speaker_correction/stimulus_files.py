"""Prepared audio files as measurement stimuli (D-08, D-16, D-32, P-24, D-28).

The measurement program plays two kinds of prepared file:

- **Music, film and speech** for training and evaluation (D-08). Each plays as one
  of the training passages (`PASSAGES`, D-32): `stereo`, the file's channels as
  they are; `left` and `right`, that channel alone with the other speaker silent,
  fed exactly what it gets in the stereo passage (D-16); and `opposite`, the
  channels' mean on the left and the same with every sample's sign reversed on the
  right (GLOSSARY.md, Opposite polarity). A one-channel file plays the same on both
  speakers in `stereo`, and is itself the copy in `opposite`. One mic hears the
  sum; changing the relation between the channels lets training tell a left error
  from a right error.
- **An already processed comparison file** (P-24): the corrector ran ahead of
  time, and the file holds the two speaker channels as they are to play. It plays
  as written; nothing is limited, clipped or resampled (R-19).

Every drive plays at the level the caller supplies: `level_db`, a gain in dB on
every channel alike (0 plays the samples as written; several levels give the
several volumes of D-08). The file must be at the device's sample rate (48 kHz,
D-23), since resampling would change what was prepared.

The final channels play through the shared playback function
(`PlaybackSession.play_checked` via `measurement.play_and_capture`), so each
passes the pre-check from the playback history at that moment before any frame
goes out (P-27, P-35, level-limits.md, The check). A refused drive raises
`PlaybackRefused`, which carries each failed limit, its speaker and its excess in
dB; the device gets no sample of it. The inputs are released either way.

A stop holds until it is cleared (`stop_latch`, D-29, P-35, rig/stop-rule.md § The
hold and who clears it), for passages as for takes. While a stop is latched (by
default `stop.json` in the data folder) every passage and comparison is refused
with `StopLatched` before the file or the device is looked at: nothing opens and
nothing plays. A passage that the capture guard (missing or clipped capture) or
the level guard stops latches its stop, after playback has stopped and the inputs
are released, and raises `PassageStopped`.

Nothing here opens a device: the session and its device come from the caller.
"""

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import soundfile

from speaker_correction.audio_device import SAMPLE_RATE
from speaker_correction.capture_faults import CaptureFault
from speaker_correction.level_guard import LevelFault
from speaker_correction.measurement import Capture, CaptureSetup, play_and_capture
from speaker_correction.playback import PlaybackSession
from speaker_correction.stop_latch import STOP_FILE, StopLatch, StopLatched
from speaker_correction.takes import DATA_FOLDER

Kind = Literal["music", "film", "speech", "comparison"]
KINDS: tuple[str, ...] = ("music", "film", "speech", "comparison")
"""What a prepared file is for: the material of D-08, or a processed comparison
file (P-24)."""

Passage = Literal["stereo", "left", "right", "opposite"]
PASSAGES: tuple[str, ...] = ("stereo", "left", "right", "opposite")
"""The training passages (D-32): ordinary stereo, each channel alone, and the two in
opposite polarity."""

SPEAKERS = 2


class PassageStopped(RuntimeError):
    """A passage or comparison was stopped while it played, and its stop is latched.

    `stage` is `missing` or `clipped` (the capture guard: `fault` is the
    `capture_faults.CaptureFault`, naming the input and the cause) or `stopped`
    (the level guard: `fault` is the `LevelFault`). `capture` holds what was
    captured up to the stop, or `None` for a level fault. A stop that could not be
    latched is said so in the message."""

    def __init__(
        self,
        stage: str,
        message: str,
        fault: CaptureFault | LevelFault,
        capture: Capture | None = None,
    ):
        super().__init__(message)
        self.stage = stage
        self.fault = fault
        self.capture = capture


@dataclass(frozen=True, eq=False)
class StimulusFile:
    """A prepared file read for playback: `samples` are (frames, channels) floats
    with full scale at 1.0, read-only, exactly as the file holds them (a float
    file's overshoot included)."""

    path: Path
    kind: str
    samples: np.ndarray
    sample_rate: int


def read_stimulus(path: Path | str, *, kind: str, sample_rate: int = SAMPLE_RATE) -> StimulusFile:
    """Read a prepared file as a stimulus of `kind` (one of `KINDS`).

    The file must be at `sample_rate` and hold one or two channels; a comparison
    file must hold the two speaker channels. Anything else is a ValueError."""
    if kind not in KINDS:
        raise ValueError(f"unknown stimulus kind {kind!r}: choose one of {', '.join(KINDS)}")
    path = Path(path)
    samples, rate = soundfile.read(path, dtype="float64", always_2d=True)
    if rate != sample_rate:
        raise ValueError(
            f"{path} is at {rate} Hz, not the {sample_rate} Hz the device plays; "
            "it is not resampled"
        )
    channels = samples.shape[1]
    if kind == "comparison" and channels != SPEAKERS:
        raise ValueError(
            f"{path} has {channels} channel(s): a comparison file holds the two speaker "
            "channels, as processed"
        )
    if channels not in (1, SPEAKERS):
        raise ValueError(f"{path} has {channels} channels: a stimulus has one or two")
    if samples.shape[0] == 0:
        raise ValueError(f"{path} holds no frames")
    samples.flags.writeable = False
    return StimulusFile(path=path, kind=kind, samples=samples, sample_rate=int(rate))


def training_passage(stimulus: StimulusFile, passage: str, *, level_db: float) -> np.ndarray:
    """The final speaker channels, (frames, 2), of `stimulus` played as `passage`
    (one of `PASSAGES`) at `level_db`. A comparison file is not a training
    stimulus: ValueError."""
    if stimulus.kind == "comparison":
        raise ValueError("a comparison file plays as processed, not as a training passage")
    if passage not in PASSAGES:
        raise ValueError(f"unknown passage {passage!r}: choose one of {', '.join(PASSAGES)}")
    gain = _gain(level_db)
    source = stimulus.samples
    if source.shape[1] == 1:
        source = np.repeat(source, SPEAKERS, axis=1)
    left, right = source[:, 0], source[:, 1]
    silent = np.zeros_like(left)
    if passage == "stereo":
        channels = (left, right)
    elif passage == "left":
        channels = (left, silent)
    elif passage == "right":
        channels = (silent, right)
    else:
        middle = (left + right) / 2
        channels = (middle, -middle)
    return gain * np.column_stack(channels)


def comparison_drive(stimulus: StimulusFile, *, level_db: float) -> np.ndarray:
    """The processed file's two speaker channels at `level_db`: as written at 0."""
    if stimulus.kind != "comparison":
        raise ValueError(f"a {stimulus.kind} file is not a processed comparison file")
    return _gain(level_db) * stimulus.samples


def play_passage(
    stimulus: StimulusFile,
    passage: str,
    *,
    level_db: float,
    session: PlaybackSession,
    setup: CaptureSetup,
    block_frames: int = 4800,
    stop_latch: StopLatch | None = None,
) -> Capture:
    """Play `stimulus` as `passage` at `level_db` through the pre-check on the
    session's device, capturing every input of `setup`. A refused passage raises
    `PlaybackRefused` and plays nothing. A latched stop in `stop_latch` (by
    default `stop.json` in the data folder) raises `StopLatched` before anything
    opens; a passage stopped for missing or clipped capture, or by the level guard,
    latches its stop and raises `PassageStopped`."""
    label = f"{passage} passage of {stimulus.path.name}"
    latch = _refuse_if_latched(stop_latch, label)
    if stimulus.sample_rate != session.device.sample_rate:
        raise ValueError(
            f"{stimulus.path} is at {stimulus.sample_rate} Hz, the device plays "
            f"{session.device.sample_rate} Hz"
        )
    drive = training_passage(stimulus, passage, level_db=level_db)
    return _play(drive, session, setup, block_frames, latch, label)


def play_comparison(
    path: Path | str,
    *,
    level_db: float,
    session: PlaybackSession,
    setup: CaptureSetup,
    block_frames: int = 4800,
    stop_latch: StopLatch | None = None,
) -> Capture:
    """Play the already processed file at `path` at `level_db` through the
    pre-check on the session's device, capturing every input of `setup`. A file
    that fails raises `PlaybackRefused`, with each failed limit, its speaker and
    its excess, and sends no sample. A latched stop in `stop_latch` (by default
    `stop.json` in the data folder) raises `StopLatched` before the file is read
    or anything opens; a comparison stopped for missing or clipped capture, or by
    the level guard, latches its stop and raises `PassageStopped`."""
    label = f"comparison {Path(path).name}"
    latch = _refuse_if_latched(stop_latch, label)
    stimulus = read_stimulus(path, kind="comparison", sample_rate=session.device.sample_rate)
    drive = comparison_drive(stimulus, level_db=level_db)
    return _play(drive, session, setup, block_frames, latch, label)


def _gain(level_db: float) -> float:
    if not math.isfinite(level_db):
        raise ValueError(f"the level must be a finite number of dB, not {level_db}")
    return 10 ** (level_db / 20)


def _refuse_if_latched(stop_latch: StopLatch | None, label: str) -> StopLatch:
    """The latch to use (`stop.json` in the data folder by default); raises
    `StopLatched` if a stop is latched, so `label` does not start."""
    latch = StopLatch(DATA_FOLDER / STOP_FILE) if stop_latch is None else stop_latch
    latch.refuse_start(label)
    return latch


def _play(
    drive: np.ndarray,
    session: PlaybackSession,
    setup: CaptureSetup,
    block_frames: int,
    latch: StopLatch,
    label: str,
) -> Capture:
    try:
        try:
            capture = play_and_capture(
                drive, session=session, setup=setup, block_frames=block_frames
            )
        except LevelFault as fault:
            raise _latched(
                latch, label, "stopped", f"{label}: playback stopped, {fault}", fault
            ) from fault
    finally:
        session.device.close_inputs()
    if capture.fault is not None:
        raise _latched(
            latch,
            label,
            capture.fault.kind,
            f"{label} stopped: {capture.fault}",
            capture.fault,
            capture,
        )
    return capture


def _latched(
    latch: StopLatch,
    label: str,
    stage: str,
    message: str,
    fault: CaptureFault | LevelFault,
    capture: Capture | None = None,
) -> PassageStopped:
    """Latch the stop of `label`, and give the `PassageStopped` to raise. A stop
    that cannot be written is said so in the message: it would not hold."""
    try:
        latch.latch(label, stage, fault)
    except (OSError, StopLatched) as error:
        message = f"{message}; the stop could not be latched in {latch.path}: {error}"
    return PassageStopped(stage, message, fault, capture)
