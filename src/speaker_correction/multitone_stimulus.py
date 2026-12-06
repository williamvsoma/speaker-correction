"""A steady multitone at a fixed level as a take's stimulus (D-08, D-16, P-27, P-28).

A multitone is many steady tones at once; the distortion audit plays one because
tones that sound together excite intermodulation, which a sweep never does
(measurement.md, Stimuli). The take supplies the tones and the fixed level as the
settings of `multitone.Multitone`: each tone's frequency and relative level, the
duration, the fixed total RMS level, the fade and the phases (Schroeder's when
none are given). Nothing here chooses tones or levels.

`multitone_stimulus` makes the multitone with the stage 0 generator
(`multitone.generate_multitone`) on the speakers named, with silence before it
(`lead_s`) and after it (`tail_s`), and gives the take:

- `reference`: one line of text that names every setting, so the same drive can be
  made again from it (`multitone_from_reference`), sample for sample. It is what the
  take manifest keeps as the take's stimulus.
- `drive`: the exact speaker channels to play, (frames, speakers) floats already on
  the interface's 24-bit grid, so what is checked, played and saved is the same
  samples. The same multitone plays on each speaker named.
- `frequencies_hz` and `level_dbfs`: the driven frequencies and the fixed drive
  level, which `level_entries` puts in the take's drive level table with each
  tone's own level (`tone_<k>_hz`, `tone_<k>_dbfs`, counting from 1).
- `tones_frames`: where in the drive the multitone plays, `(start, end)`.
- `window_frames`: the steady window, the multitone less its fade at each end and
  less `settle_s` after the fade in, so the room's sound has built up. A distortion
  reading is taken over it. `window_rms_dbfs` gives each playing speaker's digital
  RMS level there, on the drive's samples.

The multitone passes the pre-check (level-limits.md, The check) twice before it can
play: as the generator makes it, the tones judged together, and then as the whole
drive, padded and on the grid, from the playback history and against the limits the
caller gives. A refusal at either raises `SignalRefused` and no drive exists to
play. A component below 45 Hz is refused as a ValueError (P-28: held tones stay at
or above 45 Hz, as no limit guards the woofer's travel in the low bass).
`record_multitone_take` plays the drive through `measurement.record_take`, whose
session checks it once more from its own history before any frame goes to the
device. Nothing here opens a device.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from speaker_correction.audio_device import SAMPLE_RATE
from speaker_correction.fixed_level import SignalRefused, rms_level_dbfs
from speaker_correction.measurement import (
    SPEAKERS,
    CaptureSetup,
    TakeFailed,
    quantize_drive,
    record_take,
)
from speaker_correction.multitone import Multitone, component_levels_dbfs, generate_multitone
from speaker_correction.playback import PlaybackSession
from speaker_correction.precheck import SustainedLimits, Verdict, precheck
from speaker_correction.sustained import SustainedState
from speaker_correction.takes import DATA_FOLDER, DRIVE_FULL_SCALE, MANIFEST_PATH, Scalar

REFERENCE_KIND = "multitone"
"""The first word of every multitone stimulus's reference."""

DEFAULT_SETTLE_S = 1.0
"""Left out of the window after the fade in: the room's sound builds up within its
decay time."""

SCHROEDER = "schroeder"
"""The reference's `phases_rad` when the phases are Schroeder's (none given)."""

TONES = "tones"
"""The multitone's frames in a take's playback table: `tones_start_frame` and
`tones_end_frame`, on the playback clock."""

WINDOW = "window"
"""The steady window's frames in a take's playback table: `window_start_frame` and
`window_end_frame`, on the playback clock."""

_FLOATS = ("duration_s", "level_dbfs", "fade_s", "lead_s", "tail_s", "settle_s")
_LISTS = ("frequencies_hz", "relative_levels_db", "phases_rad")


@dataclass(frozen=True, eq=False)
class MultitoneStimulus:
    """A multitone ready to play as a take's drive, checked by the pre-check.

    `drive` is (frames, speakers) floats on the 24-bit grid, read-only: `lead_s` of
    silence, the multitone on the `speakers` named (the others silent), `tail_s` of
    silence. `tones_frames` is where the multitone is in it, `window_frames` the
    steady window. `verdict` is the pre-check's verdict on the whole drive from the
    history it was made for."""

    tones: Multitone
    sample_rate: int
    speakers: tuple[str, ...]
    lead_s: float
    tail_s: float
    settle_s: float
    drive: np.ndarray
    tones_frames: tuple[int, int]
    window_frames: tuple[int, int]
    verdict: Verdict

    @property
    def frequencies_hz(self) -> tuple[float, ...]:
        """The driven frequencies, in the order the take gave them."""
        return tuple(self.tones.frequencies_hz)

    @property
    def level_dbfs(self) -> float:
        """The fixed drive level: the multitone's total RMS on each playing speaker."""
        return float(self.tones.level_dbfs)

    @property
    def route(self) -> str:
        """The speakers the multitone plays on: `left`, `right` or `left+right`."""
        return "+".join(self.speakers)

    @property
    def reference(self) -> str:
        """Every setting, as one line of text: `multitone_from_reference` reads it
        back."""
        tones = self.tones
        phases = SCHROEDER if tones.phases_rad is None else _join(tones.phases_rad)
        fields = [
            REFERENCE_KIND,
            f"frequencies_hz={_join(tones.frequencies_hz)}",
            f"relative_levels_db={_join(tones.relative_levels_db)}",
            f"phases_rad={phases}",
            f"duration_s={float(tones.duration_s)!r}",
            f"level_dbfs={float(tones.level_dbfs)!r}",
            f"fade_s={float(tones.fade_s)!r}",
            f"speakers={self.route}",
            f"lead_s={self.lead_s!r}",
            f"tail_s={self.tail_s!r}",
            f"settle_s={self.settle_s!r}",
            f"sample_rate={self.sample_rate}",
        ]
        return " ".join(fields)

    @property
    def window_rms_dbfs(self) -> dict[str, float]:
        """Each playing speaker's digital RMS level over the window, in dBFS, on the
        drive's samples."""
        first, last = self.window_frames
        return {
            name: rms_level_dbfs(self.drive[first:last, SPEAKERS.index(name)])
            for name in self.speakers
        }

    def level_entries(self) -> dict[str, Scalar]:
        """What the take's drive level table keeps: the fixed level
        (`requested_rms_dbfs`), the route, the number of tones, each tone's
        frequency and level (`tone_<k>_hz`, `tone_<k>_dbfs`, from 1, in the order
        given) and each playing speaker's window RMS (`window_<speaker>_rms_dbfs`)."""
        entries: dict[str, Scalar] = {
            "requested_rms_dbfs": self.level_dbfs,
            "route": self.route,
            "tone_count": len(self.frequencies_hz),
        }
        levels = component_levels_dbfs(self.tones)
        for k, (frequency, level) in enumerate(
            zip(self.frequencies_hz, levels, strict=True), start=1
        ):
            entries[f"tone_{k}_hz"] = float(frequency)
            entries[f"tone_{k}_dbfs"] = float(level)
        for name, level in self.window_rms_dbfs.items():
            entries[f"window_{name}_rms_dbfs"] = level
        return entries


def multitone_stimulus(
    tones: Multitone,
    sample_rate: int = SAMPLE_RATE,
    *,
    limits: SustainedLimits,
    history: Sequence[SustainedState],
    speakers: Sequence[str] | None = None,
    lead_s: float = 0.0,
    tail_s: float = 0.0,
    settle_s: float = DEFAULT_SETTLE_S,
) -> MultitoneStimulus:
    """The multitone `tones` as a take's drive at `sample_rate` (48 kHz by default),
    one channel per speaker of `history`, checked from `history` against `limits`.

    `speakers` names who plays it (`left`, `right`; all of the history's speakers
    when omitted). `lead_s` and `tail_s` are the silence before and after it, and
    `settle_s` the time left out of the window after the fade in, each rounded to
    whole frames. Raises `SignalRefused` when the pre-check refuses the multitone or
    the drive, and ValueError for a component below 45 Hz (P-28) or settings that
    cannot make the multitone or leave no window.
    """
    history = tuple(history)
    names = SPEAKERS[: len(history)]
    chosen = names if speakers is None else tuple(speakers)
    if not chosen or len(set(chosen)) != len(chosen) or any(s not in names for s in chosen):
        raise ValueError(
            f"a multitone plays on one or more of the speakers {names}, each once, not {chosen}"
        )
    for name, seconds in (("lead_s", lead_s), ("tail_s", tail_s), ("settle_s", settle_s)):
        if not (math.isfinite(seconds) and seconds >= 0):
            raise ValueError(f"{name} is a finite number of seconds, 0 or more, not {seconds}")
    if sample_rate != int(sample_rate):
        raise ValueError(f"the sample rate is a whole number of hertz, not {sample_rate}")
    sample_rate = int(sample_rate)

    checked = generate_multitone(
        tones,
        sample_rate,
        limits=limits,
        history=history,
        speakers=[names.index(s) for s in chosen],
    )
    samples = checked.samples.reshape(len(checked.samples), -1)
    lead = round(lead_s * sample_rate)
    tail = round(tail_s * sample_rate)
    fade = round(tones.fade_s * sample_rate)
    settle = round(settle_s * sample_rate)
    frames = len(samples)
    window = (lead + fade + settle, lead + frames - fade)
    if window[1] - window[0] < 1:
        raise ValueError(
            f"{tones.duration_s} s of tones less their fades ({tones.fade_s} s each) and "
            f"{settle_s} s to settle leaves no steady window"
        )
    padded = np.zeros((lead + frames + tail, len(history)))
    padded[lead : lead + frames] = samples
    try:
        drive = quantize_drive(padded) / DRIVE_FULL_SCALE
    except ValueError as error:
        raise ValueError(f"the multitone does not fit the 24-bit grid: {error}") from error
    drive.flags.writeable = False
    verdict = precheck(drive, sample_rate, limits, history)
    if not verdict.plays:
        raise SignalRefused(drive, tones.level_dbfs, verdict)
    return MultitoneStimulus(
        tones=tones,
        sample_rate=sample_rate,
        speakers=chosen,
        lead_s=float(lead_s),
        tail_s=float(tail_s),
        settle_s=float(settle_s),
        drive=drive,
        tones_frames=(lead, lead + frames),
        window_frames=window,
        verdict=verdict,
    )


def multitone_from_reference(reference: str) -> tuple[Multitone, dict[str, Any]]:
    """The multitone and the other settings a `MultitoneStimulus.reference` names, as
    `multitone_stimulus(tones, limits=..., history=..., **options)` takes them. A text
    that is not such a reference is a ValueError."""
    kind, *fields = reference.split(" ")
    if kind != REFERENCE_KIND:
        raise ValueError(f"a multitone reference starts with {REFERENCE_KIND!r}, not {reference!r}")
    values: dict[str, str] = {}
    for field in fields:
        name, sep, value = field.partition("=")
        if not sep or name in values:
            raise ValueError(f"{reference!r}: {field!r} is not one name=value setting")
        values[name] = value
    expected = {*_FLOATS, *_LISTS, "speakers", "sample_rate"}
    if set(values) != expected:
        missing = ", ".join(sorted(expected - set(values)))
        extra = ", ".join(sorted(set(values) - expected))
        raise ValueError(
            f"{reference!r}: missing {missing or 'nothing'}, unknown {extra or 'none'}"
        )
    try:
        numbers = {name: float(values[name]) for name in _FLOATS}
        frequencies = _split(values["frequencies_hz"])
        relative = _split(values["relative_levels_db"])
        phases = None if values["phases_rad"] == SCHROEDER else _split(values["phases_rad"])
        sample_rate = int(values["sample_rate"])
    except ValueError as error:
        raise ValueError(f"{reference!r}: {error}") from error
    tones = Multitone(
        frequencies_hz=frequencies,
        relative_levels_db=relative,
        duration_s=numbers["duration_s"],
        level_dbfs=numbers["level_dbfs"],
        fade_s=numbers["fade_s"],
        phases_rad=phases,
    )
    return tones, {
        "sample_rate": sample_rate,
        "speakers": tuple(values["speakers"].split("+")),
        "lead_s": numbers["lead_s"],
        "tail_s": numbers["tail_s"],
        "settle_s": numbers["settle_s"],
    }


def record_multitone_take(
    stimulus: MultitoneStimulus,
    *,
    take_id: str,
    session: PlaybackSession,
    setup: CaptureSetup,
    position: str,
    level: str,
    day: str,
    portion: str,
    block_frames: int = 4800,
    manifest: Path = MANIFEST_PATH,
    data_folder: Path = DATA_FOLDER,
) -> str:
    """Record one take of `stimulus` (`measurement.record_take`): its drive plays
    through the session's pre-check while `setup` captures, the manifest keeps its
    reference as the take's stimulus, the drive's playback table gains the tones'
    and the window's frames on the playback clock (`tones_start_frame`,
    `tones_end_frame`, `window_start_frame`, `window_end_frame`), and its level table
    gains `MultitoneStimulus.level_entries`.

    A stimulus made at another rate than the device plays is refused as
    `TakeFailed('drive', ...)` before anything opens; a drive the session's
    pre-check refuses raises `TakeFailed('refused', ...)` and sends the device no
    frame."""
    rate = session.device.sample_rate
    if stimulus.sample_rate != rate:
        raise TakeFailed(
            "drive",
            f"take {take_id!r}: the multitone was made at {stimulus.sample_rate} Hz and "
            f"the device plays at {rate} Hz",
        )
    return record_take(
        stimulus.drive,
        take_id=take_id,
        session=session,
        setup=setup,
        position=position,
        level=level,
        day=day,
        stimulus=stimulus.reference,
        portion=portion,
        block_frames=block_frames,
        stimulus_frames={TONES: stimulus.tones_frames, WINDOW: stimulus.window_frames},
        drive_level=stimulus.level_entries(),
        manifest=manifest,
        data_folder=data_folder,
    )


def _join(values: Sequence[float]) -> str:
    return ",".join(repr(float(value)) for value in values)


def _split(text: str) -> tuple[float, ...]:
    return tuple(float(part) for part in text.split(","))
