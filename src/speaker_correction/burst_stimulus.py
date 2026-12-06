"""A step of the level check below the crossover as a take's stimulus: a train of
short tone bursts at a fixed level, with a fixed rest between them (D-22, D-24,
P-22, P-27, P-28).

The level check raises the level in small steps until the first sign of limiting
or the ceiling, with short bursts at several frequencies below 2.6 kHz
(measurement.md, Level check and hearing safety). The approved take plan supplies
every setting of a step: the burst's frequency, length and fixed level
(`tone_burst.ToneBurst`), how many bursts and the rest between them
(`BurstTrain`), and which level-check series and which step of it the take is.
Nothing here chooses a level or raises one.

`burst_train_stimulus` makes the step's drive and gives the take:

- `reference`: one line of text naming every setting, the series and the step, so
  the same drive can be made again from it (`burst_train_from_reference`), sample
  for sample. It is what the take manifest keeps as the take's stimulus.
- `drive`: the exact speaker channels to play, (frames, speakers) floats on the
  interface's 24-bit grid: `lead_s` of silence, the bursts with `rest_s` of
  silence between them, `tail_s` of silence. Every burst is the same samples at
  the same fixed level: the drive of a step is fixed.
- `burst_frames`: where each burst is in the drive, `(start, end)`.
- `window_frames`: each burst's analysis window, `(start, end)`: the burst less
  its fade at each end, where the tone is at its full level. The mic's level is
  read over these windows to see whether 1 dB more input gave 1 dB more sound.
- `window_rms_dbfs`: each playing speaker's digital RMS over the windows, on the
  drive's samples.
- `series` and `step`: the level-check series (a plain word, such as
  `lc-500hz-left`) and the step's number in it (1, 2, ...), kept in the
  reference and in the drive's level table.

Every burst and the whole train pass the pre-check before anything can play
(level-limits.md, The check). Each burst is checked at its place in the train,
from the history the bursts and rests before it leave (`generate_tone_burst`), so
the burst a train cannot take is named; then the whole drive, padded and on the
grid, is checked once more from the history given. Power accumulates over a train
the way the averages carry it, so a train can be refused although its burst alone
passes. A refusal raises `BurstTrainRefused` (a `SignalRefused`) and no drive
exists to play. `record_burst_train_take` plays the drive through
`measurement.record_take`, whose session checks it again from its own history
before any frame goes to the device. Nothing here opens a device.
"""

import math
import re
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
from speaker_correction.playback import PlaybackSession
from speaker_correction.precheck import SustainedLimits, Verdict, advance_silence, precheck
from speaker_correction.sustained import SustainedState
from speaker_correction.takes import DATA_FOLDER, DRIVE_FULL_SCALE, MANIFEST_PATH, Scalar
from speaker_correction.tone_burst import ToneBurst, generate_tone_burst

REFERENCE_KIND = "tone-burst-train"
"""The first word of every burst-train stimulus's reference."""

LONGEST_TRAIN = 100
"""The most bursts one step holds: a step is a short train, not a held sound."""

SERIES_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
"""A level-check series is named by letters, digits, '.', '_' and '-'."""

_FLOATS = ("frequency_hz", "duration_s", "level_dbfs", "fade_s", "rest_s", "lead_s", "tail_s")
_INTS = ("count", "step", "sample_rate")


@dataclass(frozen=True)
class BurstTrain:
    """One step of the level check: `count` bursts of `burst`, each followed by
    `rest_s` seconds of silence before the next."""

    burst: ToneBurst
    count: int
    rest_s: float


class BurstTrainRefused(SignalRefused):
    """The pre-check refused a burst train. `burst` is the 1-based number of the
    first burst refused at its place in the train, or None when the bursts each
    passed and the whole drive was refused."""

    def __init__(self, samples: np.ndarray, level_dbfs: float, verdict: Verdict, burst: int | None):
        super().__init__(samples, level_dbfs, verdict)
        self.burst = burst
        where = "the whole train" if burst is None else f"burst {burst}"
        self.args = (f"{where}: {self.args[0]}",)


@dataclass(frozen=True, eq=False)
class BurstStimulus:
    """A level-check step ready to play as a take's drive, checked by the pre-check.

    `drive` is (frames, speakers) floats on the 24-bit grid, read-only. `burst_frames`
    and `window_frames` give each burst and its analysis window, in order. `verdict`
    is the pre-check's verdict on the whole drive from the history it was made for."""

    train: BurstTrain
    series: str
    step: int
    sample_rate: int
    speakers: tuple[str, ...]
    lead_s: float
    tail_s: float
    drive: np.ndarray
    burst_frames: tuple[tuple[int, int], ...]
    window_frames: tuple[tuple[int, int], ...]
    verdict: Verdict

    @property
    def route(self) -> str:
        """The speakers the bursts play on: `left`, `right` or `left+right`."""
        return "+".join(self.speakers)

    @property
    def reference(self) -> str:
        """Every setting, the series and the step, as one line of text:
        `burst_train_from_reference` reads it back."""
        burst = self.train.burst
        fields = [
            REFERENCE_KIND,
            f"series={self.series}",
            f"step={self.step}",
            f"frequency_hz={burst.frequency_hz!r}",
            f"duration_s={burst.duration_s!r}",
            f"level_dbfs={burst.level_dbfs!r}",
            f"fade_s={burst.fade_s!r}",
            f"count={self.train.count}",
            f"rest_s={self.train.rest_s!r}",
            f"speakers={self.route}",
            f"lead_s={self.lead_s!r}",
            f"tail_s={self.tail_s!r}",
            f"sample_rate={self.sample_rate}",
        ]
        return " ".join(fields)

    @property
    def window_rms_dbfs(self) -> dict[str, float]:
        """Each playing speaker's digital RMS level over the bursts' windows taken
        together, in dBFS, on the drive's samples."""
        return {
            name: rms_level_dbfs(
                np.concatenate(
                    [self.drive[a:b, SPEAKERS.index(name)] for a, b in self.window_frames]
                )
            )
            for name in self.speakers
        }

    def stimulus_frames(self) -> dict[str, tuple[int, int]]:
        """The drive's named parts for the take's playback table: `burst_<n>` and
        `window_<n>` for each burst n = 1, 2, ..."""
        parts: dict[str, tuple[int, int]] = {}
        for n, (burst, window) in enumerate(
            zip(self.burst_frames, self.window_frames, strict=True), start=1
        ):
            parts[f"burst_{n}"] = burst
            parts[f"window_{n}"] = window
        return parts

    def level_entries(self) -> dict[str, Scalar]:
        """What the take's drive level table keeps for the level check: the series
        and step, the requested level, the burst's frequency, length, count and
        rest, the route, and each playing speaker's window RMS
        (`window_<speaker>_rms_dbfs`)."""
        burst = self.train.burst
        entries: dict[str, Scalar] = {
            "level_check_series": self.series,
            "level_check_step": self.step,
            "requested_rms_dbfs": float(burst.level_dbfs),
            "burst_frequency_hz": float(burst.frequency_hz),
            "burst_duration_s": float(burst.duration_s),
            "burst_count": self.train.count,
            "burst_rest_s": float(self.train.rest_s),
            "route": self.route,
        }
        for name, level in self.window_rms_dbfs.items():
            entries[f"window_{name}_rms_dbfs"] = level
        return entries


def burst_train_stimulus(
    train: BurstTrain,
    sample_rate: int = SAMPLE_RATE,
    *,
    series: str,
    step: int,
    limits: SustainedLimits,
    history: Sequence[SustainedState],
    speakers: Sequence[str] | None = None,
    lead_s: float = 0.0,
    tail_s: float = 0.0,
) -> BurstStimulus:
    """The level-check step `step` of `series`: `train` as a take's drive at
    `sample_rate` (48 kHz by default), one channel per speaker of `history`, every
    burst and the whole drive checked from `history` against `limits`.

    `speakers` names who plays it (`left`, `right`; all of the history's speakers
    when omitted). `lead_s` and `tail_s` are the silence before the first burst and
    after the last one; `rest_s` is only between bursts. Each is rounded to whole
    frames. Raises `BurstTrainRefused` when the
    pre-check refuses a burst at its place or the whole drive, and ValueError for
    settings that cannot make the train (the burst's own: 45 Hz up to below the
    2.6 kHz crossover, P-28).
    """
    if not (isinstance(series, str) and SERIES_PATTERN.fullmatch(series)):
        raise ValueError(
            f"a level-check series is named by letters, digits, '.', '_' and '-', not {series!r}"
        )
    if not (isinstance(step, int) and not isinstance(step, bool) and step >= 1):
        raise ValueError(f"a level-check step is numbered 1, 2, ..., not {step!r}")
    count = train.count
    if not (isinstance(count, int) and not isinstance(count, bool) and 1 <= count <= LONGEST_TRAIN):
        raise ValueError(f"a train holds 1 to {LONGEST_TRAIN} bursts, not {count!r}")
    for name, seconds in (("rest_s", train.rest_s), ("lead_s", lead_s), ("tail_s", tail_s)):
        if not (math.isfinite(seconds) and seconds >= 0):
            raise ValueError(f"{name} is a finite number of seconds, 0 or more, not {seconds}")
    if sample_rate != int(sample_rate) or sample_rate <= 0:
        raise ValueError(f"the sample rate is a whole number of hertz, not {sample_rate}")
    sample_rate = int(sample_rate)
    history = tuple(history)
    names = SPEAKERS[: len(history)]
    chosen = names if speakers is None else tuple(speakers)
    if not chosen or len(set(chosen)) != len(chosen) or any(s not in names for s in chosen):
        raise ValueError(
            f"bursts play on one or more of the speakers {names}, each once, not {chosen}"
        )
    playing = [names.index(s) for s in chosen]

    rest = round(train.rest_s * sample_rate)
    lead = round(lead_s * sample_rate)
    tail = round(tail_s * sample_rate)
    fade = round(train.burst.fade_s * sample_rate)
    # Each burst at its place: from the history the bursts and rests before it leave.
    state = history
    checked = None
    for n in range(1, count + 1):
        try:
            checked = generate_tone_burst(
                train.burst, sample_rate, limits=limits, history=state, speakers=playing
            )
        except SignalRefused as refused:
            raise BurstTrainRefused(
                refused.samples, train.burst.level_dbfs, refused.verdict, burst=n
            ) from refused
        state = advance_silence(checked.verdict.projected, rest / sample_rate)
    samples = checked.samples.reshape(len(checked.samples), -1)
    frames = len(samples)
    starts = [lead + k * (frames + rest) for k in range(count)]
    total = lead + count * frames + (count - 1) * rest + tail
    padded = np.zeros((total, len(history)))
    for start in starts:
        padded[start : start + frames] = samples
    try:
        drive = quantize_drive(padded) / DRIVE_FULL_SCALE
    except ValueError as error:
        raise ValueError(f"the bursts do not fit the 24-bit grid: {error}") from error
    drive.flags.writeable = False
    verdict = precheck(drive, sample_rate, limits, history)
    if not verdict.plays:
        raise BurstTrainRefused(drive, train.burst.level_dbfs, verdict, burst=None)
    return BurstStimulus(
        train=train,
        series=series,
        step=step,
        sample_rate=sample_rate,
        speakers=chosen,
        lead_s=float(lead_s),
        tail_s=float(tail_s),
        drive=drive,
        burst_frames=tuple((s, s + frames) for s in starts),
        window_frames=tuple((s + fade, s + frames - fade) for s in starts),
        verdict=verdict,
    )


def burst_train_from_reference(reference: str) -> tuple[BurstTrain, dict[str, Any]]:
    """The train and the other settings a `BurstStimulus.reference` names, as
    `burst_train_stimulus(train, limits=..., history=..., **options)` takes them.
    A text that is not such a reference is a ValueError."""
    kind, *fields = reference.split(" ")
    if kind != REFERENCE_KIND:
        raise ValueError(
            f"a burst-train reference starts with {REFERENCE_KIND!r}, not {reference!r}"
        )
    values: dict[str, str] = {}
    for field in fields:
        name, sep, value = field.partition("=")
        if not sep or name in values:
            raise ValueError(f"{reference!r}: {field!r} is not one name=value setting")
        values[name] = value
    expected = {*_FLOATS, *_INTS, "series", "speakers"}
    if set(values) != expected:
        missing = ", ".join(sorted(expected - set(values)))
        extra = ", ".join(sorted(set(values) - expected))
        raise ValueError(
            f"{reference!r}: missing {missing or 'nothing'}, unknown {extra or 'none'}"
        )
    try:
        numbers = {name: float(values[name]) for name in _FLOATS}
        integers = {name: int(values[name]) for name in _INTS}
    except ValueError as error:
        raise ValueError(f"{reference!r}: {error}") from error
    train = BurstTrain(
        burst=ToneBurst(
            frequency_hz=numbers["frequency_hz"],
            duration_s=numbers["duration_s"],
            level_dbfs=numbers["level_dbfs"],
            fade_s=numbers["fade_s"],
        ),
        count=integers["count"],
        rest_s=numbers["rest_s"],
    )
    return train, {
        "sample_rate": integers["sample_rate"],
        "series": values["series"],
        "step": integers["step"],
        "speakers": tuple(values["speakers"].split("+")),
        "lead_s": numbers["lead_s"],
        "tail_s": numbers["tail_s"],
    }


def record_burst_train_take(
    stimulus: BurstStimulus,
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
    reference as the take's stimulus, the drive's playback table gains each burst's
    and each window's frames on the playback clock (`burst_<n>_start_frame`, ...,
    `window_<n>_end_frame`), and its level table gains
    `BurstStimulus.level_entries`.

    A stimulus made at another rate than the device plays is refused as
    `TakeFailed('drive', ...)` before anything opens; a drive the session's
    pre-check refuses raises `TakeFailed('refused', ...)` and sends the device no
    frame."""
    rate = session.device.sample_rate
    if stimulus.sample_rate != rate:
        raise TakeFailed(
            "drive",
            f"take {take_id!r}: the bursts were made at {stimulus.sample_rate} Hz and the "
            f"device plays at {rate} Hz",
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
        stimulus_frames=stimulus.stimulus_frames(),
        drive_level=stimulus.level_entries(),
        manifest=manifest,
        data_folder=data_folder,
    )
