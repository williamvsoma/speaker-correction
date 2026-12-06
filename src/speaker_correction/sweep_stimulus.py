"""A sine sweep as a measurement stimulus (D-08, D-16, P-27, P-28, P-34).

A take that measures the room, or plays a timing reference, names its sweep by the
settings of `log_sweep.LogSweep`: the range, the duration and the fixed RMS level.
`sweep_stimulus` makes it with the stage 0 generator (`log_sweep.generate_log_sweep`),
on the speakers named (D-16 solo takes), with silence before it (`lead_s`) and after
it (`tail_s`, for the room's decay). It gives the take three things:

- `reference`: one line of text that names every setting, so the same drive can be
  made again from it (`sweep_from_reference`), sample for sample. It is what the
  take manifest keeps as the take's stimulus.
- `drive`: the exact speaker channels to play, (frames, speakers) floats already on
  the interface's 24-bit grid, so what is checked, played and saved is the same
  samples.
- `sweep_frames`: where in the drive the sweep plays, `(start, end)`; a recorded take
  turns it into frames on the playback clock.

The sweep passes the pre-check twice before it can play: alone, as it is generated,
and then as the whole drive, padded and on the grid, from the playback history and
against the limits the caller gives. A sweep refused at either raises `SignalRefused`
and no drive exists to play. `record_sweep_take` plays the drive through
`measurement.record_take`, whose session checks it once more from its own history
before any frame goes to the device. Nothing here opens a device.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from speaker_correction.audio_device import SAMPLE_RATE
from speaker_correction.fixed_level import SignalRefused
from speaker_correction.log_sweep import LogSweep, generate_log_sweep
from speaker_correction.measurement import (
    SPEAKERS,
    CaptureSetup,
    TakeFailed,
    quantize_drive,
    record_take,
)
from speaker_correction.playback import PlaybackSession
from speaker_correction.precheck import SustainedLimits, Verdict, precheck
from speaker_correction.sustained import SustainedState
from speaker_correction.takes import DATA_FOLDER, DRIVE_FULL_SCALE, MANIFEST_PATH

REFERENCE_KIND = "log-sweep"
"""The first word of every sweep stimulus's reference."""

SWEEP = "sweep"
"""The name of the sweep's frames in a take's playback table: `sweep_start_frame`
and `sweep_end_frame`, on the playback clock."""

_FLOATS = ("start_hz", "stop_hz", "duration_s", "level_dbfs", "fade_s", "lead_s", "tail_s")


@dataclass(frozen=True, eq=False)
class SweepStimulus:
    """A sweep ready to play as a take's drive, checked by the pre-check.

    `drive` is (frames, speakers) floats on the 24-bit grid, read-only: `lead_s` of
    silence, the sweep on the `speakers` named (the others silent), `tail_s` of
    silence. `sweep_frames` is where the sweep is in it. `verdict` is the pre-check's
    verdict on the whole drive from the history it was made for."""

    sweep: LogSweep
    sample_rate: int
    speakers: tuple[str, ...]
    lead_s: float
    tail_s: float
    drive: np.ndarray
    sweep_frames: tuple[int, int]
    verdict: Verdict

    @property
    def reference(self) -> str:
        """Every setting, as one line of text: `sweep_from_reference` reads it back."""
        return sweep_reference(
            self.sweep,
            speakers=self.speakers,
            lead_s=self.lead_s,
            tail_s=self.tail_s,
            sample_rate=self.sample_rate,
        )


def sweep_reference(
    sweep: LogSweep,
    *,
    speakers: Sequence[str],
    lead_s: float,
    tail_s: float,
    sample_rate: int,
) -> str:
    """The one line of text naming a sweep stimulus's every setting, as
    `SweepStimulus.reference` gives it and `sweep_from_reference` reads it."""
    fields = [
        REFERENCE_KIND,
        f"start_hz={float(sweep.start_hz)!r}",
        f"stop_hz={float(sweep.stop_hz)!r}",
        f"duration_s={float(sweep.duration_s)!r}",
        f"level_dbfs={float(sweep.level_dbfs)!r}",
        f"fade_s={float(sweep.fade_s)!r}",
        f"speakers={'+'.join(speakers)}",
        f"lead_s={float(lead_s)!r}",
        f"tail_s={float(tail_s)!r}",
        f"sample_rate={int(sample_rate)}",
    ]
    return " ".join(fields)


def sweep_stimulus(
    sweep: LogSweep,
    sample_rate: int = SAMPLE_RATE,
    *,
    limits: SustainedLimits,
    history: Sequence[SustainedState],
    speakers: Sequence[str] | None = None,
    lead_s: float = 0.0,
    tail_s: float = 0.0,
) -> SweepStimulus:
    """The sweep `sweep` as a take's drive at `sample_rate` (48 kHz by default), one
    channel per speaker of `history`, checked from `history` against `limits`.

    `speakers` names who plays it (`left`, `right`; all of the history's speakers when
    omitted). `lead_s` and `tail_s` are the silence before and after it, rounded to
    whole frames. Raises `SignalRefused` when the pre-check refuses the sweep or the
    drive, and ValueError for settings that cannot make one.
    """
    history = tuple(history)
    names = SPEAKERS[: len(history)]
    chosen = names if speakers is None else tuple(speakers)
    if not chosen or len(set(chosen)) != len(chosen) or any(s not in names for s in chosen):
        raise ValueError(
            f"a sweep plays on one or more of the speakers {names}, each once, not {chosen}"
        )
    for name, seconds in (("lead_s", lead_s), ("tail_s", tail_s)):
        if not (math.isfinite(seconds) and seconds >= 0):
            raise ValueError(f"{name} is a finite number of seconds, 0 or more, not {seconds}")
    if sample_rate != int(sample_rate):
        raise ValueError(f"the sample rate is a whole number of hertz, not {sample_rate}")
    sample_rate = int(sample_rate)

    checked = generate_log_sweep(
        sweep,
        sample_rate,
        limits=limits,
        history=history,
        speakers=[names.index(s) for s in chosen],
    )
    sweep_samples = checked.samples.reshape(len(checked.samples), -1)
    lead = round(lead_s * sample_rate)
    tail = round(tail_s * sample_rate)
    padded = np.zeros((lead + len(sweep_samples) + tail, len(history)))
    padded[lead : lead + len(sweep_samples)] = sweep_samples
    try:
        drive = quantize_drive(padded) / DRIVE_FULL_SCALE
    except ValueError as error:
        raise ValueError(f"the sweep does not fit the 24-bit grid: {error}") from error
    drive.flags.writeable = False
    verdict = precheck(drive, sample_rate, limits, history)
    if not verdict.plays:
        raise SignalRefused(drive, sweep.level_dbfs, verdict)
    return SweepStimulus(
        sweep=sweep,
        sample_rate=sample_rate,
        speakers=chosen,
        lead_s=float(lead_s),
        tail_s=float(tail_s),
        drive=drive,
        sweep_frames=(lead, lead + len(sweep_samples)),
        verdict=verdict,
    )


def sweep_from_reference(reference: str) -> tuple[LogSweep, dict[str, Any]]:
    """The sweep and the other settings a `SweepStimulus.reference` names, as
    `sweep_stimulus(sweep, limits=..., history=..., **options)` takes them. A text
    that is not such a reference is a ValueError."""
    kind, *fields = reference.split(" ")
    if kind != REFERENCE_KIND:
        raise ValueError(f"a sweep reference starts with {REFERENCE_KIND!r}, not {reference!r}")
    values: dict[str, str] = {}
    for field in fields:
        name, sep, value = field.partition("=")
        if not sep or name in values:
            raise ValueError(f"{reference!r}: {field!r} is not one name=value setting")
        values[name] = value
    expected = {*_FLOATS, "speakers", "sample_rate"}
    if set(values) != expected:
        missing = ", ".join(sorted(expected - set(values)))
        extra = ", ".join(sorted(set(values) - expected))
        raise ValueError(
            f"{reference!r}: missing {missing or 'nothing'}, unknown {extra or 'none'}"
        )
    try:
        numbers = {name: float(values[name]) for name in _FLOATS}
        sample_rate = int(values["sample_rate"])
    except ValueError as error:
        raise ValueError(f"{reference!r}: {error}") from error
    sweep = LogSweep(
        start_hz=numbers["start_hz"],
        stop_hz=numbers["stop_hz"],
        duration_s=numbers["duration_s"],
        level_dbfs=numbers["level_dbfs"],
        fade_s=numbers["fade_s"],
    )
    return sweep, {
        "sample_rate": sample_rate,
        "speakers": tuple(values["speakers"].split("+")),
        "lead_s": numbers["lead_s"],
        "tail_s": numbers["tail_s"],
    }


def record_sweep_take(
    stimulus: SweepStimulus,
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
    reference as the take's stimulus, and the drive's playback table gains the
    sweep's frames on the playback clock (`sweep_start_frame`, `sweep_end_frame`).

    A stimulus made at another rate than the device plays is refused as
    `TakeFailed('drive', ...)` before anything opens; a drive the session's
    pre-check refuses raises `TakeFailed('refused', ...)` and sends the device no
    frame."""
    rate = session.device.sample_rate
    if stimulus.sample_rate != rate:
        raise TakeFailed(
            "drive",
            f"take {take_id!r}: the sweep was made at {stimulus.sample_rate} Hz and the "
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
        stimulus_frames={SWEEP: stimulus.sweep_frames},
        manifest=manifest,
        data_folder=data_folder,
    )
