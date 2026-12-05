"""A long take with fixed sweep markers at its start, its end and every ten minutes
(P-10, P-11, P-17, P-34, P-27).

A long music take plays the same fixed sweep, the marker, on one playback path at
its start and end and at the schedule's interval between: every ten minutes
(`TEN_MINUTES`, P-10), or every five on a rerun when the P-17 check fails
(`FIVE_MINUTES`, `marker_schedule`). The alignment step finds each marker in both
mics' recordings and interpolates between them (P-34); the drift check predicts
each marker that has two neighbours from those two alone and compares (P-17).

`plan_markers` works out where the markers go, from the length of the material
between them and the marker's block (its sweep with the silence before and after
it, `sweep_stimulus`); it needs no samples. Marker `k` (`marker00`, `marker01`, ...)
starts its block `k` intervals after the first; the material plays, in order,
in what is left between blocks, and the end marker follows the material's last
frame. The plan names:

- `reference`: the marker's `SweepStimulus.reference`, which makes the same marker
  again sample for sample (`sweep_stimulus.sweep_from_reference`);
- `ids` and `frames`: each marker's ID and where its sweep starts in the drive,
  every sweep `sweep_frames` long;
- `fit`: the markers the time-stretch fit interpolates between, every one of them;
- `checks`: the P-17 check's assignments: each marker with two neighbours is
  checked against a prediction fitted from those two neighbours alone, so the
  marker checked is never one of the markers it is predicted from (P-34's
  independent markers). On the ten-minute schedule the two are twenty minutes
  apart.

`long_take` builds the timeline: the marker blocks and the material between them,
on the 24-bit grid, checked by the pre-check as one sound from the playback
history before it can play (level-limits.md, The check). A timeline refused raises
`SignalRefused` and no drive exists. `record_long_take` records it through
`measurement.record_take`: the plan goes to the manifest as the take's
`[take.markers]` table, and each marker's sweep goes to the drive's playback table
as `<id>_start_frame` and `<id>_end_frame` on the playback clock.
`take_marker_plan` reads the plan back from a loaded take. Nothing here opens a
device.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from speaker_correction.audio_device import SAMPLE_RATE
from speaker_correction.fixed_level import SignalRefused
from speaker_correction.log_sweep import LogSweep
from speaker_correction.measurement import CaptureSetup, TakeFailed, quantize_drive, record_take
from speaker_correction.playback import PlaybackSession
from speaker_correction.precheck import SustainedLimits, Verdict, precheck
from speaker_correction.sustained import SustainedState
from speaker_correction.sweep_stimulus import SweepStimulus, sweep_from_reference, sweep_stimulus
from speaker_correction.takes import (
    DATA_FOLDER,
    DRIVE_FULL_SCALE,
    MANIFEST_PATH,
    Scalar,
    Take,
)


@dataclass(frozen=True)
class MarkerSchedule:
    """How often a long take plays its marker: every `interval_s` seconds."""

    name: str
    interval_s: float


TEN_MINUTES = MarkerSchedule("ten-minute", 600.0)
"""A marker every ten minutes (P-10)."""

FIVE_MINUTES = MarkerSchedule("five-minute", 300.0)
"""A marker every five minutes: the rerun when the P-17 check fails."""

_NAMED = {schedule.name: schedule for schedule in (TEN_MINUTES, FIVE_MINUTES)}


def marker_schedule(*, p17_check_failed: bool = False) -> MarkerSchedule:
    """The ten-minute schedule, or the five-minute one when the P-17 check on a
    take at ten minutes failed."""
    return FIVE_MINUTES if p17_check_failed else TEN_MINUTES


@dataclass(frozen=True)
class MarkerCheck:
    """One assignment of the P-17 check: `marker` is predicted from `fit`, its two
    neighbours, and compared with its recording."""

    marker: str
    fit: tuple[str, str]


@dataclass(frozen=True)
class MarkerPlan:
    """Where a long take's markers play and what each is for. Frames count from
    the drive's first frame; `frames[k]` is where marker `ids[k]`'s sweep starts."""

    schedule: MarkerSchedule
    reference: str
    sample_rate: int
    interval_frames: int
    sweep_frames: int
    drive_frames: int
    ids: tuple[str, ...]
    frames: tuple[int, ...]
    fit: tuple[str, ...]
    checks: tuple[MarkerCheck, ...]

    def stimulus_frames(self) -> dict[str, tuple[int, int]]:
        """Each marker's sweep, `(start, end)` frames into the drive, by ID."""
        return {i: (f, f + self.sweep_frames) for i, f in zip(self.ids, self.frames, strict=True)}

    def table(self) -> dict[str, Scalar]:
        """The plan as the manifest's `[take.markers]` table: plain values, lists as
        IDs separated by spaces. `marker_plan_from_table` reads it back."""
        table: dict[str, Scalar] = {
            "schedule": self.schedule.name,
            "interval_s": float(self.schedule.interval_s),
            "interval_frames": self.interval_frames,
            "sample_rate": self.sample_rate,
            "reference": self.reference,
            "sweep_frames": self.sweep_frames,
            "drive_frames": self.drive_frames,
            "ids": " ".join(self.ids),
            "fit": " ".join(self.fit),
            "checks": " ".join(check.marker for check in self.checks),
        }
        for marker_id, frame in zip(self.ids, self.frames, strict=True):
            table[f"{marker_id}_frame"] = frame
        for check in self.checks:
            table[f"{check.marker}_fit"] = " ".join(check.fit)
        return table


def plan_markers(
    material_frames: int, marker: SweepStimulus, schedule: MarkerSchedule = TEN_MINUTES
) -> MarkerPlan:
    """The marker plan for `material_frames` of material between markers made as
    `marker` (its drive is one marker block), on `schedule`. ValueError when there
    is no material or the interval leaves no room for material between blocks."""
    if isinstance(material_frames, bool) or int(material_frames) != material_frames:
        raise ValueError(f"the material is a whole number of frames, not {material_frames}")
    material_frames = int(material_frames)
    if material_frames < 1:
        raise ValueError("a long take needs material between its markers, at least one frame")
    if not (math.isfinite(schedule.interval_s) and schedule.interval_s > 0):
        raise ValueError(f"the interval is a positive number of seconds, not {schedule}")
    rate = marker.sample_rate
    interval = round(schedule.interval_s * rate)
    block = len(marker.drive)
    lead, end = marker.sweep_frames
    room = interval - block
    if room < 1:
        raise ValueError(
            f"the {schedule.name} schedule's interval ({interval} frames) leaves no room "
            f"for material between marker blocks of {block} frames"
        )
    pieces = math.ceil(material_frames / room)
    blocks = [k * interval for k in range(pieces)]
    blocks.append((pieces - 1) * interval + block + material_frames - (pieces - 1) * room)
    ids = tuple(f"marker{k:02d}" for k in range(len(blocks)))
    checks = tuple(MarkerCheck(ids[k], (ids[k - 1], ids[k + 1])) for k in range(1, len(ids) - 1))
    return MarkerPlan(
        schedule=schedule,
        reference=marker.reference,
        sample_rate=rate,
        interval_frames=interval,
        sweep_frames=end - lead,
        drive_frames=material_frames + len(blocks) * block,
        ids=ids,
        frames=tuple(start + lead for start in blocks),
        fit=ids,
        checks=checks,
    )


_KEYS = (
    "schedule",
    "interval_s",
    "interval_frames",
    "sample_rate",
    "reference",
    "sweep_frames",
    "drive_frames",
    "ids",
    "fit",
    "checks",
)


def marker_plan_from_table(table: Mapping[str, Scalar]) -> MarkerPlan:
    """The plan a `[take.markers]` table holds (`MarkerPlan.table`). ValueError for
    a table that does not hold together: a key missing or unknown, a schedule
    named as a planned one at another interval, markers that are not where the
    schedule puts them, an end marker no more than one marker block (the
    reference's `lead_s`, sweep and `tail_s`) after the one before (no material
    in the last stretch) or more than one interval after it (markers missing), a
    drive that does not end with the end marker's block, a fit that is not every
    marker once in order, or checks that are not every marker with two
    neighbours, each predicted from those two."""
    missing = [key for key in _KEYS if key not in table]
    if missing:
        raise ValueError(f"the marker table has no {', '.join(missing)}")
    ids = tuple(str(table["ids"]).split())
    if len(ids) < 2 or len(set(ids)) != len(ids):
        raise ValueError(f"a long take has a start and an end marker, each once, not {ids}")
    known = {*_KEYS, *(f"{i}_frame" for i in ids)}
    checked = tuple(str(table["checks"]).split())
    known |= {f"{i}_fit" for i in checked}
    unknown = sorted(set(table) - known)
    if unknown:
        raise ValueError(f"the marker table has unknown keys {', '.join(unknown)}")

    name, interval_s = str(table["schedule"]), float(table["interval_s"])
    if name in _NAMED and _NAMED[name].interval_s != interval_s:
        raise ValueError(
            f"the {name} schedule is every {_NAMED[name].interval_s} s, not {interval_s}"
        )
    schedule = MarkerSchedule(name, interval_s)
    sweep, options = sweep_from_reference(str(table["reference"]))
    rate = int(table["sample_rate"])
    if options["sample_rate"] != rate:
        raise ValueError(f"the marker was made at {options['sample_rate']} Hz, not {rate}")
    interval = int(table["interval_frames"])
    if interval != round(interval_s * rate):
        raise ValueError(f"{interval} frames is not {interval_s} s at {rate} Hz")
    sweep_frames = int(table["sweep_frames"])
    if sweep_frames != round(sweep.duration_s * rate):
        raise ValueError(f"the marker's sweep is not {sweep_frames} frames long")

    frames = tuple(int(table[f"{i}_frame"]) for i in ids)
    lead = round(options["lead_s"] * rate)
    block = lead + sweep_frames + round(options["tail_s"] * rate)
    interior = [frames[0] + k * interval for k in range(len(ids) - 1)]
    last_ok = block < frames[-1] - frames[-2] <= interval
    if frames[0] != lead or list(frames[:-1]) != interior or not last_ok:
        raise ValueError(
            f"the markers at {frames} are not at the start and every {interval} frames, "
            f"with the end marker more than one block of {block} frames and at most one "
            f"interval after the one before"
        )
    drive_frames = int(table["drive_frames"])
    if drive_frames != frames[-1] - lead + block:
        raise ValueError(
            f"the drive of {drive_frames} frames does not end with the end marker's block"
        )
    fit = tuple(str(table["fit"]).split())
    if fit != ids:
        raise ValueError(f"the fit uses every marker, each once, in order, not {fit}")
    if checked != ids[1:-1]:
        raise ValueError(f"every marker with two neighbours is checked, not {checked}")
    checks = []
    for k, marker_id in enumerate(checked, start=1):
        if f"{marker_id}_fit" not in table:
            raise ValueError(f"marker {marker_id} is checked but not assigned")
        pair = tuple(str(table[f"{marker_id}_fit"]).split())
        if pair != (ids[k - 1], ids[k + 1]):
            raise ValueError(
                f"marker {marker_id} is predicted from its neighbours "
                f"{ids[k - 1]} and {ids[k + 1]}, not {pair}"
            )
        checks.append(MarkerCheck(marker_id, (pair[0], pair[1])))
    return MarkerPlan(
        schedule=schedule,
        reference=str(table["reference"]),
        sample_rate=rate,
        interval_frames=interval,
        sweep_frames=sweep_frames,
        drive_frames=drive_frames,
        ids=ids,
        frames=frames,
        fit=fit,
        checks=tuple(checks),
    )


def take_marker_plan(take: Take) -> MarkerPlan:
    """The marker plan of a loaded take. ValueError for a take with no markers."""
    if not take.markers:
        raise ValueError(f"take {take.take_id!r} has no sweep markers")
    return marker_plan_from_table(take.markers)


@dataclass(frozen=True, eq=False)
class LongTake:
    """A long take's timeline, checked by the pre-check: `drive` is (frames,
    speakers) floats on the 24-bit grid, read-only, with `marker`'s drive at every
    block of `plan` and the material, in order, between them. `verdict` is the
    pre-check's verdict on the whole drive from the history it was made for."""

    plan: MarkerPlan
    marker: SweepStimulus
    material_reference: str
    drive: np.ndarray
    verdict: Verdict

    @property
    def stimulus(self) -> str:
        """What the manifest keeps as the take's stimulus."""
        return f"long-take {self.plan.schedule.name} markers, material: {self.material_reference}"


def long_take(
    material: np.ndarray,
    material_reference: str,
    marker: LogSweep,
    schedule: MarkerSchedule = TEN_MINUTES,
    sample_rate: int = SAMPLE_RATE,
    *,
    limits: SustainedLimits,
    history: Sequence[SustainedState],
    speakers: Sequence[str] | None = None,
    lead_s: float = 0.0,
    tail_s: float = 0.0,
) -> LongTake:
    """The timeline of a long take: `material` ((frames, speakers) floats, full
    scale at 1.0, one channel per speaker of `history`), named by
    `material_reference`, with the fixed sweep `marker` on `speakers` (all when
    omitted), `lead_s` and `tail_s` of silence around it, at the start, the end and
    every `schedule` interval. The whole timeline is checked from `history`
    against `limits`.

    Raises `SignalRefused` when the pre-check refuses the marker or the timeline,
    and ValueError for material or settings that cannot make one."""
    history = tuple(history)
    if not isinstance(material_reference, str) or not material_reference.strip():
        raise ValueError("the material needs a reference (text) for the take's stimulus")
    signal = np.asarray(material)
    if signal.ndim != 2 or signal.shape[1] != len(history):
        raise ValueError(
            f"the material is (frames, {len(history)}) samples, one channel per speaker, "
            f"not shape {signal.shape}"
        )
    stimulus = sweep_stimulus(
        marker,
        sample_rate,
        limits=limits,
        history=history,
        speakers=speakers,
        lead_s=lead_s,
        tail_s=tail_s,
    )
    plan = plan_markers(len(signal), stimulus, schedule)
    try:
        grid = quantize_drive(signal) / DRIVE_FULL_SCALE
    except ValueError as error:
        raise ValueError(f"the material does not fit the 24-bit grid: {error}") from error

    block = len(stimulus.drive)
    lead = stimulus.sweep_frames[0]
    drive = np.zeros((plan.drive_frames, len(history)))
    used = 0
    for k, frame in enumerate(plan.frames):
        start = frame - lead
        drive[start : start + block] = stimulus.drive
        if k + 1 < len(plan.frames):
            piece = plan.frames[k + 1] - lead - start - block
            drive[start + block : start + block + piece] = grid[used : used + piece]
            used += piece
    drive.flags.writeable = False
    verdict = precheck(drive, stimulus.sample_rate, limits, history)
    if not verdict.plays:
        raise SignalRefused(drive, marker.level_dbfs, verdict)
    return LongTake(
        plan=plan,
        marker=stimulus,
        material_reference=material_reference,
        drive=drive,
        verdict=verdict,
    )


def record_long_take(
    take: LongTake,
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
    """Record one long take (`measurement.record_take`): its timeline plays through
    the session's pre-check while `setup` captures; the manifest keeps the take's
    stimulus, its marker plan as `[take.markers]` and each marker's sweep on the
    playback clock in the drive's playback table.

    A timeline made at another rate than the device plays is refused as
    `TakeFailed('drive', ...)` before anything opens; one the session's pre-check
    refuses raises `TakeFailed('refused', ...)` and sends the device no frame."""
    rate = session.device.sample_rate
    if take.plan.sample_rate != rate:
        raise TakeFailed(
            "drive",
            f"take {take_id!r}: the timeline was made at {take.plan.sample_rate} Hz and "
            f"the device plays at {rate} Hz",
        )
    return record_take(
        take.drive,
        take_id=take_id,
        session=session,
        setup=setup,
        position=position,
        level=level,
        day=day,
        stimulus=take.stimulus,
        portion=portion,
        block_frames=block_frames,
        stimulus_frames=take.plan.stimulus_frames(),
        markers=take.plan.table(),
        manifest=manifest,
        data_folder=data_folder,
    )
