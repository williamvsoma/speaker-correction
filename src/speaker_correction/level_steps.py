"""How much the sound at the mic rises for each step of drive in the level check
(D-22, P-18, P-28).

The level check raises the level in small steps and reads whether the speaker
responds in step with the input: 1 dB more input, 1 dB more sound at the mic
(measurement.md, Level check and hearing safety). Below the 2.6 kHz crossover each
step is a train of short tone bursts (`burst_stimulus`, one frequency per series);
above it, the tweeter portion of music-shaped noise (`level_check_noise`). Each step
is one take.

`measure_level_steps(takes)` reads the steps in the order they played. Each
`LevelStepTake` is a take's measurement input on the playback grid
(`playback_grid.prepare_playback_grid_take`) and its calibrated pressure in pascals
over that grid take's whole valid span, in the representation
`umik_take.calibrate_umik_take` returns (`CalibratedUmikTake`): sample 0 of the
pressure is grid position `grid.valid[0]`, as `sum_residual` takes it. The
calibration file is never read here.

For each step it reads, from the take manifest by take ID:

- what the step is: a burst train's reference names its series and step; a noise
  step's are in the take's `level_check` table. Anything else is not a level-check
  step and is unusable outside any series;
- the defined window: each burst's window (the burst less its fades) or the noise's
  steady window, from the drive's playback table on the playback clock. The drive
  is read over the window; the pressure over the window `delay_frames` later, the
  path from a drive frame leaving to its sound reaching the mic on the playback grid.

and reports the actual digital drive RMS (the playing speakers' power added, on the
saved drive's samples), the recorded RMS SPL and peak SPL, and the playback gain
(GLOSSARY.md, Playback gain), all over the window.

Steps are grouped by series, kind and route, in the order each series first played.
Within a series every step is compared with the last usable step before it in
playback order: the input change is the change of drive RMS, the output change the
change of RMS SPL, and the shortfall the input change less the output change (the
playback gain lost). A step whose shortfall exceeds `tolerance_db` is not in step;
the first such step is the series' first shortfall, the first sign of limiting.

A step is only compared like for like: the same stimulus at another level. A burst
step must have the frequency, burst length, fade, count, rest and speakers of the
step it is compared with (the last usable step, or the series' first step read as
measured while there is none yet: a step that is not usable is never the
reference); a noise step its duration, band, fade, seed, speakers and settling,
with the band above the crossover. The capture is fixed gain: the pressure in
pascals with that step's pascals of full scale and the same value of each capture
entry naming a gain. A step that is not, or whose pressure is not the
take's own on the playback grid, is `unusable`. A step with any window frame the
grid take or the pressure's usable span lacks, a pressure that is not finite there,
or a drive that did not play through it is `missing`. A step whose recording is on
its rail anywhere it is read is `clipped`. None of them has a change, and none is
a shortfall: an unusable capture is told apart from a measured one. Step numbers a
series skips are its missing steps, and steps played out of their numbered order
are named.

A series is "in step throughout" only when every step after its first usable one
was compared and in step. Otherwise its verdict claims no more than was measured:
the highest step read in step (`in_step_through`) and the steps not read, or that
no step was compared.
"""

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from speaker_correction.burst_stimulus import burst_train_from_reference
from speaker_correction.capture_faults import rails
from speaker_correction.level_check_noise import WINDOW, noise_from_reference
from speaker_correction.measurement import SPEAKERS
from speaker_correction.playback_grid import HALF_WIDTH, PlaybackGridTake
from speaker_correction.repeat_difference import CalibratedPressure
from speaker_correction.sustained import CROSSOVER_HZ
from speaker_correction.takes import DATA_FOLDER, MANIFEST_PATH, Take, TakeError, load_take

BURST = "burst"
"""A step below the crossover: a train of short tone bursts."""

NOISE = "noise"
"""A step above the crossover: music-shaped noise."""

MEASURED = "measured"
UNUSABLE = "unusable"
MISSING = "missing"
CLIPPED = "clipped"

DEFAULT_TOLERANCE_DB = 0.5
"""A step short by more than this is not in step: well above the scatter of a quiet
step, well below a limiter's first dB."""

REFERENCE_PA = 20e-6
"""0 dB SPL, in pascals."""

UNITS = {
    "requested_dbfs": "dBFS (RMS)",
    "drive_rms_dbfs": "dBFS (RMS, playing speakers' power added)",
    "spl_rms_db": "dB SPL",
    "spl_peak_db": "dB SPL peak",
    "playback_gain_db": "dB SPL at 0 dBFS",
    "input_change_db": "dB",
    "output_change_db": "dB",
    "shortfall_db": "dB (input change less output change)",
    "window_frames": "frames on the playback grid (drive side)",
}

_GAIN = re.compile(r"gain", re.IGNORECASE)


@dataclass(frozen=True, eq=False)
class LevelStepTake:
    """One step's take as the measurement reads it: its measurement input on the
    playback grid and that input's calibrated pressure over the grid's valid span."""

    grid: PlaybackGridTake
    pressure: CalibratedPressure


@dataclass(frozen=True, eq=False)
class LevelStep:
    """One step as measured (module docstring).

    `playback` is its place among the takes given (0 first). `kind`, `series` and
    `step` are None for a take that is not a level-check step. `window_frames` are
    the windows read, drive frames from playback's start. The levels are None
    where the step could not be read; the changes are None for the first usable
    step of a series and for any step that is not `measured`. `against` is the take
    the changes are taken from."""

    take_id: str
    playback: int
    kind: str | None
    series: str | None
    step: int | None
    route: str | None
    status: str
    problems: tuple[str, ...] = ()
    frequency_hz: float | None = None
    band_hz: tuple[float, float] | None = None
    requested_dbfs: float | None = None
    window_frames: tuple[tuple[int, int], ...] = ()
    drive_rms_dbfs: float | None = None
    spl_rms_db: float | None = None
    spl_peak_db: float | None = None
    missing_frames: int = 0
    clipped_frames: int = 0
    against: str | None = None
    input_change_db: float | None = None
    output_change_db: float | None = None
    in_step: bool | None = None
    shape: tuple[Any, ...] | None = field(default=None, repr=False)
    gains: Mapping[str, Any] = field(default_factory=dict, repr=False)
    pa_per_full_scale: float | None = None

    @property
    def usable(self) -> bool:
        return self.status == MEASURED

    @property
    def playback_gain_db(self) -> float | None:
        if self.spl_rms_db is None or self.drive_rms_dbfs is None:
            return None
        return self.spl_rms_db - self.drive_rms_dbfs

    @property
    def shortfall_db(self) -> float | None:
        if self.input_change_db is None or self.output_change_db is None:
            return None
        return self.input_change_db - self.output_change_db

    def result(self) -> dict[str, Any]:
        return {
            "take_id": self.take_id,
            "playback": self.playback,
            "kind": self.kind,
            "series": self.series,
            "step": self.step,
            "route": self.route,
            "status": self.status,
            "problems": list(self.problems),
            "frequency_hz": self.frequency_hz,
            "band_hz": None if self.band_hz is None else list(self.band_hz),
            "requested_dbfs": self.requested_dbfs,
            "window_frames": [list(w) for w in self.window_frames],
            "drive_rms_dbfs": self.drive_rms_dbfs,
            "spl_rms_db": self.spl_rms_db,
            "spl_peak_db": self.spl_peak_db,
            "playback_gain_db": self.playback_gain_db,
            "missing_frames": self.missing_frames,
            "clipped_frames": self.clipped_frames,
            "against": self.against,
            "input_change_db": self.input_change_db,
            "output_change_db": self.output_change_db,
            "shortfall_db": self.shortfall_db,
            "in_step": self.in_step,
        }


@dataclass(frozen=True, eq=False)
class LevelStepSeries:
    """One series' steps in playback order, with the step numbers it skips and the
    steps played out of their order (`problems`)."""

    kind: str
    series: str
    route: str
    steps: tuple[LevelStep, ...]
    missing_steps: tuple[int, ...]
    problems: tuple[str, ...]

    @property
    def frequency_hz(self) -> float | None:
        return self.steps[0].frequency_hz

    @property
    def band_hz(self) -> tuple[float, float] | None:
        return self.steps[0].band_hz

    @property
    def unusable_steps(self) -> tuple[LevelStep, ...]:
        return tuple(s for s in self.steps if not s.usable)

    @property
    def first_shortfall(self) -> LevelStep | None:
        """The first step in playback order that is not in step."""
        return next((s for s in self.steps if s.in_step is False), None)

    @property
    def in_step_through(self) -> LevelStep | None:
        """The last step in playback order compared and in step before any
        shortfall: how far the series was read in step. None when no step was
        compared (none usable, or only one) or the first compared fell short."""
        through = None
        for s in self.steps:
            if s.in_step is False:
                break
            if s.in_step:
                through = s
        return through

    @property
    def not_read(self) -> tuple[LevelStep, ...]:
        """The steps after the first usable one that were not compared: unusable,
        missing or clipped."""
        first = next((i for i, s in enumerate(self.steps) if s.usable), len(self.steps))
        return tuple(s for s in self.steps[first + 1 :] if s.in_step is None)

    @property
    def in_step_throughout(self) -> bool:
        """No step number skipped, and every step after the first usable one was
        measured, compared and in step: only then is the series clean up to its
        top step."""
        return (
            self.first_shortfall is None
            and self.in_step_through is not None
            and not self.not_read
            and not self.missing_steps
        )

    def verdict(self) -> str:
        """The series' level-check verdict, claiming no more than was measured."""
        shortfall = self.first_shortfall
        if shortfall is not None:
            return f"first shortfall: step {shortfall.step} ({shortfall.take_id})"
        if self.in_step_throughout:
            return "in step throughout"
        through = self.in_step_through
        if through is None:
            return "no step compared"
        numbered = sorted(
            {s.step for s in self.not_read if s.step is not None} | set(self.missing_steps)
        )
        skipped = [str(n) for n in numbered] + [s.take_id for s in self.not_read if s.step is None]
        return (
            f"in step up to step {through.step} ({through.take_id}); "
            f"step{'s' if len(skipped) > 1 else ''} {', '.join(skipped)} not read"
        )

    def describe(self) -> str:
        what = (
            f"{self.frequency_hz:g} Hz bursts"
            if self.kind == BURST
            else f"music-shaped noise {self.band_hz[0]:g} to {self.band_hz[1]:g} Hz"
            if self.band_hz is not None
            else self.kind
        )
        lines = [f"series {self.series} ({what}, {self.route})"]
        for s in self.steps:
            head = f"  step {s.step} {s.take_id}"
            if s.drive_rms_dbfs is None or s.spl_rms_db is None:
                lines.append(f"{head}: {s.status}: {'; '.join(s.problems)}")
                continue
            levels = (
                f"drive {s.drive_rms_dbfs:.2f} dBFS, {s.spl_rms_db:.2f} dB SPL "
                f"(peak {s.spl_peak_db:.2f})"
            )
            if not s.usable:
                lines.append(f"{head}: {levels}; {s.status}: {'; '.join(s.problems)}")
            elif s.shortfall_db is None:
                lines.append(f"{head}: {levels}")
            else:
                verdict = "in step" if s.in_step else f"short by {s.shortfall_db:.2f} dB"
                lines.append(
                    f"{head}: {levels}; against {s.against} in {s.input_change_db:+.2f} dB, "
                    f"out {s.output_change_db:+.2f} dB: {verdict}"
                )
        if self.missing_steps:
            lines.append(f"  missing steps: {', '.join(map(str, self.missing_steps))}")
        lines += [f"  {p}" for p in self.problems]
        lines.append(f"  {self.verdict()}")
        return "\n".join(lines)

    def result(self) -> dict[str, Any]:
        shortfall = self.first_shortfall
        through = self.in_step_through
        return {
            "kind": self.kind,
            "series": self.series,
            "route": self.route,
            "frequency_hz": self.frequency_hz,
            "band_hz": None if self.band_hz is None else list(self.band_hz),
            "missing_steps": list(self.missing_steps),
            "problems": list(self.problems),
            "first_shortfall": None if shortfall is None else shortfall.take_id,
            "in_step_through": None if through is None else through.take_id,
            "in_step_throughout": self.in_step_throughout,
            "not_read": [s.take_id for s in self.not_read],
            "not_recorded": list(self.missing_steps),
            "verdict": self.verdict(),
            "steps": [s.result() for s in self.steps],
        }


@dataclass(frozen=True, eq=False)
class LevelSteps:
    """Every step in playback order (`steps`) and grouped by series (`series`)."""

    steps: tuple[LevelStep, ...]
    series: tuple[LevelStepSeries, ...]
    delay_frames: int
    tolerance_db: float

    def describe(self) -> str:
        lines = [s.describe() for s in self.series]
        lines += [
            f"take {s.take_id}: {s.status}: {'; '.join(s.problems)}"
            for s in self.steps
            if s.series is None
        ]
        return "\n".join(lines)

    def result(self) -> dict[str, Any]:
        return {
            "units": dict(UNITS),
            "delay_frames": self.delay_frames,
            "tolerance_db": self.tolerance_db,
            "series": [s.result() for s in self.series],
            "outside_any_series": [s.result() for s in self.steps if s.series is None],
        }


def measure_level_steps(
    takes: Sequence[LevelStepTake],
    *,
    delay_frames: int = 0,
    tolerance_db: float = DEFAULT_TOLERANCE_DB,
    manifest: Path = MANIFEST_PATH,
    data_folder: Path = DATA_FOLDER,
) -> LevelSteps:
    """The level check's steps, `takes` in the order they played (module docstring).

    `delay_frames` is the path's delay on the playback grid, from a drive frame
    leaving to its sound at the mic (the device latency and the flight time); the
    pressure is read that much after the drive's window. Every problem with a take
    is reported on its step, not raised. ValueError for a negative or non-integer
    delay or a tolerance that is not a positive finite number of dB."""
    if isinstance(delay_frames, bool) or not isinstance(delay_frames, int) or delay_frames < 0:
        raise ValueError(f"the delay is a whole number of frames, 0 or more, not {delay_frames!r}")
    if not (math.isfinite(tolerance_db) and tolerance_db > 0):
        raise ValueError(f"the tolerance is a positive number of dB, not {tolerance_db!r}")
    read = [
        _read_step(i, t, delay_frames, Path(manifest), Path(data_folder))
        for i, t in enumerate(takes)
    ]

    groups: dict[tuple[str, str, str], list[LevelStep]] = {}
    for step in read:
        if step.series is not None:
            assert step.kind is not None and step.route is not None
            groups.setdefault((step.series, step.kind, step.route), []).append(step)

    placed: dict[int, LevelStep] = {}
    series = []
    for (name, kind, route), members in groups.items():
        compared = _compare(members, tolerance_db)
        for step in compared:
            placed[step.playback] = step
        numbers = [s.step for s in compared if s.step is not None]
        missing = tuple(sorted(set(range(1, max(numbers) + 1)) - set(numbers)))
        problems = []
        highest = 0
        for number in numbers:
            if number < highest:
                problems.append(f"step {number} played after step {highest}")
            elif number == highest:
                problems.append(f"step {number} played more than once")
            highest = max(highest, number)
        series.append(
            LevelStepSeries(
                kind=kind,
                series=name,
                route=route,
                steps=tuple(compared),
                missing_steps=missing,
                problems=tuple(problems),
            )
        )
    steps = tuple(placed.get(s.playback, s) for s in read)
    return LevelSteps(
        steps=steps,
        series=tuple(series),
        delay_frames=delay_frames,
        tolerance_db=float(tolerance_db),
    )


def _compare(members: list[LevelStep], tolerance_db: float) -> list[LevelStep]:
    """The series' steps with like-for-like and fixed-gain checked against the step
    each is compared with, and each usable step's changes from it: the last usable
    step before it, or the series' first step read as measured while there is none
    yet. A step that is not usable is never the reference."""
    out = []
    last: LevelStep | None = None
    for step in members:
        reference = last or next((s for s in members if s.status == MEASURED), None)
        problems = []
        if reference is None or reference is step:
            out.append(step)
            if step.status == MEASURED:
                last = step
            continue
        if step.shape is not None and reference.shape is not None and step.shape != reference.shape:
            problems.append(
                f"not like for like with step {reference.step} ({reference.take_id}): "
                + _shape_difference(step, reference)
            )
        if step.pa_per_full_scale is not None and reference.pa_per_full_scale is not None:
            if not math.isclose(step.pa_per_full_scale, reference.pa_per_full_scale, rel_tol=1e-9):
                problems.append(
                    f"its pressure has {step.pa_per_full_scale:.6g} pascals of full scale, step "
                    f"{reference.step}'s {reference.pa_per_full_scale:.6g}: the gain is not fixed"
                )
        for key in sorted(set(step.gains) | set(reference.gains)):
            if step.gains.get(key) != reference.gains.get(key):
                problems.append(
                    f"capture {key} {step.gains.get(key)!r}, step {reference.step}'s "
                    f"{reference.gains.get(key)!r}: the gain is not fixed"
                )
        if problems and step.status == MEASURED:
            step = _with(step, status=UNUSABLE, problems=(*problems, *step.problems))
        if step.status != MEASURED:
            out.append(step)
            continue
        if last is not None:
            assert last.drive_rms_dbfs is not None and last.spl_rms_db is not None
            assert step.drive_rms_dbfs is not None and step.spl_rms_db is not None
            inp = step.drive_rms_dbfs - last.drive_rms_dbfs
            outp = step.spl_rms_db - last.spl_rms_db
            step = _with(
                step,
                against=last.take_id,
                input_change_db=inp,
                output_change_db=outp,
                in_step=bool(inp - outp <= tolerance_db),
            )
        out.append(step)
        last = step
    return out


def _shape_difference(step: LevelStep, first: LevelStep) -> str:
    assert step.shape is not None and first.shape is not None
    names = _BURST_SHAPE if step.kind == BURST else _NOISE_SHAPE
    return ", ".join(
        f"{n} {a!r} against {b!r}"
        for n, a, b in zip(names, step.shape, first.shape, strict=True)
        if a != b
    )


_BURST_SHAPE = ("frequency_hz", "duration_s", "fade_s", "count", "rest_s", "speakers", "rate")
_NOISE_SHAPE = (
    "duration_s",
    "start_hz",
    "stop_hz",
    "fade_s",
    "seed",
    "speakers",
    "settle_s",
    "rate",
)


def _with(step: LevelStep, **changes: Any) -> LevelStep:
    values = {f: getattr(step, f) for f in step.__dataclass_fields__}
    values.update(changes)
    return LevelStep(**values)


def _read_step(
    index: int, given: LevelStepTake, delay: int, manifest: Path, data_folder: Path
) -> LevelStep:
    grid, pressure = given.grid, given.pressure
    take_id = pressure.take_id

    def unusable(*problems: str, **known: Any) -> LevelStep:
        values: dict[str, Any] = dict(kind=None, series=None, step=None, route=None)
        values.update(known)
        return LevelStep(
            take_id=take_id, playback=index, status=UNUSABLE, problems=problems, **values
        )

    try:
        take = load_take(take_id, manifest=manifest, data_folder=data_folder)
    except TakeError as error:
        return unusable(f"the take cannot be read: {error}")
    try:
        known, windows = _identify(take)
    except ValueError as error:
        return unusable(f"it is not a level-check step: {error}")
    drive = take.drive
    assert drive is not None

    problems = []
    if grid.take_id != take_id:
        problems.append(f"its grid take is take {grid.take_id!r}'s, not its own")
    if grid.role != pressure.role:
        problems.append(f"its grid take is the {grid.role} input, its pressure the {pressure.role}")
    if pressure.grid != "playback":
        problems.append(f"its pressure is on the {pressure.grid} grid, not the playback grid")
    if pressure.units != "Pa" or pressure.pa_per_full_scale is None:
        problems.append(f"its pressure is in {pressure.units} units, not pascals: no SPL")
    if pressure.sample_rate != drive.sample_rate or grid.sample_rate != drive.sample_rate:
        problems.append(
            f"its pressure is at {pressure.sample_rate} Hz, the drive at {drive.sample_rate} Hz"
        )
    samples = np.asarray(pressure.samples)
    if samples.ndim != 2 or samples.shape[1] != 1:
        problems.append(f"its pressure is not one channel: shape {samples.shape}")
    elif samples.shape[0] != grid.valid[1] - grid.valid[0]:
        problems.append(
            f"its pressure has {samples.shape[0]} samples, its grid take's valid span "
            f"{grid.valid[1] - grid.valid[0]}"
        )
    if problems:
        return unusable(*problems, **known)
    known["pa_per_full_scale"] = float(pressure.pa_per_full_scale)
    known["gains"] = {k: v for k, v in take.capture.items() if _GAIN.search(k)}

    played = drive.as_played()
    playing = [SPEAKERS.index(s) for s in known["route"].split("+")]
    drive_part = np.concatenate([played[a:b, playing] for a, b in windows])
    power = float(np.mean(np.sum(drive_part**2, axis=1)))
    known["drive_rms_dbfs"] = 10 * math.log10(power) if power > 0 else -math.inf

    # The pressure over the windows, `delay` later; what it lacks is missing.
    first_valid = grid.valid[0]
    usable_from = first_valid + pressure.usable_span[0]
    usable_to = first_valid + pressure.usable_span[1]
    frames_played = int(drive.playback.get("frames_played", len(played)))
    missing = 0
    parts = []
    for a, b in windows:
        lo, hi = a + delay, b + delay
        inside_lo, inside_hi = max(lo, usable_from), min(hi, usable_to)
        missing += (hi - lo) - max(0, inside_hi - inside_lo)
        missing += max(0, b - max(a, frames_played))
        if inside_hi > inside_lo:
            part = samples[inside_lo - first_valid : inside_hi - first_valid, 0]
            missing += int(np.count_nonzero(~np.isfinite(part)))
            parts.append(part[np.isfinite(part)])
    if missing:
        return LevelStep(
            take_id=take_id,
            playback=index,
            status=MISSING,
            problems=(
                f"{missing} of the {sum(b - a for a, b in windows)} window frames are missing "
                "from the recording, the pressure's usable span or the drive that played",
            ),
            missing_frames=missing,
            **known,
        )
    pa = np.concatenate(parts)
    rms = float(np.sqrt(np.mean(pa**2)))
    peak = float(np.max(np.abs(pa)))
    known["spl_rms_db"] = _spl(rms)
    known["spl_peak_db"] = _spl(peak)

    clipped = _clipped(take, grid, [(a + delay, b + delay) for a, b in windows])
    if clipped:
        return LevelStep(
            take_id=take_id,
            playback=index,
            status=CLIPPED,
            problems=(
                f"the recording is clipped: {clipped} of its samples where the windows are "
                "read are on its rail",
            ),
            clipped_frames=clipped,
            **known,
        )
    return LevelStep(take_id=take_id, playback=index, status=MEASURED, **known)


def _identify(take: Take) -> tuple[dict[str, Any], list[tuple[int, int]]]:
    """What step the take is and its windows, drive frames from playback's start."""
    drive = take.drive
    if drive is None:
        raise ValueError("the take saved no drive")
    start = int(drive.playback["start_frame"])
    playback = drive.playback
    rate = drive.sample_rate

    def window(name: str) -> tuple[int, int]:
        keys = (f"{name}_start_frame", f"{name}_end_frame")
        if any(k not in playback for k in keys):
            raise ValueError(f"its drive's playback table has no {name} window")
        return int(playback[keys[0]]) - start, int(playback[keys[1]]) - start

    reference = take.stimulus
    if reference.split(" ", 1)[0] == "tone-burst-train":
        train, options = burst_train_from_reference(reference)
        burst = train.burst
        windows = [window(f"window_{n}") for n in range(1, train.count + 1)]
        route = "+".join(options["speakers"])
        shape = (
            burst.frequency_hz,
            burst.duration_s,
            burst.fade_s,
            train.count,
            train.rest_s,
            route,
            options["sample_rate"],
        )
        return {
            "kind": BURST,
            "series": options["series"],
            "step": options["step"],
            "route": route,
            "frequency_hz": float(burst.frequency_hz),
            "requested_dbfs": float(burst.level_dbfs),
            "window_frames": tuple(windows),
            "shape": shape,
        }, windows
    try:
        noise, options = noise_from_reference(reference)
    except ValueError:
        raise ValueError(
            f"its stimulus {reference!r} is neither a burst train nor music-shaped noise"
        ) from None
    table = take.level_check
    if not table or "series" not in table or "step" not in table:
        raise ValueError("its music-shaped noise has no level_check table naming series and step")
    route = "+".join(options["speakers"])
    known: dict[str, Any] = {
        "kind": NOISE,
        "series": str(table["series"]),
        "step": int(table["step"]),
        "route": route,
        "band_hz": (float(noise.start_hz), float(noise.stop_hz)),
        "requested_dbfs": float(noise.level_dbfs),
    }
    windows = [window(WINDOW)]
    known["window_frames"] = tuple(windows)
    known["shape"] = (
        noise.duration_s,
        noise.start_hz,
        noise.stop_hz,
        noise.fade_s,
        noise.seed,
        route,
        options["settle_s"],
        rate,
    )
    if noise.start_hz < CROSSOVER_HZ:
        raise ValueError(
            f"its noise starts at {noise.start_hz:g} Hz, below the {CROSSOVER_HZ:g} Hz "
            "crossover: the level check's noise is the tweeter portion"
        )
    return known, windows


def _clipped(take: Take, grid: PlaybackGridTake, spans: list[tuple[int, int]]) -> int:
    """How many of the recording's samples behind the grid positions `spans` are on
    its rails: the samples themselves on the playback clock, or every sample the
    interpolation reads for an input on its own clock."""
    try:
        item = take.input(grid.role)
    except KeyError:
        return 0
    raw = np.asarray(item.samples).reshape(len(item.samples), -1)[:, 0]
    low, high = rails(raw)
    hits = (raw <= low) | (raw >= high)
    marked = np.zeros(len(raw), dtype=bool)
    for a, b in spans:
        if grid.clock is None:
            lo, hi = a + grid.playback_origin, b + grid.playback_origin
        else:
            reads = grid.clock.to_measurement(np.array([a, b - 1], dtype=float))
            lo = int(np.floor(reads[0])) - HALF_WIDTH + 1
            hi = int(np.floor(reads[1])) + HALF_WIDTH + 1
        marked[max(lo, 0) : max(min(hi, len(raw)), 0)] = True
    return int(np.count_nonzero(hits & marked))


def _spl(pa: float) -> float:
    return 20 * math.log10(pa / REFERENCE_PA) if pa > 0 else -math.inf
