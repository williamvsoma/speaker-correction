"""The level check's verdict: the first sign of limiting and the last clean peak
(D-22, D-24, P-40, Q-06).

The level check raises the level in small steps and stops at the first sign of the
Rokit's limiter or at the chosen ceiling, whichever comes first (D-22). Every
measurement stays at or below the ceiling (D-24). The loudest clean peak reached sets
the headroom for the boost cap (P-40). `level_steps.measure_level_steps` reads each
step's input change and output change; `check_level_steps(steps, ceiling_spl_db=,
shortfall_db=, step_db=)` scores them and says what a planned check does next. It can be run
after each step on the steps played so far: an ordered prefix of each series.

Each series is walked in playback order and scored against the one-for-one change:
1 dB more input, 1 dB more sound at the mic. Its steps must be numbered 1, 2, 3, ...
in the order they played. Each step is, in turn:

- `no_evidence` when it is not the next step number or is not measured (unusable,
  missing, clipped: a peak read above the ceiling is named, but a capture on its
  rail shows nothing more), was not compared with the step before it, or rose more
  than its input by more than the criterion (not one-for-one: a stray sound, a
  moved knob);
- `over_ceiling` when it is measured and its peak SPL is above the planned peak
  ceiling: it should not have played (D-24), and it is no evidence of being clean;
- `short` when its output change falls short of its input change by more than
  `shortfall_db`, the detectable shortfall: the first sign of limiting;
- `clean` when it was compared with the step before and stayed one-for-one within
  the criterion: verified clean up to its peak;
- `baseline` for step 1, measured and at or below the ceiling: the reference the
  next step is compared with, itself not verified.

The first step that is none of `clean` or `baseline` is the series' first failure;
every step after it is `not_used`. Only steps before the first failure count. The
series' clean peak is the peak SPL of its last `clean` step before the failure (None
when no step was verified clean): a step above the ceiling, or with unusable
evidence, never extends it.

The series' next peak (`next_peak_spl_db`) is projected from its last counted step,
the baseline included: its peak plus `step_db`, the planned input change of the next
step, or plus its own input change when that is larger (a compared step). It is None
only when no step counts.

The series' outcome:

- `limiting`: the first failure is a shortfall at or below the ceiling. Lower the
  ceiling to at most the clean peak.
- `clean_through_ceiling`: no shortfall, the last counted step is `clean`, and its
  projected next peak is above the ceiling: the verified steps reach it, whatever
  any later step shows. The limiter does not matter up to the ceiling.
- `below_ceiling`: every step so far is verified (or the baseline) and the
  projected next peak is at or below the ceiling. The check may go on.
- `inconclusive`: anything else. The first failure is a step with no evidence, or a
  step above the ceiling before the verified steps reached it (the last clean
  step's projected next peak is at or below the ceiling); or the baseline alone
  counts and its projected next peak is above the ceiling, so no step can be
  compared without passing it. Nothing past the last clean step is known.

Every outcome but `below_ceiling` stops the series. The whole check's outcome is
`limiting` if any series is, else `inconclusive` if any series is (or a take is
outside any series, or no series was given), else `below_ceiling` if any series
is, else `clean_through_ceiling`. Its clean peak is the lowest of the series' clean
peaks: the loudest peak verified clean in every series. It goes to
`levels.clean_peak_spl_db` in `rig/measured.toml` only when the check is complete,
every series `limiting` or `clean_through_ceiling` with a verified clean peak.
`write_level_check` writes the report to `results/rig-level-check/result.json`.
"""

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from speaker_correction.level_steps import LevelStep, LevelSteps, LevelStepSeries

RESULT_FOLDER = Path(__file__).resolve().parents[2] / "results" / "rig-level-check"

MEASURED_KEY = "levels.clean_peak_spl_db"

LIMITING = "limiting"
CLEAN_THROUGH_CEILING = "clean_through_ceiling"
BELOW_CEILING = "below_ceiling"
INCONCLUSIVE = "inconclusive"

BASELINE = "baseline"
CLEAN = "clean"
SHORT = "short"
OVER_CEILING = "over_ceiling"
NO_EVIDENCE = "no_evidence"
NOT_USED = "not_used"

UNITS = {
    "ceiling_spl_db": "dB SPL peak",
    "shortfall_db": "dB (input change less output change)",
    "peak_spl_db": "dB SPL peak",
    "clean_peak_spl_db": "dB SPL peak",
    "next_peak_spl_db": (
        "dB SPL peak (the last counted step's peak plus the planned step or its own "
        "input change, whichever is larger)"
    ),
    "step_db": "dB (the planned input change of the next step)",
    "input_change_db": "dB",
    "output_change_db": "dB",
}


@dataclass(frozen=True)
class StepCheck:
    """One step's part in the verdict (module docstring)."""

    take_id: str
    step: int | None
    verdict: str
    reason: str
    peak_spl_db: float | None
    input_change_db: float | None
    output_change_db: float | None

    @property
    def shortfall_db(self) -> float | None:
        if self.input_change_db is None or self.output_change_db is None:
            return None
        return self.input_change_db - self.output_change_db

    def result(self) -> dict[str, Any]:
        return {
            "take_id": self.take_id,
            "step": self.step,
            "verdict": self.verdict,
            "reason": self.reason,
            "peak_spl_db": self.peak_spl_db,
            "input_change_db": self.input_change_db,
            "output_change_db": self.output_change_db,
            "shortfall_db": self.shortfall_db,
        }


@dataclass(frozen=True)
class SeriesCheck:
    """One series' verdict: its outcome, first limiting step and last clean peak."""

    kind: str
    series: str
    route: str
    frequency_hz: float | None
    band_hz: tuple[float, float] | None
    outcome: str
    reason: str
    steps: tuple[StepCheck, ...]
    next_peak_spl_db: float | None

    @property
    def stop(self) -> bool:
        """Whether the planned check stops this series here."""
        return self.outcome != BELOW_CEILING

    @property
    def first_failure(self) -> StepCheck | None:
        return next((s for s in self.steps if s.verdict not in (BASELINE, CLEAN)), None)

    @property
    def first_limiting(self) -> StepCheck | None:
        failure = self.first_failure
        return failure if failure is not None and failure.verdict == SHORT else None

    @property
    def clean_peak(self) -> StepCheck | None:
        """The last step verified clean before the first failure."""
        clean = [s for s in self.steps if s.verdict == CLEAN]
        return clean[-1] if clean else None

    @property
    def clean_peak_spl_db(self) -> float | None:
        clean = self.clean_peak
        return None if clean is None else clean.peak_spl_db

    def describe(self) -> str:
        what = (
            f"{self.frequency_hz:g} Hz bursts"
            if self.frequency_hz is not None
            else f"music-shaped noise {self.band_hz[0]:g} to {self.band_hz[1]:g} Hz"
            if self.band_hz is not None
            else self.kind
        )
        lines = [f"series {self.series} ({what}, {self.route}): {self.outcome}"]
        for s in self.steps:
            peak = "" if s.peak_spl_db is None else f", peak {s.peak_spl_db:.2f} dB SPL"
            lines.append(f"  step {s.step} {s.take_id}{peak}: {s.verdict}: {s.reason}")
        clean = self.clean_peak
        lines.append(
            "  clean peak: none verified"
            if clean is None
            else f"  clean peak: {clean.peak_spl_db:.2f} dB SPL (step {clean.step}, "
            f"{clean.take_id})"
        )
        lines.append(f"  {self.reason}")
        return "\n".join(lines)

    def result(self) -> dict[str, Any]:
        failure = self.first_failure
        limiting = self.first_limiting
        clean = self.clean_peak
        return {
            "kind": self.kind,
            "series": self.series,
            "route": self.route,
            "frequency_hz": self.frequency_hz,
            "band_hz": None if self.band_hz is None else list(self.band_hz),
            "outcome": self.outcome,
            "stop": self.stop,
            "reason": self.reason,
            "first_failure": None if failure is None else failure.take_id,
            "first_limiting": None if limiting is None else limiting.take_id,
            "clean_peak": None if clean is None else clean.take_id,
            "clean_peak_spl_db": self.clean_peak_spl_db,
            "next_peak_spl_db": self.next_peak_spl_db,
            "steps": [s.result() for s in self.steps],
        }


@dataclass(frozen=True)
class LevelCheck:
    """The whole level check's verdict (module docstring)."""

    ceiling_spl_db: float
    shortfall_db: float
    step_db: float
    series: tuple[SeriesCheck, ...]
    outside_any_series: tuple[str, ...]

    @property
    def outcome(self) -> str:
        outcomes = {s.outcome for s in self.series}
        if LIMITING in outcomes:
            return LIMITING
        if INCONCLUSIVE in outcomes or self.outside_any_series or not self.series:
            return INCONCLUSIVE
        if BELOW_CEILING in outcomes:
            return BELOW_CEILING
        return CLEAN_THROUGH_CEILING

    @property
    def clean_peak_spl_db(self) -> float | None:
        """The lowest of the series' clean peaks; None when a series has none."""
        found = [s.clean_peak_spl_db for s in self.series]
        if not found or any(p is None for p in found):
            return None
        return min(p for p in found if p is not None)

    @property
    def complete(self) -> bool:
        """Every series stopped on limiting or at the ceiling, each with a verified
        clean peak: the clean peak may be committed."""
        return (
            self.outcome in (LIMITING, CLEAN_THROUGH_CEILING)
            and all(s.outcome in (LIMITING, CLEAN_THROUGH_CEILING) for s in self.series)
            and not self.outside_any_series
            and self.clean_peak_spl_db is not None
        )

    @property
    def measured(self) -> dict[str, float | None]:
        """The key for rig/measured.toml, None until the check is complete."""
        return {MEASURED_KEY: self.clean_peak_spl_db if self.complete else None}

    def measured_toml(self) -> str:
        """The `[levels]` table for rig/measured.toml. ValueError until complete."""
        if not self.complete:
            raise ValueError(
                f"the level check is {self.outcome}, not complete: no clean peak to commit"
            )
        peak = self.clean_peak_spl_db
        assert peak is not None
        return (
            "# The loudest peak verified clean in every series of the level check\n"
            f"# (D-22, P-40), ceiling {self.ceiling_spl_db:g} dB SPL peak, outcome "
            f"{self.outcome}.\n"
            f"[levels]\nclean_peak_spl_db = {peak:.2f}\n"
        )

    def describe(self) -> str:
        lines = [
            f"level check against a ceiling of {self.ceiling_spl_db:g} dB SPL peak, "
            f"shortfall above {self.shortfall_db:g} dB, next step {self.step_db:g} dB: "
            f"{self.outcome}"
        ]
        lines += [s.describe() for s in self.series]
        lines += [f"take {t}: outside any series" for t in self.outside_any_series]
        peak = self.measured[MEASURED_KEY]
        lines.append(
            f"{MEASURED_KEY} = {peak:.2f}"
            if peak is not None
            else f"{MEASURED_KEY}: not yet (the check is not complete)"
        )
        return "\n".join(lines)

    def result(self) -> dict[str, Any]:
        return {
            "units": dict(UNITS),
            "ceiling_spl_db": self.ceiling_spl_db,
            "shortfall_db": self.shortfall_db,
            "step_db": self.step_db,
            "outcome": self.outcome,
            "complete": self.complete,
            "clean_peak_spl_db": self.clean_peak_spl_db,
            "measured": dict(self.measured),
            "series": [s.result() for s in self.series],
            "outside_any_series": list(self.outside_any_series),
        }


def check_level_steps(
    steps: LevelSteps, *, ceiling_spl_db: float, shortfall_db: float, step_db: float
) -> LevelCheck:
    """The level check's verdict on the steps measured so far (module docstring).

    `ceiling_spl_db` is the planned peak SPL ceiling at the mic; `shortfall_db` the
    detectable shortfall, the most a step's output change may fall short of its input
    change (or exceed it) and still count as one-for-one; `step_db` the planned input
    change of the next step, which the projected next peak adds. ValueError for a
    ceiling that is not finite, or a criterion or step that is not a positive finite
    number of dB."""
    if not math.isfinite(ceiling_spl_db):
        raise ValueError(f"the ceiling is a finite dB SPL peak, not {ceiling_spl_db!r}")
    if not (math.isfinite(shortfall_db) and shortfall_db > 0):
        raise ValueError(
            f"the shortfall criterion is a positive number of dB, not {shortfall_db!r}"
        )
    if not (math.isfinite(step_db) and step_db > 0):
        raise ValueError(f"the planned step is a positive number of dB, not {step_db!r}")
    return LevelCheck(
        ceiling_spl_db=float(ceiling_spl_db),
        shortfall_db=float(shortfall_db),
        step_db=float(step_db),
        series=tuple(
            _check_series(s, ceiling_spl_db, shortfall_db, step_db) for s in steps.series
        ),
        outside_any_series=tuple(s.take_id for s in steps.steps if s.series is None),
    )


def write_level_check(report: LevelCheck, folder: Path = RESULT_FOLDER) -> Path:
    """Write `result.json` into `folder`; return its path."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "result.json"
    path.write_text(json.dumps(report.result(), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return path


def _check_series(
    series: LevelStepSeries, ceiling: float, criterion: float, step_db: float
) -> SeriesCheck:
    checked: list[StepCheck] = []
    failed = False
    previous: LevelStep | None = None
    for index, step in enumerate(series.steps):
        if failed:
            checked.append(_step(step, NOT_USED, "after the series' first failure"))
            continue
        verdict, reason = _score(step, index + 1, previous, ceiling, criterion)
        checked.append(_step(step, verdict, reason))
        if verdict in (BASELINE, CLEAN):
            previous = step
        else:
            failed = True

    failure = next((s for s in checked if s.verdict not in (BASELINE, CLEAN)), None)
    counted = [s for s in checked if s.verdict in (BASELINE, CLEAN)]
    last = counted[-1] if counted else None
    next_peak = None
    if last is not None:
        assert last.peak_spl_db is not None
        rise = max(step_db, last.input_change_db or 0.0) if last.verdict == CLEAN else step_db
        next_peak = last.peak_spl_db + rise
    reached = (
        last is not None
        and last.verdict == CLEAN
        and next_peak is not None
        and next_peak > ceiling
    )

    if failure is not None and failure.verdict == SHORT:
        outcome = LIMITING
        reason = f"first sign of limiting at step {failure.step} ({failure.take_id})"
    elif reached:
        assert last is not None
        outcome = CLEAN_THROUGH_CEILING
        reason = f"clean through the ceiling of {ceiling:g} dB SPL up to step {last.step}"
    elif failure is None and next_peak is not None and next_peak <= ceiling:
        assert last is not None
        outcome = BELOW_CEILING
        reason = f"still below the ceiling: the next step would peak near {next_peak:.2f} dB SPL"
        if last.verdict == BASELINE:
            reason += " (no step compared yet)"
    elif failure is None and next_peak is not None:
        outcome = INCONCLUSIVE
        reason = (
            f"inconclusive: the next step would peak near {next_peak:.2f} dB SPL, above the "
            f"ceiling of {ceiling:g} dB SPL, before any step was verified clean"
        )
    elif failure is None:
        outcome = INCONCLUSIVE
        reason = "inconclusive: no step in the series"
    elif failure.verdict == OVER_CEILING and last is not None and last.verdict == CLEAN:
        outcome = INCONCLUSIVE
        reason = (
            f"inconclusive at step {failure.step} ({failure.take_id}): {failure.reason}, "
            f"before the clean steps reached the ceiling (verified up to step {last.step})"
        )
    else:
        outcome = INCONCLUSIVE
        reason = f"inconclusive at step {failure.step} ({failure.take_id}): {failure.reason}"
    return SeriesCheck(
        kind=series.kind,
        series=series.series,
        route=series.route,
        frequency_hz=series.frequency_hz,
        band_hz=series.band_hz,
        outcome=outcome,
        reason=reason,
        steps=tuple(checked),
        next_peak_spl_db=next_peak,
    )


def _score(
    step: LevelStep, due: int, previous: LevelStep | None, ceiling: float, criterion: float
) -> tuple[str, str]:
    over = step.spl_peak_db is not None and step.spl_peak_db > ceiling
    above = (
        f"its peak {step.spl_peak_db:.2f} dB SPL is above the ceiling of {ceiling:g} dB SPL"
        if over
        else ""
    )
    if step.step != due:
        return NO_EVIDENCE, "; ".join(
            filter(None, [f"step {step.step} played where step {due} was due", above])
        )
    if not step.usable:
        return NO_EVIDENCE, "; ".join(
            filter(None, [f"{step.status}: {'; '.join(step.problems)}", above])
        )
    if over:
        return OVER_CEILING, above
    if previous is None:
        return BASELINE, "the first step, compared with none"
    if step.against != previous.take_id or step.shortfall_db is None:
        return NO_EVIDENCE, f"not compared with step {previous.step} ({previous.take_id})"
    assert step.input_change_db is not None and step.output_change_db is not None
    changes = f"in {step.input_change_db:+.2f} dB, out {step.output_change_db:+.2f} dB"
    if step.shortfall_db > criterion:
        return SHORT, f"{changes}: short by {step.shortfall_db:.2f} dB"
    if -step.shortfall_db > criterion:
        return NO_EVIDENCE, (
            f"{changes}: rose {-step.shortfall_db:.2f} dB more than its input, not one-for-one"
        )
    return CLEAN, f"{changes}: one-for-one"


def _step(step: LevelStep, verdict: str, reason: str) -> StepCheck:
    return StepCheck(
        take_id=step.take_id,
        step=step.step,
        verdict=verdict,
        reason=reason,
        peak_spl_db=step.spl_peak_db,
        input_change_db=step.input_change_db,
        output_change_db=step.output_change_db,
    )
