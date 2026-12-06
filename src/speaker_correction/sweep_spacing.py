"""The P-17 verdict: whether a long take's sweep spacing holds, from its neighbour
predictions and acceptance criteria set before measuring (P-10, P-17).

`drift_check.predict_neighbour_sweeps` predicts each interior marker of a long take
from its two neighbours and scores the prediction by band: the discrepancy, the
energy of the difference relative to the recorded response, in dB. On the
ten-minute schedule the two neighbours are twenty minutes apart, twice the spacing
the fits interpolate over, so a pass is conservative. `check_sweep_spacing` turns
those discrepancies into a verdict against `SpacingCriteria`, a named largest
discrepancy per band, which the owner supplies; nothing here chooses a tolerance.

A take's verdict (`TakeSpacing`) is one of:

- pass: every interior marker was predicted and scored in every band, each within
  its band's limit, and there were at least `criteria.min_interior` of them;
- fail: a measured failure, some scored marker over its limit in some band. The
  failing markers and their bands are kept;
- inconclusive: no measured failure, but too few interior markers, or a marker
  that could not be predicted or scored (its problems are kept).

A failure of the first take requests a follow-up take on the five-minute schedule
(`long_take.FIVE_MINUTES`). Given that follow-up, the same check is run on it and
the result says whether the shorter spacing passed. The interval that passed is
the one `drift.sweep_interval_minutes` in `rig/measured.toml` takes;
`SweepSpacing.result()` is the JSON object for `results/rig-drift/result.json`.

`check_long_take_neighbours` runs the prediction and this check on one long take,
named by its manifest ID, and writes `results/neighbour-check/<take-id>.json`:
each interior prediction with its discrepancy by band, the verdict, whether a
five-minute take is requested (the take failed at a longer spacing), the interval
that passed (null when it did not), and the usable spans, the stretches between
consecutive markers that later fits may use. A stretch next to a failed marker
is unusable; one next to a marker that could not be checked is unchecked.
`read_spacing_criteria` reads criteria from a TOML file. Nothing here plays or
records.
"""

from __future__ import annotations

import json
import math
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from speaker_correction.drift_check import (
    NeighbourPredictions,
    SweepPrediction,
    _check_bands,
    predict_neighbour_sweeps,
)
from speaker_correction.room_stretch import MAX_STRETCH
from speaker_correction.takes import DATA_FOLDER, MANIFEST_PATH

PASS = "pass"
FAIL = "fail"
INCONCLUSIVE = "inconclusive"

USABLE = "usable"
UNUSABLE = "unusable"
UNCHECKED = "unchecked"

FIVE_MINUTE_INTERVAL_S = 300.0
"""The follow-up schedule's interval (`long_take.FIVE_MINUTES`), restated here so
the package root need not import the audio device's module."""

RESULTS_FOLDER = Path(__file__).resolve().parents[2] / "results" / "neighbour-check"
"""Where `check_long_take_neighbours` writes one file per long take."""

RIG_DRIFT_RESULT = "rig-drift"
"""The name of the stage 2 drift check's result, `results/rig-drift/result.json`."""


@dataclass(frozen=True)
class SpacingCriteria:
    """The acceptance criteria, set before measuring: in band `bands_hz[k]` an
    interior marker's discrepancy may be at most `max_discrepancy_db[k]`; the check
    needs at least `min_interior` interior markers. `name` names them in results."""

    name: str
    bands_hz: tuple[tuple[float, float], ...]
    max_discrepancy_db: tuple[float, ...]
    min_interior: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("the acceptance criteria need a name")
        bands = _check_bands(self.bands_hz)
        limits = tuple(float(limit) for limit in self.max_discrepancy_db)
        if len(limits) != len(bands):
            raise ValueError(
                f"give one largest discrepancy per band: {len(bands)} bands, {len(limits)} limits"
            )
        if not all(math.isfinite(limit) for limit in limits):
            raise ValueError(f"each band's largest discrepancy is a finite dB value, not {limits}")
        if isinstance(self.min_interior, bool) or int(self.min_interior) != self.min_interior:
            raise ValueError(f"min_interior is a whole number, not {self.min_interior}")
        if self.min_interior < 1:
            raise ValueError("the check needs at least one interior marker")
        object.__setattr__(self, "bands_hz", bands)
        object.__setattr__(self, "max_discrepancy_db", limits)
        object.__setattr__(self, "min_interior", int(self.min_interior))

    def json(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "min_interior": self.min_interior,
            "max_discrepancy_db": {
                _band(band): limit
                for band, limit in zip(self.bands_hz, self.max_discrepancy_db, strict=True)
            },
        }


@dataclass(frozen=True)
class MarkerFailure:
    """Interior marker `marker` was over its limit in `bands_hz`."""

    marker: str
    bands_hz: tuple[tuple[float, float], ...]


@dataclass(frozen=True)
class UncheckedMarker:
    """Interior marker `marker` could not be predicted or scored: `problems` say why."""

    marker: str
    problems: tuple[str, ...]


@dataclass(frozen=True, eq=False)
class TakeSpacing:
    """One long take's verdict at its own spacing. `interval_s` is its schedule's
    interval and `neighbour_span_s` the spacing its check tests, two intervals
    (twenty minutes on the ten-minute schedule). `worst_db` gives, per band of the
    criteria, the largest discrepancy scored (None where nothing was scored).
    `follow_up_interval_s` is the follow-up schedule's interval, five minutes."""

    take_id: str
    schedule: str
    interval_s: float
    neighbour_span_s: float
    criteria: SpacingCriteria
    verdict: str
    interior: int
    checked: int
    failures: tuple[MarkerFailure, ...]
    unchecked: tuple[UncheckedMarker, ...]
    reasons: tuple[str, ...]
    worst_db: tuple[float | None, ...]
    predictions: NeighbourPredictions
    follow_up_interval_s: float = FIVE_MINUTE_INTERVAL_S

    @property
    def passed(self) -> bool:
        return self.verdict == PASS

    @property
    def failing_markers(self) -> tuple[str, ...]:
        return tuple(failure.marker for failure in self.failures)

    @property
    def follow_up_requested(self) -> bool:
        """True when this take failed on a measurement at a spacing longer than the
        follow-up schedule's (five minutes): a five-minute take is then needed. A
        five-minute take that fails requests nothing more."""
        return self.verdict == FAIL and self.interval_s > self.follow_up_interval_s

    @property
    def sweep_interval_minutes(self) -> float | None:
        """This take's interval when it passed, for `drift.sweep_interval_minutes`
        in `rig/measured.toml`; None when it did not pass."""
        return self.interval_s / 60 if self.passed else None

    def json(self) -> dict[str, Any]:
        """The verdict and its discrepancy summary, as plain JSON values."""
        return {
            "take_id": self.take_id,
            "schedule": self.schedule,
            "interval_minutes": self.interval_s / 60,
            "neighbour_span_minutes": self.neighbour_span_s / 60,
            "verdict": self.verdict,
            "interior_markers": self.interior,
            "checked_markers": self.checked,
            "failing": [
                {"marker": f.marker, "bands": [_band(b) for b in f.bands_hz]} for f in self.failures
            ],
            "unchecked": [
                {"marker": u.marker, "problems": list(u.problems)} for u in self.unchecked
            ],
            "reasons": list(self.reasons),
            "worst_discrepancy_db": _by_band(self.criteria.bands_hz, self.worst_db),
            "discrepancy_db": {
                p.marker: _by_band(self.criteria.bands_hz, p.discrepancy_db)
                for p in self.predictions.predictions
            },
        }


@dataclass(frozen=True, eq=False)
class SweepSpacing:
    """The sweep-spacing verdict: `first` is the long take checked at its own
    spacing (the ten-minute schedule), `follow_up` the five-minute take checked the
    same way, when one was given. `follow_up_requested` is true when the first take
    failed on a measurement and no follow-up was given. `sweep_interval_s` is the
    interval that passed, None when none did."""

    criteria: SpacingCriteria
    first: TakeSpacing
    follow_up: TakeSpacing | None
    follow_up_requested: bool
    follow_up_interval_s: float

    @property
    def verdict(self) -> str:
        """pass when an interval passed; otherwise the follow-up's verdict when
        there is one, the first take's when not."""
        if self.first.passed:
            return PASS
        return (self.follow_up or self.first).verdict

    @property
    def sweep_interval_s(self) -> float | None:
        for take in (self.first, self.follow_up):
            if take is not None and take.passed:
                return take.interval_s
        return None

    @property
    def sweep_interval_minutes(self) -> float | None:
        """The value for `drift.sweep_interval_minutes` in `rig/measured.toml`."""
        interval = self.sweep_interval_s
        return None if interval is None else interval / 60

    def result(self) -> dict[str, Any]:
        """The JSON object for `results/rig-drift/result.json`: `name` and `metrics`
        (the verdict, the passing interval, whether a five-minute take is requested,
        and each take's verdict with its discrepancy summary)."""
        return {
            "name": RIG_DRIFT_RESULT,
            "metrics": {
                "verdict": self.verdict,
                "sweep_interval_minutes": self.sweep_interval_minutes,
                "follow_up_requested": self.follow_up_requested,
                "follow_up_interval_minutes": self.follow_up_interval_s / 60,
                "criteria": self.criteria.json(),
                "first": self.first.json(),
                "follow_up": None if self.follow_up is None else self.follow_up.json(),
            },
        }


def check_sweep_spacing(
    predictions: NeighbourPredictions,
    criteria: SpacingCriteria,
    *,
    follow_up: NeighbourPredictions | None = None,
    follow_up_interval_s: float = FIVE_MINUTE_INTERVAL_S,
) -> SweepSpacing:
    """The sweep-spacing verdict for long take `predictions` (on the ten-minute
    schedule) against `criteria`, and for its `follow_up` take on the shorter
    schedule, every `follow_up_interval_s`, when one is given.

    ValueError when the predictions were scored in other bands than the criteria
    name, when a follow-up's interval differs from `follow_up_interval_s`, or when
    that interval is not shorter than the first take's."""
    if not (math.isfinite(follow_up_interval_s) and follow_up_interval_s > 0):
        raise ValueError(f"the follow-up interval is positive seconds, not {follow_up_interval_s}")
    first = check_take_spacing(predictions, criteria, follow_up_interval_s=follow_up_interval_s)
    if follow_up_interval_s >= first.interval_s:
        raise ValueError(
            f"the follow-up's interval ({follow_up_interval_s:g} s) is shorter than the "
            f"first take's ({first.interval_s:g} s)"
        )
    second = None
    if follow_up is not None:
        second = check_take_spacing(follow_up, criteria, follow_up_interval_s=follow_up_interval_s)
        if second.interval_s != follow_up_interval_s:
            raise ValueError(
                f"take {second.take_id!r} has a marker every {second.interval_s:g} s, not "
                f"the follow-up's {follow_up_interval_s:g} s"
            )
    return SweepSpacing(
        criteria=criteria,
        first=first,
        follow_up=second,
        follow_up_requested=first.verdict == FAIL and second is None,
        follow_up_interval_s=float(follow_up_interval_s),
    )


def check_take_spacing(
    predictions: NeighbourPredictions,
    criteria: SpacingCriteria,
    *,
    follow_up_interval_s: float = FIVE_MINUTE_INTERVAL_S,
) -> TakeSpacing:
    """One long take's verdict at its own spacing against `criteria`, with the
    follow-up schedule's interval `follow_up_interval_s`. ValueError when the
    predictions were scored in other bands than the criteria name."""
    if tuple(predictions.bands_hz) != criteria.bands_hz:
        raise ValueError(
            f"take {predictions.take_id!r} was scored in {list(predictions.bands_hz)}, "
            f"the criteria {criteria.name!r} name {list(criteria.bands_hz)}"
        )
    failures, unchecked = [], []
    worst: list[float | None] = [None] * len(criteria.bands_hz)
    for prediction in predictions.predictions:
        over = _over(prediction, criteria)
        if over:
            failures.append(MarkerFailure(prediction.marker, over))
        if not prediction.usable:
            unchecked.append(UncheckedMarker(prediction.marker, _problems(prediction)))
        for k, value in enumerate(prediction.discrepancy_db):
            if value is not None and (worst[k] is None or value > worst[k]):
                worst[k] = value

    interior = len(predictions.predictions)
    checked = interior - len(unchecked)
    reasons = []
    for failure in failures:
        reasons.append(
            f"{failure.marker} is over the {criteria.name!r} limit in "
            f"{', '.join(_band(b) for b in failure.bands_hz)}"
        )
    for marker in unchecked:
        reasons.append(f"{marker.marker} could not be checked: {'; '.join(marker.problems)}")
    if checked < criteria.min_interior:
        reasons.append(
            f"{checked} interior markers checked, the criteria need at least "
            f"{criteria.min_interior}"
        )
    if failures:
        verdict = FAIL
    elif unchecked or checked < criteria.min_interior:
        verdict = INCONCLUSIVE
    else:
        verdict = PASS
    return TakeSpacing(
        take_id=predictions.take_id,
        schedule=predictions.schedule,
        interval_s=float(predictions.interval_s),
        neighbour_span_s=2 * float(predictions.interval_s),
        criteria=criteria,
        verdict=verdict,
        interior=interior,
        checked=checked,
        failures=tuple(failures),
        unchecked=tuple(unchecked),
        reasons=tuple(reasons),
        worst_db=tuple(worst),
        predictions=predictions,
        follow_up_interval_s=float(follow_up_interval_s),
    )


@dataclass(frozen=True)
class UsableSpan:
    """The stretch of a long take from marker `start` to marker `end` (where their
    sweeps start, in frames into the take's drive) and whether later fits may use
    it: usable, unusable (next to a failed marker) or unchecked."""

    start: str
    end: str
    start_frame: int
    end_frame: int
    disposition: str
    reason: str


def usable_spans(
    ids: Sequence[str], frames: Sequence[int], spacing: TakeSpacing
) -> tuple[UsableSpan, ...]:
    """The stretches between consecutive markers `ids` (sweeps at `frames` into the
    drive) and whether later fits may use them, from `spacing`.

    A stretch is unusable when a marker at either end failed its check, unchecked
    when a marker at either end is interior and could not be checked or neither
    end is an interior marker (a take with no interior marker is not checked), and
    usable otherwise."""
    failed = {f.marker: f for f in spacing.failures}
    unchecked = {u.marker for u in spacing.unchecked}
    interior = {p.marker for p in spacing.predictions.predictions}
    spans = []
    for k in range(len(ids) - 1):
        ends = (ids[k], ids[k + 1])
        bad = [m for m in ends if m in failed]
        open_ = [m for m in ends if m in unchecked]
        if bad:
            disposition, reason = UNUSABLE, f"{' and '.join(bad)} failed the check"
        elif open_:
            disposition, reason = UNCHECKED, f"{' and '.join(open_)} could not be checked"
        elif not any(m in interior for m in ends):
            disposition, reason = UNCHECKED, "no interior marker checks this stretch"
        else:
            checked = [m for m in ends if m in interior]
            disposition, reason = USABLE, f"{' and '.join(checked)} passed the check"
        spans.append(
            UsableSpan(ends[0], ends[1], int(frames[k]), int(frames[k + 1]), disposition, reason)
        )
    return tuple(spans)


def check_long_take_neighbours(
    take_id: str,
    criteria: SpacingCriteria,
    *,
    role: str = "timing",
    max_stretch: float = MAX_STRETCH,
    response_frames: int | None = None,
    results_folder: Path = RESULTS_FOLDER,
    manifest: Path = MANIFEST_PATH,
    data_folder: Path = DATA_FOLDER,
    follow_up_interval_s: float | None = None,
) -> tuple[TakeSpacing, Path]:
    """Predict every interior marker of long take `take_id` from its neighbours
    (`predict_neighbour_sweeps`, read from input `role`), check the take's spacing
    against `criteria`, and write `<results_folder>/<take_id>.json`. A five-minute
    take is requested when the take fails at a spacing longer than
    `follow_up_interval_s` (default `FIVE_MINUTE_INTERVAL_S`, read when called).

    The file holds every interior prediction with its discrepancy by band, the
    verdict, `follow_up_requested` and `sweep_interval_minutes` (`TakeSpacing`'s
    properties of those names) and the usable spans. Returns the verdict and the
    file written. A take with no marker plan is a ValueError and writes nothing."""
    from speaker_correction.long_take import take_marker_plan
    from speaker_correction.takes import load_take

    plan = take_marker_plan(load_take(take_id, manifest=manifest, data_folder=data_folder))
    predictions = predict_neighbour_sweeps(
        take_id,
        role=role,
        bands_hz=criteria.bands_hz,
        max_stretch=max_stretch,
        response_frames=response_frames,
        manifest=manifest,
        data_folder=data_folder,
    )
    if follow_up_interval_s is None:
        follow_up_interval_s = FIVE_MINUTE_INTERVAL_S
    spacing = check_take_spacing(predictions, criteria, follow_up_interval_s=follow_up_interval_s)
    spans = usable_spans(plan.ids, plan.frames, spacing)
    record = {
        "take_id": take_id,
        "role": role,
        "schedule": predictions.schedule,
        "sample_rate": plan.sample_rate,
        "criteria": criteria.json(),
        "predictions": [_prediction_json(p, criteria) for p in predictions.predictions],
        "verdict": spacing.json(),
        "follow_up_requested": spacing.follow_up_requested,
        "sweep_interval_minutes": spacing.sweep_interval_minutes,
        "usable_spans": [
            {
                "start": s.start,
                "end": s.end,
                "start_frame": s.start_frame,
                "end_frame": s.end_frame,
                "disposition": s.disposition,
                "reason": s.reason,
            }
            for s in spans
        ],
    }
    results_folder = Path(results_folder)
    results_folder.mkdir(parents=True, exist_ok=True)
    path = results_folder / f"{take_id}.json"
    path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return spacing, path


def read_spacing_criteria(path: Path) -> SpacingCriteria:
    """The criteria a TOML file holds: `name`, optionally `min_interior`, and one
    `[[band]]` per band with `low_hz`, `high_hz` and `max_discrepancy_db`."""
    with Path(path).open("rb") as file:
        table = tomllib.load(file)
    return spacing_criteria_from_table(table)


def spacing_criteria_from_table(table: Mapping[str, Any]) -> SpacingCriteria:
    """The criteria in a parsed table (`read_spacing_criteria`). ValueError for keys
    missing or unknown."""
    unknown = sorted(set(table) - {"name", "min_interior", "band"})
    if unknown:
        raise ValueError(f"the criteria have unknown keys {', '.join(unknown)}")
    if "name" not in table or not table.get("band"):
        raise ValueError("the criteria need a name and at least one [[band]]")
    if not isinstance(table["band"], list) or not all(
        isinstance(band, Mapping) for band in table["band"]
    ):
        raise ValueError(
            "the criteria's bands are [[band]] tables with low_hz, high_hz and "
            f"max_discrepancy_db, not {table['band']!r}"
        )
    bands, limits = [], []
    for band in table["band"]:
        if set(band) != {"low_hz", "high_hz", "max_discrepancy_db"}:
            raise ValueError(
                f"a [[band]] holds low_hz, high_hz and max_discrepancy_db, not {sorted(band)}"
            )
        bands.append((band["low_hz"], band["high_hz"]))
        limits.append(band["max_discrepancy_db"])
    return SpacingCriteria(
        name=table["name"],
        bands_hz=tuple(bands),
        max_discrepancy_db=tuple(limits),
        min_interior=table.get("min_interior", 1),
    )


def _over(
    prediction: SweepPrediction, criteria: SpacingCriteria
) -> tuple[tuple[float, float], ...]:
    """The bands where the prediction's scored discrepancy is over its limit."""
    return tuple(
        band
        for band, value, limit in zip(
            criteria.bands_hz, prediction.discrepancy_db, criteria.max_discrepancy_db, strict=True
        )
        if value is not None and value > limit
    )


def _problems(prediction: SweepPrediction) -> tuple[str, ...]:
    problems = tuple(prediction.problems)
    if prediction.predicted is None and not problems:
        problems = ("no prediction",)
    return problems


def _prediction_json(p: SweepPrediction, criteria: SpacingCriteria) -> dict[str, Any]:
    return {
        "marker": p.marker,
        "neighbours": list(p.neighbours),
        "sweep_start_frames": list(p.times_frames),
        "fraction": p.fraction,
        "nominal_spacing_s": p.nominal_spacing_s,
        "actual_span_s": p.actual_span_s,
        "neighbour_stretch": _finite(p.stretch.factor),
        "interpolated_stretch": _finite(p.factor),
        "discrepancy_db": _by_band(criteria.bands_hz, p.discrepancy_db),
        "over_limit": [_band(b) for b in _over(p, criteria)],
        "usable": p.usable,
        "problems": list(p.problems),
    }


def _by_band(bands, values) -> dict[str, float | None]:
    return {_band(band): _finite(value) for band, value in zip(bands, values, strict=True)}


def _finite(value: float | None) -> float | None:
    """`value` as JSON allows: a discrepancy of -inf (no difference at all) is
    written as -1000 dB, far below any limit; None stays null (not scored)."""
    if value is None:
        return None
    return float(value) if math.isfinite(value) else -1000.0


def _band(band: tuple[float, float]) -> str:
    low, high = band
    return f"{low:g}-{high:g} Hz"
