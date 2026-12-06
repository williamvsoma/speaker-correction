"""The sum test's own floor, from repeated interleaved sets (D-14, D-16, A-09, Q-25).

One set's residual (`sum_residual.measure_sum_residual`) holds the noise of three
recordings. Whether a residual is more than that noise is only shown by repeats
(measurement.md, Stimuli). `estimate_sum_test_floor(residuals)` takes the
residuals of repeats of one sum test set, the same left-only, right-only and both
takes played again, and splits what they hold into two parts, by octave band:

- the persistent residual: the mean residual over the repeats, what every repeat
  holds. A joint effect, a stable fault in timing or capture, or an order effect
  is here. Its power is debiased by the repeat variability left in a mean of K
  repeats (`floor / K`), so with no persistent part it reads near nothing.
- the floor: the repeat variability of one set's residual, the power of each
  repeat's residual less the mean, summed over repeats and divided by K - 1. It
  is what one residual holds that the next repeat does not: the noise of all
  three recordings together, read from the residuals themselves.

Beside the floor, each condition's own repeat variability (left, right, both:
each recording less its mean over the repeats, the same way) is reported, with:

- the independent floor: the three conditions' variability added. It is what the
  floor would be if the three recordings of a repeat were independent;
- the two-take difference: twice the conditions' mean variability, which is the
  mean power of the difference between two repeats of one condition, the
  repeatability floor's kind of difference. With equal independent noise the
  floor is 10 log10(3/2), about 1.8 dB, above it (D-16).

Dependence between recordings. Within a repeat, the floor is read from the
residuals, so whatever the three recordings share (a drift common to the set, a
noise in all three) is counted as it acts on the residual: noise common to the
three takes appears once in a residual, not three times. `dependence_db`, the
floor less the independent floor, shows how far the recordings of a repeat were
from independent. Between repeats, the repeats are taken as exchangeable: what
changes slowly over all of them (a drift through the session, an order effect
when every repeat plays in the same order) looks the same in each and so lands
in the persistent residual, not in the floor. That is why the play order and the
warm-up are checked as evidence before a persistent residual counts.

A band's persistent residual is `above_floor` when its debiased power is above
the floor, the repeat variability of one residual: a reproducible difference
larger than the noise of the three-take comparison (GLOSSARY.md, Sum test).
Otherwise it is `within_floor`, or `unresolved` with no frequency bin.

Evidence gaps are listed, never hidden; any gap makes the verdict `inconclusive`:

- fewer than `MIN_REPEATS` repeats;
- a repeat with a clipped input (by take ID);
- no start time given for a take, a start time that is not a datetime or ISO
  text, or start times mixing a time zone with none (each naming the takes), so
  interleaving cannot be shown; the takes of
  a repeat not played one after another (each repeat's three conditions in one
  block); every repeat played in the same order of conditions;
- a take recording no warm-up (the capture table's `warm_up`), or warm-ups that
  differ between the takes;
- no band inside the correction band of every take.

Otherwise the verdict is `reproducible_excess` when a band inside the correction
band is above the floor, and `within_floor` when none is.

The repeats must be repeats of one set, or `SumTestFloorMismatch` is raised with
every problem found: one set ID, each repeat once, the same sample rate, units
and calibration constant, the same bands, a common span on the playback grid,
and, read from the take manifest, the same stimulus, position, level, speaker
samples, capture setup, rate and gain, and mic and input settings in every take.
Nothing here loads the audio device.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import MappingProxyType
from typing import Any, Protocol

import numpy as np

from speaker_correction.takes import MANIFEST_PATH, TakeError, manifest_entry

ROUTINGS = ("left", "right", "both")
"""The three conditions of a set (as `sum_test.ROUTINGS`)."""

MIN_REPEATS = 3
"""Fewer repeats than this is an evidence gap: two give one difference only."""

WARM_UP_KEY = "warm_up"
"""The capture-table key that names what played before a take to warm the rig."""

MATCHED_FIELDS = ("stimulus", "position", "level")
"""Manifest fields every take of every repeat must share."""

MATCHED_CAPTURE = ("setup", "sample_rate")
"""Capture entries every take of every repeat must share (with any gain)."""

ABOVE_FLOOR = "above_floor"
WITHIN_FLOOR = "within_floor"
UNRESOLVED = "unresolved"

REPRODUCIBLE_EXCESS = "reproducible_excess"
INCONCLUSIVE = "inconclusive"

DEPENDENCE = (
    "within a repeat the floor is read from the residuals, so what the three "
    "recordings share counts as it acts on the residual (dependence_db is the floor "
    "less the sum of the three conditions' variability); between repeats the repeats "
    "are taken as exchangeable, so what changes slowly over all of them lands in the "
    "persistent residual, not the floor"
)


class SumResidualLike(Protocol):
    """What `sum_residual.SumResidual` gives."""

    set_id: str
    repeat: int
    takes: Mapping[str, str]
    sample_rate: int
    units: str
    pa_per_full_scale: float | None
    reference: float
    span: tuple[int, int]
    aligned: Mapping[str, np.ndarray]
    residual: np.ndarray
    bands: Sequence[Any]
    clipping: Sequence[Any]


class SumTestFloorMismatch(ValueError):
    """The residuals given are not repeats of one set. `problems` lists each."""

    def __init__(self, problems: Sequence[str]):
        self.problems = tuple(problems)
        super().__init__(
            "the sum test residuals are not repeats of one set: " + "; ".join(problems)
        )


@dataclass(frozen=True)
class FloorBand:
    """One band's floor and persistent residual, in dB re `SumTestFloor.reference`
    (-inf for nothing). `variability_db` is each condition's repeat variability;
    `repeat_residual_db` each repeat's residual, in the order of the repeats."""

    low_hz: float
    high_hz: float
    bins: int
    supported: bool
    floor_db: float
    independent_floor_db: float
    two_take_db: float
    variability_db: Mapping[str, float]
    mean_residual_db: float
    mean_floor_db: float
    persistent_db: float
    repeat_residual_db: tuple[float, ...]
    status: str

    @property
    def floor_to_two_take_db(self) -> float:
        """The floor above the two-take difference (about 1.8 dB for equal,
        independent noise)."""
        return _difference(self.floor_db, self.two_take_db)

    @property
    def dependence_db(self) -> float:
        """The floor less the independent floor: 0 for independent recordings,
        negative when the recordings of a repeat share what cancels in the residual,
        positive when they share what adds."""
        return _difference(self.floor_db, self.independent_floor_db)

    @property
    def persistent_to_floor_db(self) -> float:
        """The persistent residual above (positive) or below the floor."""
        return _difference(self.persistent_db, self.floor_db)


@dataclass(frozen=True, eq=False)
class SumTestFloor:
    """The floor of one sum test set from its repeats (module docstring).

    `repeats` and `takes` (each repeat's take ID by condition) are in the order the
    residuals were given; `span` is the grid span every repeat covers; `persistent`
    the mean residual over it (read-only); `order` each repeat's conditions in the
    order they played, or None where start times were not given."""

    set_id: str
    repeats: tuple[int, ...]
    takes: tuple[Mapping[str, str], ...]
    sample_rate: int
    units: str
    reference: float
    span: tuple[int, int]
    persistent: np.ndarray
    bands: tuple[FloorBand, ...]
    gaps: tuple[str, ...]
    order: tuple[tuple[str, ...], ...] | None
    dependence: str = DEPENDENCE

    @property
    def above_floor(self) -> tuple[FloorBand, ...]:
        """The bands inside the correction band whose persistent residual is above
        the floor."""
        return tuple(b for b in self.bands if b.supported and b.status == ABOVE_FLOOR)

    @property
    def verdict(self) -> str:
        if self.gaps:
            return INCONCLUSIVE
        return REPRODUCIBLE_EXCESS if self.above_floor else WITHIN_FLOOR

    def describe(self) -> str:
        """The result in a few lines."""
        start, stop = self.span
        unit = "dB SPL" if self.units == "Pa" else "dB re full scale"
        lines = [
            f"sum test set {self.set_id!r}: {len(self.repeats)} repeats "
            f"({', '.join(str(r) for r in self.repeats)}), grid positions {start} to {stop} "
            f"({(stop - start) / self.sample_rate:.3f} s), levels in {unit}",
            f"verdict: {self.verdict}",
        ]
        for b in self.bands:
            mark = "" if b.supported else " (outside the correction band)"
            lines.append(
                f"  {b.low_hz:8.1f}-{b.high_hz:8.1f} Hz: floor {b.floor_db:7.1f}, "
                f"two-take {b.two_take_db:7.1f} ({b.floor_to_two_take_db:+.2f} dB), "
                f"dependence {b.dependence_db:+.2f} dB, persistent {b.persistent_db:7.1f} "
                f"({b.status}){mark}"
            )
        if self.gaps:
            lines.append("evidence gaps:")
            lines += [f"  {gap}" for gap in self.gaps]
        lines.append(f"dependence: {self.dependence}")
        return "\n".join(lines)

    def result(self) -> dict[str, Any]:
        """The result as plain JSON values (levels in dB, null for -inf)."""
        return {
            "set": self.set_id,
            "repeats": list(self.repeats),
            "takes": [dict(t) for t in self.takes],
            "order": None if self.order is None else [list(o) for o in self.order],
            "sample_rate": self.sample_rate,
            "units": self.units,
            "level_reference": self.reference,
            "span": list(self.span),
            "verdict": self.verdict,
            "gaps": list(self.gaps),
            "dependence": self.dependence,
            "bands": [
                {
                    "low_hz": b.low_hz,
                    "high_hz": b.high_hz,
                    "bins": b.bins,
                    "supported": b.supported,
                    "status": b.status,
                    "floor_db": _json(b.floor_db),
                    "independent_floor_db": _json(b.independent_floor_db),
                    "dependence_db": _json(b.dependence_db),
                    "two_take_db": _json(b.two_take_db),
                    "floor_to_two_take_db": _json(b.floor_to_two_take_db),
                    "variability_db": {r: _json(v) for r, v in b.variability_db.items()},
                    "mean_residual_db": _json(b.mean_residual_db),
                    "mean_floor_db": _json(b.mean_floor_db),
                    "persistent_db": _json(b.persistent_db),
                    "persistent_to_floor_db": _json(b.persistent_to_floor_db),
                    "repeat_residual_db": [_json(v) for v in b.repeat_residual_db],
                }
                for b in self.bands
            ],
        }


def estimate_sum_test_floor(
    residuals: Sequence[SumResidualLike],
    *,
    started: Mapping[str, datetime | str] | None = None,
    manifest: Path = MANIFEST_PATH,
) -> SumTestFloor:
    """The floor of the sum test and the persistent residual, by band, from the
    residuals of repeats of one set (`measure_sum_residual`, one per repeat).

    `started` gives each take's start time by take ID (a datetime or ISO text, all
    with a time zone or all without), to show the repeats were interleaved. A take
    with no start time, a start time that is not a time, or start times mixing a
    time zone with none are an evidence gap naming the takes, not an error: the
    estimate is still made, without the play order. The
    manifest is read for what each take records. Raises `SumTestFloorMismatch` when
    the residuals are not repeats of one set (module docstring)."""
    residuals = list(residuals)
    problems = _repeat_problems(residuals)
    if problems:
        raise SumTestFloorMismatch(problems)
    entries, problems = _entries(residuals, Path(manifest))
    if problems:
        raise SumTestFloorMismatch(problems)
    problems = _manifest_problems(residuals, entries)
    start = max(r.span[0] for r in residuals)
    stop = min(r.span[1] for r in residuals)
    if start >= stop:
        problems.append(
            "the repeats have no grid position in common: "
            + ", ".join(f"repeat {r.repeat} covers {r.span[0]} to {r.span[1]}" for r in residuals)
        )
    if problems:
        raise SumTestFloorMismatch(problems)

    k = len(residuals)
    first = residuals[0]
    rate = first.sample_rate

    def cut(r: SumResidualLike, x: np.ndarray) -> np.ndarray:
        return np.asarray(x, dtype=np.float64)[start - r.span[0] : stop - r.span[0]]

    res = np.stack([cut(r, r.residual) for r in residuals])
    conditions = {c: np.stack([cut(r, r.aligned[c]) for r in residuals]) for c in ROUTINGS}
    persistent = res.mean(axis=0)
    edges = [(b.low_hz, b.high_hz) for b in first.bands]
    floor_p = _band_powers(res - persistent, rate, edges) / (k - 1)
    variability_p = {
        c: _band_powers(x - x.mean(axis=0), rate, edges) / (k - 1) for c, x in conditions.items()
    }
    mean_p = _band_powers(persistent[None, :], rate, edges)
    repeat_p = [_band_powers(res[i][None, :], rate, edges) for i in range(k)]
    bins = _band_bins(stop - start, rate, edges)

    reference = first.reference
    bands = []
    for i, band in enumerate(first.bands):
        floor = float(floor_p[i])
        independent = sum(float(v[i]) for v in variability_p.values())
        two_take = 2 * independent / len(ROUTINGS)
        mean = float(mean_p[i])
        persistent_power = mean - floor / k
        if bins[i] == 0:
            status = UNRESOLVED
        elif persistent_power > floor:
            status = ABOVE_FLOOR
        else:
            status = WITHIN_FLOOR
        bands.append(
            FloorBand(
                low_hz=band.low_hz,
                high_hz=band.high_hz,
                bins=bins[i],
                supported=all(r.bands[i].supported for r in residuals),
                floor_db=_db(floor, reference),
                independent_floor_db=_db(independent, reference),
                two_take_db=_db(two_take, reference),
                variability_db=MappingProxyType(
                    {c: _db(float(v[i]), reference) for c, v in variability_p.items()}
                ),
                mean_residual_db=_db(mean, reference),
                mean_floor_db=_db(floor / k, reference),
                persistent_db=_db(persistent_power, reference),
                repeat_residual_db=tuple(_db(float(p[i]), reference) for p in repeat_p),
                status=status,
            )
        )

    order, gaps = _order(residuals, started)
    gaps = _repeat_gaps(residuals) + gaps + _warm_up_gaps(residuals, entries)
    if not any(b.supported and b.status != UNRESOLVED for b in bands):
        gaps.append("no band lies inside every take's correction band")
    persistent.flags.writeable = False
    return SumTestFloor(
        set_id=first.set_id,
        repeats=tuple(r.repeat for r in residuals),
        takes=tuple(MappingProxyType(dict(r.takes)) for r in residuals),
        sample_rate=rate,
        units=first.units,
        reference=reference,
        span=(start, stop),
        persistent=persistent,
        bands=tuple(bands),
        gaps=tuple(gaps),
        order=order,
    )


def _repeat_problems(residuals: Sequence[SumResidualLike]) -> list[str]:
    """What keeps the residuals from being repeats of one set, read from them."""
    if len(residuals) < 2:
        return [f"a floor needs two repeats or more, not {len(residuals)}"]
    first = residuals[0]
    problems = []
    seen: set[int] = set()
    for r in residuals:
        name = f"repeat {r.repeat}"
        if r.set_id != first.set_id:
            problems.append(f"{name} is of set {r.set_id!r}, not {first.set_id!r}")
        if r.repeat in seen:
            problems.append(f"{name} is given twice")
        seen.add(r.repeat)
        for what in ("sample_rate", "units", "pa_per_full_scale"):
            if getattr(r, what) != getattr(first, what):
                problems.append(
                    f"{name} has {what} {getattr(r, what)!r}, "
                    f"repeat {first.repeat}'s {getattr(first, what)!r}"
                )
        edges = [(b.low_hz, b.high_hz) for b in r.bands]
        if edges != [(b.low_hz, b.high_hz) for b in first.bands]:
            problems.append(f"{name} is read in other bands than repeat {first.repeat}")
        if set(r.takes) != set(ROUTINGS):
            problems.append(f"{name} does not name a left, right and both take")
    return problems


def _entries(
    residuals: Sequence[SumResidualLike], manifest: Path
) -> tuple[list[dict[str, dict[str, Any]]], list[str]]:
    entries, problems = [], []
    for r in residuals:
        found = {}
        for c in ROUTINGS:
            try:
                found[c] = manifest_entry(r.takes[c], manifest=manifest)
            except (TakeError, OSError) as error:
                problems.append(f"repeat {r.repeat} take {r.takes[c]!r}: {error}")
        entries.append(found)
    return entries, problems


def _manifest_problems(
    residuals: Sequence[SumResidualLike], entries: Sequence[Mapping[str, Mapping[str, Any]]]
) -> list[str]:
    """Every take against the first repeat's take of the same condition: the same
    stimulus, position, level, speaker samples, capture and mic settings."""
    problems = []
    for r, found in zip(residuals[1:], entries[1:], strict=True):
        for c in ROUTINGS:
            take, ref = found[c], entries[0][c]
            where = f"repeat {r.repeat} take {take.get('id')!r}"
            other = f"repeat {residuals[0].repeat}'s {ref.get('id')!r}"
            for what in MATCHED_FIELDS:
                if take.get(what) != ref.get(what):
                    problems.append(
                        f"{where}: {what} {take.get(what)!r}, {other} {ref.get(what)!r}"
                    )
            samples = {k: v for k, v in take.get("sum_test", {}).items() if k.endswith("_sha256")}
            if samples != {
                k: v for k, v in ref.get("sum_test", {}).items() if k.endswith("_sha256")
            }:
                problems.append(f"{where}: its speakers' samples are not those of {other}")
            capture, ref_capture = take.get("capture", {}), ref.get("capture", {})
            keys = set(MATCHED_CAPTURE) | {k for k in (*capture, *ref_capture) if "gain" in k}
            for key in sorted(keys):
                if capture.get(key) != ref_capture.get(key):
                    problems.append(
                        f"{where}: capture {key} {capture.get(key)!r}, "
                        f"{other} {ref_capture.get(key)!r}"
                    )
            inputs = {i.get("role"): i for i in take.get("input", [])}
            ref_inputs = {i.get("role"): i for i in ref.get("input", [])}
            for role in sorted(set(inputs) | set(ref_inputs), key=str):
                mine, theirs = inputs.get(role, {}), ref_inputs.get(role, {})
                for what in ("mic", "settings"):
                    if mine.get(what) != theirs.get(what):
                        problems.append(
                            f"{where}: input {role!r} {what} {mine.get(what)!r}, "
                            f"{other} {theirs.get(what)!r}"
                        )
    return problems


def _repeat_gaps(residuals: Sequence[SumResidualLike]) -> list[str]:
    gaps = []
    if len(residuals) < MIN_REPEATS:
        gaps.append(
            f"only {len(residuals)} repeats: at least {MIN_REPEATS} are needed to read "
            "the repeat variability"
        )
    for r in residuals:
        for c in r.clipping:
            gaps.append(
                f"repeat {r.repeat} take {c.take_id!r} {c.role} is clipped ({c.samples} samples)"
            )
    return gaps


def _order(
    residuals: Sequence[SumResidualLike], started: Mapping[str, datetime | str] | None
) -> tuple[tuple[tuple[str, ...], ...] | None, list[str]]:
    """Each repeat's conditions in play order, and the gaps in showing the repeats
    were interleaved."""
    every = [(r.repeat, c, r.takes[c]) for r in residuals for c in ROUTINGS]
    missing = [take for _, _, take in every if started is None or take not in started]
    if missing:
        return None, [
            "no start time for take(s) "
            + ", ".join(repr(t) for t in missing)
            + ", so the interleaving is not shown"
        ]
    assert started is not None
    times: dict[str, datetime] = {}
    unreadable = []
    for _, _, take in every:
        try:
            times[take] = _time(started[take])
        except (TypeError, ValueError):
            unreadable.append(f"{take!r} ({started[take]!r})")
    if unreadable:
        return None, [
            "the start time of take(s) "
            + ", ".join(unreadable)
            + " is not a time (a datetime or ISO text), so the interleaving is not shown"
        ]
    aware = [take for take, t in times.items() if t.utcoffset() is not None]
    naive = [take for take in times if take not in aware]
    if aware and naive:
        return None, [
            "the start times mix a time zone ("
            + ", ".join(repr(t) for t in aware)
            + ") with none ("
            + ", ".join(repr(t) for t in naive)
            + "), so they cannot be put in order and the interleaving is not shown"
        ]
    played = sorted(every, key=lambda e: times[e[2]])
    gaps = []
    blocks = [played[i : i + len(ROUTINGS)] for i in range(0, len(played), len(ROUTINGS))]
    if any(len({repeat for repeat, _, _ in block}) != 1 for block in blocks):
        sequence = ", ".join(f"{take!r}" for _, _, take in played)
        gaps.append(
            "the repeats are not interleaved: each repeat's left, right and both "
            f"takes do not play one after another (played {sequence})"
        )
    by_repeat = {
        r.repeat: tuple(c for repeat, c, _ in played if repeat == r.repeat) for r in residuals
    }
    order = tuple(by_repeat[r.repeat] for r in residuals)
    if len(residuals) > 1 and len(set(order)) == 1:
        gaps.append(
            f"every repeat played in the order {', '.join(order[0])}, so an order effect "
            "would look like a persistent residual"
        )
    return order, gaps


def _warm_up_gaps(
    residuals: Sequence[SumResidualLike], entries: Sequence[Mapping[str, Mapping[str, Any]]]
) -> list[str]:
    values: dict[Any, list[str]] = {}
    unrecorded = []
    for found in entries:
        for c in ROUTINGS:
            value = found[c].get("capture", {}).get(WARM_UP_KEY)
            if value is None:
                unrecorded.append(found[c].get("id"))
            else:
                values.setdefault(value, []).append(found[c].get("id"))
    gaps = []
    if unrecorded:
        gaps.append(
            "no warm-up recorded (capture "
            f"{WARM_UP_KEY}) for take(s) " + ", ".join(repr(t) for t in unrecorded)
        )
    if len(values) > 1:
        gaps.append(
            "the warm-ups are not matched: "
            + "; ".join(
                f"{v!r} before {', '.join(repr(t) for t in ts)}" for v, ts in values.items()
            )
        )
    return gaps


def _band_powers(x: np.ndarray, rate: int, edges: Sequence[tuple[float, float]]) -> np.ndarray:
    """The mean-square power of the rows of `x`, summed over rows, in each band
    (by FFT, so a band's power is its share of the mean square)."""
    n = x.shape[1]
    power = np.abs(np.fft.rfft(x, axis=1)) ** 2 / n**2
    power[:, 1 : (n + 1) // 2] *= 2
    total = power.sum(axis=0)
    frequencies = np.fft.rfftfreq(n, 1 / rate)
    return np.array([total[(frequencies >= lo) & (frequencies < hi)].sum() for lo, hi in edges])


def _band_bins(n: int, rate: int, edges: Sequence[tuple[float, float]]) -> list[int]:
    frequencies = np.fft.rfftfreq(n, 1 / rate)
    return [int(np.count_nonzero((frequencies >= lo) & (frequencies < hi))) for lo, hi in edges]


def _time(value: datetime | str) -> datetime:
    return value if isinstance(value, datetime) else datetime.fromisoformat(value)


def _db(power: float, reference: float) -> float:
    if power <= 0:
        return -math.inf
    return 10 * math.log10(power / reference**2)


def _difference(a: float, b: float) -> float:
    """a - b, NaN when both are the same infinity."""
    return a - b


def _json(value: float) -> float | None:
    return None if not math.isfinite(value) else value
