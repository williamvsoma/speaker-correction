"""The repeatability floor reported over minutes, an hour, a day and a mic
remount (measurement.md, P-34, Q-15, A-03, A-10).

`report_repeatability_floor(differences, started=...)` takes matched repeat
pairs as `measure_repeat_difference` gives them (`RepeatDifference`) and the
time each take started, and groups them into rows by frequency band, drive
level, elapsed interval and remount status:

- The elapsed interval is read from the observed gap between the two takes'
  start times (`INTERVALS`): up to 30 minutes is `minutes`, over 30 minutes to
  3 hours is `hour`, 12 to 48 hours is `day`. A gap in none of them is kept out
  of the rows, with the gap stated.
- The remount status is `same mount` when both takes record the same mounting
  (the capture table's `mount`), `remount` when they differ. A pair where either
  take records no mounting is kept out.
- A pair's value in a band is its residual over the reference take's RMS in dB
  (`BandDifference.relative_db`), the largest over channels. A band the pair
  does not resolve is left out of that band's row.

Each row gives its pair count, the take IDs and observed gap of every pair in
it, and the residual statistics over its pairs: the smallest, median and
largest relative residual, their power mean, and the median and largest
residual RMS in the report's units. The row's floor is its largest relative
residual: the conservative reading for the few pairs a rig session gives.

Every band and drive level met is expected over minutes, an hour and a day on
one mounting, and so is the band and level of every supplied allowance; a cell
with no pair is reported missing. The single remount
comparison P-34 asks for is designated by its take IDs (`remount=`); it is
reported on its own beside the same-mount floor of its band, level and
interval, and reported missing when it is not designated, not among the
pairs, not usable, or not a remount.

An allowance is the residual, in dB re the reference take's RMS, that the
listening volume already tolerates in a band at a drive level (A-10). Each row,
and each band of the remount comparison, is `within` its allowance, `exceeds`
it, or `unassessed` when none was supplied.

`RepeatabilityFloor.result()` is the JSON of `results/rig-repeatability/
result.json` (`write_repeatability_floor`); `measured_rows()` and
`measured_toml()` give the rows as `[[repeatability.floor]]` tables of
`rig/measured.toml`.
"""

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np

from speaker_correction.repeat_difference import RepeatDifference

RESULT_FOLDER = Path(__file__).resolve().parents[2] / "results" / "rig-repeatability"
"""Where the report is written: `results/rig-repeatability/result.json`."""

INTERVALS: tuple[tuple[str, float, float, bool], ...] = (
    ("minutes", 0.0, 30 * 60.0, True),
    ("hour", 30 * 60.0, 3 * 3600.0, False),
    ("day", 12 * 3600.0, 48 * 3600.0, True),
)
"""(name, lowest gap s, highest gap s, lowest included): an interval holds gaps
above its lowest (or at it, when included) up to and including its highest."""

SAME_MOUNT = "same mount"
REMOUNT = "remount"

WITHIN = "within"
EXCEEDS = "exceeds"
UNASSESSED = "unassessed"

MEASURED_KEY = "repeatability.floor"
"""The key of the rows in `rig/measured.toml` (an array of tables)."""


@dataclass(frozen=True)
class Allowance:
    """The residual the listening volume tolerates in a band at a drive level,
    in dB re the reference take's RMS (A-10)."""

    low_hz: float
    high_hz: float
    level: str
    allowance_db: float


@dataclass(frozen=True)
class FloorPair:
    """One pair as the report uses it: its takes, when and how they were
    captured, and its value per band (None where the band is not resolved)."""

    reference: str
    repeat: str
    stimulus: str | None
    position: str | None
    level: str
    reference_mount: Any
    repeat_mount: Any
    reference_day: str | None
    repeat_day: str | None
    reference_started: str
    repeat_started: str
    gap_s: float
    interval: str
    remount: bool
    samples: tuple[int, int]
    bands: tuple[tuple[tuple[float, float], float | None, float | None, bool], ...]
    """(band, relative dB, residual RMS, supported) per band."""


@dataclass(frozen=True)
class PairRef:
    reference: str
    repeat: str
    gap_s: float


@dataclass(frozen=True)
class FloorRow:
    """The pairs of one band, drive level, interval and remount status."""

    low_hz: float
    high_hz: float
    level: str
    interval: str
    remount: bool
    pairs: tuple[PairRef, ...]
    relative_db_min: float
    relative_db_median: float
    relative_db_max: float
    relative_db_power_mean: float
    residual_rms_median: float
    residual_rms_max: float
    supported: bool
    allowance_db: float | None
    verdict: str

    @property
    def count(self) -> int:
        return len(self.pairs)

    @property
    def floor_db(self) -> float:
        return self.relative_db_max

    @property
    def gap_s_range(self) -> tuple[float, float]:
        gaps = [p.gap_s for p in self.pairs]
        return (min(gaps), max(gaps))


@dataclass(frozen=True)
class MissingCell:
    low_hz: float
    high_hz: float
    level: str
    interval: str
    remount: bool


@dataclass(frozen=True)
class RemountBand:
    low_hz: float
    high_hz: float
    relative_db: float | None
    same_mount_floor_db: float | None
    above_same_mount_db: float | None
    allowance_db: float | None
    verdict: str


@dataclass(frozen=True)
class RemountComparison:
    """The designated remount pair, band by band, beside the same-mount floor of
    its band, drive level and interval."""

    pair: FloorPair
    bands: tuple[RemountBand, ...]


@dataclass(frozen=True)
class ExcludedPair:
    reference: str
    repeat: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class RepeatabilityFloor:
    """What `report_repeatability_floor` gives (module docstring)."""

    units: str | None
    pa_per_full_scale: float | None
    pairs: tuple[FloorPair, ...]
    rows: tuple[FloorRow, ...]
    missing: tuple[MissingCell, ...]
    remount: RemountComparison | None
    remount_missing: str | None
    excluded: tuple[ExcludedPair, ...]

    def row(self, band: tuple[float, float], level: str, interval: str, remount: bool = False):
        """The row of a band, level, interval and remount status, or None."""
        for r in self.rows:
            if (
                _same_band((r.low_hz, r.high_hz), band)
                and (r.level, r.interval, r.remount) == (level, interval, remount)
            ):
                return r
        return None

    def measured_rows(self) -> list[dict[str, Any]]:
        """The rows as `[[repeatability.floor]]` tables of `rig/measured.toml`."""
        return [
            {
                "low_hz": round(r.low_hz, 3),
                "high_hz": round(r.high_hz, 3),
                "level": r.level,
                "interval": r.interval,
                "remount": r.remount,
                "pairs": r.count,
                "floor_db": round(r.floor_db, 3),
                "power_mean_db": round(r.relative_db_power_mean, 3),
            }
            for r in self.rows
        ]

    def measured_toml(self) -> str:
        """`measured_rows()` in TOML, to commit to `rig/measured.toml` (the floor
        of identical takes is -inf)."""
        out = []
        for row in self.measured_rows():
            out.append("[[repeatability.floor]]")
            for key, value in row.items():
                out.append(f"{key} = {_toml(value)}")
            out.append("")
        return "\n".join(out)

    def result(self) -> dict[str, Any]:
        """The JSON of `results/rig-repeatability/result.json`."""
        return {
            "what": "the repeatability floor: matched repeat pairs subtracted on the playback "
            "grid, by frequency band, drive level, elapsed interval and remount status "
            "(P-34, Q-15, A-03, A-10)",
            "units": self.units,
            "pa_per_full_scale": self.pa_per_full_scale,
            "value": "a pair's value in a band is its residual RMS over the reference take's "
            "RMS in dB, the largest over channels; a row's floor is its largest pair",
            "intervals": [
                {"name": name, "lowest_gap_s": low, "highest_gap_s": high, "lowest_included": inc}
                for name, low, high, inc in INTERVALS
            ],
            "pairs": [_pair_json(p) for p in self.pairs],
            "rows": [_row_json(r) for r in self.rows],
            "missing": [
                {
                    "low_hz": _round(m.low_hz),
                    "high_hz": _round(m.high_hz),
                    "level": m.level,
                    "interval": m.interval,
                    "remount": m.remount,
                }
                for m in self.missing
            ],
            "remount": None
            if self.remount is None
            else {
                "pair": _pair_json(self.remount.pair),
                "bands": [
                    {
                        "low_hz": _round(b.low_hz),
                        "high_hz": _round(b.high_hz),
                        "relative_db": _round(b.relative_db),
                        "same_mount_floor_db": _round(b.same_mount_floor_db),
                        "above_same_mount_db": _round(b.above_same_mount_db),
                        "allowance_db": _round(b.allowance_db),
                        "verdict": b.verdict,
                    }
                    for b in self.remount.bands
                ],
            },
            "remount_missing": self.remount_missing,
            "excluded": [
                {"reference": e.reference, "repeat": e.repeat, "reasons": list(e.reasons)}
                for e in self.excluded
            ],
            "measured": {
                MEASURED_KEY: [
                    {k: _round(v) if isinstance(v, float) else v for k, v in row.items()}
                    for row in self.measured_rows()
                ]
            },
        }

    def describe(self) -> str:
        """The report in a few lines."""
        lines = [f"repeatability floor in {self.units}: {len(self.pairs)} pair(s)"]
        for r in self.rows:
            low, high = r.gap_s_range
            allowance = "" if r.allowance_db is None else f" against {r.allowance_db:+.1f} dB"
            lines.append(
                f"  {r.low_hz:7.1f}-{r.high_hz:7.1f} Hz {r.level} {r.interval}"
                f"{' remount' if r.remount else ''}: {r.count} pair(s), gaps "
                f"{low:.0f}-{high:.0f} s, floor {r.floor_db:+.1f} dB "
                f"(median {r.relative_db_median:+.1f}): {r.verdict}{allowance}"
            )
        for m in self.missing:
            lines.append(
                f"  missing: {m.low_hz:.1f}-{m.high_hz:.1f} Hz {m.level} {m.interval}"
                f"{' remount' if m.remount else ''}"
            )
        if self.remount is not None:
            p = self.remount.pair
            lines.append(
                f"  remount {p.reference} -> {p.repeat} ({p.reference_mount} -> "
                f"{p.repeat_mount}, {p.interval}, gap {p.gap_s:.0f} s, {p.level})"
            )
            for b in self.remount.bands:
                lines.append(
                    f"    {b.low_hz:7.1f}-{b.high_hz:7.1f} Hz: {_fmt(b.relative_db)} dB, "
                    f"same-mount floor {_fmt(b.same_mount_floor_db)} dB: {b.verdict}"
                )
        else:
            lines.append(f"  remount missing: {self.remount_missing}")
        for e in self.excluded:
            lines.append(f"  excluded {e.reference} -> {e.repeat}: {'; '.join(e.reasons)}")
        return "\n".join(lines)


def report_repeatability_floor(
    differences: Sequence[RepeatDifference],
    *,
    started: Mapping[str, datetime | str],
    remount: tuple[str, str] | None = None,
    allowances: Sequence[Allowance] = (),
) -> RepeatabilityFloor:
    """Group matched repeat pairs into the repeatability floor (module
    docstring). `started` gives each take's start time by take ID (a datetime or
    an ISO 8601 string; all aware or all naive). `remount` designates the single
    remount comparison by its two take IDs, in either order.

    A pair that is mismatched or unusable, lacks a start time or a mounting,
    has a start time off its take's recorded day, whose gap is in no interval,
    or whose two takes were already given, in either order, is kept out of
    the rows and listed with its reasons. Raises ValueError when the pairs
    that remain are in different units or pascals of full scale."""
    pairs: list[FloorPair] = []
    excluded: list[ExcludedPair] = []
    units: str | None = None
    scale: float | None = None
    given: dict[frozenset[str], tuple[str, str]] = {}
    for difference in differences:
        key = (difference.reference.take_id, difference.repeat.take_id)
        earlier = given.get(frozenset(key))
        if earlier is not None:
            reason = f"pair already given (as {earlier[0]} -> {earlier[1]})"
            excluded.append(ExcludedPair(*key, (reason,)))
            continue
        given[frozenset(key)] = key
        pair, reasons = _floor_pair(difference, started)
        if pair is None:
            ref, rep = difference.reference.take_id, difference.repeat.take_id
            excluded.append(ExcludedPair(ref, rep, tuple(reasons)))
            continue
        if not pairs:
            units, scale = difference.units, difference.pa_per_full_scale
        elif (difference.units, difference.pa_per_full_scale) != (units, scale):
            raise ValueError(
                f"pair {pair.reference!r} -> {pair.repeat!r} is in {difference.units} "
                f"({difference.pa_per_full_scale} Pa at full scale), the others in {units} "
                f"({scale} Pa at full scale)"
            )
        pairs.append(pair)

    rows = _rows(pairs, allowances)
    missing = _missing(pairs, rows, allowances)
    comparison, remount_missing = _remount(pairs, excluded, remount, rows, allowances)
    return RepeatabilityFloor(
        units=units,
        pa_per_full_scale=scale,
        pairs=tuple(pairs),
        rows=tuple(rows),
        missing=tuple(missing),
        remount=comparison,
        remount_missing=remount_missing,
        excluded=tuple(excluded),
    )


def write_repeatability_floor(report: RepeatabilityFloor, folder: Path = RESULT_FOLDER) -> Path:
    """Write `result.json` into `folder`; return its path."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "result.json"
    path.write_text(
        json.dumps(report.result(), indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return path


def interval_of(gap_s: float) -> str | None:
    """The interval a gap in seconds falls in, or None."""
    for name, low, high, included in INTERVALS:
        if (low <= gap_s if included else low < gap_s) and gap_s <= high:
            return name
    return None


def _floor_pair(
    d: RepeatDifference, started: Mapping[str, datetime | str]
) -> tuple[FloorPair | None, list[str]]:
    a, b = d.reference, d.repeat
    reasons = [f"mismatched: {r}" for r in d.mismatches]
    reasons += [f"unusable: {r}" for r in d.unusable]
    times = {}
    for take in (a, b):
        if take.take_id not in started:
            reasons.append(f"no start time for take {take.take_id!r}")
        else:
            times[take.take_id] = when = _time(started[take.take_id])
            if take.day is not None and when.date().isoformat() != str(take.day):
                reasons.append(
                    f"start time {when.isoformat()} of take {take.take_id!r} is not on its "
                    f"recorded day {take.day}"
                )
        if take.mount is None:
            reasons.append(f"no mount recorded for take {take.take_id!r}")
    gap = interval = None
    if len(times) == 2:
        try:
            gap = abs((times[b.take_id] - times[a.take_id]).total_seconds())
        except TypeError as error:
            raise ValueError(
                f"start times of {a.take_id!r} and {b.take_id!r} cannot be compared: {error}"
            ) from error
        interval = interval_of(gap)
        if interval is None:
            reasons.append(f"the gap of {gap:.0f} s falls in no interval (minutes, hour, day)")
    if reasons or d.interval is None or gap is None or interval is None:
        return None, reasons or ["no difference was computed"]
    bands = []
    for band in d.bands:
        if band.resolved:
            rel = float(np.max(band.relative_db))
            rms = float(np.max(band.residual_rms))
        else:
            rel = rms = None
        bands.append(((band.low_hz, band.high_hz), rel, rms, band.supported))
    assert a.level is not None
    return (
        FloorPair(
            reference=a.take_id,
            repeat=b.take_id,
            stimulus=a.stimulus,
            position=a.position,
            level=a.level,
            reference_mount=a.mount,
            repeat_mount=b.mount,
            reference_day=a.day,
            repeat_day=b.day,
            reference_started=times[a.take_id].isoformat(),
            repeat_started=times[b.take_id].isoformat(),
            gap_s=gap,
            interval=interval,
            remount=a.mount != b.mount,
            samples=d.interval,
            bands=tuple(bands),
        ),
        [],
    )


def _rows(pairs: list[FloorPair], allowances: Sequence[Allowance]) -> list[FloorRow]:
    groups: dict[tuple, list[tuple[FloorPair, float, float, bool]]] = {}
    for pair in pairs:
        for band, rel, rms, supported in pair.bands:
            if rel is None or rms is None:
                continue
            key = (_band_key(band), pair.level, pair.interval, pair.remount)
            groups.setdefault(key, []).append((pair, rel, rms, supported))
    order = {name: i for i, (name, *_) in enumerate(INTERVALS)}
    rows = []
    for (band, level, interval, remount), members in sorted(
        groups.items(), key=lambda kv: (kv[0][0], kv[0][1], order[kv[0][2]], kv[0][3])
    ):
        rel = [m[1] for m in members]
        rms = [m[2] for m in members]
        floor = max(rel)
        allowance = _allowance(band, level, allowances)
        rows.append(
            FloorRow(
                low_hz=band[0],
                high_hz=band[1],
                level=level,
                interval=interval,
                remount=remount,
                pairs=tuple(PairRef(m[0].reference, m[0].repeat, m[0].gap_s) for m in members),
                relative_db_min=min(rel),
                relative_db_median=float(median(rel)),
                relative_db_max=floor,
                relative_db_power_mean=_power_mean(rel),
                residual_rms_median=float(median(rms)),
                residual_rms_max=max(rms),
                supported=all(m[3] for m in members),
                allowance_db=allowance,
                verdict=_verdict(floor, allowance),
            )
        )
    return rows


def _missing(
    pairs: list[FloorPair], rows: list[FloorRow], allowances: Sequence[Allowance]
) -> list[MissingCell]:
    bands = sorted({_band_key(b[0]) for p in pairs for b in p.bands})
    levels = sorted({p.level for p in pairs})
    cells = {(band, level) for band in bands for level in levels}
    for a in allowances:
        band = _band_key((a.low_hz, a.high_hz))
        if not any(_same_band(band, b) and level == a.level for b, level in cells):
            cells.add((band, a.level))
    present = [((r.low_hz, r.high_hz), r.level, r.interval) for r in rows if not r.remount]
    return [
        MissingCell(band[0], band[1], level, name, False)
        for band, level in sorted(cells)
        for name, *_ in INTERVALS
        if not any(
            _same_band(band, b) and (level, name) == (lv, iv) for b, lv, iv in present
        )
    ]


def _remount(
    pairs: list[FloorPair],
    excluded: list[ExcludedPair],
    designated: tuple[str, str] | None,
    rows: list[FloorRow],
    allowances: Sequence[Allowance],
) -> tuple[RemountComparison | None, str | None]:
    if designated is None:
        return None, "no remount comparison was designated (P-34)"
    ref, rep = designated
    wanted = frozenset(designated)
    found = [p for p in pairs if frozenset((p.reference, p.repeat)) == wanted]
    if not found:
        # A placed pair wins over a later copy of it excluded as already given.
        for e in excluded:
            if frozenset((e.reference, e.repeat)) == wanted:
                reasons = "; ".join(e.reasons)
                return None, f"the designated remount {ref!r} -> {rep!r} was excluded: {reasons}"
        return None, f"the designated remount {ref!r} -> {rep!r} is not among the pairs"
    pair = found[0]
    if not pair.remount:
        return None, (
            f"the designated remount {ref!r} -> {rep!r} is on one mounting "
            f"({pair.reference_mount!r})"
        )
    bands = []
    for band, rel, _, _ in pair.bands:
        key = _band_key(band)
        same = next(
            (
                r
                for r in rows
                if (r.low_hz, r.high_hz) == key
                and (r.level, r.interval, r.remount) == (pair.level, pair.interval, False)
            ),
            None,
        )
        floor = None if same is None else same.floor_db
        allowance = _allowance(key, pair.level, allowances)
        bands.append(
            RemountBand(
                low_hz=key[0],
                high_hz=key[1],
                relative_db=rel,
                same_mount_floor_db=floor,
                above_same_mount_db=None if rel is None or floor is None else rel - floor,
                allowance_db=allowance,
                verdict=UNASSESSED if rel is None else _verdict(rel, allowance),
            )
        )
    return RemountComparison(pair=pair, bands=tuple(bands)), None


def _allowance(
    band: tuple[float, float], level: str, allowances: Sequence[Allowance]
) -> float | None:
    for a in allowances:
        if a.level == level and _same_band((a.low_hz, a.high_hz), band):
            return float(a.allowance_db)
    return None


def _verdict(value: float, allowance: float | None) -> str:
    if allowance is None:
        return UNASSESSED
    return EXCEEDS if value > allowance else WITHIN


def _same_band(x: tuple[float, float], y: tuple[float, float]) -> bool:
    return bool(np.allclose(x, y, rtol=1e-6, atol=1e-9))


def _band_key(band: tuple[float, float]) -> tuple[float, float]:
    return (float(band[0]), float(band[1]))


def _power_mean(values: list[float]) -> float:
    with np.errstate(divide="ignore"):
        return float(10 * np.log10(np.mean(10 ** (np.asarray(values) / 10))))


def _time(value: datetime | str) -> datetime:
    if isinstance(value, datetime):
        return value
    return datetime.fromisoformat(value)


def _pair_json(p: FloorPair) -> dict[str, Any]:
    return {
        "reference": p.reference,
        "repeat": p.repeat,
        "stimulus": p.stimulus,
        "position": p.position,
        "level": p.level,
        "mount": {"reference": p.reference_mount, "repeat": p.repeat_mount},
        "remount": p.remount,
        "day": {"reference": p.reference_day, "repeat": p.repeat_day},
        "started": {"reference": p.reference_started, "repeat": p.repeat_started},
        "gap_s": _round(p.gap_s),
        "interval": p.interval,
        "samples": list(p.samples),
        "bands": [
            {
                "low_hz": _round(band[0]),
                "high_hz": _round(band[1]),
                "relative_db": _round(rel),
                "residual_rms": _sig(rms),
                "supported": supported,
            }
            for band, rel, rms, supported in p.bands
        ],
    }


def _row_json(r: FloorRow) -> dict[str, Any]:
    low, high = r.gap_s_range
    return {
        "low_hz": _round(r.low_hz),
        "high_hz": _round(r.high_hz),
        "level": r.level,
        "interval": r.interval,
        "remount": r.remount,
        "pairs": r.count,
        "take_ids": [[p.reference, p.repeat] for p in r.pairs],
        "gap_s": {"lowest": _round(low), "highest": _round(high)},
        "relative_db": {
            "min": _round(r.relative_db_min),
            "median": _round(r.relative_db_median),
            "max": _round(r.relative_db_max),
            "power_mean": _round(r.relative_db_power_mean),
        },
        "residual_rms": {"median": _sig(r.residual_rms_median), "max": _sig(r.residual_rms_max)},
        "floor_db": _round(r.floor_db),
        "supported": r.supported,
        "allowance_db": _round(r.allowance_db),
        "verdict": r.verdict,
    }


def _round(value: float | None, digits: int = 3) -> float | None:
    if value is None or not math.isfinite(value):
        return None
    return round(float(value), digits)


def _sig(value: float | None) -> float | None:
    if value is None or not math.isfinite(value):
        return None
    return float(f"{value:.6g}")


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:+.1f}"


def _toml(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return json.dumps(value)
    return repr(value)
