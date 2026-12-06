"""The long alignment test: whether the two-mic setup stays aligned throughout a
long recording, or the rig moves to the XLR mic (D-19, Q-14, A-07, P-34).

The agreed setup times the UMIK-1 from the condenser on the playback clock
(D-19). Stage 2's exit test asks whether, once the UMIK-1 is put on the playback
grid, alignment holds at the start, throughout and at the end of a long take
(A-07). If it does not, the measurement mic becomes an XLR mic through the
interface, on the playback clock itself.

`check_long_alignment` runs that test on long takes named by their IDs in the
take manifest. For each take it locates the markers on both mics
(`sweep_markers.locate_sweep_markers`), fits the UMIK-1's clock on the markers
not held out (`playback_clock.fit_playback_clock`), puts both mics on the
playback grid (`playback_grid`), measures the fixed relative path reference on
the fit markers and rechecks every held-out marker by band against the timing
tolerances set before measuring (`alignment_markers.check_alignment_markers`).
The held-out markers are chosen before the take: by default every other marker
from the second, never the first or the last, which the UMIK-1's grid needs to
reach the take's ends (`default_held_out`).

Each take's span is split into three parts. The start is the first stretch of
the clock map, between its first two fit markers; the end is its last; the
interior is every stretch between. A part is covered when the fit markers reach
it and a held-out marker in each of its stretches gives a usable residual in
every band. The interior needs a stretch of its own, so a take needs at least
three, four fit markers, for every part to have evidence.

The verdict:

- `USE_XLR`: a usable residual is outside its band's tolerance on any take, a
  measured failure. The rig takes the XLR mic (D-19).
- `INCONCLUSIVE`: no failure, but a part of a take lacks evidence: a marker or
  band unusable (not found cleanly on a mic, outside the aligned samples, a
  phase that is not a timing shift), the fit markers not reaching the span's
  ends, a part with no stretch, or too few fit markers for a clock. Coverage or
  capture quality alone stands in the way, so another take is needed, not
  another mic.
- `PASS`: every part of every take covered and every residual within.

`LongAlignment.result()` is the JSON for `results/rig-alignment/result.json`
(`write_long_alignment`). It names the alignment mode the verdict points to,
for the `alignment.mode` entry in `rig/measured.toml`: `two-mic` on a pass,
`shared-clock` on a failure, none while inconclusive. That entry is written
only once the sitting has verified the route chosen; nothing here writes it.
Nothing here plays or records.
"""

import json
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from speaker_correction.alignment_markers import (
    MAX_SPREAD_DEG,
    OUTSIDE,
    AlignmentCheck,
    IntervalCoverage,
    check_alignment_markers,
    relative_path_reference,
)
from speaker_correction.audio_device import MEASUREMENT, TIMING
from speaker_correction.long_take import MarkerPlan
from speaker_correction.playback_clock import ClockFit, fit_playback_clock
from speaker_correction.playback_grid import prepare_playback_grid_take
from speaker_correction.recorded_takes import ALIGNMENT_MODE_KEY, SHARED_CLOCK, TWO_MIC
from speaker_correction.sweep_markers import FOUND, TakeMarkers, locate_sweep_markers
from speaker_correction.takes import DATA_FOLDER, MANIFEST_PATH
from speaker_correction.timing_tolerances import TimingTolerances

PASS = "pass"
USE_XLR = "use_xlr"
INCONCLUSIVE = "inconclusive"

START, INTERIOR, END = "start", "interior", "end"
PARTS = (START, INTERIOR, END)

RESULT_NAME = "rig-alignment"
RESULT_FOLDER = Path(__file__).resolve().parents[2] / "results" / RESULT_NAME
"""Where the result is written: `results/rig-alignment/result.json`."""

MODE_NOTE = (
    "The verdict points to this alignment mode. rig/measured.toml gains "
    "alignment.mode only once the sitting has verified the route chosen (D-19)."
)


@dataclass(frozen=True)
class PartCoverage:
    """One part of a take's span: the clock's stretches in it, and what lacks
    evidence there, in words (empty when covered)."""

    part: str
    intervals: tuple[IntervalCoverage, ...]
    missing: tuple[str, ...]

    @property
    def covered(self) -> bool:
        return not self.missing

    def row(self) -> dict[str, Any]:
        return {
            "covered": self.covered,
            "intervals": [
                {
                    "first": i.first,
                    "last": i.last,
                    "frames": list(i.frames),
                    "checks": list(i.checks),
                    "uncovered": list(i.uncovered),
                }
                for i in self.intervals
            ],
            "missing": list(self.missing),
        }


@dataclass(frozen=True, eq=False)
class TakeAlignment:
    """The long alignment test on one take. `clock` and `check` are None when
    too few fit markers were found for a clock; `reasons` then says so."""

    take_id: str
    verdict: str
    path_delay: float
    held_out: tuple[str, ...]
    fit_markers: tuple[str, ...]
    unused_fit_markers: dict[str, str]
    clock: ClockFit | None
    check: AlignmentCheck | None
    coverage: tuple[PartCoverage, ...]
    parts: dict[str, str]
    reasons: tuple[str, ...]

    def failing(self) -> list[dict[str, Any]]:
        """Each usable residual outside its band's tolerance."""
        if self.check is None:
            return []
        return [
            {
                "marker": marker.marker,
                "band": band.band,
                "part": self.parts[marker.marker],
                "residual_samples": band.residual,
                "tolerance_samples": band.tolerance,
            }
            for marker in self.check.markers
            for band in marker.bands
            if band.within is False
        ]

    def row(self) -> dict[str, Any]:
        check, clock = self.check, self.clock
        return {
            "take_id": self.take_id,
            "verdict": self.verdict,
            "marker_check": None if check is None else check.verdict,
            "path_delay_samples": self.path_delay,
            "held_out": list(self.held_out),
            "fit_markers": list(self.fit_markers),
            "unused_fit_markers": dict(self.unused_fit_markers),
            "span": None if check is None else list(check.span),
            "fit_span": None
            if clock is None or check is None
            else {
                "markers": [clock.fit_markers[0], clock.fit_markers[-1]],
                "frames": [clock.fit_frames[0], clock.fit_frames[-1]],
                "playback_positions": list(clock.span),
                "bracketed": check.bracketed,
                "rate_ppm": [i.rate_ppm for i in clock.intervals],
            },
            "reference_markers": None if check is None else list(check.reference.markers),
            "coverage": {c.part: c.row() for c in self.coverage},
            "markers": {}
            if check is None
            else {
                m.marker: {
                    "frame": m.frame,
                    "part": self.parts[m.marker],
                    "interval": None if m.interval is None else list(m.interval),
                    "unusable": m.unusable,
                    "bands": {
                        b.band: {
                            "residual_samples": b.residual,
                            "tolerance_samples": b.tolerance,
                            "within": b.within,
                            "spread_deg": b.spread_deg,
                            "level_db": b.level_db,
                            "bins_hz": None if b.bins_hz is None else list(b.bins_hz),
                            "unusable": b.unusable,
                        }
                        for b in m.bands
                    },
                }
                for m in check.markers
            },
            "failing": self.failing(),
            "unusable": []
            if check is None
            else [
                {"marker": marker, "band": band, "reason": reason}
                for marker, band, reason in check.unusable()
            ],
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True, eq=False)
class LongAlignment:
    """The long alignment test over takes `take_ids`, against `tolerances`."""

    take_ids: tuple[str, ...]
    tolerances: TimingTolerances
    takes: tuple[TakeAlignment, ...]
    verdict: str

    @property
    def proposed_mode(self) -> str | None:
        """The alignment mode the verdict points to; None while inconclusive."""
        return {PASS: TWO_MIC, USE_XLR: SHARED_CLOCK}.get(self.verdict)

    def result(self) -> dict[str, Any]:
        """The JSON object of `results/rig-alignment/result.json`."""
        failing = [{"take_id": t.take_id, **row} for t in self.takes for row in t.failing()]
        failed = {row["band"] for row in failing}
        worst: dict[str, float | None] = {}
        for band in self.tolerances.bands:
            values = [
                abs(b.residual)
                for t in self.takes
                if t.check is not None
                for m in t.check.markers
                for b in m.bands
                if b.band == band.name and b.residual is not None
            ]
            worst[band.name] = max(values) if values else None
        return {
            "name": RESULT_NAME,
            "metrics": {
                "verdict": self.verdict,
                "failed_bands": [b.name for b in self.tolerances.bands if b.name in failed],
                "worst_residual_samples": worst,
            },
            "verdict": self.verdict,
            "take_ids": list(self.take_ids),
            "bands": self.tolerances.rows(),
            "tolerance_sample_rate": self.tolerances.sample_rate,
            "failing": failing,
            "reasons": [f"{t.take_id}: {reason}" for t in self.takes for reason in t.reasons],
            "alignment_mode": {
                "key": ALIGNMENT_MODE_KEY,
                "proposed": self.proposed_mode,
                "note": MODE_NOTE,
            },
            "takes": [t.row() for t in self.takes],
        }


def default_held_out(plan: MarkerPlan) -> tuple[str, ...]:
    """The markers held out of the clock fit, chosen before the take: every other
    marker from the second, never the first or the last."""
    return tuple(plan.ids[1:-1:2])


def check_long_alignment(
    take_ids: Sequence[str],
    tolerances: TimingTolerances,
    *,
    path_delay: float | Mapping[str, float],
    held_out: Collection[str] | None = None,
    max_spread_deg: float = MAX_SPREAD_DEG,
    manifest: Path = MANIFEST_PATH,
    data_folder: Path = DATA_FOLDER,
) -> LongAlignment:
    """The long alignment test on the long takes `take_ids` of the two-mic setup.

    `tolerances` are the bands' timing limits set before measuring.
    `path_delay` is the fixed relative path delay in samples (the UMIK-1's path
    less the condenser's, from a separate reference under the same geometry),
    one for every take or a mapping by take ID. `held_out` names the markers
    rechecked, the same IDs for every take (by default `default_held_out`).

    ValueError for no take, a take named twice, no path delay for a take, a
    held-out ID not in a take's plan, and the errors of the steps it runs (a
    take without markers, a UMIK-1 on the playback clock, ...)."""
    ids = tuple(take_ids)
    if not ids:
        raise ValueError("the long alignment test needs at least one take")
    if len(set(ids)) != len(ids):
        raise ValueError(f"a take is named more than once: {list(ids)}")
    delays = {}
    for take_id in ids:
        if isinstance(path_delay, Mapping):
            if take_id not in path_delay:
                raise ValueError(f"no path delay for take {take_id!r}")
            delays[take_id] = float(path_delay[take_id])
        else:
            delays[take_id] = float(path_delay)
    takes = tuple(
        _check_take(
            take_id,
            tolerances,
            delays[take_id],
            held_out,
            max_spread_deg,
            manifest,
            data_folder,
        )
        for take_id in ids
    )
    verdicts = {t.verdict for t in takes}
    verdict = USE_XLR if USE_XLR in verdicts else INCONCLUSIVE if INCONCLUSIVE in verdicts else PASS
    return LongAlignment(ids, tolerances, takes, verdict)


def write_long_alignment(result: LongAlignment, folder: Path = RESULT_FOLDER) -> Path:
    """Write `result.json` into `folder`; return its path."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "result.json"
    path.write_text(json.dumps(result.result(), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return path


def _check_take(
    take_id, tolerances, path_delay, held_out, max_spread_deg, manifest, data_folder
) -> TakeAlignment:
    markers = locate_sweep_markers(take_id, manifest=manifest, data_folder=data_folder)
    plan = markers.plan
    held = default_held_out(plan) if held_out is None else tuple(held_out)
    unknown = sorted(set(held) - set(plan.ids))
    if unknown:
        raise ValueError(
            f"take {take_id!r}: held-out markers not in the plan: {', '.join(unknown)}"
        )
    held = tuple(marker for marker in plan.ids if marker in held)
    usable, unused = _fit_markers(markers, held)
    if len(usable) < 2:
        return _unchecked(
            take_id,
            path_delay,
            held,
            usable,
            unused,
            None,
            f"{len(usable)} usable fit marker(s), the clock needs two"
            + "".join(f"; {name}: {why}" for name, why in unused.items()),
        )

    clock = fit_playback_clock(markers, path_delay=path_delay, held_out=held)
    measurement = prepare_playback_grid_take(
        take_id, clock=clock, manifest=manifest, data_folder=data_folder
    )
    timing = prepare_playback_grid_take(
        take_id, role=TIMING, manifest=manifest, data_folder=data_folder
    )
    try:
        reference = relative_path_reference(markers, measurement, timing)
    except ValueError as error:
        # Only the fit markers at the ends, whose blocks the UMIK-1's aligned
        # samples do not hold whole: no fixed relative path to check against.
        return _unchecked(
            take_id,
            path_delay,
            held,
            clock.fit_markers,
            unused,
            clock,
            f"no fixed relative path reference: {error}",
        )
    check = check_alignment_markers(
        markers, measurement, timing, reference, tolerances, max_spread_deg=max_spread_deg
    )
    coverage, parts = _coverage(check, clock)
    reasons = [
        f"{marker} ({parts[marker]}) is {value:+.4f} samples off in band {band}, outside "
        f"its {tolerances.band(band).tolerance_samples:.4f}"
        for marker, band, value in (
            (m.marker, b.band, b.residual)
            for m in check.markers
            for b in m.bands
            if b.within is False
        )
    ]
    reasons += [f"{c.part}: {missing}" for c in coverage for missing in c.missing]
    if check.verdict == OUTSIDE:
        verdict = USE_XLR
    elif any(not c.covered for c in coverage):
        verdict = INCONCLUSIVE
    else:
        verdict = PASS
    return TakeAlignment(
        take_id=take_id,
        verdict=verdict,
        path_delay=path_delay,
        held_out=held,
        fit_markers=clock.fit_markers,
        unused_fit_markers=unused,
        clock=clock,
        check=check,
        coverage=coverage,
        parts=parts,
        reasons=tuple(reasons),
    )


def _unchecked(take_id, path_delay, held, fit_markers, unused, clock, reason) -> TakeAlignment:
    """A take the markers could not be rechecked on: inconclusive, for the reason given."""
    return TakeAlignment(
        take_id=take_id,
        verdict=INCONCLUSIVE,
        path_delay=path_delay,
        held_out=held,
        fit_markers=tuple(fit_markers),
        unused_fit_markers=unused,
        clock=clock,
        check=None,
        coverage=tuple(PartCoverage(part, (), ("no marker check",)) for part in PARTS),
        parts={},
        reasons=(reason,),
    )


def _fit_markers(markers: TakeMarkers, held: tuple[str, ...]):
    """The fit markers found cleanly on both mics, and each other marker of the
    plan's fit with why it was left out (held-out markers aside)."""
    plan = markers.plan
    mics = (markers.mic(MEASUREMENT), markers.mic(TIMING))
    usable, unused = [], {}
    for k, marker in enumerate(plan.ids):
        if marker in held or marker not in plan.fit:
            continue
        problem = next(
            (
                f"not found on the {mic.role} mic ({mic.matches[k].status})"
                for mic in mics
                if mic.matches[k].status != FOUND
            ),
            None,
        )
        if problem is None:
            usable.append(marker)
        else:
            unused[marker] = problem
    return tuple(usable), unused


def _coverage(check: AlignmentCheck, clock: ClockFit):
    """The start, interior and end of the span, and each held-out marker's part."""
    start, end = check.span
    intervals = check.coverage
    first_fit, last_fit = clock.fit_frames[0], clock.fit_frames[-1]
    reaches_start, reaches_end = first_fit <= start, last_fit >= end
    head = intervals[:1] if reaches_start else ()
    tail = intervals[-1:] if reaches_end and len(intervals) > len(head) else ()
    middle = intervals[len(head) : len(intervals) - len(tail)]

    def gaps(chosen) -> list[str]:
        return [
            f"{i.first} to {i.last}: no usable held-out marker in " + ", ".join(i.uncovered)
            for i in chosen
            if i.uncovered
        ]

    start_missing = gaps(head)
    if not reaches_start:
        start_missing.insert(
            0, f"the fit markers start at {clock.fit_markers[0]}, after the span's start"
        )
    end_missing = gaps(tail)
    if not reaches_end:
        end_missing.insert(
            0, f"the fit markers end at {clock.fit_markers[-1]}, before the span's end"
        )
    elif not tail:
        end_missing.insert(0, "the clock map has no stretch of the end's own")
    interior_missing = gaps(middle)
    if not middle:
        interior_missing.insert(
            0, "no stretch of the clock map lies between the start's and the end's"
        )
    coverage = (
        PartCoverage(START, tuple(head), tuple(start_missing)),
        PartCoverage(INTERIOR, tuple(middle), tuple(interior_missing)),
        PartCoverage(END, tuple(tail), tuple(end_missing)),
    )

    def part(marker) -> str:
        interval = marker.interval
        if interval is None:
            return START if marker.frame < first_fit else END
        if head and interval == (head[0].first, head[0].last):
            return START
        if tail and interval == (tail[0].first, tail[0].last):
            return END
        return INTERIOR

    return coverage, {m.marker: part(m) for m in check.markers}
