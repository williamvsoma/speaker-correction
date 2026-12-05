"""The alignment rechecked on withheld sweep markers, by band, throughout a long take
(D-19, P-11, P-17, P-34, A-07).

The UMIK-1 is put on the playback grid by a map fitted to some of a long take's
fixed sweep markers (`playback_clock`, `playback_grid`). The markers held out of
that fit are independent evidence: each plays the same sweep on the same speakers,
heard by both mics, so on the playback grid each mic's recording of it should
relate to the other's exactly as it does at every other marker. What it does not
is timing error left after resampling.

`check_alignment_markers` compares like marker paths between the mics. For each
withheld marker in the span it takes the same stretch of the playback grid, the
marker's block, from the aligned UMIK-1 and from the condenser on the playback
clock, and divides the UMIK-1's spectrum by the condenser's. That relative
response holds the two mics' different responses, the different mixture of the
room each hears and the fixed distance between their capsules. All of those are
the same at every marker, so it is divided by the fixed relative path reference
(`RelativePath`): the same relative response measured once, here from the fit
markers on the grid (`relative_path_reference`), with the fixed relative path
delay the clock was fitted with. The same reference serves every check window.
What is left is a delay. In each band it is read from the phase, as the straight
line through zero frequency that fits it best (weighted by the energy both mics
heard), and it is the signed residual in samples at the take's rate: positive
when the UMIK-1 lands later on the grid than the reference says.

A clock error is one delay in every band, and it leaves the level alone. The
fixed distance between the capsules is in the reference, so it is no residual. A
change in the room's mixture between the reference and the check does not look
like a delay: the phase strays from the line (its weighted spread,
`BandResidual.spread_deg`), the level changes (`level_db`), and the bands
disagree. A band whose phase spreads more than `max_spread_deg` is not a timing
shift and is reported unusable rather than as a residual. A change in the
capsules' distance is a pure delay, and is read as one.

Each residual is compared with the band's timing tolerance, set before measuring
(`timing_tolerances`, #141), and never changes it. A marker is unusable when it
was not found cleanly on both mics or its block lies outside either mic's
samples on the grid; a band, when it lies outside the marker's sweep or its phase
spreads too far. Coverage is judged per fit interval: the stretch of the map
between two consecutive fit markers is checked in a band when a withheld marker
inside it gives a usable residual there. The check is complete when the fit
markers bracket the span and every interval of the span is covered in every band,
so the start, the stretch throughout and the end each have evidence.
"""

from collections.abc import Collection
from dataclasses import dataclass, replace

import numpy as np

from speaker_correction.playback_clock import HELD_OUT
from speaker_correction.playback_grid import PlaybackGridTake
from speaker_correction.sweep_markers import FOUND, TakeMarkers
from speaker_correction.sweep_stimulus import sweep_from_reference
from speaker_correction.timing_tolerances import TimingTolerances

WITHIN = "within"
"""Every usable residual is within its band's tolerance, and the check is complete."""
OUTSIDE = "outside"
"""At least one usable residual is outside its band's tolerance."""
INCOMPLETE = "incomplete"
"""Every usable residual is within tolerance, but some of the span has no evidence."""

MAX_SPREAD_DEG = 10.0
"""A band whose phase strays from its fitted delay by more than this (weighted
root mean square) is not a timing shift. A clock error leaves the phase on its
line to a fraction of a degree where both mics hear the marker well; a changed
mixture of reflections bends it by tens of degrees."""


@dataclass(frozen=True, eq=False)
class RelativePath:
    """The fixed relative path: the UMIK-1's response over the condenser's to the
    same marker, on the playback grid, under the take's geometry.

    `path_delay` is the fixed relative path delay in samples, the one the clock was
    fitted with. `shape` is the rest, the relative response with that delay taken
    out, at `frequencies` (Hz, the bins of one marker block). `markers` names the
    markers of take `take_id` it was measured from."""

    take_id: str
    sample_rate: int
    path_delay: float
    markers: tuple[str, ...]
    frequencies: np.ndarray
    shape: np.ndarray

    def response(self) -> np.ndarray:
        """The whole relative response, the path delay included."""
        turns = np.exp(-2j * np.pi * self.frequencies * self.path_delay / self.sample_rate)
        return self.shape * turns


@dataclass(frozen=True)
class BandResidual:
    """One band of one withheld marker. `residual` is the signed timing error in
    samples (positive: the UMIK-1 is late), `within` whether it is inside
    `tolerance` (samples); both None when `unusable` gives the reason. `bins_hz`
    is the part of the band the residual was read from, `spread_deg` the phase's
    weighted spread about the fitted delay and `level_db` the level of the
    relative response against the reference's."""

    band: str
    tolerance: float
    residual: float | None
    within: bool | None
    spread_deg: float | None
    level_db: float | None
    bins_hz: tuple[float, float] | None
    unusable: str | None


@dataclass(frozen=True)
class MarkerResidual:
    """One withheld marker rechecked: `frame` is where its sweep starts in the
    drive, `window` the grid positions compared (half-open), `interval` the two fit
    markers either side of it (None outside the fit span). `unusable` gives the
    reason the whole marker could not be used, else each band is in `bands`."""

    marker: str
    frame: int
    window: tuple[int, int]
    interval: tuple[str, str] | None
    bands: tuple[BandResidual, ...]
    unusable: str | None

    def band(self, name: str) -> BandResidual:
        for band in self.bands:
            if band.band == name:
                return band
        raise KeyError(f"{self.marker} has no band named {name!r}")


@dataclass(frozen=True)
class IntervalCoverage:
    """One fit interval of the span: the withheld markers inside it and the bands
    none of them gives a usable residual in."""

    first: str
    last: str
    frames: tuple[int, int]
    checks: tuple[str, ...]
    uncovered: tuple[str, ...]

    @property
    def covered(self) -> bool:
        return not self.uncovered


@dataclass(frozen=True, eq=False)
class AlignmentCheck:
    """The withheld markers of take `take_id` in `span` (drive frames) rechecked
    against `reference` and `tolerances`."""

    take_id: str
    span: tuple[int, int]
    reference: RelativePath
    tolerances: TimingTolerances
    markers: tuple[MarkerResidual, ...]
    coverage: tuple[IntervalCoverage, ...]
    bracketed: bool

    def residuals(self) -> dict[str, dict[str, float]]:
        """The usable residuals, in samples, by marker and band."""
        out: dict[str, dict[str, float]] = {}
        for marker in self.markers:
            values = {b.band: b.residual for b in marker.bands if b.residual is not None}
            if values:
                out[marker.marker] = values
        return out

    def outside(self) -> tuple[tuple[str, str], ...]:
        """(marker, band) of each usable residual outside its tolerance."""
        return tuple(
            (marker.marker, band.band)
            for marker in self.markers
            for band in marker.bands
            if band.within is False
        )

    def unusable(self) -> tuple[tuple[str, str | None, str], ...]:
        """(marker, band, reason) of each marker (band None) or band not used."""
        out: list[tuple[str, str | None, str]] = []
        for marker in self.markers:
            if marker.unusable is not None:
                out.append((marker.marker, None, marker.unusable))
            out += [(marker.marker, b.band, b.unusable) for b in marker.bands if b.unusable]
        return tuple(out)

    def gaps(self) -> tuple[str, ...]:
        """What the span lacks evidence for, in words; empty when complete."""
        out = []
        if not self.bracketed:
            out.append(f"the fit markers do not bracket the span {self.span}")
        if not self.coverage and self.bracketed:
            out.append("no fit interval lies in the span")
        for interval in self.coverage:
            if interval.uncovered:
                out.append(
                    f"{interval.first} to {interval.last}: no usable withheld marker in "
                    + ", ".join(interval.uncovered)
                )
        return tuple(out)

    @property
    def complete(self) -> bool:
        return not self.gaps()

    @property
    def verdict(self) -> str:
        if self.outside():
            return OUTSIDE
        return WITHIN if self.complete else INCOMPLETE


def relative_path_reference(
    markers: TakeMarkers,
    measurement: PlaybackGridTake,
    timing: PlaybackGridTake,
    *,
    ids: Collection[str] | None = None,
) -> RelativePath:
    """The fixed relative path measured on the markers `ids` (by default the clock's
    fit markers whose blocks both mics have on the grid: the UMIK-1's grid samples
    end at the first and last fit markers' arrivals, so not those two) of an
    aligned take: the UMIK-1's spectrum over the condenser's
    over each marker's block on the playback grid, averaged over the markers, with
    the clock's path delay taken out.

    ValueError for inputs that do not belong together (`check_alignment_markers`),
    or a marker not found on both mics or outside either's samples."""
    clock = _check_inputs(markers, measurement, timing)
    plan = markers.plan
    if ids is None:
        names = tuple(
            name
            for name in clock.fit_markers
            if _marker_problem(markers, name) is None
            and _inside(measurement, timing, _window(plan, plan.ids.index(name)))
        )
    else:
        names = tuple(ids)
    if not names:
        raise ValueError("the reference needs at least one marker heard whole on both mics")
    cross = power = None
    for name in names:
        if name not in plan.ids:
            raise ValueError(f"take {markers.take_id!r} has no marker {name!r}")
        problem = _marker_problem(markers, name)
        if problem is not None:
            raise ValueError(f"{name} cannot be a reference: {problem}")
        window = _window(plan, plan.ids.index(name))
        spectra = _spectra(measurement, timing, window)
        if spectra is None:
            raise ValueError(f"{name} cannot be a reference: its block is outside the samples")
        u, t = spectra
        cross = u * np.conj(t) if cross is None else cross + u * np.conj(t)
        power = np.abs(t) ** 2 if power is None else power + np.abs(t) ** 2
    frequencies = _frequencies(plan)
    with np.errstate(divide="ignore", invalid="ignore"):
        relative = np.where(power > 0, cross / power, 0.0)
    shape = relative * np.exp(2j * np.pi * frequencies * clock.path_delay / plan.sample_rate)
    frequencies.flags.writeable = False
    shape.flags.writeable = False
    return RelativePath(
        take_id=markers.take_id,
        sample_rate=plan.sample_rate,
        path_delay=clock.path_delay,
        markers=names,
        frequencies=frequencies,
        shape=shape,
    )


def check_alignment_markers(
    markers: TakeMarkers,
    measurement: PlaybackGridTake,
    timing: PlaybackGridTake,
    reference: RelativePath,
    tolerances: TimingTolerances,
    *,
    span: tuple[int, int] | None = None,
    max_spread_deg: float = MAX_SPREAD_DEG,
) -> AlignmentCheck:
    """Recheck the alignment on every marker withheld from the clock fit whose
    sweep starts in `span` (drive frames; by default the clock's analysis span).

    `markers` are the take's located markers, `measurement` the UMIK-1 on the
    playback grid (resampled by its clock map) and `timing` the condenser on the
    playback clock. `reference` is the fixed relative path, used unchanged for
    every marker, and `tolerances` the bands' limits set before measuring.

    ValueError when the inputs are not of one take at one rate, the UMIK-1 is not
    aligned by a clock map or the condenser is, the reference's path delay is not
    the clock's or its frequencies are not a marker block's, or the span is
    empty."""
    clock = _check_inputs(markers, measurement, timing)
    plan = markers.plan
    rate = plan.sample_rate
    if tolerances.sample_rate != rate:
        raise ValueError(f"the tolerances are at {tolerances.sample_rate} Hz, the take at {rate}")
    if reference.sample_rate != rate or reference.path_delay != clock.path_delay:
        raise ValueError(
            f"the reference's path delay ({reference.path_delay} samples at "
            f"{reference.sample_rate} Hz) is not the clock's ({clock.path_delay} at {rate})"
        )
    frequencies = _frequencies(plan)
    if reference.frequencies.shape != frequencies.shape or not np.allclose(
        reference.frequencies, frequencies
    ):
        raise ValueError("the reference's frequencies are not those of this take's marker block")
    if not max_spread_deg > 0:
        raise ValueError(f"the largest phase spread must be above 0 degrees, not {max_spread_deg}")
    if span is None:
        span = clock.analysis_frames
    start, end = (int(v) for v in span)
    if not start < end:
        raise ValueError(f"the span {span} is empty")

    sweep, _ = sweep_from_reference(plan.reference)
    response = reference.response()
    fit_frames = dict(zip(clock.fit_markers, clock.fit_frames, strict=True))
    pairs = list(zip(clock.fit_markers, clock.fit_markers[1:], strict=False))
    checks = [
        k
        for k, name in enumerate(plan.ids)
        if clock.unused.get(name) == HELD_OUT and start <= plan.frames[k] <= end
    ]

    results = []
    for k in checks:
        name, frame = plan.ids[k], plan.frames[k]
        interval = next(((a, b) for a, b in pairs if fit_frames[a] < frame < fit_frames[b]), None)
        window = _window(plan, k)
        problem = _marker_problem(markers, name)
        spectra = None
        if problem is None:
            spectra = _spectra(measurement, timing, window)
            if spectra is None:
                problem = "its block lies outside the aligned samples"
        if problem is not None:
            results.append(MarkerResidual(name, frame, window, interval, (), problem))
            continue
        u, t = spectra
        bands = tuple(
            _band(
                band,
                u,
                t,
                response,
                frequencies,
                (sweep.start_hz, sweep.stop_hz),
                rate,
                max_spread_deg,
            )
            for band in tolerances.bands
        )
        results.append(MarkerResidual(name, frame, window, interval, bands, None))

    coverage = []
    for a, b in pairs:
        first, last = fit_frames[a], fit_frames[b]
        if not (first < end and last > start):
            continue
        inside = [r for r in results if r.interval == (a, b)]
        uncovered = tuple(
            band.name
            for band in tolerances.bands
            if not any(r.bands and r.band(band.name).residual is not None for r in inside)
        )
        coverage.append(
            IntervalCoverage(a, b, (first, last), tuple(r.marker for r in inside), uncovered)
        )
    return AlignmentCheck(
        take_id=markers.take_id,
        span=(start, end),
        reference=reference,
        tolerances=tolerances,
        markers=tuple(results),
        coverage=tuple(coverage),
        bracketed=clock.fit_frames[0] <= start and clock.fit_frames[-1] >= end,
    )


def _check_inputs(markers: TakeMarkers, measurement: PlaybackGridTake, timing: PlaybackGridTake):
    clock = measurement.clock
    if clock is None:
        raise ValueError(
            f"the {measurement.role} input is not aligned by a clock map: it is not the UMIK-1 "
            "on the playback grid"
        )
    if timing.clock is not None:
        raise ValueError(f"the {timing.role} input is resampled: it must be on the playback clock")
    ids = {markers.take_id, measurement.take_id, timing.take_id, clock.take_id}
    if len(ids) != 1:
        raise ValueError(f"the markers, inputs and clock are of different takes: {sorted(ids)}")
    rates = {markers.plan.sample_rate, measurement.sample_rate, timing.sample_rate}
    if len(rates) != 1:
        raise ValueError(f"the markers and inputs are at different rates: {sorted(rates)}")
    return clock


def _marker_problem(markers: TakeMarkers, name: str) -> str | None:
    for item in markers.mics:
        match = next(m for m in item.matches if m.marker == name)
        if match.status != FOUND:
            return f"{match.status} on the {item.role} mic"
    return None


def _window(plan, k: int) -> tuple[int, int]:
    """The grid positions a marker is compared over: from half its block's lead
    before the sweep to the end of the block's tail."""
    _, options = sweep_from_reference(plan.reference)
    lead = round(options["lead_s"] * plan.sample_rate)
    tail = round(options["tail_s"] * plan.sample_rate)
    frame = plan.frames[k]
    return frame - lead // 2, frame + plan.sweep_frames + tail


def _frequencies(plan) -> np.ndarray:
    start, stop = _window(plan, 0)
    return np.fft.rfftfreq(stop - start, 1 / plan.sample_rate)


def _spectra(measurement: PlaybackGridTake, timing: PlaybackGridTake, window):
    if not _inside(measurement, timing, window):
        return None
    start, stop = window
    return (
        np.fft.rfft(measurement.segment(start, stop)),
        np.fft.rfft(timing.segment(start, stop)),
    )


def _inside(measurement: PlaybackGridTake, timing: PlaybackGridTake, window) -> bool:
    start, stop = window
    return all(take.valid[0] <= start <= stop <= take.valid[1] for take in (measurement, timing))


def _band(band, u, t, response, frequencies, sweep_hz, rate, max_spread_deg) -> BandResidual:
    low, high = max(band.low_hz, sweep_hz[0]), min(band.high_hz, sweep_hz[1])
    unusable = BandResidual(band.name, band.tolerance_samples, None, None, None, None, None, "")
    if not low < high:
        return replace(
            unusable, unusable=f"outside the marker's sweep ({sweep_hz[0]} to {sweep_hz[1]} Hz)"
        )
    bins = (frequencies >= low) & (frequencies <= high)
    expected = t[bins] * response[bins]
    cross = u[bins] * np.conj(expected)
    weight = np.abs(cross)
    if not weight.sum() > 0:
        return replace(unusable, unusable="nothing heard in the band")
    omega = 2 * np.pi * frequencies[bins] / rate
    coarse = _coarse_delay(cross, frequencies[bins], rate)
    phase = np.angle(cross * np.exp(1j * omega * coarse))
    fine = -np.sum(weight * omega * phase) / np.sum(weight * omega**2)
    delay = coarse + fine
    deviation = np.angle(cross * np.exp(1j * omega * delay))
    spread = float(np.degrees(np.sqrt(np.sum(weight * deviation**2) / np.sum(weight))))
    level = float(10 * np.log10(np.sum(np.abs(u[bins]) ** 2) / np.sum(np.abs(expected) ** 2)))
    edges = (float(frequencies[bins][0]), float(frequencies[bins][-1]))
    if spread > max_spread_deg:
        return replace(
            unusable,
            spread_deg=spread,
            level_db=level,
            bins_hz=edges,
            unusable=f"its phase spreads {spread:.1f} degrees about a delay: not a timing shift",
        )
    return BandResidual(
        band=band.name,
        tolerance=band.tolerance_samples,
        residual=float(delay),
        within=bool(abs(delay) <= band.tolerance_samples),
        spread_deg=spread,
        level_db=level,
        bins_hz=edges,
        unusable=None,
    )


def _coarse_delay(cross, frequencies, rate) -> float:
    """The whole-sample lag at which the band's cross-spectrum adds up most in phase,
    so the fine fit's phase does not wrap."""
    lags = np.arange(-64, 65)
    turns = np.exp(2j * np.pi * np.outer(lags, frequencies) / rate)
    return float(lags[np.argmax((turns * cross[None, :]).real.sum(axis=1))])
