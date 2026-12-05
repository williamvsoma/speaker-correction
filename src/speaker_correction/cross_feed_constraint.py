"""The linear filters kept within the cross-feed cap (D-14, D-18, D-25, P-19).

For each input the opposite speaker's linear response is held under the cap
against the direct one, one frequency at a time (cross-feed-cap.md, Enforce
during training):

    |Hcross(f)| <= C(f) |Hdirect(f)| + tolerance

for the left input `left_to_right` against `left_to_left`, for the right
input `right_to_left` against `right_to_right`. `C(f)` is a
`cross_feed_cap.CrossFeedCap`: infinity where exempt, 0 where no cross path
is built. `tolerance` is the leakage floor, a linear gain from the input to
the opposite drive (1 passes the input straight through): no finite filter
is exactly silent over a band, so a cross path "not built" above the upper
limit means one at most `20 log10(tolerance)` dB, −80 dB to start. Where the
direct path has a zero, and throughout a direct path that is all zeros, the
cross path must sit under the same floor outside an exempt band. The floor
is absolute, not relative to the direct path, so a direct path that boosts
one band a lot does not loosen the cap in another.

Two pieces, both shared by the least-squares fit and any later training
(the joint system starts from a `fit_linear` and trains a copy, P-05):

- The capped representation (`capped_cross_paths`): a cross path of `taps`
  taps is `basis @ values`, the first Slepian sequences (discrete prolate
  spheroidal sequences) of half-bandwidth the cap's upper limit. Only the
  values are trainable, so no trainable cross path exists above the upper
  limit (D-25), and there are about `2 taps upper / sample_rate` of them in
  place of `taps`. The sequences are orthonormal, so for any values the
  response at and above the upper limit is at most `reconstruction_tolerance`
  times the path's largest gain (an amplitude ratio): the sequences are kept
  while their combined leakage, read on the fit grid (16 points per tap) and
  16 times finer over the 8 bins just above the upper limit, where it peaks,
  stays within `tolerance`. Whatever the values, training cannot move a cross
  path's response above the upper limit past that ratio of its peak. A cap
  that builds cross paths at every frequency (`none`) leaves all taps free.
- The projection (`constrain_cross_feed`): clip each offending complex gain
  of the cross path to 0.9 of its bound on the fit grid, project back onto
  real finite filters in the capped representation (which also keeps the
  filter's length), and repeat until the fit grid is within the bounds; then
  scale the cross path down, if needed, by the one factor that brings every
  frequency within its bound, read off the check grid (64 points per tap) as
  below. The scaling always succeeds, at worst to no cross path, so the
  filters returned meet the bound at every frequency, not only on a grid.
  The direct paths are not changed.

Between grid points a finite filter's response can still rise over its
bound, most where the direct path dips steeply to a zero. So the last scaling
proves the bound over the whole half grid step either side of each check-grid
point (`_gain_range`): by Taylor's theorem, with the first derivatives of each
response read on the grid and the third bounded from the taps, it takes the
most the cross gain can reach there and the least the direct gain can fall
to, and holds the one under the smallest cap ratio of the point and its two
neighbours times the other, plus `CLIP_MARGIN` of the floor. Above the bass
edge the cap ratio never rises with frequency and below it is constant, so
that smallest ratio is at most the ratio anywhere in the half steps. The
cross path's highest gain scales with it, so one factor solves it.
`cross_feed_excess` is the check, the largest excess of either cross path
over its bound on a grid of any density, so a reader can look past the check
grid.
"""

import functools
import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy
import scipy.fft
import scipy.ndimage
import scipy.signal

from speaker_correction.cross_feed_cap import CrossFeedCap

if TYPE_CHECKING:
    from speaker_correction.simulation import LinearFilters

CROSS_FEED_TOLERANCE = 1e-4
"""The starting leakage floor, −80 dB, and the capped representation's
reconstruction tolerance: at a direct gain of 1 it loosens the strict cap
(−33 dB, P-19) by under 0.04 dB."""

FIT_GRID = 16
"""The fit grid, in points per tap: the projection clips on it and the capped
representation is chosen on it."""

CHECK_GRID = 64
"""The check grid, denser than the fit grid: the projection's last scaling and
the fit's check of the filters it returns read it."""

EDGE_BINS = 8
"""How many bins (sample rate / taps) above the upper limit the capped
representation reads its leakage on a finer grid."""

EDGE_GRID = 16
"""How much finer than the fit grid that reading is."""

CLIP_MARGIN = 0.9
"""The projection clips to this fraction of each bound, so the filters it
refits from the fit grid also fall within between its points; its last
scaling holds the cross path's highest possible gain under this fraction of
the leakage floor where the direct path may reach a zero, leaving room for
rounding."""

TAYLOR_ORDER = 3
"""The order of the remainder in the bound on a gain between check-grid
points (`_gain_range`): the derivatives below it are read on the grid."""

PROJECTION_ROUNDS = 50
"""The most clip-and-refit rounds before the dense grid's scaling decides."""

INPUTS = (("left_to_left", "left_to_right"), ("right_to_right", "right_to_left"))
"""Each input's direct path and cross path, the left input's first."""


def check_cross_feed_tolerance(tolerance: float) -> float:
    tolerance = float(tolerance)
    if not (math.isfinite(tolerance) and 0.0 < tolerance < 1.0):
        raise ValueError(f"the cross-feed tolerance must be above 0 and under 1, not {tolerance}")
    return tolerance


def _grid(taps: int, factor: int) -> int:
    return scipy.fft.next_fast_len(factor * taps, real=True)


@dataclass(frozen=True)
class CappedCrossPaths:
    """The capped representation of a cross path of `taps` taps at `sample_rate`."""

    cap: CrossFeedCap
    taps: int
    sample_rate: int
    basis: numpy.ndarray | None
    """(taps, values), orthonormal columns; None leaves every tap free."""
    reconstruction_tolerance: float
    """At and above the upper limit, the response of any cross path in this
    representation is at most this times its largest gain (amplitude ratio)."""

    @property
    def values(self) -> int:
        """How many trainable values a cross path has."""
        return self.taps if self.basis is None else self.basis.shape[1]

    def project(self, taps: numpy.ndarray) -> numpy.ndarray:
        """The nearest cross path in the representation (least squares)."""
        if self.basis is None:
            return numpy.array(taps, dtype=numpy.float64)
        return self.basis @ (self.basis.T @ taps)

    def leakage(self, taps: numpy.ndarray, grid: int = CHECK_GRID) -> float:
        """The cross path's largest gain at and above the upper limit over its
        largest gain anywhere, on a grid `grid` times its taps (0 for silence)."""
        response = numpy.abs(scipy.fft.rfft(taps, _grid(self.taps, grid)))
        frequencies = scipy.fft.rfftfreq(_grid(self.taps, grid), 1 / self.sample_rate)
        peak = response.max()
        above = frequencies >= self.cap.limits.upper_limit_hz
        if peak == 0 or not above.any():
            return 0.0
        return float(response[above].max() / peak)


def capped_cross_paths(
    cap: CrossFeedCap,
    taps: int,
    sample_rate_hz: int,
    tolerance: float = CROSS_FEED_TOLERANCE,
) -> CappedCrossPaths:
    """The capped representation of a cross path for `cap` (module docstring)."""
    if not (isinstance(taps, int | numpy.integer) and taps > 0):
        raise ValueError(f"a cross path needs a whole number of taps above 0, not {taps}")
    if not (isinstance(sample_rate_hz, int | numpy.integer) and sample_rate_hz > 0):
        raise ValueError(
            f"the sample rate must be a positive whole number of Hz, not {sample_rate_hz}"
        )
    tolerance = check_cross_feed_tolerance(tolerance)
    return _capped_cross_paths(cap, int(taps), int(sample_rate_hz), tolerance)


@functools.lru_cache(maxsize=16)
def _capped_cross_paths(
    cap: CrossFeedCap, taps: int, sample_rate: int, tolerance: float
) -> CappedCrossPaths:
    upper = cap.limits.upper_limit_hz
    nyquist = sample_rate / 2
    if cap.cross_path_built(numpy.array([nyquist]))[0] or upper >= nyquist:
        return CappedCrossPaths(cap, taps, sample_rate, None, 0.0)
    half_bandwidth = taps * upper / sample_rate
    most = min(taps, math.ceil(2 * half_bandwidth) + 1)
    sequences = numpy.atleast_2d(
        scipy.signal.windows.dpss(taps, half_bandwidth, Kmax=most, sym=True, norm=2)
    )
    size = _grid(taps, FIT_GRID)
    above = scipy.fft.rfftfreq(size, 1 / sample_rate) >= upper
    # The leakage peaks just above the upper limit and changes fastest there:
    # read the first EDGE_BINS bins above it (a bin is sample_rate / taps)
    # EDGE_GRID times as densely as the fit grid.
    edge = (upper, min(upper + EDGE_BINS * sample_rate / taps, nyquist))
    edge_points = EDGE_BINS * FIT_GRID * EDGE_GRID

    def leakage_squared(sequence: numpy.ndarray) -> numpy.ndarray:
        coarse = scipy.fft.rfft(sequence, size)[above]
        fine = scipy.signal.zoom_fft(sequence, edge, m=edge_points, fs=sample_rate, endpoint=True)
        return numpy.abs(numpy.concatenate([coarse, fine])) ** 2

    # A path w = basis @ v has |H(f)| <= sqrt(sum_k |B_k(f)|^2) |v|, and |v| = |w|
    # is at most its largest gain (Parseval): keep sequences while the sum allows.
    summed = numpy.zeros(int(above.sum()) + edge_points)
    kept = 0
    leak = 0.0
    for sequence in sequences:
        summed += leakage_squared(sequence)
        if math.sqrt(summed.max()) > tolerance:
            break
        kept += 1
        leak = math.sqrt(summed.max())
    basis = numpy.ascontiguousarray(sequences[:kept].T)
    basis.flags.writeable = False
    return CappedCrossPaths(cap, taps, sample_rate, basis, leak)


def _bounds(
    direct: numpy.ndarray, cap: CrossFeedCap, sample_rate: int, size: int, floor: float
) -> numpy.ndarray:
    """Each frequency's largest allowed cross gain on an rfft grid of `size`:
    C |Hdirect| + `floor`, infinity where exempt."""
    gain = numpy.abs(scipy.fft.rfft(direct, size))
    ratio = cap.ratio(scipy.fft.rfftfreq(size, 1 / sample_rate))
    exempt = numpy.isinf(ratio)
    return numpy.where(exempt, numpy.inf, numpy.where(exempt, 0.0, ratio) * gain + floor)


def _gain_range(taps: numpy.ndarray, size: int) -> tuple[numpy.ndarray, numpy.ndarray]:
    """The most and the least the filter's gain can be within half a step,
    dw = pi / size radians per sample, of each point of an rfft grid of `size`.

    Shifting the filter in time by its centre c does not change its gain, so
    take g(w) = sum_n h[n] exp(-i w (n - c)): its j-th derivative at a grid
    point is the rfft of (-i (n - c))^j h, and every derivative of order K
    anywhere is at most sum_n |n - c|^K |h[n]|. Taylor's theorem then bounds
    |g| over the half step by sum_{j<K} dw^j / j! |g^(j)| plus or minus that
    sum times dw^K / K!. c is the median of |h|, which keeps the sums small."""
    taps = numpy.asarray(taps, dtype=numpy.float64)
    weights = numpy.abs(taps)
    if not weights.any():
        zeros = numpy.zeros(size // 2 + 1)
        return zeros, zeros
    cumulative = numpy.cumsum(weights)
    offsets = numpy.arange(taps.size) - numpy.searchsorted(cumulative, cumulative[-1] / 2)
    step = math.pi / size
    gain = numpy.abs(scipy.fft.rfft(taps, size))
    spread = numpy.zeros_like(gain)
    for order in range(1, TAYLOR_ORDER):
        derivative = numpy.abs(scipy.fft.rfft(offsets**order * taps, size))
        spread += step**order / math.factorial(order) * derivative
    spread += (
        step**TAYLOR_ORDER
        / math.factorial(TAYLOR_ORDER)
        * float(numpy.sum(numpy.abs(offsets) ** TAYLOR_ORDER * weights))
    )
    return gain + spread, numpy.maximum(gain - spread, 0.0)


def _excess(cross: numpy.ndarray, bounds: numpy.ndarray, size: int) -> float:
    gain = numpy.abs(scipy.fft.rfft(cross, size))
    over = numpy.where(numpy.isinf(bounds), -numpy.inf, gain - bounds)
    return float(over.max())


def _sample_rate(filters: "LinearFilters", sample_rate_hz: int | None) -> int:
    rate = filters.sample_rate if sample_rate_hz is None else sample_rate_hz
    if rate is None:
        raise ValueError(
            "the cap is set in Hz: give sample_rate_hz for filters built without a sample rate"
        )
    if filters.sample_rate is not None and rate != filters.sample_rate:
        raise ValueError(f"the filters are at {filters.sample_rate} Hz, not {rate} Hz")
    return int(rate)


def cross_feed_excess(
    filters: "LinearFilters",
    cap: CrossFeedCap,
    *,
    tolerance: float = CROSS_FEED_TOLERANCE,
    grid: int = CHECK_GRID,
    sample_rate_hz: int | None = None,
) -> float:
    """The largest amount, as a linear gain, by which either cross path exceeds
    its bound, read on a grid `grid` times the longest filter's taps: at most 0
    when the filters are within the cap there (−inf when every frequency is
    exempt)."""
    tolerance = check_cross_feed_tolerance(tolerance)
    rate = _sample_rate(filters, sample_rate_hz)
    worst = -numpy.inf
    for direct_name, cross_name in INPUTS:
        direct = getattr(filters, direct_name)
        cross = getattr(filters, cross_name)
        size = _grid(max(direct.size, cross.size), grid)
        worst = max(worst, _excess(cross, _bounds(direct, cap, rate, size, tolerance), size))
    return float(worst)


def constrain_cross_feed(
    filters: "LinearFilters",
    cap: CrossFeedCap,
    tolerance: float = CROSS_FEED_TOLERANCE,
    *,
    sample_rate_hz: int | None = None,
) -> "LinearFilters":
    """`filters` with both cross paths brought within `cap` (module docstring):
    the shared projection for the least-squares starting filters and for every
    update of the trained ones. The direct paths, lookahead and alignment stay;
    each cross path keeps its length and lands in the capped representation.
    Filters in the representation and within the cap, with the floor's margin,
    come back unchanged, to rounding. `sample_rate_hz` is for filters built by
    hand without one; it must match theirs otherwise."""
    tolerance = check_cross_feed_tolerance(tolerance)
    rate = _sample_rate(filters, sample_rate_hz)
    changed = {}
    for direct_name, cross_name in INPUTS:
        direct = getattr(filters, direct_name)
        cross = numpy.array(getattr(filters, cross_name), dtype=numpy.float64)
        representation = capped_cross_paths(cap, cross.size, rate, tolerance)
        taps = max(direct.size, cross.size)
        fit_size = _grid(taps, FIT_GRID)
        check_size = _grid(taps, CHECK_GRID)
        fit_bounds = _bounds(direct, cap, rate, fit_size, tolerance)
        clip_to = CLIP_MARGIN * fit_bounds
        cross = representation.project(cross)
        for _ in range(PROJECTION_ROUNDS):
            if _excess(cross, fit_bounds, fit_size) <= 0:
                break
            response = scipy.fft.rfft(cross, fit_size)
            gain = numpy.abs(response)
            scale = numpy.minimum(
                1.0, numpy.divide(clip_to, gain, out=numpy.ones_like(gain), where=gain > clip_to)
            )
            clipped = scipy.fft.irfft(response * scale, fit_size)[: cross.size]
            cross = representation.project(clipped)
        # Each check-grid point answers for every frequency within half a grid
        # step of it: the most the cross gain can be there, which scales with
        # the cross path, against the least its bound can be.
        highest, _ = _gain_range(cross, check_size)
        _, lowest = _gain_range(direct, check_size)
        ratio = scipy.ndimage.minimum_filter1d(
            cap.ratio(scipy.fft.rfftfreq(check_size, 1 / rate)), 3, mode="nearest"
        )
        limited = numpy.isfinite(ratio) & (highest > 0)
        allowed = ratio[limited] * lowest[limited] + CLIP_MARGIN * tolerance
        if numpy.any(highest[limited] > allowed):
            # A hair under the tightest ratio, so rounding cannot leave an excess.
            factor = float(numpy.min(allowed / highest[limited]))
            cross = cross * (factor * (1 - 1e-9))
        changed[cross_name] = cross
    constrained = replace(filters, **changed)
    excess = cross_feed_excess(constrained, cap, tolerance=tolerance, sample_rate_hz=rate)
    if excess > 0:  # pragma: no cover - the scaling above rules it out
        raise RuntimeError(f"the cross paths still exceed the cap by {excess:.3g}")
    return constrained
