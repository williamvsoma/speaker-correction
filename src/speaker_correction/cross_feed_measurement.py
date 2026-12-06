"""Cross-feed read at the corrector's digital outputs from solo inputs (D-14,
D-18, D-25, D-26, Q-05).

Feed the corrector a left-only input and read both outputs, then a right-only
input (corrector.md, Cross-feed and the stereo image). `measure_cross_feed`
takes the two solo inputs with the outputs they gave, and returns for each
input, by frequency:

- the linear paths, read from the linear outputs (each speaker's drive after
  the four linear filters and the alignment, `simulation.apply_linear`): the
  direct response (input to its own speaker), the opposite response (input to
  the other speaker, the cross path) and their ratio `|opposite| / |direct|`,
  infinite where the direct response vanishes and the opposite one does not;
- against the cap `C(f)` (`cross_feed_cap.CrossFeedCap`), the excess
  `|opposite| - (C |direct| + tolerance)`, the bound the linear filters are
  fitted within (`cross_feed_constraint`): above 0 is a breach, −inf exempt.
  Above the upper limit `C` is 0, so there the excess judges the linear cross
  path's leakage against the tolerance alone;
- when the final outputs are given (the drives after each speaker's neural
  stage, `joint_training.apply_corrector`), the final responses read the same
  way, and the products: the power the final output adds to the linear one at
  the opposite speaker. In the agreed order (D-14) the opposite speaker's
  neural stage sees only its own drive, which for a solo input is the
  cross-fed signal alone, so everything it adds is made from cross-feed: the
  higher-frequency products of cross-fed bass among them. They are part of
  the driver correction and are kept apart from the linear cross path's
  leakage (cross-feed-cap.md, Enforce during training), never judged against
  the cap here.

Nothing is masked: the responses run from 0 Hz to Nyquist, so an uncapped run's
cross path above the upper limit stays in the result for inspection (D-26). The
upper limit is the cap's, kept with the `none` preset too.

How the responses are read: each solo input ends in digital silence longer
than the linear paths' reach (their taps, lookahead and alignment), so the
linear outputs ring out before the end and nothing is cut off. Then the
discrete Fourier transform of a whole linear output is exactly the path's
response times the input's, at every bin of the input's length, and the
response is their quotient: exact to rounding, whatever the input's spectrum.
That the outputs have rung out is checked: over the last half of the input's
silent end, each linear output stays under `RING_FLOOR` of its peak. A bin
where the input carries under `INPUT_FLOOR` of its strongest power is not
measured: its responses are NaN. The final responses are the same quotient,
so they hold the products too, bin by bin; the products alone are the
periodogram of the final output less the linear one, as a one-sided power
spectral density per Hz like `input_power`, on the same bins.
"""

from dataclasses import dataclass

import numpy
import scipy.fft

from speaker_correction.cross_feed_cap import CrossFeedCap
from speaker_correction.cross_feed_constraint import (
    CROSS_FEED_TOLERANCE,
    check_cross_feed_tolerance,
)

INPUT_FLOOR = 1e-12
"""A bin where the input's power is under this fraction of its strongest power
(−120 dB) is not measured."""

RING_FLOOR = 1e-12
"""Over the last half of the input's silent end, each linear output must stay
under this fraction of its peak (−240 dB of power): the paths have rung out."""

SPEAKERS = ("left", "right")


@dataclass(frozen=True)
class CrossFeedDirection:
    """One solo input's cross-feed by frequency (module docstring)."""

    input: str
    """The input playing: "left" or "right"."""
    direct_speaker: str
    opposite_speaker: str
    frequencies_hz: numpy.ndarray
    direct: numpy.ndarray
    """The linear direct response, complex: input to its own speaker's drive."""
    opposite: numpy.ndarray
    """The linear opposite response, complex: input to the other speaker's drive."""
    bound: numpy.ndarray
    """`C |direct| + tolerance`, the most the opposite response may be: +inf
    where exempt."""
    upper_limit_hz: float
    final_direct: numpy.ndarray | None
    """The final direct response, complex, read the same way; None without
    final outputs."""
    final_opposite: numpy.ndarray | None
    products: numpy.ndarray | None
    """Power spectral density (one-sided, per Hz) of the final opposite output
    less the linear one: what the opposite speaker's neural stage made from
    the cross-fed signal. None without final outputs."""
    input_power: numpy.ndarray
    """Power spectral density of the input, on the same scale."""

    @property
    def ratio(self) -> numpy.ndarray:
        """`|opposite| / |direct|`: +inf where only the direct response
        vanishes, NaN where both do or the bin is not measured."""
        return _ratio(numpy.abs(self.opposite), numpy.abs(self.direct))

    @property
    def ratio_db(self) -> numpy.ndarray:
        """`20 log10` of `ratio`: the cross path's level against the direct one."""
        return _db(self.ratio, 20)

    @property
    def final_ratio_db(self) -> numpy.ndarray | None:
        """The same for the final responses; None without final outputs."""
        if self.final_direct is None or self.final_opposite is None:
            return None
        return _db(_ratio(numpy.abs(self.final_opposite), numpy.abs(self.final_direct)), 20)

    @property
    def products_ratio_db(self) -> numpy.ndarray | None:
        """The products against what the linear direct path delivers in each
        bin, `10 log10(products / (|direct|² input_power))`: on the scale of
        `ratio_db`, opposite over direct. None without final outputs."""
        if self.products is None:
            return None
        delivered = numpy.abs(self.direct) ** 2 * self.input_power
        return _db(_ratio(self.products, delivered), 10)

    @property
    def excess(self) -> numpy.ndarray:
        """`|opposite| - bound`: above 0 is a breach of the cap, −inf exempt,
        NaN not measured."""
        return numpy.where(
            numpy.isinf(self.bound), -numpy.inf, numpy.abs(self.opposite) - self.bound
        )

    @property
    def above_cutoff(self) -> numpy.ndarray:
        """Which bins are at or above the cap's upper limit."""
        return self.frequencies_hz >= self.upper_limit_hz

    @property
    def leakage_above_cutoff(self) -> float:
        """The linear opposite response's largest gain at or above the upper
        limit (0 when Nyquist is below it)."""
        gains = numpy.abs(self.opposite[self.above_cutoff])
        return float(numpy.nanmax(gains, initial=0.0))


@dataclass(frozen=True)
class CrossFeedMeasurement:
    """Both solo inputs' cross-feed (module docstring)."""

    left: CrossFeedDirection
    right: CrossFeedDirection
    cap: CrossFeedCap
    tolerance: float
    sample_rate: int

    @property
    def upper_limit_hz(self) -> float:
        return self.cap.limits.upper_limit_hz

    @property
    def directions(self) -> tuple[CrossFeedDirection, CrossFeedDirection]:
        return (self.left, self.right)

    @property
    def excess(self) -> float:
        """The largest excess of either linear cross path over its bound, at
        any measured bin: at most 0 within the cap, −inf when every bin is
        exempt."""
        return float(max(numpy.nanmax(d.excess, initial=-numpy.inf) for d in self.directions))

    @property
    def within(self) -> bool:
        """Whether both linear cross paths are within the cap plus tolerance."""
        return self.excess <= 0


def _ratio(top: numpy.ndarray, bottom: numpy.ndarray) -> numpy.ndarray:
    positive = bottom > 0
    with numpy.errstate(divide="ignore", invalid="ignore"):
        ratio = numpy.where(positive, top / numpy.where(positive, bottom, 1.0), numpy.inf)
    ratio = numpy.where((bottom == 0) & (top == 0), numpy.nan, ratio)
    return numpy.where(numpy.isnan(top) | numpy.isnan(bottom), numpy.nan, ratio)


def _db(ratio: numpy.ndarray, factor: float) -> numpy.ndarray:
    with numpy.errstate(divide="ignore", invalid="ignore"):
        return factor * numpy.log10(ratio)


def _density(spectrum: numpy.ndarray, frames: int, sample_rate: int) -> numpy.ndarray:
    """The one-sided power spectral density per Hz of an rfft of `frames`."""
    power = numpy.abs(spectrum) ** 2 / (sample_rate * frames)
    power[1 : (frames + 1) // 2] *= 2
    return power


def _stereo(signal, what: str, frames: int | None) -> numpy.ndarray:
    signal = numpy.asarray(signal, dtype=numpy.float64)
    if signal.ndim != 2 or signal.shape[0] != 2:
        raise ValueError(f"{what} must be two channels (2, frames), not shape {signal.shape}")
    if frames is not None and signal.shape[1] != frames:
        raise ValueError(f"{what} has {signal.shape[1]} frames, not the input's {frames}")
    if not numpy.all(numpy.isfinite(signal)):
        raise ValueError(f"{what} must be finite")
    return signal


def _pair(outputs, what: str, frames: int) -> tuple[numpy.ndarray, numpy.ndarray]:
    if isinstance(outputs, numpy.ndarray) or len(outputs) != 2:
        raise ValueError(
            f"give the {what} outputs as a pair: the left-only input's, then the right-only's"
        )
    return (
        _stereo(outputs[0], f"the left-only input's {what} output", frames),
        _stereo(outputs[1], f"the right-only input's {what} output", frames),
    )


def measure_cross_feed(
    left_only,
    right_only,
    *,
    linear,
    final=None,
    sample_rate: int,
    cap: CrossFeedCap,
    tolerance: float = CROSS_FEED_TOLERANCE,
) -> CrossFeedMeasurement:
    """Cross-feed in both directions by frequency (module docstring).

    `left_only` and `right_only` are digital inputs (2, frames), left channel
    first, each digitally silent on the other channel and ending in digital
    silence longer than the linear paths' reach. `linear` is the pair of
    linear outputs (2, frames: the left speaker's drive, then the right's)
    they gave, the left-only input's first; `final`, if given, the pair of
    final outputs. `cap` is the sensitivity run's preset (strict, loose or
    none) whose bound the linear cross paths are judged against, with the
    leakage floor `tolerance`, a linear gain."""
    if not (
        isinstance(sample_rate, int | numpy.integer)
        and not isinstance(sample_rate, bool)
        and sample_rate > 0
    ):
        raise ValueError(
            f"the sample rate must be a positive whole number of Hz, not {sample_rate}"
        )
    tolerance = check_cross_feed_tolerance(tolerance)
    left_only = _stereo(left_only, "the left-only input", None)
    frames = left_only.shape[1]
    right_only = _stereo(right_only, "the right-only input", frames)
    linear_outputs = _pair(linear, "linear", frames)
    final_outputs = None if final is None else _pair(final, "final", frames)
    directions = []
    for index, x in enumerate((left_only, right_only)):
        directions.append(
            _direction(
                index,
                x,
                linear_outputs[index],
                None if final_outputs is None else final_outputs[index],
                sample_rate=int(sample_rate),
                cap=cap,
                tolerance=tolerance,
            )
        )
    return CrossFeedMeasurement(
        left=directions[0],
        right=directions[1],
        cap=cap,
        tolerance=tolerance,
        sample_rate=int(sample_rate),
    )


def _direction(
    index: int,
    x: numpy.ndarray,
    linear: numpy.ndarray,
    final: numpy.ndarray | None,
    *,
    sample_rate: int,
    cap: CrossFeedCap,
    tolerance: float,
) -> CrossFeedDirection:
    name, other = SPEAKERS[index], SPEAKERS[1 - index]
    if numpy.any(x[1 - index]):
        raise ValueError(f"the {name}-only input must be digitally silent on the {other} channel")
    signal = x[index]
    frames = signal.size
    sounding = numpy.flatnonzero(signal)
    if sounding.size == 0:
        raise ValueError(f"the {name}-only input is silent: nothing to measure")
    silent_end = frames - 1 - int(sounding[-1])
    check = silent_end // 2
    for speaker, output in zip(SPEAKERS, linear, strict=True):
        peak = float(numpy.max(numpy.abs(output)))
        last = float(numpy.max(numpy.abs(output[frames - check :]), initial=0.0))
        if check == 0 or last > RING_FLOOR * peak:
            raise ValueError(
                f"the {name}-only input's linear output at the {speaker} speaker has not rung "
                f"out by the end ({silent_end} silent frames at the input's end): end each "
                "solo input with digital silence of more than twice the linear paths' reach"
            )
    spectrum = scipy.fft.rfft(signal)
    input_power = _density(spectrum, frames, sample_rate)
    measured = input_power >= INPUT_FLOOR * float(input_power.max())
    safe = numpy.where(measured, spectrum, 1.0)

    def response(output: numpy.ndarray) -> numpy.ndarray:
        return numpy.where(measured, scipy.fft.rfft(output) / safe, numpy.nan + 0j)

    frequencies = scipy.fft.rfftfreq(frames, 1 / sample_rate)
    direct = response(linear[index])
    opposite = response(linear[1 - index])
    ratio = cap.ratio(frequencies)
    exempt = numpy.isinf(ratio)
    bound = numpy.where(
        exempt, numpy.inf, numpy.where(exempt, 0.0, ratio) * numpy.abs(direct) + tolerance
    )
    final_direct = final_opposite = products = None
    if final is not None:
        final_direct = response(final[index])
        final_opposite = response(final[1 - index])
        products = _density(
            scipy.fft.rfft(final[1 - index] - linear[1 - index]), frames, sample_rate
        )
    return CrossFeedDirection(
        input=name,
        direct_speaker=name,
        opposite_speaker=other,
        frequencies_hz=frequencies,
        direct=direct,
        opposite=opposite,
        bound=bound,
        upper_limit_hz=cap.limits.upper_limit_hz,
        final_direct=final_direct,
        final_opposite=final_opposite,
        products=products,
        input_power=input_power,
    )
