"""A simulated speaker and room, a linear corrector fitted to it, and the error
on held-out input: the thin end-to-end slice of ADR 0001 (P-09).

The room is purely linear (P-37): one impulse response from the signal sent to
the DAC to the mic. The speaker may add distortion with known parameters before
the room (H1); `simulate_room` gives the mic signal and `simulated_distortion`
its nonlinear contribution. The corrector is one causal FIR filter, fitted by regularised
least squares (P-05) so that the mic signal approaches the target: the input
delayed by the travel time plus the lookahead (P-33, with one speaker and the
calibration constant at 1). Nothing here plays or records.
"""

from dataclasses import dataclass

import numpy
import scipy.linalg
import scipy.signal
import scipy.sparse.linalg

from speaker_correction.loss import Weighting, check_effort_lambda, waveform_error, weight

SAMPLE_RATE = 48_000
"""The sample rate of the rig (D-23)."""

SPEED_OF_SOUND = 343.0
"""Metres per second in air at room temperature."""


@dataclass(frozen=True)
class Room:
    """A simulated linear path from the DAC to the mic.

    `travel_delay` is the first arrival, in samples: where the direct sound sits
    in `impulse_response`, and the delay the target allows for it.
    """

    impulse_response: numpy.ndarray
    travel_delay: int
    sample_rate: int

    def play(self, signal: numpy.ndarray) -> numpy.ndarray:
        """What the mic records when `signal` is sent, cut to the signal's length."""
        signal = numpy.asarray(signal, dtype=numpy.float64)
        return scipy.signal.fftconvolve(signal, self.impulse_response)[: signal.size]


@dataclass(frozen=True)
class LinearCorrector:
    """A causal FIR filter. Its `lookahead`, in samples, is how far ahead of the
    target's moment it can see: the target is delayed by that much."""

    taps: numpy.ndarray
    lookahead: int

    def apply(self, signal: numpy.ndarray) -> numpy.ndarray:
        """Filter `signal`, cut to its length."""
        signal = numpy.asarray(signal, dtype=numpy.float64)
        return scipy.signal.fftconvolve(signal, self.taps)[: signal.size]


def no_correction(lookahead: int = 0) -> LinearCorrector:
    """The input passed through, delayed by the lookahead so that it is scored
    against the same target as a corrector with that lookahead."""
    taps = numpy.zeros(lookahead + 1)
    taps[lookahead] = 1.0
    return LinearCorrector(taps=taps, lookahead=lookahead)


def generate_room(
    seed: int,
    sample_rate: int = SAMPLE_RATE,
    length_s: float = 0.1,
    reflections: int = 12,
) -> Room:
    """Generate a small linear room from a seed.

    The direct sound arrives with gain 1 after a travel time for 1.5 to 3 m. Sparse
    reflections of either sign decay after it, and one decaying room mode between
    40 and 120 Hz rings over the length of the response.
    """
    rng = numpy.random.default_rng(seed)
    frames = round(length_s * sample_rate)
    travel_delay = round(rng.uniform(1.5, 3.0) / SPEED_OF_SOUND * sample_rate)
    if travel_delay >= frames:
        raise ValueError(f"a response of {length_s} s is shorter than the travel time")

    response = numpy.zeros(frames)
    response[travel_delay] = 1.0
    decay_s = length_s / 4
    delays = rng.integers(travel_delay + 1, frames, size=reflections)
    times = (delays - travel_delay) / sample_rate
    gains = rng.choice([-1.0, 1.0], size=reflections) * rng.uniform(0.2, 0.6, size=reflections)
    numpy.add.at(response, delays, gains * numpy.exp(-times / decay_s))

    after = numpy.arange(frames - travel_delay) / sample_rate
    mode_hz = rng.uniform(40.0, 120.0)
    mode = 0.02 * numpy.sin(2 * numpy.pi * mode_hz * after) * numpy.exp(-after / decay_s)
    response[travel_delay:] += mode
    return Room(impulse_response=response, travel_delay=travel_delay, sample_rate=sample_rate)


@dataclass(frozen=True)
class SpeakerDistortion:
    """The simulated speaker's distortion: known parameters, kept as ground truth.

    The drive `u` sent to the DAC leaves the speaker as

        u + coefficients[0]·u² + coefficients[1]·u³ + ...

    a memoryless polynomial, so the distortion depends on level (H1): at twice
    the drive, the term in u^k is 2^k times as large. A tone at amplitude A gets
    harmonics (an a2 of `coefficients[0]` puts a2·A²/2 at twice its frequency),
    and two tones get intermodulation at their sum and difference. No
    coefficients is a linear speaker.
    """

    coefficients: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        coefficients = tuple(float(c) for c in self.coefficients)
        if not all(numpy.isfinite(coefficients)):
            raise ValueError(f"the distortion coefficients must be finite: {coefficients}")
        object.__setattr__(self, "coefficients", coefficients)

    def nonlinear(self, drive: numpy.ndarray) -> numpy.ndarray:
        """What the speaker adds to `drive`, before the room."""
        drive = numpy.asarray(drive, dtype=numpy.float64)
        added = numpy.zeros_like(drive)
        for power, coefficient in enumerate(self.coefficients, start=2):
            added += coefficient * drive**power
        return added


def simulate_room(
    u: numpy.ndarray, room: Room, speaker_distortion: SpeakerDistortion | None = None
) -> numpy.ndarray:
    """The simulated mic signal for the drive `u`: the speaker's distortion, then
    the linear room (P-03's order: driver model, then room impulse response).

    It is the linear contribution, `room.play(u)`, plus `simulated_distortion`.
    Without `speaker_distortion` the speaker is linear.
    """
    u = numpy.asarray(u, dtype=numpy.float64)
    if speaker_distortion is None:
        return room.play(u)
    return room.play(u + speaker_distortion.nonlinear(u))


def simulated_distortion(
    u: numpy.ndarray, room: Room, speaker_distortion: SpeakerDistortion
) -> numpy.ndarray:
    """The nonlinear contribution at the mic for the drive `u`: what the
    speaker's distortion adds, carried through the linear room. With the linear
    contribution, `room.play(u)`, it sums to `simulate_room(u, room,
    speaker_distortion)`. It is the ground truth a corrector's neural parts are
    compared against."""
    return room.play(speaker_distortion.nonlinear(u))


def generate_input(seed: int, frames: int, rms: float = 0.1) -> numpy.ndarray:
    """White noise from a seed, well within full scale. Fitting and scoring take
    inputs from different seeds."""
    return numpy.random.default_rng(seed).normal(scale=rms, size=frames)


def target(room: Room, signal: numpy.ndarray, lookahead: int) -> numpy.ndarray:
    """The input delayed by the room's travel time plus the lookahead."""
    signal = numpy.asarray(signal, dtype=numpy.float64)
    delay = room.travel_delay + lookahead
    delayed = numpy.zeros_like(signal)
    if delay < signal.size:
        delayed[delay:] = signal[: signal.size - delay]
    return delayed


def _check_target_reaches(room: Room, signal: numpy.ndarray, lookahead: int) -> None:
    delay = room.travel_delay + lookahead
    if signal.size <= delay:
        raise ValueError(
            f"a signal of {signal.size} samples is not longer than the target's delay "
            f"({room.travel_delay} travel + {lookahead} lookahead), so the target is all zeros"
        )


def fit_linear(
    room: Room,
    signal: numpy.ndarray,
    taps: int = 4096,
    lookahead: int = 2048,
    regularisation: float = 1e-6,
    weighting: Weighting = "none",
    effort_lambda: float = 0.0,
    effort_filter: Weighting = "none",
) -> LinearCorrector:
    """Fit a FIR corrector by regularised least squares on one input.

    It minimises the same `waveform_error` that `held_out_error` scores, over the
    same samples, with the same `weighting`. The room, the corrector and the error
    filter are linear, causal and start from rest, so their order does not change
    the first `signal.size` samples: the corrector is fitted from the weighted mic
    signal of the uncorrected input to the weighted target.

    The default filter is about 85 ms at 48 kHz, with half of it as lookahead, as
    D-33 proposes for the 500 ms filter. `regularisation` is relative to the
    weighted mic signal's energy.

    `effort_lambda` adds the effort penalty (P-01): the fit minimises
    `waveform_error` plus `effort_penalty` of the drive, the corrector's output
    sent to the simulated speaker, through `effort_filter`. Both terms average
    over the same samples. At 0 (the default) nothing is charged for drive.
    """
    effort_lambda = check_effort_lambda(effort_lambda)
    if not 0 <= lookahead < taps:
        raise ValueError(f"the lookahead ({lookahead}) must be under the filter length ({taps})")
    signal = numpy.asarray(signal, dtype=numpy.float64)
    if signal.size < taps:
        raise ValueError(
            f"a fitting signal of {signal.size} samples is shorter than the filter ({taps} taps)"
        )
    _check_target_reaches(room, signal, lookahead)
    recorded = weight(room.play(signal), weighting)
    wanted = weight(target(room, signal, lookahead), weighting)
    # The drive is the corrector applied to the input, so its effort-filtered
    # samples are the taps applied to the effort-filtered input.
    try:
        charged_input = weight(signal, effort_filter)
    except ValueError as problem:
        raise ValueError(f"effort filter: {problem}") from None
    coefficients = _solve_valid_least_squares(
        recorded, wanted, taps, regularisation, effort_lambda, charged_input
    )
    return LinearCorrector(taps=coefficients, lookahead=lookahead)


def _solve_valid_least_squares(
    recorded: numpy.ndarray,
    wanted: numpy.ndarray,
    taps: int,
    regularisation: float,
    effort_lambda: float,
    charged_input: numpy.ndarray,
) -> numpy.ndarray:
    """Solve (X^T X + effort_lambda * U^T U + regularisation * E * I) w = X^T wanted,
    where X and U are the convolution matrices of `recorded` and `charged_input`
    cut to their length (the samples the error and the effort penalty average
    over) and E is the energy of `recorded`. Dividing by the length gives the
    gradient of waveform error plus effort penalty.

    X and U are never formed: conjugate gradients apply them by FFT convolution,
    so memory stays O(taps + signal length). The Toeplitz normal equations of the
    full convolutions, which also count the corrector's taps - 1 tail rows past
    the signal's end, are the preconditioner.
    """
    frames = recorded.size
    autocorrelation = _autocorrelation(recorded)
    energy = autocorrelation[0]
    damping = regularisation * energy
    charged = effort_lambda > 0.0

    def correlate_back(residual: numpy.ndarray, against: numpy.ndarray) -> numpy.ndarray:
        """Lags 0 to taps - 1 of residual against `against`: X^T residual for X its
        convolution matrix."""
        return scipy.signal.oaconvolve(residual, against[::-1])[frames - 1 : frames - 1 + taps]

    def gram(signal: numpy.ndarray, coefficients: numpy.ndarray) -> numpy.ndarray:
        return correlate_back(scipy.signal.oaconvolve(signal, coefficients)[:frames], signal)

    def normal(coefficients: numpy.ndarray) -> numpy.ndarray:
        product = gram(recorded, coefficients) + damping * coefficients
        if charged:
            product += effort_lambda * gram(charged_input, coefficients)
        return product

    right_hand_side = correlate_back(wanted, recorded)
    preconditioner_column = autocorrelation[:taps].copy()
    if charged:
        preconditioner_column += effort_lambda * _autocorrelation(charged_input)[:taps]
    preconditioner_column[0] += damping
    # Gohberg-Semencul: from the first column of the Toeplitz inverse, one
    # Levinson solve, the inverse applies as triangular Toeplitz products by FFT.
    first = scipy.linalg.solve_toeplitz(preconditioner_column, numpy.eye(1, taps)[0])
    shifted = numpy.concatenate(([0.0], first[:0:-1]))

    def lower(column: numpy.ndarray, v: numpy.ndarray) -> numpy.ndarray:
        return scipy.signal.oaconvolve(column, v)[:taps]

    def upper(column: numpy.ndarray, v: numpy.ndarray) -> numpy.ndarray:
        return scipy.signal.oaconvolve(column[::-1], v)[taps - 1 : 2 * taps - 1]

    def toeplitz_inverse(v: numpy.ndarray) -> numpy.ndarray:
        return (lower(first, upper(first, v)) - lower(shifted, upper(shifted, v))) / first[0]

    operator = scipy.sparse.linalg.LinearOperator((taps, taps), matvec=normal, dtype=float)
    preconditioner = scipy.sparse.linalg.LinearOperator(
        (taps, taps), matvec=toeplitz_inverse, dtype=float
    )
    coefficients, info = scipy.sparse.linalg.cg(
        operator,
        right_hand_side,
        x0=toeplitz_inverse(right_hand_side),
        rtol=1e-13,
        atol=0.0,
        maxiter=10 * taps,
        M=preconditioner,
    )
    if info != 0:
        raise RuntimeError(f"the least-squares fit did not converge ({info} iterations)")
    return coefficients


def _autocorrelation(signal: numpy.ndarray) -> numpy.ndarray:
    """Lags 0 onward of `signal` against itself."""
    return scipy.signal.fftconvolve(signal, signal[::-1])[signal.size - 1 :]


def held_out_error(
    room: Room,
    corrector: LinearCorrector,
    signal: numpy.ndarray,
    weighting: Weighting = "none",
) -> float:
    """The `waveform_error` of the corrected mic signal against the target, on an
    input that was not used to fit the corrector. With `weighting="none"` it is
    the mean squared sample error."""
    signal = numpy.asarray(signal, dtype=numpy.float64)
    _check_target_reaches(room, signal, corrector.lookahead)
    recorded = room.play(corrector.apply(signal))
    return waveform_error(recorded, target(room, signal, corrector.lookahead), weighting)
