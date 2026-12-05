"""A simulated room, a linear corrector fitted to it, and the error on held-out
input: the thin end-to-end slice of ADR 0001 (P-09).

The room is purely linear (P-37): one impulse response from the signal sent to
the DAC to the mic. The corrector is one causal FIR filter, fitted by regularised
least squares (P-05) so that the mic signal approaches the target: the input
delayed by the travel time plus the lookahead (P-33, with one speaker and the
calibration constant at 1). Nothing here plays or records.
"""

from dataclasses import dataclass

import numpy
import scipy.fft
import scipy.linalg
import scipy.signal
import scipy.sparse.linalg

from speaker_correction.loss import (
    BandWeighting,
    Weighting,
    error_bank,
    split_into_bands,
    waveform_error,
)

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


def simulate_room(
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
) -> LinearCorrector:
    """Fit a FIR corrector by regularised least squares on one input.

    It minimises the same `waveform_error` that `held_out_error` scores, over the
    same samples, with the same `weighting`. The room, the corrector and the error
    filters are linear, causal and start from rest, so their order does not change
    the first `signal.size` samples: the corrector is fitted from the mic signal
    of the uncorrected input, through each error filter, to the target through the
    same filter. A band weighting normalises each band to the energy of this
    input's target in that band (`loss.error_bank`).

    The default filter is about 85 ms at 48 kHz, with half of it as lookahead, as
    D-33 proposes for the 500 ms filter. `regularisation` is relative to the
    weighted mic signal's energy: its weighted error against silence.
    """
    if not 0 <= lookahead < taps:
        raise ValueError(f"the lookahead ({lookahead}) must be under the filter length ({taps})")
    signal = numpy.asarray(signal, dtype=numpy.float64)
    if signal.size < taps:
        raise ValueError(
            f"a fitting signal of {signal.size} samples is shorter than the filter ({taps} taps)"
        )
    _check_target_reaches(room, signal, lookahead)
    _check_sample_rate(room, weighting)
    wanted = target(room, signal, lookahead)
    filters, gains = error_bank(weighting, wanted)
    active = gains > 0
    coefficients = _solve_valid_least_squares(
        split_into_bands(room.play(signal), filters[active]),
        split_into_bands(wanted, filters[active]),
        gains[active],
        taps,
        regularisation,
    )
    return LinearCorrector(taps=coefficients, lookahead=lookahead)


def _check_sample_rate(room: Room, weighting: Weighting) -> None:
    if isinstance(weighting, BandWeighting) and weighting.sample_rate_hz != room.sample_rate:
        raise ValueError(
            f"the bands are for a sample rate of {weighting.sample_rate_hz:g} Hz "
            f"and the room's is {room.sample_rate} Hz"
        )


def _solve_valid_least_squares(
    recorded: numpy.ndarray,
    wanted: numpy.ndarray,
    gains: numpy.ndarray,
    taps: int,
    regularisation: float,
) -> numpy.ndarray:
    """Solve (sum_b g_b X_b^T X_b + regularisation * E * I) w = sum_b g_b X_b^T
    wanted_b, where X_b is the convolution matrix of `recorded[b]` (the mic signal
    through error filter b) cut to its length (the samples the error scores), g_b
    the filter's gain and E = sum_b g_b |recorded[b]|² the weighted mic energy.

    No X_b is formed: conjugate gradients apply them by FFT, with each band's
    transform computed once, so memory stays O(bands × (taps + signal length)).
    The Toeplitz normal equations of the full convolution, which also count the
    corrector's taps - 1 tail rows past the signal's end, are the preconditioner.
    """
    frames = recorded.shape[-1]
    # Long enough that no product below wraps around: the mic signal's frames
    # plus the corrector's taps.
    size = scipy.fft.next_fast_len(frames + taps, real=True)
    spectra = scipy.fft.rfft(recorded, size, axis=-1)
    weighted_conjugates = gains[:, None] * numpy.conj(spectra)

    def correlate_back(band_spectra: numpy.ndarray) -> numpy.ndarray:
        """sum_b g_b X_b^T v_b, from the spectra of v_b: lags 0 to taps - 1."""
        summed = numpy.sum(weighted_conjugates * band_spectra, axis=0)
        return scipy.fft.irfft(summed, size)[:taps]

    autocorrelation = correlate_back(spectra)
    damping = regularisation * autocorrelation[0]

    def normal(coefficients: numpy.ndarray) -> numpy.ndarray:
        mic = scipy.fft.irfft(spectra * scipy.fft.rfft(coefficients, size), size, axis=-1)
        return correlate_back(scipy.fft.rfft(mic[:, :frames], size, axis=-1)) + (
            damping * coefficients
        )

    right_hand_side = correlate_back(scipy.fft.rfft(wanted, size, axis=-1))
    preconditioner_column = autocorrelation.copy()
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
    _check_sample_rate(room, weighting)
    recorded = room.play(corrector.apply(signal))
    return waveform_error(recorded, target(room, signal, corrector.lookahead), weighting)
