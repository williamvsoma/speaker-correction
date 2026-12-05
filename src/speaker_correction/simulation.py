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
import scipy.linalg
import scipy.signal

from speaker_correction.loss import Weighting, waveform_error, weight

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
    filter are linear, causal and start from rest, so their order does not change
    the first `signal.size` samples: the corrector is fitted from the weighted mic
    signal of the uncorrected input to the weighted target.

    The default filter is about 85 ms at 48 kHz, with half of it as lookahead, as
    D-33 proposes for the 500 ms filter. `regularisation` is relative to the
    weighted mic signal's energy.
    """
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
    autocorrelation = scipy.signal.correlate(recorded, recorded, method="fft")
    crosscorrelation = scipy.signal.correlate(wanted, recorded, method="fft")
    zero_lag = recorded.size - 1
    # The autocorrelation counts every sample of the full convolution, including
    # the corrector's tail past the signal's end, which the error does not score.
    # Take those taps - 1 rows back out: row m holds recorded[size + m - k] at
    # each tap k > m, the taps that still reach into the signal.
    tail = numpy.zeros(taps)
    tail[1:] = recorded[::-1][: taps - 1]
    beyond = scipy.linalg.toeplitz(numpy.zeros(taps - 1), tail)
    normal = scipy.linalg.toeplitz(autocorrelation[zero_lag : zero_lag + taps])
    normal -= beyond.T @ beyond
    normal[numpy.diag_indices(taps)] += regularisation * autocorrelation[zero_lag]
    coefficients = scipy.linalg.solve(
        normal, crosscorrelation[zero_lag : zero_lag + taps], assume_a="pos"
    )
    return LinearCorrector(taps=coefficients, lookahead=lookahead)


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
