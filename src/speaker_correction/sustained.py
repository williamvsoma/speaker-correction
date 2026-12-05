"""The sustained level measurement (P-28): how hard a signal loads a driver over time.

The same small function does two jobs (level-limits.md, The check). Run on music,
it reads off the limits; run on a test sound, it gives the values the pre-check
compares with them. For one speaker's signal: split it at the Rokit's 2.6 kHz
crossover, square each band's samples, pass that power through a first-order
running average, and note the highest value the average reaches, as an RMS level
in dBFS. A steady tone whose peaks touch full scale reads -3 dBFS.

So far the woofer and tweeter bands and the fast (0.8 s) average are here. The
slow (20 s) average and the averages carrying on from one sound to the next
come later. Nothing here plays or records.
"""

import math

import numpy
from scipy import signal as scipy_signal

CROSSOVER_HZ = 2600.0
"""The Rokit's crossover, where the woofer band ends and the tweeter band begins."""

FAST_TIME_CONSTANT_S = 0.8
"""The fast running average's time constant: Chapman's tweeter voice-coil constant."""

FULL_SCALE = 1.0
"""Full scale for floating-point samples; 0 dBFS is a mean square of FULL_SCALE**2."""


def woofer_band(samples: numpy.ndarray, sample_rate: float) -> numpy.ndarray:
    """The part of one speaker's signal below the crossover.

    A second-order Butterworth low-pass at 2.6 kHz (12 dB per octave), so that a
    tone just below the crossover is counted partly into the tweeter band too. The
    filter starts from rest, as if silence came before the signal.
    """
    return _crossover_band(samples, sample_rate, "lowpass")


def tweeter_band(samples: numpy.ndarray, sample_rate: float) -> numpy.ndarray:
    """The part of one speaker's signal above the crossover.

    A second-order Butterworth high-pass at 2.6 kHz (12 dB per octave), the partner
    of `woofer_band`. Its gentle slope counts a tone just below the crossover partly
    into this band, as the real tweeter receives part of it (level-limits.md, Why
    these bands). The filter starts from rest, as if silence came before the signal.
    """
    return _crossover_band(samples, sample_rate, "highpass")


def _crossover_band(samples: numpy.ndarray, sample_rate: float, kind: str) -> numpy.ndarray:
    samples = numpy.asarray(samples, dtype=numpy.float64)
    if samples.size == 0:
        return samples.copy()
    sections = scipy_signal.butter(2, CROSSOVER_HZ, btype=kind, fs=sample_rate, output="sos")
    return scipy_signal.sosfilt(sections, samples)


def running_average(
    power: numpy.ndarray, sample_rate: float, time_constant_s: float
) -> numpy.ndarray:
    """A first-order running average of `power`, sample by sample.

    At each sample it moves the fraction 1 - exp(-1 / (time constant x sample
    rate)) of the way towards the present value, starting from zero. After one
    time constant of a steady input it has covered about 63% of the way, and in
    silence it falls by the same rule.
    """
    if not time_constant_s > 0:
        raise ValueError(f"the time constant must be positive, not {time_constant_s}")
    if not sample_rate > 0:
        raise ValueError(f"the sample rate must be positive, not {sample_rate}")
    fraction = -math.expm1(-1 / (time_constant_s * sample_rate))
    return scipy_signal.lfilter(
        [fraction], [1.0, fraction - 1.0], numpy.asarray(power, dtype=numpy.float64)
    )


def highest_average_dbfs(band: numpy.ndarray, sample_rate: float, time_constant_s: float) -> float:
    """The highest value the running average of a band's squared samples reaches,
    as an RMS level in dBFS. Silence, or no samples, reads minus infinity."""
    band = numpy.asarray(band, dtype=numpy.float64)
    if band.size == 0:
        return -math.inf
    highest = float(numpy.max(running_average(numpy.square(band), sample_rate, time_constant_s)))
    if highest <= 0:
        return -math.inf
    return 10 * math.log10(highest / FULL_SCALE**2)
