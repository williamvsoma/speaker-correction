"""True peak (P-35): the highest point of the waveform reconstructed from the samples.

A converter does not output the stored samples as steps: it reconstructs the
band-limited waveform through them, and that waveform can rise between two samples
above both. The pre-check compares this true peak with full scale, as it does the
stored samples (level-limits.md, The check).

The reconstruction is the ideal one, a sinc through every sample, with silence
before and after the signal, so switching on or off abruptly overshoots as a
converter's would. It is read at OVERSAMPLING points per sample interval: the
stored samples themselves, and each fraction in between computed with a sinc
truncated to HALF_LENGTH samples on each side under a Kaiser window. Between grid
points the reading can fall short of a crest by a factor of at most
cos(pi f / (fs * OVERSAMPLING)), 0.03 dB at 20 kHz and 48 kHz; the window's own
error is a few parts in 10,000 (under 0.01 dB). Nothing here plays or records.
"""

import numpy
from scipy import signal as scipy_signal

OVERSAMPLING = 16
"""Points read per sample interval, the stored sample included."""

HALF_LENGTH = 64
"""Samples on each side that the truncated sinc reaches."""

KAISER_BETA = 10.0
"""The Kaiser window's shape: wide enough a main lobe, low enough side lobes."""


def true_peak(samples: numpy.ndarray) -> float:
    """The highest magnitude of the waveform reconstructed from one signal's samples.

    `samples` has shape (frames,), with full scale at 1.0. It is read, never altered.
    Silence and an empty signal read 0. The result is never below the highest stored
    sample, which is one of the points read.
    """
    signal = numpy.asarray(samples, dtype=numpy.float64)
    if signal.ndim != 1:
        raise ValueError(f"one signal at a time, shape (frames,), not {signal.shape}")
    if signal.size == 0:
        return 0.0
    peak = float(numpy.max(numpy.abs(signal)))
    for fraction in range(1, OVERSAMPLING):
        between = scipy_signal.oaconvolve(signal, _interpolator(fraction / OVERSAMPLING))
        peak = max(peak, float(numpy.max(numpy.abs(between))))
    return peak


def _interpolator(fraction: float) -> numpy.ndarray:
    """Taps that give the waveform `fraction` of a sample after each sample.

    Convolved in full with the signal, output index i is the waveform at time
    i - HALF_LENGTH + fraction (in samples), so the ringing before the first and
    after the last sample is included.
    """
    # The waveform at n + fraction is sum over k of x[n - k] sinc(k + fraction),
    # k from -HALF_LENGTH to HALF_LENGTH - 1.
    offsets = numpy.arange(-HALF_LENGTH, HALF_LENGTH) + fraction
    window = numpy.i0(KAISER_BETA * numpy.sqrt(1 - (offsets / HALF_LENGTH) ** 2))
    window /= numpy.i0(KAISER_BETA)
    return numpy.sinc(offsets) * window
