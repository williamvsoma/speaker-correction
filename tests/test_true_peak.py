"""True peak (P-35): the highest point of the waveform reconstructed from the samples,
which can fall between samples and exceed the highest stored sample (GLOSSARY.md)."""

import math

import numpy
import pytest

from speaker_correction.true_peak import OVERSAMPLING, true_peak


def faded(samples: numpy.ndarray, fade: int) -> numpy.ndarray:
    """Raised-cosine fades in and out, so that switching on and off does not overshoot."""
    envelope = numpy.ones(samples.size)
    ramp = 0.5 - 0.5 * numpy.cos(numpy.pi * numpy.arange(fade) / fade)
    envelope[:fade] = ramp
    envelope[samples.size - fade :] = ramp[::-1]
    return envelope * samples


def quarter_rate_burst(amplitude: float, frames: int, fade: int = 32) -> numpy.ndarray:
    """A tone at a quarter of the sample rate whose samples fall 45 degrees off its
    crests: every stored sample is amplitude / sqrt(2), the waveform reaches amplitude
    halfway between samples."""
    n = numpy.arange(frames)
    return faded(amplitude * numpy.sin(numpy.pi / 2 * n + numpy.pi / 4), fade)


def test_a_quarter_rate_tone_peaks_halfway_between_its_samples():
    samples = quarter_rate_burst(1.2, 480)
    assert numpy.max(numpy.abs(samples)) == pytest.approx(1.2 / math.sqrt(2))

    assert true_peak(samples) == pytest.approx(1.2, rel=1e-3)


def test_two_equal_samples_between_silence_peak_four_over_pi_higher():
    # Ideal reconstruction halfway between them: a * 2 * sinc(1/2) = a * 4 / pi.
    samples = numpy.zeros(400)
    samples[200:202] = 0.9

    assert true_peak(samples) == pytest.approx(0.9 * 4 / math.pi, rel=1e-3)


def test_an_isolated_sample_is_its_own_true_peak():
    samples = numpy.zeros(400)
    samples[123] = -0.7

    assert true_peak(samples) == pytest.approx(0.7, abs=1e-6)


@pytest.mark.parametrize("frequency", [100.0, 1000.0, 10000.0, 20000.0])
def test_a_slow_steady_tone_reads_its_amplitude(frequency):
    t = numpy.arange(48000) / 48000
    samples = faded(0.5 * numpy.sin(2 * numpy.pi * frequency * t + 0.3), 4800)

    # Between points of the oversampled grid the reading can fall short of the crest by
    # at most a factor cos(pi f / (fs * OVERSAMPLING)): 0.4 % at 20 kHz.
    assert true_peak(samples) == pytest.approx(0.5, rel=5e-3)
    assert OVERSAMPLING == 16


def test_silence_and_an_empty_signal_have_no_peak():
    assert true_peak(numpy.zeros(100)) == 0.0
    assert true_peak(numpy.zeros(0)) == 0.0


def test_the_true_peak_never_reads_below_the_sample_peak():
    samples = numpy.random.default_rng(0).standard_normal(4800) * 0.2
    assert true_peak(samples) >= numpy.max(numpy.abs(samples))


def test_the_measurement_leaves_the_samples_unaltered():
    samples = quarter_rate_burst(1.2, 480)
    before = samples.copy()

    true_peak(samples)

    numpy.testing.assert_array_equal(samples, before)


def test_one_signal_at_a_time():
    with pytest.raises(ValueError):
        true_peak(numpy.zeros((10, 2)))
