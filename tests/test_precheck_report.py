"""The pre-check reports which limit a refused signal failed and by how much (#21,
P-27, P-35): a peak refusal names full scale, the channel and the excess in dB; a
sustained refusal names the channel, the band, the fast or slow average, the
measured maximum, the limit and the excess. Generated signals only; nothing plays."""

import math

import numpy
import pytest

from speaker_correction import precheck as precheck_module
from speaker_correction.precheck import (
    FULL_SCALE,
    TWEETER_FAST_LIMIT_DBFS,
    TWEETER_SLOW_LIMIT_DBFS,
    WOOFER_FAST_LIMIT_DBFS,
    WOOFER_SLOW_LIMIT_DBFS,
    precheck,
)

SAMPLE_RATE = 48000
QUIET = 0.001


@pytest.fixture(autouse=True)
def starting_limits(monkeypatch, tmp_path):
    """The agreed starting limits (P-28), whatever rig/measured.toml later holds."""
    empty = tmp_path / "measured.toml"
    empty.write_text("", encoding="utf-8")
    monkeypatch.setattr(precheck_module, "MEASURED_PATH", empty)


def held_tone(level_dbfs: float, frequency: float, seconds: float) -> numpy.ndarray:
    # A held tone's RMS level is its peak less 3 dB: amplitude sqrt(2) * 10^(L/20).
    t = numpy.arange(round(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    return math.sqrt(2) * 10 ** (level_dbfs / 20) * numpy.sin(2 * numpy.pi * frequency * t)


def faded(samples: numpy.ndarray, fade: int) -> numpy.ndarray:
    envelope = numpy.ones(samples.size)
    ramp = 0.5 - 0.5 * numpy.cos(numpy.pi * numpy.arange(fade) / fade)
    envelope[:fade] = ramp
    envelope[samples.size - fade :] = ramp[::-1]
    return envelope * samples


def intersample_burst(amplitude: float) -> numpy.ndarray:
    """Samples 45 degrees off the crests of a quarter-rate tone: the stored peak is
    amplitude / sqrt(2), the reconstructed waveform reaches amplitude."""
    n = numpy.arange(120)
    burst = faded(amplitude * numpy.sin(numpy.pi / 2 * n + numpy.pi / 4), 24)
    return numpy.concatenate([numpy.zeros(480), burst, numpy.zeros(480)])


def quiet_beside(loud: numpy.ndarray) -> numpy.ndarray:
    return QUIET * numpy.sin(2 * numpy.pi * 440 * numpy.arange(loud.size) / SAMPLE_RATE)


def on_the_right(loud: numpy.ndarray) -> numpy.ndarray:
    return numpy.column_stack([quiet_beside(loud), loud])


def slow_reach_db(seconds: float) -> float:
    # How far below a held level the slow (20 s) average is after `seconds`.
    return 10 * math.log10(1 - math.exp(-seconds / 20))


def test_a_passing_input_reports_no_failed_limit():
    left = faded(held_tone(-12, 1000, 0.5), 480)

    verdict = precheck(numpy.column_stack([left, -left]), SAMPLE_RATE)

    assert verdict.plays
    assert verdict.failures == ()
    assert str(verdict) == "plays: within every limit checked"


@pytest.mark.parametrize("speaker", [0, 1], ids=["left", "right"])
def test_a_sample_peak_refusal_names_full_scale_the_channel_and_the_excess(speaker):
    loud = 0.5 * numpy.sin(2 * numpy.pi * 1000 * numpy.arange(4800) / SAMPLE_RATE)
    loud[1234] = 1.5
    channels = [quiet_beside(loud), quiet_beside(loud)]
    channels[speaker] = loud

    verdict = precheck(numpy.column_stack(channels), SAMPLE_RATE)

    sample_peak = verdict.failures[0]
    assert sample_peak.limit == "sample peak"
    assert sample_peak.speaker == speaker
    assert sample_peak.limit_dbfs == 0.0  # full scale
    assert sample_peak.full_scale
    assert sample_peak.band is None and sample_peak.average is None
    assert sample_peak.measured_dbfs == pytest.approx(20 * math.log10(1.5))
    assert sample_peak.excess_db == pytest.approx(20 * math.log10(1.5))
    assert sample_peak.excess_db == sample_peak.measured_dbfs - sample_peak.limit_dbfs
    assert {failure.speaker for failure in verdict.failures} == {speaker}


def test_a_true_peak_refusal_on_the_right_names_full_scale_and_the_excess():
    loud = intersample_burst(1.2)
    assert numpy.max(numpy.abs(loud)) < FULL_SCALE

    [failure] = precheck(on_the_right(loud), SAMPLE_RATE).failures

    assert failure.limit == "true peak"
    assert failure.speaker == 1
    assert failure.full_scale
    assert failure.limit_dbfs == 0.0
    assert failure.measured_dbfs == pytest.approx(20 * math.log10(1.2), abs=0.01)
    assert failure.excess_db == failure.measured_dbfs
    assert str(failure) == (
        f"speaker 1: true peak exceeds its limit by {failure.excess_db:.2f} dB "
        f"(peak {failure.measured_dbfs:+.2f} dBFS, full scale 0 dBFS)"
    )


# Each sustained limit violated on the right by a held tone: the limit, the tone,
# the maximum its average reaches, and how closely that is known.
SUSTAINED = {
    ("woofer", "fast"): (WOOFER_FAST_LIMIT_DBFS, held_tone(-9, 100, 6), -9.0, 0.02),
    ("woofer", "slow"): (
        WOOFER_SLOW_LIMIT_DBFS,
        held_tone(-12.5, 100, 60),
        -12.5 + slow_reach_db(60),
        0.02,
    ),
    ("tweeter", "fast"): (TWEETER_FAST_LIMIT_DBFS, held_tone(-20, 10000, 4), -20.0, 0.05),
    ("tweeter", "slow"): (
        TWEETER_SLOW_LIMIT_DBFS,
        held_tone(-25.5, 15000, 60),
        -25.5 + slow_reach_db(60),
        0.05,
    ),
}


@pytest.mark.parametrize("band, average", list(SUSTAINED), ids=[f"{b}-{a}" for b, a in SUSTAINED])
def test_a_sustained_refusal_on_the_right_names_band_average_maximum_limit_and_excess(
    band, average
):
    limit, loud, maximum, tolerance = SUSTAINED[(band, average)]

    [failure] = precheck(on_the_right(loud), SAMPLE_RATE).failures

    assert failure.limit == f"{band} {average} average"
    assert failure.speaker == 1
    assert failure.band == band
    assert failure.average == average
    assert not failure.full_scale
    assert failure.limit_dbfs == limit
    assert failure.measured_dbfs == pytest.approx(maximum, abs=tolerance)
    assert failure.excess_db == failure.measured_dbfs - failure.limit_dbfs
    assert failure.excess_db == pytest.approx(maximum - limit, abs=tolerance)
    assert str(failure) == (
        f"speaker 1: {band} {average} average exceeds its limit by {failure.excess_db:.2f} dB "
        f"(maximum {failure.measured_dbfs:.2f} dBFS, limit {limit:.2f} dBFS)"
    )


def test_a_sample_that_is_not_a_finite_number_has_no_level():
    samples = numpy.zeros(480)
    samples[10] = numpy.nan

    [failure] = precheck(samples, SAMPLE_RATE).failures

    assert failure.limit == "finite samples"
    assert failure.excess_db == math.inf
    assert failure.measured_dbfs is None and failure.limit_dbfs is None
    assert not failure.full_scale
    assert str(failure) == "speaker 0: a sample is not a finite number"
