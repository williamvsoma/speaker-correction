"""The sustained level measurement: a band's squared samples through a first-order
running average, read as the highest RMS level in dBFS (P-28). Nothing plays."""

import math

import numpy
import pytest

from speaker_correction.sustained import (
    FAST_TIME_CONSTANT_S,
    SLOW_TIME_CONSTANT_S,
    SustainedLevels,
    highest_average_dbfs,
    measure_sustained_levels,
    running_average,
    tweeter_band,
    woofer_band,
)

SAMPLE_RATE = 48000
HELD_FULL_SCALE_TONE_DBFS = 10 * math.log10(0.5)


def tone(amplitude: float, frequency: float, seconds: float) -> numpy.ndarray:
    t = numpy.arange(round(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    return amplitude * numpy.sin(2 * numpy.pi * frequency * t)


def woofer_fast_dbfs(signal: numpy.ndarray) -> float:
    return highest_average_dbfs(woofer_band(signal, SAMPLE_RATE), SAMPLE_RATE, FAST_TIME_CONSTANT_S)


def tweeter_fast_dbfs(signal: numpy.ndarray) -> float:
    return highest_average_dbfs(
        tweeter_band(signal, SAMPLE_RATE), SAMPLE_RATE, FAST_TIME_CONSTANT_S
    )


def test_the_fast_time_constant_is_0_8_s():
    assert FAST_TIME_CONSTANT_S == 0.8


def test_the_running_average_covers_63_percent_of_a_step_in_one_time_constant():
    power = numpy.ones(3 * SAMPLE_RATE)

    average = running_average(power, SAMPLE_RATE, 0.8)

    one = round(0.8 * SAMPLE_RATE) - 1
    assert average[0] == pytest.approx(1 - math.exp(-1 / (0.8 * SAMPLE_RATE)))
    assert average[one] == pytest.approx(1 - math.exp(-1), rel=1e-4)
    assert average[3 * one + 2] == pytest.approx(1 - math.exp(-3), rel=1e-4)


def test_the_running_average_falls_during_silence():
    power = numpy.concatenate([numpy.ones(10 * SAMPLE_RATE), numpy.zeros(SAMPLE_RATE)])

    average = running_average(power, SAMPLE_RATE, 0.8)

    assert average[-1] == pytest.approx(
        average[10 * SAMPLE_RATE - 1] * math.exp(-1 / 0.8), rel=1e-4
    )


def test_a_held_full_scale_bass_tone_reads_minus_3_dbfs():
    assert woofer_fast_dbfs(tone(1.0, 100, 10)) == pytest.approx(
        HELD_FULL_SCALE_TONE_DBFS, abs=0.01
    )


def test_a_tone_20_db_lower_reads_20_db_lower():
    assert woofer_fast_dbfs(tone(0.1, 100, 10)) == pytest.approx(
        HELD_FULL_SCALE_TONE_DBFS - 20, abs=0.01
    )


def test_a_burst_one_time_constant_long_reaches_63_percent_of_its_held_level():
    burst = numpy.concatenate([tone(1.0, 100, FAST_TIME_CONSTANT_S), numpy.zeros(SAMPLE_RATE)])

    expected = HELD_FULL_SCALE_TONE_DBFS + 10 * math.log10(1 - math.exp(-1))
    assert woofer_fast_dbfs(burst) == pytest.approx(expected, abs=0.05)


def butterworth_loss_db(frequency: float) -> float:
    # A second-order Butterworth low-pass at fc passes 1 / (1 + (f / fc)^4) of the power;
    # made digital by the bilinear transform, f / fc becomes tan(pi f / fs) / tan(pi fc / fs).
    ratio = math.tan(math.pi * frequency / SAMPLE_RATE) / math.tan(math.pi * 2600 / SAMPLE_RATE)
    return 10 * math.log10(1 + ratio**4)


@pytest.mark.parametrize("frequency", [100, 1000, 2600, 5200, 10400])
def test_the_woofer_band_is_a_second_order_butterworth_low_pass_at_2_6_khz(frequency):
    loss_db = butterworth_loss_db(frequency)
    assert woofer_fast_dbfs(tone(1.0, frequency, 5)) == pytest.approx(
        HELD_FULL_SCALE_TONE_DBFS - loss_db, abs=0.05
    )


def high_pass_loss_db(frequency: float) -> float:
    # The matching high-pass passes 1 / (1 + (fc / f)^4) of the power, warped the same way.
    ratio = math.tan(math.pi * 2600 / SAMPLE_RATE) / math.tan(math.pi * frequency / SAMPLE_RATE)
    return 10 * math.log10(1 + ratio**4)


@pytest.mark.parametrize("frequency", [650, 1300, 2600, 5200, 10400])
def test_the_tweeter_band_is_a_second_order_butterworth_high_pass_at_2_6_khz(frequency):
    loss_db = high_pass_loss_db(frequency)
    assert tweeter_fast_dbfs(tone(1.0, frequency, 5)) == pytest.approx(
        HELD_FULL_SCALE_TONE_DBFS - loss_db, abs=0.05
    )


def test_a_tone_just_below_the_crossover_counts_into_the_tweeter_band():
    # level-limits.md, Why these bands: a gentle slope leaves no hole below 2.6 kHz.
    below = tweeter_fast_dbfs(tone(1.0, 2200, 5))
    assert below == pytest.approx(HELD_FULL_SCALE_TONE_DBFS - high_pass_loss_db(2200), abs=0.05)
    assert below > HELD_FULL_SCALE_TONE_DBFS - 6


def test_a_high_tone_reads_on_the_tweeter_band_as_a_bass_tone_does_on_the_woofer_band():
    assert tweeter_fast_dbfs(tone(0.1, 15000, 10)) == pytest.approx(
        woofer_fast_dbfs(tone(0.1, 100, 10)), abs=0.05
    )


def test_the_tweeter_band_uses_the_same_fast_average():
    burst = numpy.concatenate([tone(1.0, 10000, FAST_TIME_CONSTANT_S), numpy.zeros(SAMPLE_RATE)])

    expected = HELD_FULL_SCALE_TONE_DBFS - high_pass_loss_db(10000)
    expected += 10 * math.log10(1 - math.exp(-1))
    assert tweeter_fast_dbfs(burst) == pytest.approx(expected, abs=0.05)


def test_silence_reads_minus_infinity():
    assert woofer_fast_dbfs(numpy.zeros(480)) == -math.inf
    assert woofer_fast_dbfs(numpy.zeros(0)) == -math.inf
    assert tweeter_fast_dbfs(numpy.zeros(480)) == -math.inf
    assert tweeter_fast_dbfs(numpy.zeros(0)) == -math.inf


def test_a_time_constant_that_is_not_positive_is_an_error():
    with pytest.raises(ValueError):
        running_average(numpy.ones(10), SAMPLE_RATE, 0)


def test_the_slow_time_constant_is_20_s():
    assert SLOW_TIME_CONSTANT_S == 20.0


def test_the_four_levels_of_a_held_bass_tone():
    # A 40 s 100 Hz tone at full scale: the fast average settles at -3 dBFS, the slow
    # one reaches 1 - exp(-2) of it; the tweeter band is far down on both.
    levels = measure_sustained_levels(tone(1.0, 100, 40), SAMPLE_RATE)

    assert isinstance(levels, SustainedLevels)
    assert levels.woofer_fast == pytest.approx(HELD_FULL_SCALE_TONE_DBFS, abs=0.01)
    assert levels.woofer_slow == pytest.approx(
        HELD_FULL_SCALE_TONE_DBFS + 10 * math.log10(1 - math.exp(-2)), abs=0.01
    )
    expected_tweeter = HELD_FULL_SCALE_TONE_DBFS - high_pass_loss_db(100)
    assert levels.tweeter_fast == pytest.approx(expected_tweeter, abs=0.05)
    assert levels.tweeter_slow == pytest.approx(
        expected_tweeter + 10 * math.log10(1 - math.exp(-2)), abs=0.05
    )


def test_the_four_levels_of_a_held_high_tone():
    levels = measure_sustained_levels(tone(0.1, 15000, 40), SAMPLE_RATE)

    held = HELD_FULL_SCALE_TONE_DBFS - 20
    assert levels.tweeter_fast == pytest.approx(held, abs=0.05)
    assert levels.tweeter_slow == pytest.approx(held + 10 * math.log10(1 - math.exp(-2)), abs=0.05)
    assert levels.woofer_fast == pytest.approx(held - butterworth_loss_db(15000), abs=0.05)
    assert levels.woofer_slow < levels.woofer_fast


def test_the_fast_levels_are_those_of_the_band_measurements():
    signal = numpy.concatenate([tone(0.5, 300, 3), tone(0.2, 6000, 2), numpy.zeros(SAMPLE_RATE)])

    levels = measure_sustained_levels(signal, SAMPLE_RATE)

    assert levels.woofer_fast == woofer_fast_dbfs(signal)
    assert levels.tweeter_fast == tweeter_fast_dbfs(signal)


def test_a_short_burst_reads_far_lower_on_the_slow_average():
    # level-limits.md, Why two averages: the slow average barely sees one second.
    burst = numpy.concatenate([tone(1.0, 100, 1), numpy.zeros(SAMPLE_RATE)])

    levels = measure_sustained_levels(burst, SAMPLE_RATE)

    expected = HELD_FULL_SCALE_TONE_DBFS + 10 * math.log10(1 - math.exp(-1 / 20))
    assert levels.woofer_slow == pytest.approx(expected, abs=0.05)
    assert levels.woofer_fast - levels.woofer_slow > 10


def test_silence_reads_minus_infinity_on_all_four():
    for frames in (0, 480):
        levels = measure_sustained_levels(numpy.zeros(frames), SAMPLE_RATE)
        assert levels == SustainedLevels(-math.inf, -math.inf, -math.inf, -math.inf)


def test_the_measurement_takes_one_speaker_signal_only():
    with pytest.raises(ValueError):
        measure_sustained_levels(numpy.zeros((480, 2)), SAMPLE_RATE)
