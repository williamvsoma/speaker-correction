"""Generated test signals are set to their requested fixed RMS level and checked
before they play (#25, P-22, P-27, P-28, P-35). Offline waveforms only; nothing plays."""

import math

import numpy
import pytest

from speaker_correction.fixed_level import (
    CheckedTestSignal,
    SignalRefused,
    prepare_test_signal,
    rms_level_dbfs,
)
from speaker_correction.precheck import (
    STARTING_SUSTAINED_LIMITS,
    TWEETER_SLOW_LIMIT_DBFS,
    advance_silence,
    cold_state,
    precheck,
)

SAMPLE_RATE = 48000
LIMITS = STARTING_SUSTAINED_LIMITS


def tone(frequency: float, seconds: float, amplitude: float = 1.0) -> numpy.ndarray:
    t = numpy.arange(round(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    return amplitude * numpy.sin(2 * numpy.pi * frequency * t)


def faded(samples: numpy.ndarray, fade: int) -> numpy.ndarray:
    envelope = numpy.ones(samples.shape[0])
    ramp = 0.5 - 0.5 * numpy.cos(numpy.pi * numpy.arange(fade) / fade)
    envelope[:fade] = ramp
    envelope[samples.shape[0] - fade :] = ramp[::-1]
    return envelope * samples


def click_train(seconds: float, every: int = 4800) -> numpy.ndarray:
    """One full-height sample every 0.1 s: a crest factor of sqrt(every), 36.8 dB."""
    clicks = numpy.zeros(round(seconds * SAMPLE_RATE))
    clicks[every // 2 :: every] = 1.0
    return clicks


def test_the_rms_convention_reads_a_full_scale_tone_at_minus_3_dbfs():
    assert rms_level_dbfs(tone(1000, 1)) == pytest.approx(-3.0103, abs=1e-3)
    assert rms_level_dbfs(numpy.zeros(10)) == -math.inf


@pytest.mark.parametrize("level", [-40.0, -30.0, -20.0])
def test_a_generated_signal_comes_out_at_the_requested_rms_level(level):
    waveform = faded(tone(1000, 2, amplitude=0.37), 2400)
    checked = prepare_test_signal(
        waveform, level, SAMPLE_RATE, limits=LIMITS, history=cold_state(SAMPLE_RATE, 1)
    )
    assert isinstance(checked, CheckedTestSignal)
    assert rms_level_dbfs(checked.samples) == pytest.approx(level, abs=1e-9)
    assert checked.level_dbfs == level
    # Only the level changes: the shape is the generator's.
    numpy.testing.assert_allclose(
        checked.samples / numpy.max(numpy.abs(checked.samples)),
        waveform / numpy.max(numpy.abs(waveform)),
        rtol=0,
        atol=1e-12,
    )


def test_each_speaker_s_channel_is_at_the_level_and_a_silent_one_stays_silent():
    left = faded(tone(500, 1, amplitude=0.1), 2400)
    right = faded(tone(2000, 1, amplitude=0.9), 2400)
    checked = prepare_test_signal(
        numpy.column_stack([left, right]),
        -30.0,
        SAMPLE_RATE,
        limits=LIMITS,
        history=cold_state(SAMPLE_RATE),
    )
    assert rms_level_dbfs(checked.samples[:, 0]) == pytest.approx(-30.0, abs=1e-9)
    assert rms_level_dbfs(checked.samples[:, 1]) == pytest.approx(-30.0, abs=1e-9)

    one_sided = prepare_test_signal(
        numpy.column_stack([left, numpy.zeros(left.size)]),
        -30.0,
        SAMPLE_RATE,
        limits=LIMITS,
        history=cold_state(SAMPLE_RATE),
    )
    assert rms_level_dbfs(one_sided.samples[:, 0]) == pytest.approx(-30.0, abs=1e-9)
    assert not numpy.any(one_sided.samples[:, 1])


def test_the_returned_waveform_is_exactly_what_the_pre_check_passed():
    waveform = faded(tone(1000, 2), 2400)
    history = cold_state(SAMPLE_RATE, 1)
    checked = prepare_test_signal(waveform, -30.0, SAMPLE_RATE, limits=LIMITS, history=history)
    verdict = precheck(checked.samples, SAMPLE_RATE, LIMITS, history)
    assert verdict.plays and checked.verdict.plays
    assert checked.verdict.projected == verdict.projected
    assert not checked.samples.flags.writeable
    assert numpy.max(numpy.abs(checked.samples)) <= 1.0


def test_a_high_crest_factor_signal_at_its_level_but_over_full_scale_is_refused_for_its_peak():
    # Clicks at -30 dBFS RMS need peaks of 10^((36.8 - 30) / 20), about 2.2x full scale.
    with pytest.raises(SignalRefused) as refused:
        prepare_test_signal(
            click_train(1), -30.0, SAMPLE_RATE, limits=LIMITS, history=cold_state(SAMPLE_RATE, 1)
        )
    failures = refused.value.failures
    assert failures and all(failure.full_scale for failure in failures)
    assert {failure.limit for failure in failures} == {"sample peak", "true peak"}
    sample_peak = next(failure for failure in failures if failure.limit == "sample peak")
    assert sample_peak.excess_db == pytest.approx(-30.0 + 10 * math.log10(4800), abs=1e-6)
    # The refused samples reach the requested level: the peak is the reason, not the level.
    assert rms_level_dbfs(refused.value.samples) == pytest.approx(-30.0, abs=1e-9)
    assert not refused.value.verdict.plays
    assert "sample peak exceeds its limit" in str(refused.value)


def test_a_sustained_failure_is_refused():
    # 60 s of 15 kHz at -25.5 dBFS reaches about -25.7 on the tweeter's slow average.
    waveform = faded(tone(15000, 60), 4800)
    with pytest.raises(SignalRefused) as refused:
        prepare_test_signal(
            waveform, -25.5, SAMPLE_RATE, limits=LIMITS, history=cold_state(SAMPLE_RATE, 1)
        )
    (failure,) = refused.value.failures
    assert (failure.band, failure.average) == ("tweeter", "slow")
    assert failure.limit_dbfs == TWEETER_SLOW_LIMIT_DBFS
    assert failure.excess_db > 0


def test_the_playback_history_counts():
    # #19's fixture: 20 s of 15 kHz at -25.5 dBFS plays cold and is refused straight
    # after itself, then plays again after a long rest.
    waveform = faded(tone(15000, 20), 4800)
    first = prepare_test_signal(
        waveform, -25.5, SAMPLE_RATE, limits=LIMITS, history=cold_state(SAMPLE_RATE, 1)
    )
    with pytest.raises(SignalRefused) as refused:
        prepare_test_signal(
            waveform, -25.5, SAMPLE_RATE, limits=LIMITS, history=first.verdict.projected
        )
    assert refused.value.failures[0].average == "slow"
    rested = advance_silence(first.verdict.projected, 60)
    prepare_test_signal(waveform, -25.5, SAMPLE_RATE, limits=LIMITS, history=rested)


def test_the_generator_s_waveform_and_history_are_left_as_they_were():
    waveform = faded(tone(1000, 1, amplitude=0.5), 2400)
    before = waveform.copy()
    history = cold_state(SAMPLE_RATE, 1)
    prepare_test_signal(waveform, -30.0, SAMPLE_RATE, limits=LIMITS, history=history)
    numpy.testing.assert_array_equal(waveform, before)
    assert history == cold_state(SAMPLE_RATE, 1)


@pytest.mark.parametrize(
    "waveform, level",
    [
        (numpy.zeros(4800), -30.0),
        (numpy.array([0.1, numpy.nan, 0.1]), -30.0),
        (numpy.array([0.1, numpy.inf, 0.1]), -30.0),
        (tone(1000, 0.1), math.nan),
        (tone(1000, 0.1), math.inf),
        (tone(1000, 0.1), -math.inf),
        (numpy.zeros(0), -30.0),
    ],
)
def test_a_silent_or_non_finite_signal_or_level_is_an_error(waveform, level):
    with pytest.raises(ValueError):
        prepare_test_signal(
            waveform, level, SAMPLE_RATE, limits=LIMITS, history=cold_state(SAMPLE_RATE, 1)
        )


def test_a_generator_may_say_what_rms_its_level_refers_to():
    # A faded tone burst's level is its tone's: the fades do not raise the tone.
    waveform = faded(tone(1000, 0.1, amplitude=math.sqrt(2)), 480)
    checked = prepare_test_signal(
        numpy.column_stack([waveform, numpy.zeros_like(waveform)]),
        -20.0,
        SAMPLE_RATE,
        limits=LIMITS,
        history=cold_state(SAMPLE_RATE),
        reference_rms=1.0,
    )
    assert numpy.max(numpy.abs(checked.samples[:, 0])) == pytest.approx(
        math.sqrt(2) * 10 ** (-20 / 20), rel=1e-12
    )
    assert numpy.all(checked.samples[:, 1] == 0)
    assert rms_level_dbfs(checked.samples[:, 0]) < -20.0
    assert rms_level_dbfs(checked.samples[480:-480, 0]) == pytest.approx(-20.0, abs=1e-9)


@pytest.mark.parametrize("reference_rms", [0.0, -1.0, math.nan, math.inf])
def test_a_reference_rms_that_is_not_a_positive_number_is_an_error(reference_rms):
    with pytest.raises(ValueError):
        prepare_test_signal(
            tone(1000, 0.1),
            -30.0,
            SAMPLE_RATE,
            limits=LIMITS,
            history=cold_state(SAMPLE_RATE, 1),
            reference_rms=reference_rms,
        )
