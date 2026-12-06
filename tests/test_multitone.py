"""A fixed-level multitone, many steady tones at once for the distortion audit, is
checked as the combined waveform before it plays (#31, D-08, P-22, P-27, P-28).
Offline waveforms only; nothing plays."""

import math

import numpy
import pytest

from speaker_correction.fixed_level import CheckedTestSignal, SignalRefused, rms_level_dbfs
from speaker_correction.multitone import (
    Multitone,
    component_levels_dbfs,
    generate_multitone,
    multitone_waveform,
)
from speaker_correction.precheck import STARTING_SUSTAINED_LIMITS, cold_state, precheck

SAMPLE_RATE = 48000
LIMITS = STARTING_SUSTAINED_LIMITS


def one_speaker(tones: Multitone, sample_rate: float = SAMPLE_RATE) -> CheckedTestSignal:
    return generate_multitone(tones, sample_rate, limits=LIMITS, history=cold_state(sample_rate, 1))


def tone_rms(samples: numpy.ndarray, sample_rate: float, frequency: float) -> float:
    """The RMS level in dBFS of the component at `frequency`, read from the Fourier
    bin it sits on exactly (the signal holds a whole number of its periods)."""
    spectrum = numpy.fft.rfft(samples)
    bin_ = round(frequency * samples.size / sample_rate)
    assert bin_ * sample_rate / samples.size == pytest.approx(frequency, abs=1e-9)
    amplitude = 2 * abs(spectrum[bin_]) / samples.size
    return 20 * math.log10(amplitude / math.sqrt(2))


AUDIT = Multitone(
    frequencies_hz=(100.0, 315.5, 1000.0, 3150.0, 8000.0),
    relative_levels_db=(0.0, -3.0, -6.0, -12.0, -20.0),
    duration_s=10.0,
    level_dbfs=-20.0,
    fade_s=0.0,
)
"""A made-up audit tone set: each frequency a whole number of periods in 10 s, the
relative levels falling towards the tweeter, as a music-shaped multitone does."""


def test_the_components_are_the_supplied_frequencies_and_relative_levels_at_a_fixed_total_rms():
    checked = one_speaker(AUDIT)
    samples = checked.samples
    assert samples.shape == (10 * SAMPLE_RATE,)
    assert checked.level_dbfs == -20.0
    assert rms_level_dbfs(samples) == pytest.approx(-20.0, abs=1e-9)

    levels = [tone_rms(samples, SAMPLE_RATE, f) for f in AUDIT.frequencies_hz]
    expected = component_levels_dbfs(AUDIT)
    assert levels == pytest.approx(list(expected), abs=1e-9)
    # Relative to the first tone, each is at its supplied relative level.
    assert [level - levels[0] for level in levels] == pytest.approx(
        list(AUDIT.relative_levels_db), abs=1e-9
    )
    # The tones' powers add up to the total.
    total = 10 * math.log10(sum(10 ** (level / 10) for level in levels))
    assert total == pytest.approx(-20.0, abs=1e-9)

    # Nothing else is in the signal: all its power is on the five bins.
    power = numpy.abs(numpy.fft.rfft(samples)) ** 2
    bins = [round(f * samples.size / SAMPLE_RATE) for f in AUDIT.frequencies_hz]
    assert numpy.sum(power[bins]) / numpy.sum(power) == pytest.approx(1.0, abs=1e-12)


def test_the_fixed_level_does_not_depend_on_the_relative_levels_scale():
    louder = Multitone(
        AUDIT.frequencies_hz,
        tuple(level + 10 for level in AUDIT.relative_levels_db),
        AUDIT.duration_s,
        AUDIT.level_dbfs,
        fade_s=0.0,
    )
    assert numpy.allclose(one_speaker(louder).samples, one_speaker(AUDIT).samples, atol=1e-15)
    assert component_levels_dbfs(louder) == pytest.approx(component_levels_dbfs(AUDIT))


def test_the_component_levels_are_the_total_shared_by_relative_power():
    levels = component_levels_dbfs(
        Multitone((1000.0, 2000.0), (0.0, 0.0), duration_s=1.0, level_dbfs=-20.0)
    )
    assert levels == pytest.approx((-20 - 10 * math.log10(2),) * 2)


def test_the_fades_start_and_end_at_zero_and_the_rms_level_counts_them():
    tones = Multitone((440.0, 1000.0), (0.0, 0.0), duration_s=2.0, level_dbfs=-20.0)
    samples = one_speaker(tones).samples
    assert samples[0] == 0.0
    assert abs(samples[-1]) < 1e-3
    assert rms_level_dbfs(samples) == pytest.approx(-20.0, abs=1e-9)


def test_the_default_phases_keep_the_crest_factor_low():
    frequencies = tuple(100.0 * k for k in range(1, 21))
    spread = multitone_waveform(
        Multitone(frequencies, (0.0,) * 20, 1.0, -20.0, fade_s=0.0), SAMPLE_RATE
    )
    aligned = multitone_waveform(
        Multitone(frequencies, (0.0,) * 20, 1.0, -20.0, fade_s=0.0, phases_rad=(0.0,) * 20),
        SAMPLE_RATE,
    )
    assert math.sqrt(numpy.mean(spread**2)) == pytest.approx(1.0, rel=1e-12)
    # Twenty cosines in phase reach sqrt(2 * 20) = 6.3 times their RMS.
    assert numpy.max(numpy.abs(aligned)) == pytest.approx(math.sqrt(40), rel=1e-9)
    assert numpy.max(numpy.abs(spread)) < 2.5


def test_the_waveform_is_the_same_each_time():
    assert numpy.array_equal(
        multitone_waveform(AUDIT, SAMPLE_RATE), multitone_waveform(AUDIT, SAMPLE_RATE)
    )


def test_the_checked_multitone_carries_the_precheck_verdict_on_exactly_its_samples():
    history = cold_state(SAMPLE_RATE, 1)
    checked = generate_multitone(AUDIT, SAMPLE_RATE, limits=LIMITS, history=history)
    assert checked.verdict.plays
    assert not checked.samples.flags.writeable
    again = precheck(checked.samples, SAMPLE_RATE, LIMITS, history)
    assert again.plays
    assert checked.verdict.projected == again.projected


# Two held tweeter tones. Each alone may be held at -27 dBFS (level-limits.md, Tones
# and bursts: 5 kHz and above, tweeter slow); a minute at -28 passes. Together, at
# the same level each, they total 3 dB more and load the tweeter past its slow limit.
TWEETER_TONES = (5000.0, 8000.0)
EACH_DBFS = -28.0
COMBINED_DBFS = EACH_DBFS + 10 * math.log10(2)


def test_tones_that_pass_on_their_own_are_refused_when_combined_on_the_tweeter_slow_average():
    for frequency in TWEETER_TONES:
        alone = one_speaker(Multitone((frequency,), (0.0,), duration_s=60.0, level_dbfs=EACH_DBFS))
        assert alone.verdict.plays

    together = Multitone(TWEETER_TONES, (0.0, 0.0), duration_s=60.0, level_dbfs=COMBINED_DBFS)
    assert component_levels_dbfs(together) == pytest.approx((EACH_DBFS, EACH_DBFS))
    with pytest.raises(SignalRefused) as refused:
        one_speaker(together)
    failures = refused.value.failures
    assert {(f.band, f.average) for f in failures} == {("tweeter", "slow")}
    assert not any(f.full_scale for f in failures)
    # The refused samples are the combined waveform, at the combined level.
    assert rms_level_dbfs(refused.value.samples) == pytest.approx(COMBINED_DBFS, abs=1e-9)


def test_tones_whose_peaks_pass_on_their_own_are_refused_for_the_combined_peak():
    # Ten woofer-band tones, short enough that the averages stay low. Each alone at
    # -16 dBFS peaks at 0.22; started in phase, together they add to 2.2.
    frequencies = tuple(100.0 * k for k in range(1, 11))
    each = -16.0
    for frequency in frequencies:
        alone = one_speaker(
            Multitone((frequency,), (0.0,), 0.1, each, fade_s=0.0, phases_rad=(0.0,))
        )
        assert alone.verdict.plays
        assert numpy.max(numpy.abs(alone.samples)) < 0.25
    together = Multitone(
        frequencies, (0.0,) * 10, 0.1, each + 10.0, fade_s=0.0, phases_rad=(0.0,) * 10
    )
    with pytest.raises(SignalRefused) as refused:
        one_speaker(together)
    failures = refused.value.failures
    assert {f.limit for f in failures} >= {"sample peak"}
    assert all(f.full_scale for f in failures)
    assert numpy.max(numpy.abs(refused.value.samples)) == pytest.approx(
        10 * math.sqrt(2) * 10 ** (each / 20), rel=1e-9
    )


def test_the_multitone_plays_on_the_speakers_named():
    tones = Multitone((440.0, 1000.0), (0.0, -6.0), duration_s=2.0, level_dbfs=-20.0)
    right = generate_multitone(
        tones, SAMPLE_RATE, limits=LIMITS, history=cold_state(SAMPLE_RATE, 2), speakers=(1,)
    )
    assert right.samples.shape == (2 * SAMPLE_RATE, 2)
    assert numpy.all(right.samples[:, 0] == 0)
    assert rms_level_dbfs(right.samples[:, 1]) == pytest.approx(-20.0, abs=1e-9)
    both = generate_multitone(tones, SAMPLE_RATE, limits=LIMITS, history=cold_state(SAMPLE_RATE, 2))
    assert numpy.array_equal(both.samples[:, 0], both.samples[:, 1])
    assert numpy.array_equal(both.samples[:, 1], right.samples[:, 1])


@pytest.mark.parametrize(
    "tones, sample_rate",
    [
        (Multitone((), (), 1.0, -20.0), SAMPLE_RATE),
        (Multitone((1000.0,), (0.0, 0.0), 1.0, -20.0), SAMPLE_RATE),
        (Multitone((1000.0, 1000.0), (0.0, 0.0), 1.0, -20.0), SAMPLE_RATE),
        (Multitone((40.0,), (0.0,), 1.0, -20.0), SAMPLE_RATE),
        (Multitone((24_000.0,), (0.0,), 1.0, -20.0), SAMPLE_RATE),
        (Multitone((math.nan,), (0.0,), 1.0, -20.0), SAMPLE_RATE),
        (Multitone((1000.0,), (math.inf,), 1.0, -20.0), SAMPLE_RATE),
        (Multitone((1000.0,), (0.0,), 0.0, -20.0), SAMPLE_RATE),
        (Multitone((1000.0,), (0.0,), math.inf, -20.0), SAMPLE_RATE),
        (Multitone((1000.0,), (0.0,), 1.0, math.nan), SAMPLE_RATE),
        (Multitone((1000.0,), (0.0,), 1.0, -20.0, fade_s=-0.01), SAMPLE_RATE),
        (Multitone((1000.0,), (0.0,), 1.0, -20.0, fade_s=0.6), SAMPLE_RATE),
        (Multitone((1000.0,), (0.0,), 1.0, -20.0, phases_rad=(0.0, 0.0)), SAMPLE_RATE),
        (Multitone((1000.0,), (0.0,), 1.0, -20.0, phases_rad=(math.nan,)), SAMPLE_RATE),
        (Multitone((1000.0,), (0.0,), 1.0, -20.0), 0),
    ],
)
def test_impossible_settings_are_refused_before_anything_is_checked(tones, sample_rate):
    with pytest.raises(ValueError):
        generate_multitone(tones, sample_rate, limits=LIMITS, history=cold_state(SAMPLE_RATE, 1))


@pytest.mark.parametrize("speakers", [(2,), ()])
def test_speakers_outside_the_history_are_refused(speakers):
    with pytest.raises(ValueError):
        generate_multitone(
            Multitone((1000.0,), (0.0,), 1.0, -20.0),
            SAMPLE_RATE,
            limits=LIMITS,
            history=cold_state(SAMPLE_RATE, 2),
            speakers=speakers,
        )
