"""Short tone bursts at a fixed level, for the level check below the crossover, are
checked before they play (#27, D-22, D-24, P-22, P-27, P-28).
Offline waveforms only; nothing plays."""

import math

import numpy
import pytest

from speaker_correction.fixed_level import CheckedTestSignal, SignalRefused, rms_level_dbfs
from speaker_correction.precheck import (
    STARTING_SUSTAINED_LIMITS,
    advance_silence,
    cold_state,
    precheck,
)
from speaker_correction.tone_burst import (
    LOWEST_FREQUENCY_HZ,
    ToneBurst,
    generate_tone_burst,
    tone_burst_waveform,
)
from speaker_correction.true_peak import true_peak

SAMPLE_RATE = 48000
LIMITS = STARTING_SUSTAINED_LIMITS

FULL_SCALE_TONE_DBFS = 20 * math.log10(1 / math.sqrt(2))
"""GLOSSARY.md, RMS level: a steady tone whose peaks touch full scale reads -3 dBFS."""


def one_speaker(burst: ToneBurst, sample_rate: float = SAMPLE_RATE) -> CheckedTestSignal:
    return generate_tone_burst(
        burst, sample_rate, limits=LIMITS, history=cold_state(sample_rate, 1)
    )


def steady(burst: ToneBurst, samples: numpy.ndarray, sample_rate: float) -> numpy.ndarray:
    """The samples between the fades: the burst at its full level."""
    fade = round(burst.fade_s * sample_rate)
    return samples[fade : samples.size - fade]


def zero_crossing_frequency(samples: numpy.ndarray, sample_rate: float) -> float:
    """The tone's frequency read from where it crosses zero, interpolated between
    samples: half a cycle between neighbouring crossings."""
    sign = numpy.signbit(samples)
    k = numpy.nonzero(sign[1:] != sign[:-1])[0]
    crossings = k + samples[k] / (samples[k] - samples[k + 1])
    half_periods = numpy.diff(crossings)
    return sample_rate / (2 * float(numpy.mean(half_periods)))


@pytest.mark.parametrize("sample_rate", [44100, 48000, 96000])
@pytest.mark.parametrize(
    "frequency_hz, duration_s, level_dbfs",
    [(100.0, 0.1, -6.0), (500.0, 0.2, -10.0), (1000.0, 0.05, -4.0), (2000.0, 0.1, -20.0)],
)
def test_the_burst_has_the_requested_duration_frequency_and_fixed_level(
    sample_rate, frequency_hz, duration_s, level_dbfs
):
    burst = ToneBurst(frequency_hz=frequency_hz, duration_s=duration_s, level_dbfs=level_dbfs)
    checked = one_speaker(burst, sample_rate)
    samples = checked.samples
    assert samples.shape == (round(duration_s * sample_rate),)
    assert checked.level_dbfs == level_dbfs
    during = steady(burst, samples, sample_rate)
    assert zero_crossing_frequency(during, sample_rate) == pytest.approx(frequency_hz, rel=1e-4)
    # The level during the burst is the tone's: its peaks stand 3.01 dB above it,
    # and over whole cycles its RMS level is the level asked for.
    amplitude = math.sqrt(2) * 10 ** (level_dbfs / 20)
    assert numpy.max(numpy.abs(during)) == pytest.approx(amplitude, rel=1e-3)
    period = sample_rate / frequency_hz
    cycles = int(during.size // period)
    whole = during[: round(cycles * period)]
    assert rms_level_dbfs(whole) == pytest.approx(level_dbfs, abs=0.02)


def test_the_burst_is_the_tone_itself_starting_and_ending_at_zero():
    burst = ToneBurst(frequency_hz=440.0, duration_s=0.1, level_dbfs=-12.0)
    samples = one_speaker(burst).samples
    t = numpy.arange(samples.size) / SAMPLE_RATE
    tone = math.sqrt(2) * 10 ** (-12.0 / 20) * numpy.sin(2 * numpy.pi * 440.0 * t)
    assert numpy.allclose(steady(burst, samples, SAMPLE_RATE), steady(burst, tone, SAMPLE_RATE))
    assert samples[0] == 0.0
    assert abs(samples[-1]) < 1e-3
    fade = round(burst.fade_s * SAMPLE_RATE)
    assert numpy.all(numpy.abs(samples[:fade]) <= numpy.abs(tone[:fade]) + 1e-15)


def test_a_burst_whose_peaks_touch_full_scale_passes_for_a_tenth_of_a_second():
    # level-limits.md, Tones and bursts: a 0.1 s burst in the woofer band may reach
    # full scale, a tone whose peaks touch 1.0 (-3.01 dBFS RMS).
    history = cold_state(SAMPLE_RATE, 1)
    burst = ToneBurst(frequency_hz=500.0, duration_s=0.1, level_dbfs=-3.02)
    checked = generate_tone_burst(burst, SAMPLE_RATE, limits=LIMITS, history=history)
    assert checked.verdict.plays
    assert not checked.samples.flags.writeable
    assert true_peak(checked.samples) <= 1.0
    assert true_peak(checked.samples) > 10 ** (-0.02 / 20)
    again = precheck(checked.samples, SAMPLE_RATE, LIMITS, history)
    assert again.plays
    assert checked.verdict.projected == again.projected


def test_the_same_burst_a_little_louder_is_refused_for_its_peak():
    with pytest.raises(SignalRefused) as refused:
        one_speaker(ToneBurst(frequency_hz=500.0, duration_s=0.1, level_dbfs=-2.9))
    failures = refused.value.failures
    assert {f.limit for f in failures} == {"sample peak", "true peak"}
    assert all(f.full_scale for f in failures)
    assert refused.value.level_dbfs == -2.9


def test_a_fifth_of_a_second_passes_at_the_tables_level_and_is_refused_above_it():
    # level-limits.md, Tones and bursts: 0.2 s in the woofer band at -4.5 dBFS.
    passing = one_speaker(ToneBurst(frequency_hz=500.0, duration_s=0.2, level_dbfs=-4.5))
    assert passing.verdict.plays
    with pytest.raises(SignalRefused) as refused:
        one_speaker(ToneBurst(frequency_hz=500.0, duration_s=0.2, level_dbfs=-4.0))
    failures = refused.value.failures
    assert [(f.band, f.average) for f in failures] == [("woofer", "fast")]
    assert failures[0].excess_db == pytest.approx(0.39, abs=0.02)
    assert not any(f.full_scale for f in failures)


def test_a_burst_near_the_crossover_is_held_by_the_tweeter_band():
    # Between 1 and 2.6 kHz the gentle filter counts part of the tone into the
    # tweeter band (level-limits.md), so a 2 kHz burst at full scale is refused there.
    with pytest.raises(SignalRefused) as refused:
        one_speaker(ToneBurst(frequency_hz=2000.0, duration_s=0.1, level_dbfs=-3.02))
    assert {f.band for f in refused.value.failures} == {"tweeter"}
    assert one_speaker(ToneBurst(frequency_hz=2000.0, duration_s=0.1, level_dbfs=-14.0))


def test_the_bursts_before_it_count_through_the_history():
    # The level check raises the level in steps; each step is checked from what the
    # earlier ones left (P-27). A 0.2 s full-level burst passes cold, but not right
    # after another, and again after a rest.
    burst = ToneBurst(frequency_hz=500.0, duration_s=0.2, level_dbfs=-4.6)
    first = one_speaker(burst)
    with pytest.raises(SignalRefused):
        generate_tone_burst(burst, SAMPLE_RATE, limits=LIMITS, history=first.verdict.projected)
    rested = advance_silence(first.verdict.projected, 5.0)
    assert generate_tone_burst(burst, SAMPLE_RATE, limits=LIMITS, history=rested).verdict.plays


def test_the_burst_plays_on_the_speakers_named():
    burst = ToneBurst(frequency_hz=250.0, duration_s=0.1, level_dbfs=-10.0)
    left = generate_tone_burst(
        burst, SAMPLE_RATE, limits=LIMITS, history=cold_state(SAMPLE_RATE, 2), speakers=(0,)
    )
    assert left.samples.shape == (round(0.1 * SAMPLE_RATE), 2)
    assert numpy.all(left.samples[:, 1] == 0)
    both = generate_tone_burst(
        burst, SAMPLE_RATE, limits=LIMITS, history=cold_state(SAMPLE_RATE, 2)
    )
    assert numpy.array_equal(both.samples[:, 0], both.samples[:, 1])
    assert numpy.array_equal(both.samples[:, 0], left.samples[:, 0])
    assert numpy.array_equal(both.samples[:, 0], one_speaker(burst).samples)


def test_the_waveform_before_its_level_is_set_is_a_tone_of_rms_one():
    burst = ToneBurst(frequency_hz=1000.0, duration_s=0.1, level_dbfs=-10.0)
    waveform = tone_burst_waveform(burst, SAMPLE_RATE)
    assert waveform.shape == (round(0.1 * SAMPLE_RATE),)
    assert numpy.max(numpy.abs(waveform)) == pytest.approx(math.sqrt(2), rel=1e-6)
    # 1 kHz at 48 kHz: 48 samples per cycle, so the steady part holds whole cycles.
    assert math.sqrt(numpy.mean(steady(burst, waveform, SAMPLE_RATE) ** 2)) == pytest.approx(
        1.0, rel=1e-12
    )


@pytest.mark.parametrize(
    "burst, sample_rate",
    [
        (ToneBurst(2600.0, 0.1, -20.0), SAMPLE_RATE),  # the tweeter's range: noise, not tones
        (ToneBurst(5000.0, 0.1, -20.0), SAMPLE_RATE),
        (ToneBurst(LOWEST_FREQUENCY_HZ - 1, 0.1, -20.0), SAMPLE_RATE),  # below 45 Hz
        (ToneBurst(0.0, 0.1, -20.0), SAMPLE_RATE),
        (ToneBurst(math.nan, 0.1, -20.0), SAMPLE_RATE),
        (ToneBurst(500.0, 0.0, -20.0), SAMPLE_RATE),
        (ToneBurst(500.0, math.inf, -20.0), SAMPLE_RATE),
        (ToneBurst(500.0, 0.004, -20.0), SAMPLE_RATE),  # nothing left between the fades
        (ToneBurst(500.0, 0.1, math.nan), SAMPLE_RATE),
        (ToneBurst(500.0, 0.1, -20.0, fade_s=-0.001), SAMPLE_RATE),
        (ToneBurst(500.0, 0.1, -20.0, fade_s=0.05), SAMPLE_RATE),
        (ToneBurst(500.0, 0.1, -20.0), 0),
        (ToneBurst(2000.0, 0.1, -20.0), 4000),  # not below half the sample rate
    ],
)
def test_impossible_settings_are_refused_before_anything_is_checked(burst, sample_rate):
    with pytest.raises(ValueError):
        generate_tone_burst(burst, sample_rate, limits=LIMITS, history=cold_state(SAMPLE_RATE, 1))


def test_speakers_outside_the_history_are_refused():
    burst = ToneBurst(500.0, 0.1, -20.0)
    with pytest.raises(ValueError):
        generate_tone_burst(
            burst, SAMPLE_RATE, limits=LIMITS, history=cold_state(SAMPLE_RATE, 1), speakers=(1,)
        )
    with pytest.raises(ValueError):
        generate_tone_burst(
            burst, SAMPLE_RATE, limits=LIMITS, history=cold_state(SAMPLE_RATE, 2), speakers=()
        )
