"""Music-shaped noise at a fixed level, for the level check's tweeter portion, is
checked before it plays (#28, D-22, P-22, P-27, P-28).
Offline waveforms only; nothing plays."""

import math

import numpy
import pytest

from speaker_correction.fixed_level import CheckedTestSignal, SignalRefused, rms_level_dbfs
from speaker_correction.music_shaped_noise import (
    MusicShapedNoise,
    generate_music_shaped_noise,
    music_shaped_noise_waveform,
    music_spectrum_db,
)
from speaker_correction.precheck import STARTING_SUSTAINED_LIMITS, cold_state, precheck
from speaker_correction.sustained import tweeter_band, woofer_band
from speaker_correction.true_peak import true_peak

SAMPLE_RATE = 48000
LIMITS = STARTING_SUSTAINED_LIMITS


def one_speaker(noise: MusicShapedNoise, sample_rate: float = SAMPLE_RATE) -> CheckedTestSignal:
    return generate_music_shaped_noise(
        noise, sample_rate, limits=LIMITS, history=cold_state(sample_rate, 1)
    )


def spectrum(samples: numpy.ndarray, sample_rate: float) -> tuple[numpy.ndarray, numpy.ndarray]:
    power = numpy.abs(numpy.fft.rfft(samples)) ** 2
    return numpy.fft.rfftfreq(samples.size, 1 / sample_rate), power


def share_between(samples: numpy.ndarray, sample_rate: float, low: float, high: float) -> float:
    """The share of the samples' power from `low` up to (not including) `high` Hz."""
    frequency, power = spectrum(samples, sample_rate)
    return float(numpy.sum(power[(frequency >= low) & (frequency < high)]) / numpy.sum(power))


def power_per_hertz_db(samples: numpy.ndarray, sample_rate: float, low: float, high: float):
    frequency, power = spectrum(samples, sample_rate)
    return 10 * math.log10(float(numpy.mean(power[(frequency >= low) & (frequency < high)])))


def test_the_spectrum_is_elowsson_and_friberg_fit_joined_at_94_hz():
    # level-limits.md, Step 2: equations 5 and 6 on 60 bins per octave from 30 Hz,
    # equation 5's first coefficient negative, the two meeting within 0.03 dB.
    join = 30.0 * 2 ** (99 / 60)
    below, above = music_spectrum_db(numpy.array([join * (1 - 1e-9), join]))
    assert abs(below - above) < 0.03
    x = 1.0
    assert music_spectrum_db(numpy.array([30.0]))[0] == pytest.approx(
        -0.000907 * x**2 + 0.256 * x - 32.942, abs=1e-9
    )
    x = 1 + 60 * math.log2(1000 / 30)
    assert music_spectrum_db(numpy.array([1000.0]))[0] == pytest.approx(
        -0.000183 * x**2 + 0.0213 * x - 16.735, abs=1e-9
    )


@pytest.mark.parametrize(
    "centre_hz, slope_db_per_octave",
    # Elowsson and Friberg, Table 1: the fit's slope at each centre frequency.
    [(200, -2.350), (400, -3.668), (800, -4.985), (1600, -6.303), (3200, -7.621), (6400, -8.938)],
)
def test_the_noise_falls_per_octave_as_the_average_music_spectrum(centre_hz, slope_db_per_octave):
    samples = one_speaker(MusicShapedNoise(duration_s=10.0, level_dbfs=-20.0)).samples
    width = 2 ** (1 / 24)
    low = centre_hz * 2**-0.25
    high = centre_hz * 2**0.25
    rise = power_per_hertz_db(samples, SAMPLE_RATE, high / width, high * width) - (
        power_per_hertz_db(samples, SAMPLE_RATE, low / width, low * width)
    )
    assert 2 * rise == pytest.approx(slope_db_per_octave, abs=0.15)


def test_the_tweeter_band_holds_the_share_of_power_music_puts_there():
    samples = one_speaker(MusicShapedNoise(duration_s=20.0, level_dbfs=-20.0)).samples
    # level-limits.md, Step 2: the fitted curve from 30 Hz to 15.7 kHz puts 13.6 dB
    # (4.4%) above a sharp cut at 2.6 kHz, 12.6 dB through the check's filter, and
    # the woofer band 0.2 dB below the whole.
    sharp = share_between(samples, SAMPLE_RATE, 2600.0, SAMPLE_RATE)
    assert 10 * math.log10(sharp) == pytest.approx(-13.6, abs=0.1)
    tweeter = rms_level_dbfs(tweeter_band(samples, SAMPLE_RATE)) - rms_level_dbfs(samples)
    assert tweeter == pytest.approx(-12.6, abs=0.1)
    woofer = rms_level_dbfs(woofer_band(samples, SAMPLE_RATE)) - rms_level_dbfs(samples)
    assert woofer == pytest.approx(-0.2, abs=0.1)
    # The research note's integration from 94 Hz gave about 5%; this gives 4.7%.
    from_94 = share_between(samples, SAMPLE_RATE, 2600.0, SAMPLE_RATE) / share_between(
        samples, SAMPLE_RATE, 94.0, SAMPLE_RATE
    )
    assert from_94 == pytest.approx(0.047, abs=0.002)
    # Nothing outside the fit's range, 30 Hz to 15.7 kHz, but the fades' trace.
    assert share_between(samples, SAMPLE_RATE, 0.0, 25.0) < 1e-4
    assert share_between(samples, SAMPLE_RATE, 16_500.0, SAMPLE_RATE) < 1e-4


def test_the_tweeter_portion_keeps_music_s_shape_above_the_crossover_only():
    noise = MusicShapedNoise.tweeter_portion(duration_s=10.0, level_dbfs=-30.0)
    assert (noise.start_hz, noise.stop_hz) == (2600.0, 15_700.0)
    samples = one_speaker(noise).samples
    assert share_between(samples, SAMPLE_RATE, 0.0, 2400.0) < 1e-4
    assert share_between(samples, SAMPLE_RATE, 16_500.0, SAMPLE_RATE) < 1e-4
    # The same fall as the whole noise: 3.2 kHz to 6.4 kHz octave against the next.
    lower = share_between(samples, SAMPLE_RATE, 3200.0, 6400.0)
    upper = share_between(samples, SAMPLE_RATE, 6400.0, 12_800.0)
    frequency = numpy.fft.rfftfreq(100_000, 1 / SAMPLE_RATE)
    weights = 10 ** (music_spectrum_db(frequency[1:]) / 10)
    expected = numpy.sum(weights[(frequency[1:] >= 6400) & (frequency[1:] < 12_800)]) / numpy.sum(
        weights[(frequency[1:] >= 3200) & (frequency[1:] < 6400)]
    )
    assert upper / lower == pytest.approx(expected, rel=0.01)
    # Through the check's crossover nearly all of it counts as tweeter-band power.
    tweeter = rms_level_dbfs(tweeter_band(samples, SAMPLE_RATE)) - rms_level_dbfs(samples)
    assert -1.5 < tweeter < 0.0


@pytest.mark.parametrize("sample_rate", [44100, 48000, 96000])
def test_the_noise_has_the_requested_rate_duration_and_fixed_rms_level(sample_rate):
    checked = one_speaker(MusicShapedNoise(duration_s=5.0, level_dbfs=-18.0), sample_rate)
    assert checked.samples.shape == (5 * sample_rate,)
    assert checked.level_dbfs == -18.0
    assert rms_level_dbfs(checked.samples) == pytest.approx(-18.0, abs=1e-9)


def test_the_noise_is_seeded_starts_and_ends_at_zero_and_is_noise_like():
    noise = MusicShapedNoise(duration_s=10.0, level_dbfs=-20.0)
    first = one_speaker(noise).samples
    assert numpy.array_equal(first, one_speaker(noise).samples)
    other = one_speaker(MusicShapedNoise(duration_s=10.0, level_dbfs=-20.0, seed=1)).samples
    assert abs(numpy.corrcoef(first, other)[0, 1]) < 0.05
    assert first[0] == 0.0
    assert abs(first[-1]) < 1e-3
    crest_db = 20 * math.log10(true_peak(first)) - rms_level_dbfs(first)
    assert 9.0 < crest_db < 16.0


# The fixtures: one request the pre-check passes and one it refuses.
PASSING = MusicShapedNoise(duration_s=60.0, level_dbfs=-15.0)
"""level-limits.md, Noise and multitones: any signal with the spectrum of average
music may hold about -14.5 dBFS; a minute at -15 stays within all four limits."""

REFUSED = MusicShapedNoise(duration_s=60.0, level_dbfs=-14.0, seed=1)
"""A minute at -14 dBFS: its tweeter-band part, 12.6 dB down, holds the slow
average above -27 dBFS. (Seed 1 keeps its peak inside full scale; see below.)"""


def test_the_passing_request_comes_back_as_the_checked_samples():
    history = cold_state(SAMPLE_RATE, 1)
    checked = generate_music_shaped_noise(PASSING, SAMPLE_RATE, limits=LIMITS, history=history)
    assert checked.verdict.plays
    assert not checked.samples.flags.writeable
    again = precheck(checked.samples, SAMPLE_RATE, LIMITS, history)
    assert again.plays
    assert checked.verdict.projected == again.projected


def test_the_refused_request_is_refused_on_the_tweeter_slow_average():
    with pytest.raises(SignalRefused) as refused:
        one_speaker(REFUSED)
    failures = refused.value.failures
    assert {(f.band, f.average) for f in failures} == {("tweeter", "slow")}
    assert not any(f.full_scale for f in failures)
    assert refused.value.level_dbfs == -14.0
    assert rms_level_dbfs(refused.value.samples) == pytest.approx(-14.0, abs=1e-9)


def test_a_minute_of_noise_near_the_limit_can_also_be_refused_for_its_peak():
    # Noise peaks some 14 dB over its RMS level within a minute, so near -14 dBFS a
    # seed can put a sample over full scale. It is refused, not clipped (R-17).
    with pytest.raises(SignalRefused) as refused:
        one_speaker(MusicShapedNoise(duration_s=60.0, level_dbfs=-14.0, seed=0))
    failures = refused.value.failures
    assert any(f.full_scale for f in failures)
    assert ("tweeter", "slow") in {(f.band, f.average) for f in failures}
    assert true_peak(refused.value.samples) > 1.0


def test_a_level_check_step_in_the_tweeter_portion_passes_and_a_louder_one_is_refused():
    # A one-second step of the level check, from a cold history: the fast average
    # reaches 71% of the step's tweeter-band power, under -24 dBFS at -24 ...
    step = MusicShapedNoise.tweeter_portion(duration_s=1.0, level_dbfs=-24.0)
    assert one_speaker(step).verdict.plays
    # ... and over it 4 dB louder.
    with pytest.raises(SignalRefused) as refused:
        one_speaker(MusicShapedNoise.tweeter_portion(duration_s=1.0, level_dbfs=-20.0))
    assert {(f.band, f.average) for f in refused.value.failures} == {("tweeter", "fast")}


def test_the_noise_plays_on_the_speakers_named():
    short = MusicShapedNoise(duration_s=3.0, level_dbfs=-20.0)
    left = generate_music_shaped_noise(
        short, SAMPLE_RATE, limits=LIMITS, history=cold_state(SAMPLE_RATE, 2), speakers=(0,)
    )
    assert left.samples.shape == (3 * SAMPLE_RATE, 2)
    assert numpy.all(left.samples[:, 1] == 0)
    assert rms_level_dbfs(left.samples[:, 0]) == pytest.approx(-20.0, abs=1e-9)
    both = generate_music_shaped_noise(
        short, SAMPLE_RATE, limits=LIMITS, history=cold_state(SAMPLE_RATE, 2)
    )
    assert numpy.array_equal(both.samples[:, 0], both.samples[:, 1])
    assert numpy.array_equal(both.samples[:, 0], left.samples[:, 0])


def test_the_waveform_before_its_level_is_set_has_an_rms_of_one():
    waveform = music_shaped_noise_waveform(MusicShapedNoise(2.0, -20.0), SAMPLE_RATE)
    assert waveform.shape == (2 * SAMPLE_RATE,)
    assert math.sqrt(numpy.mean(waveform**2)) == pytest.approx(1.0, rel=1e-12)


@pytest.mark.parametrize(
    "noise, sample_rate",
    [
        (MusicShapedNoise(10.0, -20.0, start_hz=20.0), SAMPLE_RATE),
        (MusicShapedNoise(10.0, -20.0, stop_hz=16_000.0), SAMPLE_RATE),
        (MusicShapedNoise(10.0, -20.0, start_hz=1000.0, stop_hz=1000.0), SAMPLE_RATE),
        (MusicShapedNoise(10.0, -20.0), 30_000),
        (MusicShapedNoise(1.0, -20.0, start_hz=1000.1, stop_hz=1000.9), SAMPLE_RATE),
        (MusicShapedNoise(0.0, -20.0), SAMPLE_RATE),
        (MusicShapedNoise(math.inf, -20.0), SAMPLE_RATE),
        (MusicShapedNoise(10.0, math.nan), SAMPLE_RATE),
        (MusicShapedNoise(10.0, -20.0, fade_s=-0.01), SAMPLE_RATE),
        (MusicShapedNoise(1.0, -20.0, fade_s=0.6), SAMPLE_RATE),
        (MusicShapedNoise(10.0, -20.0, seed=-1), SAMPLE_RATE),
        (MusicShapedNoise(10.0, -20.0), 0),
    ],
)
def test_impossible_settings_are_refused_before_anything_is_checked(noise, sample_rate):
    with pytest.raises(ValueError):
        generate_music_shaped_noise(
            noise, sample_rate, limits=LIMITS, history=cold_state(SAMPLE_RATE, 1)
        )


@pytest.mark.parametrize("speakers", [(2,), ()])
def test_speakers_outside_the_history_are_refused(speakers):
    with pytest.raises(ValueError):
        generate_music_shaped_noise(
            MusicShapedNoise(1.0, -20.0),
            SAMPLE_RATE,
            limits=LIMITS,
            history=cold_state(SAMPLE_RATE, 2),
            speakers=speakers,
        )
