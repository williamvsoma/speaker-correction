"""Band-limited pink noise at a fixed level, for the at-home full-scale estimate, is
checked before it plays (#29, Q-06, D-27, P-22, P-27, P-28).
Offline waveforms only; nothing plays."""

import math

import numpy
import pytest

from speaker_correction.fixed_level import CheckedTestSignal, SignalRefused, rms_level_dbfs
from speaker_correction.pink_noise import PinkNoise, generate_pink_noise, pink_noise_waveform
from speaker_correction.precheck import STARTING_SUSTAINED_LIMITS, cold_state, precheck
from speaker_correction.true_peak import true_peak

SAMPLE_RATE = 48000
LIMITS = STARTING_SUSTAINED_LIMITS

ESTIMATE = PinkNoise(duration_s=60.0, level_dbfs=-22.0)
"""measurement.md, Estimating the full-scale level: pink noise at -22 dBFS or lower;
level-limits.md, Noise and multitones: 20 Hz to 20 kHz may be -22 dBFS."""


def one_speaker(noise: PinkNoise, sample_rate: float = SAMPLE_RATE) -> CheckedTestSignal:
    return generate_pink_noise(
        noise, sample_rate, limits=LIMITS, history=cold_state(sample_rate, 1)
    )


def power_between(samples: numpy.ndarray, sample_rate: float, low: float, high: float) -> float:
    """The share of the samples' power from `low` up to (not including) `high` Hz."""
    power = numpy.abs(numpy.fft.rfft(samples)) ** 2
    frequency = numpy.fft.rfftfreq(samples.size, 1 / sample_rate)
    return float(numpy.sum(power[(frequency >= low) & (frequency < high)]) / numpy.sum(power))


@pytest.mark.parametrize("sample_rate", [44100, 48000, 96000])
def test_the_noise_has_the_requested_rate_duration_and_fixed_rms_level(sample_rate):
    checked = one_speaker(PinkNoise(duration_s=10.0, level_dbfs=-22.0), sample_rate)
    assert checked.samples.shape == (10 * sample_rate,)
    assert checked.level_dbfs == -22.0
    assert rms_level_dbfs(checked.samples) == pytest.approx(-22.0, abs=1e-9)


def test_each_octave_holds_equal_power_and_nothing_lies_outside_the_band():
    samples = one_speaker(PinkNoise(duration_s=10.0, level_dbfs=-22.0)).samples
    octaves = math.log2(20_000 / 20)
    for k in range(9):  # 20-40 Hz up to 5120-10240 Hz, every whole octave in the band
        low = 20.0 * 2**k
        share = power_between(samples, SAMPLE_RATE, low, 2 * low)
        assert 10 * math.log10(share * octaves) == pytest.approx(0.0, abs=0.1), low
    # The last, partial octave holds its part of an octave's power.
    top = power_between(samples, SAMPLE_RATE, 10_240.0, 20_000.0 + 1)
    assert top * octaves == pytest.approx(math.log2(20_000 / 10_240), rel=0.02)
    # Band-limited: the fades leak a trace only, 40 dB down.
    assert power_between(samples, SAMPLE_RATE, 0.0, 15.0) < 1e-4
    assert power_between(samples, SAMPLE_RATE, 21_000.0, SAMPLE_RATE) < 1e-4
    # level-limits.md, Noise and multitones: 30% of pink noise's power is in the
    # tweeter band, above the 2.6 kHz crossover.
    tweeter = power_between(samples, SAMPLE_RATE, 2600.0, SAMPLE_RATE)
    assert tweeter == pytest.approx(0.295, abs=0.01)


def test_other_endpoints_limit_the_band():
    noise = PinkNoise(duration_s=5.0, level_dbfs=-22.0, start_hz=100.0, stop_hz=10_000.0)
    samples = one_speaker(noise).samples
    assert power_between(samples, SAMPLE_RATE, 0.0, 80.0) < 1e-4
    assert power_between(samples, SAMPLE_RATE, 11_000.0, SAMPLE_RATE) < 1e-4
    share = power_between(samples, SAMPLE_RATE, 200.0, 400.0)
    assert share * math.log2(100) == pytest.approx(1.0, rel=0.03)


def test_the_noise_is_seeded_starts_and_ends_at_zero_and_keeps_its_peak_under_full_scale():
    noise = PinkNoise(duration_s=10.0, level_dbfs=-22.0)
    first = one_speaker(noise).samples
    assert numpy.array_equal(first, one_speaker(noise).samples)
    other = one_speaker(PinkNoise(duration_s=10.0, level_dbfs=-22.0, seed=1)).samples
    assert abs(numpy.corrcoef(first, other)[0, 1]) < 0.05
    assert first[0] == 0.0
    assert abs(first[-1]) < 1e-3
    # Noise-like: a crest factor of a few times the RMS level, far below full scale.
    crest_db = 20 * math.log10(true_peak(first)) - rms_level_dbfs(first)
    assert 9.0 < crest_db < 16.0
    assert true_peak(first) < 0.5


def test_pink_noise_at_the_tables_level_passes_the_precheck():
    history = cold_state(SAMPLE_RATE, 1)
    checked = generate_pink_noise(ESTIMATE, SAMPLE_RATE, limits=LIMITS, history=history)
    assert checked.verdict.plays
    assert not checked.samples.flags.writeable
    again = precheck(checked.samples, SAMPLE_RATE, LIMITS, history)
    assert again.plays
    assert checked.verdict.projected == again.projected


def test_louder_pink_noise_is_refused_on_the_tweeter_slow_average():
    # A minute at -21 dBFS: its peak is far inside full scale, but its tweeter-band
    # part (about 30% of its power) holds the slow average above -27 dBFS.
    with pytest.raises(SignalRefused) as refused:
        one_speaker(PinkNoise(duration_s=60.0, level_dbfs=-21.0))
    failures = refused.value.failures
    assert failures, "refused for at least one limit"
    assert {(f.band, f.average) for f in failures} == {("tweeter", "slow")}
    assert not any(f.full_scale for f in failures)
    assert refused.value.level_dbfs == -21.0
    assert rms_level_dbfs(refused.value.samples) == pytest.approx(-21.0, abs=1e-9)


def test_the_noise_plays_on_the_speakers_named_and_the_samples_show_the_routing():
    short = PinkNoise(duration_s=5.0, level_dbfs=-22.0)
    right = generate_pink_noise(
        short, SAMPLE_RATE, limits=LIMITS, history=cold_state(SAMPLE_RATE, 2), speakers=(1,)
    )
    assert right.samples.shape == (5 * SAMPLE_RATE, 2)
    assert numpy.all(right.samples[:, 0] == 0)
    assert rms_level_dbfs(right.samples[:, 1]) == pytest.approx(-22.0, abs=1e-9)
    both = generate_pink_noise(
        short, SAMPLE_RATE, limits=LIMITS, history=cold_state(SAMPLE_RATE, 2)
    )
    # One speaker and then both (measurement.md): the same noise on each speaker,
    # so the solo take's speaker channel is the both take's.
    assert numpy.array_equal(both.samples[:, 0], both.samples[:, 1])
    assert numpy.array_equal(both.samples[:, 1], right.samples[:, 1])


def test_the_waveform_before_its_level_is_set_has_an_rms_of_one():
    waveform = pink_noise_waveform(PinkNoise(duration_s=2.0, level_dbfs=-22.0), SAMPLE_RATE)
    assert waveform.shape == (2 * SAMPLE_RATE,)
    assert math.sqrt(numpy.mean(waveform**2)) == pytest.approx(1.0, rel=1e-12)


@pytest.mark.parametrize(
    "noise, sample_rate",
    [
        (PinkNoise(10.0, -22.0, start_hz=0.0), SAMPLE_RATE),
        (PinkNoise(10.0, -22.0, start_hz=1000.0, stop_hz=1000.0), SAMPLE_RATE),
        (PinkNoise(10.0, -22.0, stop_hz=24_000.0), SAMPLE_RATE),
        (PinkNoise(10.0, -22.0, start_hz=20.01, stop_hz=20.05), SAMPLE_RATE),
        (PinkNoise(0.0, -22.0), SAMPLE_RATE),
        (PinkNoise(math.inf, -22.0), SAMPLE_RATE),
        (PinkNoise(10.0, math.nan), SAMPLE_RATE),
        (PinkNoise(10.0, -22.0, fade_s=-0.01), SAMPLE_RATE),
        (PinkNoise(1.0, -22.0, fade_s=0.6), SAMPLE_RATE),
        (PinkNoise(10.0, -22.0, seed=-1), SAMPLE_RATE),
        (PinkNoise(10.0, -22.0), 0),
    ],
)
def test_impossible_settings_are_refused_before_anything_is_checked(noise, sample_rate):
    with pytest.raises(ValueError):
        generate_pink_noise(noise, sample_rate, limits=LIMITS, history=cold_state(SAMPLE_RATE, 1))


@pytest.mark.parametrize("speakers", [(2,), ()])
def test_speakers_outside_the_history_are_refused(speakers):
    with pytest.raises(ValueError):
        generate_pink_noise(
            PinkNoise(1.0, -22.0),
            SAMPLE_RATE,
            limits=LIMITS,
            history=cold_state(SAMPLE_RATE, 2),
            speakers=speakers,
        )
