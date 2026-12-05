"""A fixed-level logarithmic sweep, for alignment, impulse responses and drift
markers, is checked before it plays (#30, P-10, P-22, P-27, P-28, D-08).
Offline waveforms only; nothing plays."""

import math

import numpy
import pytest
from scipy.signal import hilbert

from speaker_correction.fixed_level import CheckedTestSignal, SignalRefused, rms_level_dbfs
from speaker_correction.log_sweep import LogSweep, generate_log_sweep
from speaker_correction.precheck import (
    STARTING_SUSTAINED_LIMITS,
    advance_silence,
    cold_state,
    precheck,
)
from speaker_correction.true_peak import true_peak

SAMPLE_RATE = 48000
LIMITS = STARTING_SUSTAINED_LIMITS

ORDINARY = LogSweep(start_hz=20.0, stop_hz=20_000.0, duration_s=10.0, level_dbfs=-24.0)
"""level-limits.md, Sweeps: a 10 s sweep from 20 Hz to 20 kHz may be -24 dBFS."""

DRIFT_MARKER = LogSweep(start_hz=100.0, stop_hz=16_000.0, duration_s=1.0, level_dbfs=-24.0)
"""A short sweep embedded every ten minutes in a long take (P-10)."""


def instantaneous_frequency(samples: numpy.ndarray, sample_rate: float) -> numpy.ndarray:
    """Hz at each step between samples, from the analytic signal's phase."""
    phase = numpy.unwrap(numpy.angle(hilbert(samples)))
    return numpy.diff(phase) * sample_rate / (2 * numpy.pi)


def one_speaker(sweep: LogSweep, sample_rate: float = SAMPLE_RATE) -> CheckedTestSignal:
    return generate_log_sweep(sweep, sample_rate, limits=LIMITS, history=cold_state(sample_rate, 1))


@pytest.mark.parametrize("sample_rate", [44100, 48000, 96000])
def test_a_sweep_has_the_requested_rate_duration_and_fixed_rms_level(sample_rate):
    checked = one_speaker(ORDINARY, sample_rate)
    assert checked.samples.shape == (10 * sample_rate,)
    assert checked.level_dbfs == -24.0
    assert rms_level_dbfs(checked.samples) == pytest.approx(-24.0, abs=1e-9)
    # A steady tone's crest factor: the peak is 3 dB above the RMS level.
    assert 20 * math.log10(numpy.max(numpy.abs(checked.samples))) == pytest.approx(-21.0, abs=0.05)


def test_the_frequency_rises_logarithmically_from_start_to_stop():
    checked = one_speaker(ORDINARY)
    frequency = instantaneous_frequency(checked.samples, SAMPLE_RATE)
    t = (numpy.arange(frequency.size) + 0.5) / SAMPLE_RATE
    inside = (t > 0.5) & (t < 9.5)  # away from the fades and the transform's edges
    slope, intercept = numpy.polyfit(t[inside], numpy.log(frequency[inside]), 1)
    # log f is a straight line in time, from 20 Hz at 0 s to 20 kHz at 10 s.
    assert math.exp(intercept) == pytest.approx(20.0, rel=0.01)
    assert math.exp(intercept + slope * 10.0) == pytest.approx(20_000.0, rel=0.01)
    residual = numpy.log(frequency[inside]) - (intercept + slope * t[inside])
    assert numpy.max(numpy.abs(residual)) < 0.01
    # Equal time in each octave: ten octaves in 10 s, so one octave a second.
    for octave_start in (40.0, 320.0, 2560.0):
        crossed = [
            t[inside][numpy.argmax(frequency[inside] >= f)]
            for f in (octave_start, 2 * octave_start)
        ]
        assert crossed[1] - crossed[0] == pytest.approx(10 / math.log2(1000), abs=0.01)


def test_the_sweep_starts_and_ends_at_zero_without_a_click():
    samples = one_speaker(ORDINARY).samples
    assert samples[0] == 0.0
    assert samples[-1] == pytest.approx(0.0, abs=1e-12)
    assert true_peak(samples) == pytest.approx(numpy.max(numpy.abs(samples)), rel=0.01)


def test_a_passing_sweep_comes_back_as_the_samples_the_pre_check_passed():
    history = cold_state(SAMPLE_RATE, 1)
    checked = generate_log_sweep(ORDINARY, SAMPLE_RATE, limits=LIMITS, history=history)
    assert checked.verdict.plays
    assert not checked.samples.flags.writeable
    again = precheck(checked.samples, SAMPLE_RATE, LIMITS, history)
    assert again.plays
    assert checked.verdict.projected == again.projected


def test_a_sweep_above_the_sustained_limit_is_refused_though_its_peak_passes():
    # level-limits.md, Sweeps: a 60 s sweep may be -25 dBFS; at -24.5 its peak is
    # -21.5 dBFS, well inside full scale, but the tweeter's slow average is exceeded.
    too_long = LogSweep(start_hz=20.0, stop_hz=20_000.0, duration_s=60.0, level_dbfs=-24.5)
    with pytest.raises(SignalRefused) as refused:
        one_speaker(too_long)
    failures = refused.value.failures
    assert failures, "refused for at least one limit"
    assert {(f.band, f.average) for f in failures} == {("tweeter", "slow")}
    assert not any(f.full_scale for f in failures)
    assert true_peak(refused.value.samples) < 0.1
    # The same sweep at the table's level plays.
    assert one_speaker(LogSweep(20.0, 20_000.0, 60.0, -25.0)).verdict.plays


def test_a_sweep_at_rews_default_level_is_refused_on_the_tweeter():
    # level-limits.md, Sweeps: REW's default -12 dBFS would fail the check.
    with pytest.raises(SignalRefused) as refused:
        one_speaker(LogSweep(20.0, 20_000.0, 10.0, -12.0))
    assert all(f.band == "tweeter" for f in refused.value.failures)


def test_the_same_generator_makes_a_drift_marker_from_other_settings():
    marker = one_speaker(DRIFT_MARKER)
    assert marker.samples.shape == (SAMPLE_RATE,)
    assert rms_level_dbfs(marker.samples) == pytest.approx(-24.0, abs=1e-9)
    frequency = instantaneous_frequency(marker.samples, SAMPLE_RATE)
    t = (numpy.arange(frequency.size) + 0.5) / SAMPLE_RATE
    inside = (t > 0.1) & (t < 0.9)
    slope, intercept = numpy.polyfit(t[inside], numpy.log(frequency[inside]), 1)
    assert math.exp(intercept) == pytest.approx(100.0, rel=0.01)
    assert math.exp(intercept + slope) == pytest.approx(16_000.0, rel=0.01)


def test_markers_every_ten_minutes_are_checked_from_the_playback_history():
    marker = LogSweep(2000.0, 20_000.0, 5.0, -24.25)  # nearly all in the tweeter band
    assert generate_log_sweep(
        marker, SAMPLE_RATE, limits=LIMITS, history=cold_state(SAMPLE_RATE, 1)
    ).verdict.plays
    # Straight after #19's fixture (20 s of 15 kHz at -25.5 dBFS), which leaves the
    # tweeter's slow average just under its limit, the marker is refused;
    # ten minutes later (P-10) it plays.
    t = numpy.arange(20 * SAMPLE_RATE) / SAMPLE_RATE
    fixture = 10 ** (-25.5 / 20) * math.sqrt(2) * numpy.sin(2 * numpy.pi * 15_000 * t)
    after = precheck(fixture, SAMPLE_RATE, LIMITS, cold_state(SAMPLE_RATE, 1)).projected
    with pytest.raises(SignalRefused) as refused:
        generate_log_sweep(marker, SAMPLE_RATE, limits=LIMITS, history=after)
    assert {(f.band, f.average) for f in refused.value.failures} == {("tweeter", "slow")}
    rested = advance_silence(after, 600.0)
    assert generate_log_sweep(marker, SAMPLE_RATE, limits=LIMITS, history=rested).verdict.plays


def test_a_sweep_plays_on_the_speakers_named_and_the_others_stay_silent():
    checked = generate_log_sweep(
        DRIFT_MARKER, SAMPLE_RATE, limits=LIMITS, history=cold_state(SAMPLE_RATE, 2), speakers=(1,)
    )
    assert checked.samples.shape == (SAMPLE_RATE, 2)
    assert numpy.all(checked.samples[:, 0] == 0)
    assert rms_level_dbfs(checked.samples[:, 1]) == pytest.approx(-24.0, abs=1e-9)
    both = generate_log_sweep(
        DRIFT_MARKER, SAMPLE_RATE, limits=LIMITS, history=cold_state(SAMPLE_RATE, 2)
    )
    assert numpy.array_equal(both.samples[:, 0], both.samples[:, 1])


@pytest.mark.parametrize(
    "sweep, sample_rate",
    [
        (LogSweep(0.0, 20_000.0, 10.0, -24.0), SAMPLE_RATE),
        (LogSweep(1000.0, 1000.0, 10.0, -24.0), SAMPLE_RATE),
        (LogSweep(2000.0, 1000.0, 10.0, -24.0), SAMPLE_RATE),
        (LogSweep(20.0, 24_000.0, 10.0, -24.0), SAMPLE_RATE),
        (LogSweep(20.0, 20_000.0, 0.0, -24.0), SAMPLE_RATE),
        (LogSweep(20.0, 20_000.0, math.inf, -24.0), SAMPLE_RATE),
        (LogSweep(20.0, 20_000.0, 10.0, math.nan), SAMPLE_RATE),
        (LogSweep(20.0, 20_000.0, 10.0, -24.0, fade_s=-0.01), SAMPLE_RATE),
        (LogSweep(20.0, 20_000.0, 1.0, -24.0, fade_s=0.6), SAMPLE_RATE),
        (LogSweep(20.0, 20_000.0, 10.0, -24.0), 0),
    ],
)
def test_impossible_settings_are_refused_before_anything_is_checked(sweep, sample_rate):
    with pytest.raises(ValueError):
        generate_log_sweep(sweep, sample_rate, limits=LIMITS, history=cold_state(SAMPLE_RATE, 1))


def test_speakers_outside_the_history_are_refused():
    with pytest.raises(ValueError):
        generate_log_sweep(
            DRIFT_MARKER,
            SAMPLE_RATE,
            limits=LIMITS,
            history=cold_state(SAMPLE_RATE, 2),
            speakers=(2,),
        )
    with pytest.raises(ValueError):
        generate_log_sweep(
            DRIFT_MARKER,
            SAMPLE_RATE,
            limits=LIMITS,
            history=cold_state(SAMPLE_RATE, 2),
            speakers=(),
        )
