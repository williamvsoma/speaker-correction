"""The playback pre-check refuses a signal whose stored samples exceed full scale
(P-27, D-27). It never alters the signal and never plays or records audio."""

import dataclasses
import math

import numpy
import pytest
import soundfile

from speaker_correction import precheck as precheck_module
from speaker_correction.precheck import (
    FULL_SCALE,
    TWEETER_FAST_LIMIT_DBFS,
    TWEETER_SLOW_LIMIT_DBFS,
    WOOFER_FAST_LIMIT_DBFS,
    WOOFER_SLOW_LIMIT_DBFS,
    main,
    precheck,
    precheck_file,
)
from speaker_correction.sustained import SustainedLevels, SustainedMeasurement, SustainedState

SAMPLE_RATE = 48000


@pytest.fixture(autouse=True)
def starting_limits(monkeypatch, tmp_path):
    """These tests are about the agreed starting limits (P-28): point the check
    at a measured-values file with no sustained_limits table, so they hold
    whatever William later commits to rig/measured.toml (Q-24)."""
    empty = tmp_path / "measured.toml"
    empty.write_text("", encoding="utf-8")
    monkeypatch.setattr(precheck_module, "MEASURED_PATH", empty)


def tone(peak: float, frames: int = 4800) -> numpy.ndarray:
    return peak * numpy.sin(2 * numpy.pi * 1000 * numpy.arange(frames) / SAMPLE_RATE)


def faded(samples: numpy.ndarray, fade: int) -> numpy.ndarray:
    """Raised-cosine fades in and out. Switching a sound on or off abruptly makes the
    reconstructed waveform overshoot, as a converter's would; fading keeps it from that."""
    envelope = numpy.ones(samples.size)
    ramp = 0.5 - 0.5 * numpy.cos(numpy.pi * numpy.arange(fade) / fade)
    envelope[:fade] = ramp
    envelope[samples.size - fade :] = ramp[::-1]
    return envelope * samples


def test_samples_at_full_scale_play():
    # 48 samples per cycle: the crests fall on samples, so the waveform peaks there too.
    samples = faded(tone(1.0), 480)
    assert numpy.max(samples) == FULL_SCALE
    assert numpy.min(samples) == -FULL_SCALE

    verdict = precheck(samples, SAMPLE_RATE)

    assert verdict.plays
    assert verdict.failures == ()


def test_samples_below_full_scale_play():
    assert precheck(tone(0.5), SAMPLE_RATE).plays


def test_silence_plays():
    assert precheck(numpy.zeros(480), SAMPLE_RATE).plays


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_a_sample_above_full_scale_of_either_sign_is_refused(sign):
    samples = tone(0.5)
    samples[1234] = sign * 2.0

    verdict = precheck(samples, SAMPLE_RATE)

    assert not verdict.plays
    failure = verdict.failures[0]
    assert failure.limit == "sample peak"
    assert failure.excess_db == pytest.approx(20 * numpy.log10(2.0))


def test_a_sample_just_above_full_scale_is_refused():
    samples = tone(0.5)
    samples[10] = numpy.nextafter(FULL_SCALE, 2.0)

    assert not precheck(samples, SAMPLE_RATE).plays


@pytest.mark.parametrize("value", [numpy.nan, numpy.inf, -numpy.inf])
def test_a_sample_that_is_not_a_finite_number_is_refused(value):
    samples = tone(0.5)
    samples[10] = value

    verdict = precheck(samples, SAMPLE_RATE)

    assert not verdict.plays
    assert verdict.failures[0].limit == "finite samples"


def test_a_sample_rate_that_is_not_positive_is_an_error():
    with pytest.raises(ValueError):
        precheck(tone(0.5), 0)


def test_the_check_does_not_alter_the_samples():
    samples = tone(0.5)
    samples[3] = -3.0
    before = samples.copy()

    precheck(samples, SAMPLE_RATE)

    numpy.testing.assert_array_equal(samples, before)


def test_the_verdict_names_the_failure_in_words():
    samples = tone(0.5)
    samples[0] = 2.0

    assert "sample peak" in str(precheck(samples, SAMPLE_RATE))


def write_float_file(path, samples):
    soundfile.write(path, samples, SAMPLE_RATE, subtype="FLOAT")


def test_a_floating_point_file_with_a_sample_above_full_scale_is_refused(tmp_path):
    path = tmp_path / "loud.wav"
    samples = tone(0.5)
    samples[2000] = -1.5
    write_float_file(path, samples)

    verdict = precheck_file(path)

    assert not verdict.plays
    assert verdict.failures[0].excess_db == pytest.approx(20 * numpy.log10(1.5), abs=1e-6)


def test_a_floating_point_file_within_full_scale_plays(tmp_path):
    path = tmp_path / "fine.wav"
    write_float_file(path, tone(0.9))

    assert precheck_file(path).plays


def test_any_channel_of_a_file_above_full_scale_refuses_it(tmp_path):
    path = tmp_path / "stereo.wav"
    left = tone(0.5)
    right = tone(0.5)
    right[42] = 1.25
    write_float_file(path, numpy.column_stack([left, right]))

    assert not precheck_file(path).plays


def test_checking_a_file_leaves_it_unchanged(tmp_path):
    path = tmp_path / "loud.wav"
    samples = tone(0.5)
    samples[2000] = 3.0
    write_float_file(path, samples)
    before = path.read_bytes()

    precheck_file(path)

    assert path.read_bytes() == before


def test_the_command_exits_1_and_names_a_refused_file(tmp_path, capsys):
    fine = tmp_path / "fine.wav"
    loud = tmp_path / "loud.wav"
    write_float_file(fine, tone(0.5))
    samples = tone(0.5)
    samples[7] = 2.0
    write_float_file(loud, samples)

    assert main([str(fine)]) == 0
    assert main([str(fine), str(loud)]) == 1
    output = capsys.readouterr().out
    assert f"{loud}: refused" in output
    assert "sample peak exceeds its limit by 6.02 dB" in output


def bass_tone(amplitude: float, seconds: float = 8.0) -> numpy.ndarray:
    t = numpy.arange(round(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    return amplitude * numpy.sin(2 * numpy.pi * 100 * t)


def amplitude_for_dbfs(level_dbfs: float) -> float:
    # A held tone's mean square is its amplitude squared over two.
    return math.sqrt(2 * 10 ** (level_dbfs / 10))


def test_the_woofer_fast_limit_is_the_agreed_starting_value():
    assert WOOFER_FAST_LIMIT_DBFS == -11.0


def test_a_held_bass_tone_below_full_scale_above_the_woofer_fast_limit_is_refused():
    # 6 s: long enough for the fast average to settle, short enough that the slow
    # one stays under its limit.
    samples = bass_tone(amplitude_for_dbfs(WOOFER_FAST_LIMIT_DBFS + 2), 6)
    assert numpy.max(numpy.abs(samples)) < FULL_SCALE

    verdict = precheck(samples, SAMPLE_RATE)

    assert not verdict.plays
    [failure] = verdict.failures
    assert failure.limit == "woofer fast average"
    assert failure.speaker == 0
    assert failure.excess_db == pytest.approx(2, abs=0.05)
    assert "woofer fast average exceeds its limit by 2.0" in str(verdict)


def test_a_held_bass_tone_just_below_the_woofer_fast_limit_plays():
    assert precheck(bass_tone(amplitude_for_dbfs(WOOFER_FAST_LIMIT_DBFS - 0.05)), SAMPLE_RATE).plays


def test_a_short_full_scale_bass_burst_stays_within_the_woofer_fast_limit():
    # 50 ms at full scale: the fast average has no time to rise (level-limits.md, bursts).
    assert precheck(bass_tone(1.0, 0.05), SAMPLE_RATE).plays


def test_a_one_second_bass_burst_is_judged_by_its_fast_average():
    # level-limits.md: a 1 s burst may reach about -9.5 dBFS in the woofer band.
    assert precheck(bass_tone(amplitude_for_dbfs(-9.7), 1.0), SAMPLE_RATE).plays
    assert not precheck(bass_tone(amplitude_for_dbfs(-9.3), 1.0), SAMPLE_RATE).plays


def test_the_woofer_fast_limit_is_checked_on_each_speaker():
    quiet = bass_tone(0.01)
    loud = bass_tone(amplitude_for_dbfs(WOOFER_FAST_LIMIT_DBFS + 1))

    [failure] = precheck(numpy.column_stack([quiet, loud]), SAMPLE_RATE).failures

    assert failure.speaker == 1
    assert failure.limit == "woofer fast average"


def test_a_signal_above_full_scale_and_the_woofer_fast_limit_fails_both():
    samples = bass_tone(1.5, 0.3)

    limits = {failure.limit for failure in precheck(samples, SAMPLE_RATE).failures}

    assert limits == {"sample peak", "true peak", "woofer fast average"}


def high_tone(amplitude: float, frequency: float, seconds: float = 8.0) -> numpy.ndarray:
    t = numpy.arange(round(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    return amplitude * numpy.sin(2 * numpy.pi * frequency * t)


def test_the_tweeter_fast_limit_is_the_agreed_starting_value():
    assert TWEETER_FAST_LIMIT_DBFS == -24.0


def test_a_bright_tone_within_the_peak_and_woofer_limits_is_refused_by_the_tweeter_fast_limit():
    # A held 10 kHz tone at -20 dBFS: its peak is far below full scale and its woofer
    # band about 26 dB down, but its tweeter band is 4 dB above the limit.
    samples = high_tone(amplitude_for_dbfs(-20), 10000, 4)
    assert numpy.max(numpy.abs(samples)) < FULL_SCALE

    verdict = precheck(samples, SAMPLE_RATE)

    assert not verdict.plays
    [failure] = verdict.failures
    assert failure.limit == "tweeter fast average"
    assert failure.speaker == 0
    assert failure.excess_db == pytest.approx(4, abs=0.05)
    assert "tweeter fast average exceeds its limit by" in str(verdict)


def test_a_held_high_tone_just_below_the_tweeter_fast_limit_plays():
    samples = high_tone(amplitude_for_dbfs(TWEETER_FAST_LIMIT_DBFS - 0.05), 15000)
    assert precheck(samples, SAMPLE_RATE).plays


def test_a_tone_just_below_the_crossover_is_refused_on_its_tweeter_band():
    # level-limits.md, Why these bands: a 2.2 kHz tone at -14 dBFS is within the woofer's
    # fast limit, but the gentle filter counts enough of it into the tweeter band.
    # Held for 8 s it goes over the tweeter's slow limit as well, never the woofer's.
    verdict = precheck(high_tone(amplitude_for_dbfs(-14), 2200), SAMPLE_RATE)

    excess = {failure.limit: failure.excess_db for failure in verdict.failures}
    assert set(excess) == {"tweeter fast average", "tweeter slow average"}
    assert excess["tweeter fast average"] == pytest.approx(5.3, abs=0.1)


def test_the_tweeter_fast_limit_is_checked_on_each_speaker():
    quiet = high_tone(0.001, 5000)
    loud = high_tone(amplitude_for_dbfs(TWEETER_FAST_LIMIT_DBFS + 1), 5000)

    [failure] = precheck(numpy.column_stack([quiet, loud]), SAMPLE_RATE).failures

    assert failure.speaker == 1
    assert failure.limit == "tweeter fast average"


def test_a_loud_tone_at_the_crossover_fails_both_bands():
    samples = high_tone(amplitude_for_dbfs(-6), 2600)

    limits = {failure.limit for failure in precheck(samples, SAMPLE_RATE).failures}

    assert limits == {
        "woofer fast average",
        "woofer slow average",
        "tweeter fast average",
        "tweeter slow average",
    }


def intersample_burst(amplitude: float, frames: int = 120, fade: int = 24) -> numpy.ndarray:
    """A short burst at a quarter of the sample rate, its samples 45 degrees off its
    crests: every stored sample is at most amplitude / sqrt(2), while the reconstructed
    waveform reaches amplitude halfway between samples. 2.5 ms is too short to load the
    tweeter's fast average."""
    n = numpy.arange(frames)
    burst = faded(amplitude * numpy.sin(numpy.pi / 2 * n + numpy.pi / 4), fade)
    return numpy.concatenate([numpy.zeros(480), burst, numpy.zeros(480)])


def test_samples_below_full_scale_with_a_reconstructed_peak_above_it_are_refused():
    samples = intersample_burst(1.2)
    assert numpy.max(numpy.abs(samples)) == pytest.approx(1.2 / math.sqrt(2))

    verdict = precheck(samples, SAMPLE_RATE)

    assert not verdict.plays
    [failure] = verdict.failures
    assert failure.limit == "true peak"
    assert failure.speaker == 0
    assert failure.excess_db == pytest.approx(20 * math.log10(1.2 / FULL_SCALE), abs=0.01)
    assert "true peak exceeds its limit by 1.5" in str(verdict)


def test_a_reconstructed_peak_below_full_scale_plays():
    samples = intersample_burst(0.95)
    assert precheck(samples, SAMPLE_RATE).plays


def test_the_true_peak_is_checked_on_each_speaker():
    quiet = intersample_burst(0.5)
    loud = intersample_burst(1.1)

    [failure] = precheck(numpy.column_stack([quiet, loud]), SAMPLE_RATE).failures

    assert failure.speaker == 1
    assert failure.limit == "true peak"


def test_a_file_whose_samples_pass_but_whose_waveform_exceeds_full_scale_is_refused(tmp_path):
    path = tmp_path / "intersample.wav"
    write_float_file(path, intersample_burst(1.2))

    [failure] = precheck_file(path).failures

    assert failure.limit == "true peak"


def test_a_sample_above_full_scale_fails_the_true_peak_too():
    # The waveform passes through every stored sample, so its peak is at least theirs.
    samples = tone(0.5)
    samples[1234] = 2.0

    failures = precheck(samples, SAMPLE_RATE).failures

    assert [failure.limit for failure in failures] == ["sample peak", "true peak"]
    assert failures[1].excess_db >= failures[0].excess_db


def test_the_true_peak_is_checked_before_the_sustained_limits():
    samples = bass_tone(1.5)

    limits = [failure.limit for failure in precheck(samples, SAMPLE_RATE).failures]

    assert limits == ["sample peak", "true peak", "woofer fast average", "woofer slow average"]


def test_the_slow_limits_are_the_agreed_starting_values():
    assert WOOFER_SLOW_LIMIT_DBFS == -14.0
    assert TWEETER_SLOW_LIMIT_DBFS == -27.0


def slow_reach_db(seconds: float) -> float:
    # How far below its held level the slow (20 s) average is after `seconds` of a tone.
    return 10 * math.log10(1 - math.exp(-seconds / 20))


def test_a_long_bass_tone_within_the_peak_and_fast_limits_is_refused_by_the_woofer_slow_limit():
    # 60 s at -12.5 dBFS: 1.5 dB under the fast limit, but the slow average climbs
    # to -12.72 dBFS, above -14.
    samples = bass_tone(amplitude_for_dbfs(-12.5), 60)
    assert numpy.max(numpy.abs(samples)) < FULL_SCALE

    verdict = precheck(samples, SAMPLE_RATE)

    [failure] = verdict.failures
    assert failure.limit == "woofer slow average"
    assert failure.speaker == 0
    expected = -12.5 + slow_reach_db(60) - WOOFER_SLOW_LIMIT_DBFS
    assert failure.excess_db == pytest.approx(expected, abs=0.02)
    assert "woofer slow average exceeds its limit by 1.2" in str(verdict)


def test_a_long_high_tone_within_the_peak_and_fast_limits_is_refused_by_the_tweeter_slow_limit():
    samples = high_tone(amplitude_for_dbfs(-25.5), 15000, 60)
    assert numpy.max(numpy.abs(samples)) < FULL_SCALE

    verdict = precheck(samples, SAMPLE_RATE)

    [failure] = verdict.failures
    assert failure.limit == "tweeter slow average"
    assert failure.speaker == 0
    expected = -25.5 + slow_reach_db(60) - TWEETER_SLOW_LIMIT_DBFS
    assert failure.excess_db == pytest.approx(expected, abs=0.05)


def test_a_long_tone_just_below_the_slow_limit_plays():
    # 60 s whose slow average peaks 0.05 dB under each band's slow limit.
    bass = bass_tone(amplitude_for_dbfs(WOOFER_SLOW_LIMIT_DBFS - 0.05 - slow_reach_db(60)), 60)
    high = high_tone(
        amplitude_for_dbfs(TWEETER_SLOW_LIMIT_DBFS - 0.07 - slow_reach_db(60)), 15000, 60
    )
    assert precheck(bass, SAMPLE_RATE).plays
    assert precheck(high, SAMPLE_RATE).plays


def test_the_slow_limits_are_checked_on_each_speaker():
    quiet = bass_tone(0.01, 60)
    loud = high_tone(amplitude_for_dbfs(-25.5), 15000, 60)

    [failure] = precheck(numpy.column_stack([loud, quiet]), SAMPLE_RATE).failures

    assert failure.speaker == 0
    assert failure.limit == "tweeter slow average"


AT_THE_LIMITS = SustainedLevels(
    woofer_fast=WOOFER_FAST_LIMIT_DBFS,
    woofer_slow=WOOFER_SLOW_LIMIT_DBFS,
    tweeter_fast=TWEETER_FAST_LIMIT_DBFS,
    tweeter_slow=TWEETER_SLOW_LIMIT_DBFS,
)


def measuring(monkeypatch, levels: SustainedLevels) -> None:
    def measure(samples, sample_rate, state):
        return SustainedMeasurement(levels, SustainedState.cold(sample_rate))

    monkeypatch.setattr(precheck_module, "measure_sustained", measure)


def test_sustained_levels_exactly_at_the_four_limits_play(monkeypatch):
    measuring(monkeypatch, AT_THE_LIMITS)

    assert precheck(tone(0.5), SAMPLE_RATE).plays


@pytest.mark.parametrize(
    "field, name",
    [
        ("woofer_fast", "woofer fast average"),
        ("woofer_slow", "woofer slow average"),
        ("tweeter_fast", "tweeter fast average"),
        ("tweeter_slow", "tweeter slow average"),
    ],
)
def test_a_level_the_least_bit_above_its_limit_is_refused_with_no_margin(monkeypatch, field, name):
    limit = getattr(AT_THE_LIMITS, field)
    above = numpy.nextafter(limit, 0.0)
    measuring(monkeypatch, dataclasses.replace(AT_THE_LIMITS, **{field: float(above)}))

    [failure] = precheck(tone(0.5), SAMPLE_RATE).failures

    assert failure.limit == name
    assert failure.excess_db == above - limit
    assert failure.excess_db > 0


# Stereo (#18): each speaker carries its own signal, so each channel is checked on
# its own. A quiet channel beside a loud one cannot hide its violation, and
# opposite polarity cannot cancel it.

QUIET = 0.001


def quiet_beside(loud: numpy.ndarray) -> numpy.ndarray:
    return QUIET * numpy.sin(2 * numpy.pi * 440 * numpy.arange(loud.size) / SAMPLE_RATE)


def with_a_sample_above_full_scale() -> numpy.ndarray:
    samples = tone(0.5)
    samples[1234] = 1.5
    return samples


VIOLATIONS = {
    "sample peak": (with_a_sample_above_full_scale, ["sample peak", "true peak"]),
    "true peak": (lambda: intersample_burst(1.2), ["true peak"]),
    "woofer fast average": (
        lambda: bass_tone(amplitude_for_dbfs(WOOFER_FAST_LIMIT_DBFS + 2), 6),
        ["woofer fast average"],
    ),
    "woofer slow average": (
        lambda: bass_tone(amplitude_for_dbfs(-12.5), 60),
        ["woofer slow average"],
    ),
    "tweeter fast average": (
        lambda: high_tone(amplitude_for_dbfs(-20), 10000, 4),
        ["tweeter fast average"],
    ),
    "tweeter slow average": (
        lambda: high_tone(amplitude_for_dbfs(-25.5), 15000, 60),
        ["tweeter slow average"],
    ),
}


@pytest.mark.parametrize("speaker", [0, 1], ids=["left", "right"])
@pytest.mark.parametrize("violation", list(VIOLATIONS))
def test_a_violation_on_either_speaker_beside_a_quiet_one_is_refused(violation, speaker):
    make, expected = VIOLATIONS[violation]
    loud = make()
    channels = [quiet_beside(loud), quiet_beside(loud)]
    channels[speaker] = loud

    verdict = precheck(numpy.column_stack(channels), SAMPLE_RATE)

    assert not verdict.plays
    assert [failure.limit for failure in verdict.failures] == expected
    assert {failure.speaker for failure in verdict.failures} == {speaker}
    assert all(f"speaker {speaker}: " in str(failure) for failure in verdict.failures)


@pytest.mark.parametrize("violation", list(VIOLATIONS))
def test_a_stereo_failure_has_the_excess_of_that_channel_alone(violation):
    # Nothing is averaged or summed across channels: the stereo excess is the mono one.
    make, _ = VIOLATIONS[violation]
    loud = make()

    mono = precheck(loud, SAMPLE_RATE).failures
    stereo = precheck(numpy.column_stack([quiet_beside(loud), loud]), SAMPLE_RATE).failures

    assert [(f.limit, f.excess_db) for f in stereo] == [(f.limit, f.excess_db) for f in mono]


@pytest.mark.parametrize("violation", list(VIOLATIONS))
def test_opposite_polarity_cannot_cancel_a_violation(violation):
    # Left and right in opposite polarity sum to silence; each speaker still gets
    # its own loud signal, so both are refused.
    make, expected = VIOLATIONS[violation]
    loud = make()
    assert not numpy.any(loud + -loud)

    verdict = precheck(numpy.column_stack([loud, -loud]), SAMPLE_RATE)

    assert [(f.speaker, f.limit) for f in verdict.failures] == [
        (speaker, limit) for speaker in (0, 1) for limit in expected
    ]


def test_two_speakers_within_every_limit_play():
    left = faded(tone(0.9), 480)
    assert precheck(numpy.column_stack([left, -left]), SAMPLE_RATE).plays


def test_one_speaker_still_checks_as_before():
    loud = bass_tone(amplitude_for_dbfs(WOOFER_FAST_LIMIT_DBFS + 2), 6)
    [mono] = precheck(loud, SAMPLE_RATE).failures
    [column] = precheck(loud[:, numpy.newaxis], SAMPLE_RATE).failures

    assert mono == column
    assert mono.speaker == 0


def test_more_signals_than_the_two_speakers_is_an_error():
    # A stereo signal with its axes swapped, (2, frames), would read as `frames`
    # speakers of two samples each, too short for any average to rise. Refuse it.
    loud = bass_tone(amplitude_for_dbfs(WOOFER_FAST_LIMIT_DBFS + 2), 6)
    swapped = numpy.vstack([loud, loud])

    with pytest.raises(ValueError, match="speakers"):
        precheck(swapped, SAMPLE_RATE)
    with pytest.raises(ValueError, match="speakers"):
        precheck(numpy.zeros((480, 3)), SAMPLE_RATE)


def test_a_signal_for_no_speaker_is_an_error():
    with pytest.raises(ValueError, match="speakers"):
        precheck(numpy.zeros((480, 0)), SAMPLE_RATE)


@pytest.mark.parametrize("speaker", [0, 1], ids=["left", "right"])
@pytest.mark.parametrize("violation", ["true peak", "tweeter fast average"])
def test_a_stereo_file_with_a_violation_on_either_channel_is_refused(tmp_path, violation, speaker):
    make, expected = VIOLATIONS[violation]
    loud = make()
    channels = [quiet_beside(loud), quiet_beside(loud)]
    channels[speaker] = loud
    path = tmp_path / "stereo.wav"
    write_float_file(path, numpy.column_stack(channels))

    verdict = precheck_file(path)

    assert [(f.speaker, f.limit) for f in verdict.failures] == [(speaker, x) for x in expected]


def test_a_stereo_file_in_opposite_polarity_is_refused_on_both_channels(tmp_path):
    loud = intersample_burst(1.2)
    path = tmp_path / "opposite.wav"
    write_float_file(path, numpy.column_stack([loud, -loud]))

    verdict = precheck_file(path)

    assert [(f.speaker, f.limit) for f in verdict.failures] == [(0, "true peak"), (1, "true peak")]
