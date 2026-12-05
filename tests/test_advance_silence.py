"""Silence between sounds cools both running averages (level-limits.md, The check;
#20): `advance_silence` ages the playback history across a rest as an explicitly
silent stretch would, and `shortest_rest` chooses a rest using the check itself.
Nothing plays."""

import dataclasses
import math

import numpy
import pytest

from speaker_correction import precheck as precheck_module
from speaker_correction.precheck import (
    TWEETER_SLOW_LIMIT_DBFS,
    advance_silence,
    cold_state,
    played,
    precheck,
    shortest_rest,
)
from speaker_correction.sustained import FAST_TIME_CONSTANT_S, SLOW_TIME_CONSTANT_S

SAMPLE_RATE = 48000
AVERAGES = ("woofer_fast", "woofer_slow", "tweeter_fast", "tweeter_slow")


@pytest.fixture(autouse=True)
def starting_limits(monkeypatch, tmp_path):
    """The starting limits (P-28), whatever William later commits (Q-24)."""
    empty = tmp_path / "measured.toml"
    empty.write_text("", encoding="utf-8")
    monkeypatch.setattr(precheck_module, "MEASURED_PATH", empty)


def high_tone(level_dbfs: float, seconds: float, frequency: float = 15000) -> numpy.ndarray:
    t = numpy.arange(round(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    samples = math.sqrt(2) * 10 ** (level_dbfs / 20) * numpy.sin(2 * numpy.pi * frequency * t)
    fade = 480
    ramp = 0.5 - 0.5 * numpy.cos(numpy.pi * numpy.arange(fade) / fade)
    samples[:fade] *= ramp
    samples[-fade:] *= ramp[::-1]
    return samples


def loud_history():
    """Both speakers after 3 s of broadband noise, the left louder: every average warm."""
    rng = numpy.random.default_rng(20)
    noise = rng.standard_normal((3 * SAMPLE_RATE, 2)) * [0.1, 0.03]
    return played(cold_state(SAMPLE_RATE), noise, SAMPLE_RATE)


# The repeated-sound fixture of #19: 20 s of 15 kHz at -25.5 dBFS on the left. It plays
# cold, and is refused played again straight after (tweeter slow average, 0.87 dB over).
REPEATED = numpy.column_stack(
    [
        high_tone(-25.5, 20),
        0.001 * numpy.sin(2 * numpy.pi * 440 * numpy.arange(20 * SAMPLE_RATE) / SAMPLE_RATE),
    ]
)


@pytest.mark.parametrize("seconds", [0.25, 1.0, 2.5, 30.0])
def test_advancing_by_a_silence_matches_playing_that_silence_on_both_channels(seconds):
    history = loud_history()
    frames = round(seconds * SAMPLE_RATE)

    advanced = advance_silence(history, seconds)
    silent = played(history, numpy.zeros((frames, 2)), SAMPLE_RATE)

    assert len(advanced) == 2
    for speaker in range(2):
        for name in AVERAGES:
            assert getattr(advanced[speaker], name) == pytest.approx(
                getattr(silent[speaker], name), rel=1e-9, abs=1e-300
            )
        assert advanced[speaker].woofer_filter == pytest.approx(
            silent[speaker].woofer_filter, abs=1e-12
        )
        assert advanced[speaker].tweeter_filter == pytest.approx(
            silent[speaker].tweeter_filter, abs=1e-12
        )


def test_the_fast_average_drops_faster_than_the_slow_one():
    history = loud_history()

    [left, right] = advance_silence(history, 2.0)

    for before, after in zip(history, (left, right), strict=True):
        for band in ("woofer", "tweeter"):
            fast = getattr(after, f"{band}_fast") / getattr(before, f"{band}_fast")
            slow = getattr(after, f"{band}_slow") / getattr(before, f"{band}_slow")
            assert fast < slow < 1
            assert fast == pytest.approx(math.exp(-2 / FAST_TIME_CONSTANT_S), rel=0.05)
            assert slow == pytest.approx(math.exp(-2 / SLOW_TIME_CONSTANT_S), rel=0.05)


def test_zero_silence_gives_the_same_state():
    history = loud_history()

    assert advance_silence(history, 0) == history
    assert advance_silence(history, 0.0) == tuple(history)


def test_advancing_leaves_the_history_it_was_given_unchanged():
    history = loud_history()
    copy = tuple(dataclasses.replace(state) for state in history)

    advance_silence(history, 10)

    assert history == copy


@pytest.mark.parametrize("seconds", [math.inf, math.nan, -1.0])
def test_a_silence_is_a_finite_number_of_seconds(seconds):
    with pytest.raises(ValueError, match="a rest is a finite number of seconds, 0 or more"):
        advance_silence(cold_state(SAMPLE_RATE), seconds)


def expected_rest_s() -> float:
    """The rest after which the second play's slow average just reaches its limit:
    starting from P(1 - e^-1) e^(-r/20), 20 s more climb to s e^-1 + P(1 - e^-1)."""
    power = 10 ** (-25.5 / 10)
    limit = 10 ** (TWEETER_SLOW_LIMIT_DBFS / 10)
    climbed = 1 - math.exp(-1)
    return -SLOW_TIME_CONSTANT_S * math.log((limit / power - climbed) / (climbed * math.exp(-1)))


def test_the_repeated_sound_refused_back_to_back_plays_after_the_rest_the_check_chooses():
    after = precheck(REPEATED, SAMPLE_RATE).projected
    assert not precheck(REPEATED, SAMPLE_RATE, state=after).plays

    seconds = shortest_rest(after, REPEATED, SAMPLE_RATE)

    assert seconds == pytest.approx(expected_rest_s(), abs=0.5)  # about 22.4 s
    assert precheck(REPEATED, SAMPLE_RATE, state=advance_silence(after, seconds)).plays
    shorter = advance_silence(after, seconds - 0.1)
    assert not precheck(REPEATED, SAMPLE_RATE, state=shorter).plays


def test_a_sound_that_already_plays_needs_no_rest():
    assert shortest_rest(cold_state(SAMPLE_RATE), REPEATED, SAMPLE_RATE) == 0.0


def test_a_sound_refused_from_a_cold_start_has_no_rest_that_lets_it_play():
    too_loud = REPEATED * 10 ** (2 / 20)  # over both tweeter limits from cold
    after = precheck(REPEATED, SAMPLE_RATE).projected

    with pytest.raises(ValueError, match="refused even from a cold start"):
        shortest_rest(after, too_loud, SAMPLE_RATE)
