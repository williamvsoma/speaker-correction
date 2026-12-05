"""The sustained measurement carries on from one sound to the next (level-limits.md,
The check): a sequence measured in pieces, each starting from where the last left
off, reads as the whole sequence does. Nothing plays."""

import dataclasses
import math

import numpy
import pytest

from speaker_correction.sustained import (
    FAST_TIME_CONSTANT_S,
    SLOW_TIME_CONSTANT_S,
    SustainedState,
    measure_sustained,
    measure_sustained_levels,
    rest,
)

SAMPLE_RATE = 48000


def noise(seconds: float, seed: int, level: float = 0.3) -> numpy.ndarray:
    return level * numpy.random.default_rng(seed).standard_normal(round(seconds * SAMPLE_RATE))


def test_a_cold_state_has_every_average_at_zero():
    cold = SustainedState.cold(SAMPLE_RATE)

    assert cold.sample_rate == SAMPLE_RATE
    assert (cold.woofer_fast, cold.woofer_slow, cold.tweeter_fast, cold.tweeter_slow) == (0,) * 4
    assert not any(cold.woofer_filter) and not any(cold.tweeter_filter)


def test_from_a_cold_state_the_levels_are_those_of_the_signal_alone():
    signal = noise(3, 0)

    measured = measure_sustained(signal, SAMPLE_RATE, SustainedState.cold(SAMPLE_RATE))

    assert measured.levels == measure_sustained_levels(signal, SAMPLE_RATE)
    assert measure_sustained(signal, SAMPLE_RATE).levels == measured.levels


def test_the_end_state_holds_the_last_value_of_each_average():
    # A held 100 Hz tone for 10 s: the fast average has settled at the woofer's held
    # power (0.5 a^2), the slow one has covered 1 - exp(-0.5) of the way.
    amplitude = 0.5
    t = numpy.arange(10 * SAMPLE_RATE) / SAMPLE_RATE
    signal = amplitude * numpy.sin(2 * numpy.pi * 100 * t)

    state = measure_sustained(signal, SAMPLE_RATE).state

    held = 0.5 * amplitude**2
    assert state.woofer_fast == pytest.approx(held, rel=1e-3)
    assert state.woofer_slow == pytest.approx(held * (1 - math.exp(-10 / 20)), rel=1e-3)
    assert state.tweeter_fast < held * 1e-3


def levels_of(*pieces: numpy.ndarray) -> tuple[list, SustainedState]:
    state = SustainedState.cold(SAMPLE_RATE)
    levels = []
    for piece in pieces:
        measured = measure_sustained(piece, SAMPLE_RATE, state)
        levels.append(measured.levels)
        state = measured.state
    return levels, state


def highest(levels: list) -> tuple[float, ...]:
    return tuple(
        max(getattr(level, field.name) for level in levels)
        for field in dataclasses.fields(levels[0])
    )


@pytest.mark.parametrize("cuts", [[1], [24000, 24001], [7, 100000, 200000]])
def test_a_sequence_measured_in_pieces_reads_as_the_whole(cuts):
    # A burst of bass, a rest, then bright noise: every boundary carries the crossover
    # filters' state and all four averages across.
    signal = numpy.concatenate(
        [noise(2, 1), numpy.zeros(SAMPLE_RATE // 2), numpy.diff(noise(3, 2), prepend=0)]
    )

    [whole], whole_state = levels_of(signal)
    pieces, piece_state = levels_of(*numpy.split(signal, cuts))

    assert highest(pieces) == pytest.approx(highest([whole]), abs=1e-9)
    for field in dataclasses.fields(SustainedState):
        assert getattr(piece_state, field.name) == pytest.approx(
            getattr(whole_state, field.name), rel=1e-12, abs=1e-15
        )


def test_carrying_the_state_raises_the_levels_of_the_next_sound():
    first = noise(20, 3)
    second = noise(1, 4)

    after = measure_sustained(first, SAMPLE_RATE).state
    cold = measure_sustained(second, SAMPLE_RATE).levels
    carried = measure_sustained(second, SAMPLE_RATE, after).levels

    assert carried.woofer_slow > cold.woofer_slow + 5
    assert carried.tweeter_slow > cold.tweeter_slow + 5


def test_no_samples_leave_the_state_as_it_was_and_read_minus_infinity():
    state = measure_sustained(noise(1, 5), SAMPLE_RATE).state

    measured = measure_sustained(numpy.zeros(0), SAMPLE_RATE, state)

    assert measured.state == state
    assert measured.levels.woofer_fast == -math.inf


def test_measuring_leaves_the_state_it_started_from_unchanged():
    state = measure_sustained(noise(1, 6), SAMPLE_RATE).state
    before = dataclasses.astuple(state)

    measure_sustained(noise(1, 7), SAMPLE_RATE, state)

    assert dataclasses.astuple(state) == before
    with pytest.raises(dataclasses.FrozenInstanceError):
        state.woofer_fast = 0.0  # type: ignore[misc]


def test_a_state_at_another_sample_rate_is_an_error():
    with pytest.raises(ValueError, match="sample rate"):
        measure_sustained(noise(1, 8), SAMPLE_RATE, SustainedState.cold(44100))


def test_a_rest_reads_as_that_much_silence():
    state = measure_sustained(noise(2, 9), SAMPLE_RATE).state
    frames = SAMPLE_RATE // 3

    rested = rest(state, frames)
    silent = measure_sustained(numpy.zeros(frames), SAMPLE_RATE, state).state

    assert rested == silent


def test_a_long_rest_lets_each_average_fall_by_its_own_time_constant():
    state = measure_sustained(noise(30, 10), SAMPLE_RATE).state
    seconds = 60

    rested = rest(state, seconds * SAMPLE_RATE)
    silent = measure_sustained(numpy.zeros(seconds * SAMPLE_RATE), SAMPLE_RATE, state).state

    fast, slow = (
        math.exp(-seconds / FAST_TIME_CONSTANT_S),
        math.exp(-seconds / SLOW_TIME_CONSTANT_S),
    )
    assert rested.woofer_slow == pytest.approx(silent.woofer_slow, rel=1e-9)
    assert rested.tweeter_slow == pytest.approx(silent.tweeter_slow, rel=1e-9)
    assert rested.woofer_slow == pytest.approx(state.woofer_slow * slow, rel=1e-3)
    assert rested.woofer_fast == pytest.approx(state.woofer_fast * fast, rel=1e-3, abs=1e-300)
    assert rested.tweeter_slow == pytest.approx(state.tweeter_slow * slow, rel=1e-3)


def test_a_negative_rest_is_an_error():
    with pytest.raises(ValueError, match="rest"):
        rest(SustainedState.cold(SAMPLE_RATE), -1)
