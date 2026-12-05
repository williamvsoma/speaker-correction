"""The offline fit's lookahead, set in milliseconds independently of the
lookback (D-07, D-33, Q-28), and the one time convention every lookahead is
fitted and scored under."""

import numpy
import pytest

from speaker_correction.linear_baseline import select_linear_baseline
from speaker_correction.loss import waveform_error
from speaker_correction.simulation import (
    LinearCorrector,
    Room,
    apply_linear,
    fit_linear,
    generate_input,
    generate_stereo_input,
    held_out_error,
    no_correction,
    simulate_room,
    target,
)

SAMPLE_RATE = 48_000
TRAVEL = 40
"""The travel time to the main arrival, in samples."""
GAP = 20
"""Samples between the main arrival and its echo, or the pre-echo before it."""


def _room(pre: float = 0.0, post: float = 0.0) -> Room:
    """A main arrival at `TRAVEL`, the target's timing reference, with a pre-echo
    `GAP` samples before it and an echo `GAP` after it. The pre-echo's inverse
    needs future taps (offsets -GAP, -2 GAP, ...), the echo's past ones."""
    response = numpy.zeros(TRAVEL + GAP + 1)
    response[TRAVEL - GAP] = pre
    response[TRAVEL] = 1.0
    response[TRAVEL + GAP] = post
    return Room(impulse_response=response, travel_delay=TRAVEL, sample_rate=SAMPLE_RATE)


def _impulse_response(corrector: LinearCorrector, frames: int = 1_000) -> numpy.ndarray:
    """The corrector's output for a generated unit impulse at sample 0, by
    offset from the target's moment: output sample n answers to offset
    n - lookahead."""
    impulse = numpy.zeros(frames)
    impulse[0] = 1.0
    return apply_linear(impulse, corrector)


def _fit(room: Room, lookahead_ms: float, lookback_ms: float = 2.0) -> LinearCorrector:
    return fit_linear(
        room,
        generate_input(seed=1, frames=6_000),
        lookback_ms=lookback_ms,
        lookahead_ms=lookahead_ms,
        linear_regularization=0.0,
    )


@pytest.mark.parametrize("lookahead_ms", [0.0, 2.0])
def test_the_taps_span_the_future_and_past_offsets_the_two_lengths_give(lookahead_ms):
    corrector = _fit(_room(post=0.5), lookahead_ms)

    # 2 ms at 48 kHz: 96 future samples; the lookback's 2 ms: 96 past ones.
    lookahead = round(lookahead_ms * 48)
    assert (corrector.lookahead, corrector.lookback, corrector.sample_rate) == (
        lookahead,
        96,
        SAMPLE_RATE,
    )
    numpy.testing.assert_array_equal(corrector.offsets, numpy.arange(-lookahead, 97))
    response = _impulse_response(corrector)
    # Nothing before the earliest future offset can exist (it is causal) and
    # nothing after the last past offset.
    numpy.testing.assert_allclose(response[lookahead + 96 + 1 :], 0.0, atol=1e-12)
    numpy.testing.assert_allclose(response[: corrector.taps.size], corrector.taps, atol=1e-12)
    # The echo is cancelled on the past side; the target's moment holds the gain 1.
    at = dict(zip(corrector.offsets.tolist(), response, strict=False))
    for offset, tap in ((0, 1.0), (GAP, -0.5), (2 * GAP, 0.25), (3 * GAP, -0.125)):
        assert at[offset] == pytest.approx(tap, abs=0.01)


def test_changing_only_the_lookahead_keeps_the_past_window():
    room = _room(post=0.5)
    without = _fit(room, lookahead_ms=0.0)
    ahead = _fit(room, lookahead_ms=2.0)

    assert without.lookback == ahead.lookback == 96
    assert (without.lookahead, ahead.lookahead) == (0, 96)
    # The past offsets 0 to 96 hold the same taps; the future ones are unused.
    numpy.testing.assert_allclose(ahead.taps[ahead.lookahead :], without.taps, atol=1e-3)
    numpy.testing.assert_allclose(ahead.taps[: ahead.lookahead], 0.0, atol=5e-3)


def test_future_taps_cancel_a_pre_echo_that_no_lookahead_can_reach():
    room = _room(pre=0.5)
    held_out = generate_input(seed=2, frames=6_000)
    without = _fit(room, lookahead_ms=0.0)
    ahead = _fit(room, lookahead_ms=2.0)

    # The pre-echo's inverse sits at future offsets -GAP, -2 GAP, ..., halving.
    at = dict(zip(ahead.offsets.tolist(), ahead.taps, strict=True))
    for offset, tap in ((0, 1.0), (-GAP, -0.5), (-2 * GAP, 0.25), (-3 * GAP, -0.125)):
        assert at[offset] == pytest.approx(tap, abs=0.01)
    assert without.offsets.min() == 0
    assert held_out_error(room, ahead, held_out) < 0.01 * held_out_error(room, without, held_out)


def test_the_lookahead_is_counted_at_the_runs_sample_rate():
    room = Room(impulse_response=numpy.array([1.0, 0.3]), travel_delay=0, sample_rate=8_000)
    corrector = fit_linear(
        room,
        generate_input(seed=3, frames=500),
        lookback_ms=2.0,
        lookahead_ms=1.0,
        sample_rate_hz=8_000,
    )
    assert (corrector.lookahead, corrector.lookback, corrector.sample_rate) == (8, 16, 8_000)
    assert (corrector.lookahead_ms, corrector.lookback_ms) == (1.0, 2.0)


def test_omitting_the_lookahead_starts_at_250_ms():
    room = Room(impulse_response=numpy.array([1.0, 0.3]), travel_delay=0, sample_rate=8_000)
    fitting = generate_input(seed=3, frames=4_000)
    corrector = fit_linear(room, fitting, lookback_ms=1.0, sample_rate_hz=8_000)
    assert (corrector.lookahead, corrector.lookahead_ms) == (2_000, 250.0)

    baseline = select_linear_baseline(
        room,
        fitting,
        generate_input(seed=4, frames=4_000),
        lookbacks_ms=(1.0,),
        smoothings=(0.0,),
        sample_rate_hz=8_000,
    )
    assert baseline.corrector.lookahead == 2_000
    assert baseline.lookahead_ms == 250.0


def test_the_baseline_takes_its_lookahead_apart_from_its_lookbacks():
    room = _room(post=0.5)
    fitting = generate_input(seed=1, frames=4_000)
    baseline = select_linear_baseline(
        room,
        fitting,
        generate_input(seed=2, frames=4_000),
        lookbacks_ms=(0.5, 2.0),
        smoothings=(0.0,),
        lookahead_ms=1.0,
    )
    assert baseline.corrector.lookahead == 48
    assert baseline.corrector.lookback == 96


def test_a_stereo_fit_reports_its_lookahead_and_lookback_in_samples():
    rooms = (_room(post=0.5), _room(post=-0.25))
    filters = fit_linear(
        rooms, generate_stereo_input(seed=7, frames=1_000), lookback_ms=0.5, lookahead_ms=0.25
    )
    assert (filters.lookahead, filters.lookback, filters.sample_rate) == (12, 24, SAMPLE_RATE)
    assert filters.left_to_left.size == 12 + 24 + 1


def test_scoring_holds_each_lookahead_to_its_own_delayed_target_over_every_sample():
    """The convention: mic sample n is scored against input sample
    n - travel - lookahead, over every sample of the signal from rest (the
    target is silence before the delay)."""
    room = _room(post=0.5)
    held_out = generate_input(seed=2, frames=3_000)
    for lookahead_ms in (0.0, 2.0):
        corrector = _fit(room, lookahead_ms)
        mic = simulate_room(apply_linear(held_out, corrector), room)
        delay = TRAVEL + corrector.lookahead
        wanted = numpy.concatenate([numpy.zeros(delay), held_out[:-delay]])
        numpy.testing.assert_array_equal(wanted, target(room, held_out, corrector.lookahead))
        expected = float(numpy.mean((mic - wanted) ** 2))
        assert held_out_error(room, corrector, held_out) == pytest.approx(expected, rel=1e-12)
        assert expected == pytest.approx(waveform_error(mic, wanted), rel=1e-12)


def test_scoring_refuses_a_corrector_fitted_at_another_sample_rate():
    corrector = fit_linear(
        Room(numpy.array([1.0]), travel_delay=0, sample_rate=8_000),
        generate_input(seed=3, frames=500),
        lookback_ms=1.0,
        lookahead_ms=1.0,
        sample_rate_hz=8_000,
    )
    with pytest.raises(ValueError, match="sample rate"):
        held_out_error(_room(), corrector, generate_input(seed=2, frames=500))
    # A corrector built by hand, with no sample rate, is scored as before.
    assert held_out_error(
        _room(), no_correction(3), generate_input(seed=2, frames=500)
    ) == pytest.approx(0.0, abs=1e-25)


@pytest.mark.parametrize("lookahead_ms", [-1.0, float("nan"), float("inf")])
def test_the_fit_refuses_a_lookahead_out_of_range(lookahead_ms):
    with pytest.raises(ValueError, match="lookahead"):
        _fit(_room(), lookahead_ms)
