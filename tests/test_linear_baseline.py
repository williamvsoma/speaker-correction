"""The linear fit's lookback and smoothing, and the linear-only baseline chosen
on validation data (D-07, P-05, P-32)."""

import numpy
import pytest
import scipy.linalg

import speaker_correction
from speaker_correction.linear_baseline import select_linear_baseline
from speaker_correction.simulation import (
    LinearCorrector,
    Room,
    fit_linear,
    generate_input,
    generate_room,
    generate_stereo_input,
    held_out_error,
    smoothing_profile,
    target,
)

SAMPLE_RATE = 48_000
ECHO = 30
"""The echo's delay after the direct sound, in samples."""


def _echo_room() -> Room:
    """A direct sound and one echo at half its level, `ECHO` samples later. Its
    inverse has taps at past offsets 0, ECHO, 2 ECHO, ... halving each time."""
    response = numpy.zeros(ECHO + 1)
    response[0] = 1.0
    response[ECHO] = 0.5
    return Room(impulse_response=response, travel_delay=0, sample_rate=SAMPLE_RATE)


def test_the_lookback_sets_the_past_offsets_the_filter_supports():
    room = _echo_room()
    signal = generate_input(seed=1, frames=6_000)
    held_out = generate_input(seed=2, frames=6_000)
    lookahead = 4

    short = fit_linear(
        room, signal, lookback_ms=0.5, lookahead_ms=lookahead / 48, linear_regularization=0.0
    )
    long = fit_linear(
        room, signal, lookback_ms=6.0, lookahead_ms=lookahead / 48, linear_regularization=0.0
    )

    # 0.5 ms and 6 ms at 48 kHz: 24 and 288 past samples, beside the lookahead.
    assert (short.lookback, long.lookback) == (24, 288)
    assert short.taps.size == lookahead + 24 + 1
    assert long.taps.size == lookahead + 288 + 1
    impulse = numpy.zeros(400)
    impulse[0] = 1.0
    for corrector in (short, long):
        response = corrector.apply(impulse)
        past = response[lookahead + corrector.lookback + 1 :]
        numpy.testing.assert_allclose(past, 0, atol=1e-12)
    # The long lookback reaches nine of the echo's past offsets and cancels it;
    # the short one stops before the first of them.
    for offset, tap in ((0, 1.0), (ECHO, -0.5), (2 * ECHO, 0.25), (3 * ECHO, -0.125)):
        assert long.taps[lookahead + offset] == pytest.approx(tap, abs=0.01)
    assert held_out_error(room, long, held_out) < 0.01 * held_out_error(room, short, held_out)


def test_the_lookback_is_counted_at_the_given_sample_rate():
    room = Room(impulse_response=numpy.array([1.0, 0.3]), travel_delay=0, sample_rate=8_000)
    corrector = fit_linear(
        room,
        generate_input(seed=3, frames=500),
        lookback_ms=2.0,
        lookahead_ms=2 * 1000 / 8_000,
        sample_rate_hz=8_000,
    )
    assert corrector.lookback == 16


def test_the_fit_refuses_a_sample_rate_other_than_the_rooms():
    room = Room(impulse_response=numpy.array([1.0, 0.3]), travel_delay=0, sample_rate=8_000)
    with pytest.raises(ValueError, match="sample rate"):
        fit_linear(room, generate_input(seed=3, frames=500), lookback_ms=2.0, lookahead_ms=2 / 48)


@pytest.mark.parametrize(
    "arguments",
    [
        {"lookback_ms": -1.0},
        {"lookback_ms": float("nan")},
        {"lookahead_ms": -1.0},
        {"linear_smoothing": -0.1},
        {"linear_smoothing": float("inf")},
        {"linear_regularization": -1e-6},
    ],
)
def test_the_fit_refuses_settings_out_of_range(arguments):
    settings = {"lookback_ms": 0.5, "lookahead_ms": 4 / 48} | arguments
    with pytest.raises(ValueError):
        fit_linear(_echo_room(), generate_input(seed=1, frames=2_000), **settings)


def test_the_starting_lookback_and_lookahead_are_500_and_250_ms_at_48_khz():
    room = Room(impulse_response=numpy.array([1.0]), travel_delay=0, sample_rate=SAMPLE_RATE)
    corrector = fit_linear(room, generate_input(seed=4, frames=96_000))
    assert (corrector.lookback, corrector.lookahead) == (24_000, 12_000)
    assert corrector.taps[12_000] == pytest.approx(1.0, rel=1e-5)


def test_the_smoothing_charges_taps_more_the_further_they_are_from_the_target():
    profile = smoothing_profile(lookahead=4, lookback=8)
    numpy.testing.assert_allclose(
        profile,
        [
            1.0,
            0.5625,
            0.25,
            0.0625,
            0.0,
            1 / 64,
            4 / 64,
            9 / 64,
            16 / 64,
            25 / 64,
            36 / 64,
            49 / 64,
            1.0,
        ],
    )
    numpy.testing.assert_allclose(smoothing_profile(lookahead=0, lookback=2), [0.0, 0.25, 1.0])
    numpy.testing.assert_allclose(smoothing_profile(lookahead=0, lookback=0), [0.0])


def _dense_smoothed_fit(room, signal, lookahead, lookback, regularization, smoothing):
    """Regularised least squares solved densely: the valid-sample convolution
    matrix of the mic signal, and both penalties relative to its energy."""
    taps = lookahead + lookback + 1
    recorded = room.play(signal)
    first_row = numpy.zeros(taps)
    first_row[0] = recorded[0]
    matrix = scipy.linalg.toeplitz(recorded, first_row)
    energy = recorded @ recorded
    penalty = energy * (regularization + smoothing * smoothing_profile(lookahead, lookback))
    normal = matrix.T @ matrix + numpy.diag(penalty)
    return scipy.linalg.solve(normal, matrix.T @ target(room, signal, lookahead), assume_a="pos")


@pytest.mark.parametrize(
    ("room", "lookahead", "lookback", "regularization", "smoothing"),
    [
        (_echo_room(), 4, 40, 0.0, 0.0),
        (_echo_room(), 4, 40, 1e-6, 1e-3),
        (_echo_room(), 4, 40, 0.0, 0.1),
        (generate_room(seed=0, length_s=0.01), 64, 191, 1e-6, 1e-2),
    ],
)
def test_the_smoothed_fit_is_regularised_least_squares(
    room, lookahead, lookback, regularization, smoothing
):
    signal = generate_input(seed=5, frames=2_000)
    reference = _dense_smoothed_fit(room, signal, lookahead, lookback, regularization, smoothing)

    corrector = fit_linear(
        room,
        signal,
        lookback_ms=lookback * 1000 / SAMPLE_RATE,
        lookahead_ms=lookahead / 48,
        linear_smoothing=smoothing,
        linear_regularization=regularization,
    )

    numpy.testing.assert_allclose(
        corrector.taps, reference, rtol=0, atol=1e-8 * numpy.abs(reference).max()
    )


def test_smoothing_shortens_the_filter_and_smooths_its_response():
    room = generate_room(seed=0, length_s=0.02)
    signal = generate_input(seed=6, frames=9_600)
    settings = {"lookback_ms": 10.0, "lookahead_ms": 64 / 48}

    plain = fit_linear(room, signal, **settings)
    smoothed = fit_linear(room, signal, linear_smoothing=1.0, **settings)

    assert not numpy.allclose(plain.taps, smoothed.taps, atol=1e-3)
    # The far half of the lookback carries less energy.
    far = slice(64 + plain.lookback // 2, None)
    assert numpy.sum(smoothed.taps[far] ** 2) < 0.5 * numpy.sum(plain.taps[far] ** 2)

    # The corrector's response in dB varies less from one bin to the next.
    def roughness(corrector: LinearCorrector) -> float:
        level = 20 * numpy.log10(numpy.abs(numpy.fft.rfft(corrector.taps, 8_192)))
        return float(numpy.mean(numpy.diff(level) ** 2))

    assert roughness(smoothed) < 0.5 * roughness(plain)


def test_the_four_filters_take_the_lookback_and_smoothing():
    rooms = (generate_room(seed=1, length_s=0.01), generate_room(seed=2, length_s=0.01))
    x = generate_stereo_input(seed=7, frames=2_000)
    settings = {"lookback_ms": 2.0, "lookahead_ms": 32 / 48}

    plain = fit_linear(rooms, x, **settings)
    smoothed = fit_linear(rooms, x, linear_smoothing=1.0, **settings)

    assert plain.lookback == 96
    for name in ("left_to_left", "right_to_right", "left_to_right", "right_to_left"):
        assert getattr(plain, name).size == 32 + 96 + 1
    assert not numpy.allclose(plain.left_to_left, smoothed.left_to_left, atol=1e-3)


def test_each_fit_returns_its_own_read_only_filters():
    room = _echo_room()
    signal = generate_input(seed=8, frames=2_000)
    first = fit_linear(room, signal, lookback_ms=1.0, lookahead_ms=4 / 48)
    second = fit_linear(room, signal, lookback_ms=1.0, lookahead_ms=4 / 48)

    numpy.testing.assert_array_equal(first.taps, second.taps)
    assert not numpy.shares_memory(first.taps, second.taps)
    with pytest.raises(ValueError, match="read-only"):
        first.taps[4] = 0.0
    # Another method starts from a copy and changes only that.
    joint = numpy.array(first.taps)
    joint[4] += 1.0
    numpy.testing.assert_array_equal(first.taps, second.taps)

    taps = numpy.array([0.0, 1.0])
    corrector = LinearCorrector(taps=taps, lookahead=1)
    taps[1] = 5.0
    assert corrector.taps[1] == 1.0


def test_the_four_filters_are_read_only_copies():
    rooms = (generate_room(seed=1, length_s=0.01), generate_room(seed=2, length_s=0.01))
    filters = fit_linear(
        rooms, generate_stereo_input(seed=7, frames=1_000), lookback_ms=1.0, lookahead_ms=8 / 48
    )
    with pytest.raises(ValueError, match="read-only"):
        filters.left_to_right[0] = 1.0


def test_the_baseline_is_the_candidate_with_the_lowest_validation_error():
    room = _echo_room()
    fitting = generate_input(seed=9, frames=6_000)
    validation = generate_input(seed=10, frames=6_000)
    lookbacks_ms = (0.5, 2.0)
    smoothings = (0.0, 1.0)

    baseline = select_linear_baseline(
        room,
        fitting,
        validation,
        lookbacks_ms=lookbacks_ms,
        smoothings=smoothings,
        lookahead_ms=4 / 48,
    )

    assert set(baseline.validation_errors) == {(b, s) for b in lookbacks_ms for s in smoothings}
    for (lookback_ms, smoothing), error in baseline.validation_errors.items():
        fresh = fit_linear(
            room, fitting, lookback_ms=lookback_ms, lookahead_ms=4 / 48, linear_smoothing=smoothing
        )
        assert error == held_out_error(room, fresh, validation)
    best = min(baseline.validation_errors, key=baseline.validation_errors.get)
    assert (baseline.lookback_ms, baseline.linear_smoothing) == best == (2.0, 0.0)
    fresh = fit_linear(room, fitting, lookback_ms=2.0, lookahead_ms=4 / 48)
    numpy.testing.assert_array_equal(baseline.corrector.taps, fresh.taps)


def test_selecting_a_baseline_never_reuses_filters_another_method_changed():
    room = _echo_room()
    fitting = generate_input(seed=9, frames=6_000)
    validation = generate_input(seed=10, frames=6_000)

    def select():
        return select_linear_baseline(
            room,
            fitting,
            validation,
            lookbacks_ms=(0.5, 2.0),
            smoothings=(0.0,),
            lookahead_ms=4 / 48,
        )

    first = select()
    # The joint system starts from the baseline's filters (P-05) and trains its own copy.
    joint = LinearCorrector(taps=first.corrector.taps * 0.5, lookahead=4)
    assert held_out_error(room, joint, validation) > first.validation_errors[(2.0, 0.0)]

    again = select()
    assert again.corrector is not first.corrector
    assert not numpy.shares_memory(again.corrector.taps, first.corrector.taps)
    numpy.testing.assert_array_equal(again.corrector.taps, first.corrector.taps)
    assert again.validation_errors == first.validation_errors


def test_selection_refuses_an_empty_grid():
    with pytest.raises(ValueError, match="candidate"):
        select_linear_baseline(
            _echo_room(),
            generate_input(seed=1, frames=1_000),
            generate_input(seed=2, frames=1_000),
            lookbacks_ms=(),
            smoothings=(0.0,),
            lookahead_ms=4 / 48,
        )


def test_the_package_exposes_the_baseline_selection():
    assert speaker_correction.select_linear_baseline is select_linear_baseline
