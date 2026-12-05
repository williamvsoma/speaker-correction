"""The stereo linear corrector (D-14, D-17): four FIR filters, left-to-left,
right-to-right, left-to-right and right-to-left, give the two speaker drives;
two independent simulated speakers sum at the one mic; the fit finds all four
filters on a generated stereo input."""

import numpy
import pytest
import scipy.linalg
import scipy.signal

import speaker_correction
from speaker_correction.loss import (
    effort_penalty,
    erb_weighting,
    error_bank,
    waveform_error,
    weight,
)
from speaker_correction.simulation import (
    LinearFilters,
    Room,
    SpeakerDistortion,
    apply_linear,
    fit_linear,
    generate_input,
    generate_room,
    generate_stereo_input,
    held_out_error,
    no_stereo_correction,
    simulate_room,
    target,
)

SAMPLE_RATE = 48_000


def _delta(at: int, length: int, gain: float = 1.0) -> numpy.ndarray:
    taps = numpy.zeros(length)
    taps[at] = gain
    return taps


def _four_paths() -> LinearFilters:
    """Four filters that tell the paths apart: each a different delay and gain."""
    return LinearFilters(
        left_to_left=_delta(0, 6, 1.0),
        right_to_right=_delta(1, 6, 2.0),
        left_to_right=_delta(2, 6, 3.0),
        right_to_left=_delta(3, 6, 4.0),
        lookahead=0,
    )


def _room(delay: int, *reflections: tuple[int, float]) -> Room:
    response = numpy.zeros(max([delay, *(at for at, _ in reflections)]) + 1)
    response[delay] = 1.0
    for at, gain in reflections:
        response[at] += gain
    return Room(impulse_response=response, travel_delay=delay, sample_rate=SAMPLE_RATE)


def _tiny_rooms() -> tuple[Room, Room]:
    """Two different small rooms: the left speaker nearer than the right."""
    return _room(2, (5, 0.5), (9, -0.3)), _room(4, (6, -0.6), (11, 0.25))


def test_the_package_exposes_the_stereo_corrector():
    assert callable(speaker_correction.apply_linear)
    assert speaker_correction.LinearFilters is LinearFilters


def test_a_left_only_input_reaches_each_speaker_through_its_left_path():
    x = numpy.zeros((2, 12))
    x[0] = generate_input(seed=1, frames=12)

    u = apply_linear(x, _four_paths())

    numpy.testing.assert_allclose(u[0], x[0], atol=1e-12)  # left to left
    numpy.testing.assert_allclose(u[1][2:], 3.0 * x[0][:-2], atol=1e-12)  # left to right
    numpy.testing.assert_allclose(u[1][:2], 0.0, atol=1e-12)


def test_a_right_only_input_reaches_each_speaker_through_its_right_path():
    x = numpy.zeros((2, 12))
    x[1] = generate_input(seed=2, frames=12)

    u = apply_linear(x, _four_paths())

    numpy.testing.assert_allclose(u[1][1:], 2.0 * x[1][:-1], atol=1e-12)  # right to right
    numpy.testing.assert_allclose(u[0][3:], 4.0 * x[1][:-3], atol=1e-12)  # right to left
    numpy.testing.assert_allclose(u[0][:3], 0.0, atol=1e-12)


def test_each_drive_sums_its_two_paths():
    x = generate_stereo_input(seed=3, frames=50)
    filters = _four_paths()

    u = apply_linear(x, filters)

    left_only = apply_linear(numpy.stack([x[0], numpy.zeros(50)]), filters)
    right_only = apply_linear(numpy.stack([numpy.zeros(50), x[1]]), filters)
    numpy.testing.assert_allclose(u, left_only + right_only, atol=1e-12)
    assert u.shape == (2, 50)


def test_apply_linear_refuses_an_input_that_is_not_two_channels():
    with pytest.raises(ValueError, match="two channels"):
        apply_linear(numpy.zeros(10), _four_paths())
    with pytest.raises(ValueError, match="two channels"):
        apply_linear(numpy.zeros((3, 10)), _four_paths())


def test_the_mic_signal_is_the_sum_of_the_two_simulated_speakers():
    rooms = _tiny_rooms()
    distortions = (SpeakerDistortion((0.2, -0.1)), SpeakerDistortion((-0.3,)))
    u = generate_stereo_input(seed=4, frames=200, rms=0.3)

    mic = simulate_room(u, rooms, distortions)

    left = simulate_room(u[0], rooms[0], distortions[0])
    right = simulate_room(u[1], rooms[1], distortions[1])
    numpy.testing.assert_allclose(mic, left + right, atol=1e-12)
    assert mic.shape == (200,)
    # Each speaker has its own distortion: swapping them changes the mic signal.
    swapped = simulate_room(u, rooms, distortions[::-1])
    assert not numpy.allclose(mic, swapped)


def test_two_linear_speakers_need_no_distortion():
    rooms = _tiny_rooms()
    u = generate_stereo_input(seed=5, frames=100)

    expected = rooms[0].play(u[0]) + rooms[1].play(u[1])
    numpy.testing.assert_allclose(simulate_room(u, rooms), expected, atol=1e-12)
    numpy.testing.assert_allclose(simulate_room(u, rooms, (None, None)), expected, atol=1e-12)


def test_the_stereo_simulation_refuses_what_does_not_pair_up():
    rooms = _tiny_rooms()
    with pytest.raises(ValueError, match="two"):
        simulate_room(generate_input(seed=6, frames=50), rooms)
    with pytest.raises(ValueError, match="two"):
        simulate_room(generate_stereo_input(seed=6, frames=50), (rooms[0],))
    with pytest.raises(ValueError, match="two"):
        simulate_room(generate_stereo_input(seed=6, frames=50), rooms, (None,))
    other_rate = Room(rooms[1].impulse_response, rooms[1].travel_delay, 44_100)
    with pytest.raises(ValueError, match="sample rate"):
        simulate_room(generate_stereo_input(seed=6, frames=50), (rooms[0], other_rate))


def test_the_stereo_target_delays_each_channel_by_its_own_travel_time():
    rooms = _tiny_rooms()
    x = generate_stereo_input(seed=7, frames=40)

    wanted = target(rooms, x, lookahead=3)

    expected = numpy.zeros(40)
    expected[2 + 3 :] += x[0][: 40 - 5]
    expected[4 + 3 :] += x[1][: 40 - 7]
    numpy.testing.assert_allclose(wanted, expected, atol=1e-12)


def _regressors(rooms, x):
    """The mic signal of each path's input, in LinearFilters' order: left to left,
    right to right, left to right, right to left."""
    return [rooms[0].play(x[0]), rooms[1].play(x[1]), rooms[1].play(x[0]), rooms[0].play(x[1])]


def _dense_reference_fit(rooms, x, taps, lookahead, regularisation, weighting, effort_lambda):
    """The four filters solved densely: the valid-sample convolution matrices of
    the four paths side by side, per error filter, their normal equations summed
    with the filters' gains; the effort of each drive averaged over both
    speakers; the regularisation relative to the mean weighted mic energy of a
    path."""
    wanted = target(rooms, x, lookahead)
    filters, gains = error_bank(weighting, wanted)

    def convolution(signal):
        first_row = numpy.zeros(taps)
        first_row[0] = signal[0]
        return scipy.linalg.toeplitz(signal, first_row)

    normal = numpy.zeros((4 * taps, 4 * taps))
    right_hand_side = numpy.zeros(4 * taps)
    energy = 0.0
    for taps_of_filter, gain in zip(filters, gains, strict=True):
        recorded = [weight(r, taps_of_filter) for r in _regressors(rooms, x)]
        matrix = numpy.hstack([convolution(r) for r in recorded])
        normal += gain * matrix.T @ matrix
        right_hand_side += gain * matrix.T @ weight(wanted, taps_of_filter)
        energy += gain * sum(r @ r for r in recorded) / 4
    frames = x.shape[-1]
    zero = numpy.zeros((frames, taps))
    left_drive = numpy.hstack([convolution(x[0]), zero, zero, convolution(x[1])])
    right_drive = numpy.hstack([zero, convolution(x[1]), convolution(x[0]), zero])
    for drive in (left_drive, right_drive):
        normal += effort_lambda / (2 * frames) * drive.T @ drive
    normal += regularisation * energy * numpy.eye(4 * taps)
    return scipy.linalg.solve(normal, right_hand_side, assume_a="pos").reshape(4, taps)


def _taps(filters: LinearFilters) -> numpy.ndarray:
    return numpy.stack(
        [
            filters.left_to_left,
            filters.right_to_right,
            filters.left_to_right,
            filters.right_to_left,
        ]
    )


@pytest.mark.parametrize(
    ("rooms", "frames", "taps", "lookahead", "regularisation", "weighting", "effort_lambda"),
    [
        (_tiny_rooms(), 300, 12, 3, 1e-3, "none", 0.0),
        (_tiny_rooms(), 300, 12, 3, 1e-6, [1.0, -0.9], 0.0),
        (_tiny_rooms(), 300, 12, 3, 1e-4, "none", 0.05),
        (_tiny_rooms(), 300, 12, 3, 1e-4, erb_weighting(SAMPLE_RATE), 0.0),
        (
            (generate_room(seed=0, length_s=0.01), generate_room(seed=1, length_s=0.01)),
            2_000,
            128,
            64,
            1e-6,
            "none",
            0.0,
        ),
    ],
)
def test_the_four_filters_match_a_dense_reference_solve(
    rooms, frames, taps, lookahead, regularisation, weighting, effort_lambda
):
    x = generate_stereo_input(seed=8, frames=frames)
    reference = _dense_reference_fit(
        rooms, x, taps, lookahead, regularisation, weighting, effort_lambda
    )

    filters = fit_linear(
        rooms,
        x,
        lookback_ms=(taps - 1 - lookahead) / 48,
        lookahead_ms=lookahead / 48,
        linear_regularization=regularisation,
        weighting=weighting,
        effort_lambda=effort_lambda,
    )

    assert filters.lookahead == lookahead
    numpy.testing.assert_allclose(
        _taps(filters), reference, rtol=0, atol=1e-8 * numpy.abs(reference).max()
    )


def _fitted_tiny_case() -> tuple[tuple[Room, Room], LinearFilters]:
    rooms = (generate_room(seed=1, length_s=0.01), generate_room(seed=2, length_s=0.01))
    filters = fit_linear(
        rooms,
        generate_stereo_input(seed=9, frames=4_000),
        lookback_ms=255 / 48,
        lookahead_ms=256 / 48,
    )
    return rooms, filters


@pytest.mark.parametrize("channel", ["left only", "right only", "both"])
def test_the_fitted_filters_correct_a_separate_input(channel):
    rooms, filters = _fitted_tiny_case()
    held_out = generate_stereo_input(seed=10, frames=4_000)
    if channel == "left only":
        held_out[1] = 0.0
    elif channel == "right only":
        held_out[0] = 0.0

    corrected = held_out_error(rooms, filters, held_out)
    uncorrected = held_out_error(rooms, no_stereo_correction(filters.lookahead), held_out)

    assert corrected < uncorrected / 100


def test_left_only_and_right_only_inputs_tell_the_four_fitted_paths_apart():
    rooms, filters = _fitted_tiny_case()
    frames = 4_000
    left_only = numpy.stack([generate_input(seed=11, frames=frames), numpy.zeros(frames)])
    right_only = numpy.stack([numpy.zeros(frames), generate_input(seed=12, frames=frames)])

    from_left = apply_linear(left_only, filters)
    from_right = apply_linear(right_only, filters)

    # The left input reaches the left speaker only by left to left and the right
    # speaker only by left to right; the right input by the other two.
    numpy.testing.assert_allclose(
        from_left[0], scipy.signal.fftconvolve(left_only[0], filters.left_to_left)[:frames]
    )
    numpy.testing.assert_allclose(
        from_left[1], scipy.signal.fftconvolve(left_only[0], filters.left_to_right)[:frames]
    )
    numpy.testing.assert_allclose(
        from_right[1], scipy.signal.fftconvolve(right_only[1], filters.right_to_right)[:frames]
    )
    numpy.testing.assert_allclose(
        from_right[0], scipy.signal.fftconvolve(right_only[1], filters.right_to_left)[:frames]
    )
    # Each input's two paths together bring the mic signal to that channel's target.
    for x in (left_only, right_only):
        mic = simulate_room(apply_linear(x, filters), rooms)
        wanted = target(rooms, x, filters.lookahead)
        assert waveform_error(mic, wanted) < 1e-2 * numpy.mean(wanted**2)


def test_the_stereo_fit_is_charged_for_the_drive_to_both_speakers():
    rooms, _ = _fitted_tiny_case()
    x = generate_stereo_input(seed=13, frames=4_000)
    held_out = generate_stereo_input(seed=14, frames=4_000)

    def drive_effort(effort_lambda: float) -> float:
        filters = fit_linear(
            rooms, x, lookback_ms=255 / 48, lookahead_ms=256 / 48, effort_lambda=effort_lambda
        )
        return effort_penalty(apply_linear(held_out, filters), effort_lambda=1.0)

    assert drive_effort(0.1) < drive_effort(0.0)


def test_the_stereo_fit_refuses_a_mono_input_and_no_regularisation():
    rooms = _tiny_rooms()
    with pytest.raises(ValueError, match="two channels"):
        fit_linear(
            rooms, generate_input(seed=15, frames=300), lookback_ms=8 / 48, lookahead_ms=3 / 48
        )
    with pytest.raises(ValueError, match="regularisation"):
        fit_linear(
            rooms,
            generate_stereo_input(seed=15, frames=300),
            lookback_ms=8 / 48,
            lookahead_ms=3 / 48,
            linear_regularization=0,
        )
