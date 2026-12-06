"""Time alignment (D-05): each speaker's first arrival at the reference position
is read from its solo take by cross-correlation, the nearer speaker is delayed
to the later arrival, and the four filters are fitted and scored with that
alignment in place, against the stereo target of the original first arrivals
(P-33)."""

import numpy
import pytest
import scipy.signal

from speaker_correction.alignment import align_speakers, estimate_arrival_times, first_arrival
from speaker_correction.simulation import (
    LinearFilters,
    Room,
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


def _room(delay: int, *reflections: tuple[int, float]) -> Room:
    response = numpy.zeros(max([delay, *(at for at, _ in reflections)]) + 1)
    response[delay] = 1.0
    for at, gain in reflections:
        response[at] += gain
    return Room(impulse_response=response, travel_delay=delay, sample_rate=SAMPLE_RATE)


def test_the_first_arrivals_are_found_before_a_stronger_later_reflection():
    # Each speaker's direct sound is followed by a reflection half as loud again.
    rooms = (_room(37, (61, 1.5), (90, -0.4)), _room(52, (70, -1.6)))
    played = [generate_input(seed=1, frames=4_000), generate_input(seed=2, frames=4_000)]
    observed = [room.play(signal) for room, signal in zip(rooms, played, strict=True)]

    assert estimate_arrival_times(played, observed) == (37, 52)
    # The strongest peak of the cross-correlation is the reflection, not the arrival.
    peaks = [
        int(numpy.argmax(numpy.abs(scipy.signal.correlate(o, p, mode="full")[p.size - 1 :])))
        for p, o in zip(played, observed, strict=True)
    ]
    assert peaks == [61, 70]


def test_the_first_arrivals_of_generated_rooms_are_their_travel_delays():
    rooms = [generate_room(seed=seed) for seed in range(4)]
    played = [generate_input(seed=10 + i, frames=24_000) for i in range(4)]
    observed = [room.play(signal) for room, signal in zip(rooms, played, strict=True)]

    arrivals = estimate_arrival_times(played, observed)

    assert arrivals == tuple(room.travel_delay for room in rooms)
    assert len(set(arrivals)) == 4


def test_the_arrivals_are_found_under_recording_noise():
    room = _room(120, (200, 1.3))
    played = generate_input(seed=3, frames=8_000)
    observed = room.play(played) + numpy.random.default_rng(4).normal(scale=0.02, size=8_000)

    assert estimate_arrival_times(numpy.stack([played]), numpy.stack([observed])) == (120,)


def test_the_first_arrival_of_an_impulse_response_comes_before_its_stronger_reflection():
    # A response divided out of a sweep (sweep_response): band-limited, so the
    # direct sound has sidelobes, with a reflection twice as strong after it.
    lags = numpy.arange(600)
    response = 0.5 * numpy.sinc((lags - 212.0) * 0.8) - 1.0 * numpy.sinc((lags - 305.0) * 0.8)

    assert first_arrival(response) == 212
    with pytest.raises(ValueError, match="silent"):
        first_arrival(numpy.zeros(10))
    with pytest.raises(ValueError, match="NaN"):
        first_arrival(numpy.array([0.0, numpy.nan]))


def test_estimate_arrival_times_refuses_unmatched_or_silent_takes():
    played = [generate_input(seed=5, frames=500)]
    with pytest.raises(ValueError, match="one recording per"):
        estimate_arrival_times(played, [])
    with pytest.raises(ValueError, match="length"):
        estimate_arrival_times(played, [numpy.zeros(400)])
    with pytest.raises(ValueError, match="silent"):
        estimate_arrival_times(played, [numpy.zeros(500)])
    with pytest.raises(ValueError, match="silent"):
        estimate_arrival_times([numpy.zeros(500)], [numpy.ones(500)])


def test_the_nearer_speaker_is_delayed_to_the_later_arrival_at_the_reference():
    # At position 0 the left speaker is nearer; at position 1 both are as far.
    arrivals = [(30, 45), (40, 40)]

    assert align_speakers(arrivals, reference_position=0) == (15, 0)
    assert align_speakers(arrivals, reference_position=1) == (0, 0)
    assert align_speakers({"seat": (50, 41)}, reference_position="seat") == (0, 9)


def test_align_speakers_refuses_negative_arrivals():
    with pytest.raises(ValueError, match="arrival"):
        align_speakers([(-1, 4)], reference_position=0)


def test_the_aligned_speakers_arrive_together_at_the_reference():
    rooms = (generate_room(seed=0), generate_room(seed=1))
    played = generate_stereo_input(seed=6, frames=24_000)
    solo = [
        simulate_room(numpy.stack([played[0], 0 * played[1]]), rooms),
        simulate_room(numpy.stack([0 * played[0], played[1]]), rooms),
    ]
    alignment = align_speakers([estimate_arrival_times(played, solo)], 0)
    assert alignment != (0, 0)

    aligned = no_stereo_correction(0, alignment=alignment)
    solo_aligned = [
        simulate_room(apply_linear(numpy.stack([played[0], 0 * played[1]]), aligned), rooms),
        simulate_room(apply_linear(numpy.stack([0 * played[0], played[1]]), aligned), rooms),
    ]
    left, right = estimate_arrival_times(played, solo_aligned)
    assert left == right == max(room.travel_delay for room in rooms)


def test_the_alignment_delays_each_speakers_drive():
    filters = LinearFilters(
        numpy.array([1.0]),
        numpy.array([2.0]),
        numpy.array([0.0, 3.0]),
        numpy.array([0.0, 0.0, 4.0]),
        lookahead=0,
        alignment=(3, 0),
    )
    x = generate_stereo_input(seed=7, frames=50)

    unaligned = apply_linear(x, LinearFilters(*(getattr(filters, p) for p in _PATHS), lookahead=0))
    drives = apply_linear(x, filters)

    numpy.testing.assert_allclose(drives[0, 3:], unaligned[0, :-3])
    numpy.testing.assert_allclose(drives[0, :3], 0.0)
    numpy.testing.assert_allclose(drives[1], unaligned[1])


_PATHS = ("left_to_left", "right_to_right", "left_to_right", "right_to_left")


@pytest.mark.parametrize("alignment", [(-1, 0), (0,), (1.5, 0)])
def test_linear_filters_refuse_an_alignment_that_is_not_two_delays(alignment):
    with pytest.raises(ValueError, match="alignment"):
        LinearFilters(*([numpy.ones(1)] * 4), lookahead=0, alignment=alignment)


def _aligned_case():
    rooms = (generate_room(seed=1, length_s=0.01), generate_room(seed=2, length_s=0.01))
    probe = generate_stereo_input(seed=20, frames=4_000)
    solo = [rooms[0].play(probe[0]), rooms[1].play(probe[1])]
    alignment = align_speakers([estimate_arrival_times(probe, solo)], reference_position=0)
    return rooms, alignment


@pytest.mark.parametrize("effort_lambda", [0.0, 0.05])
def test_the_fit_starts_from_aligned_arrivals_and_keeps_the_original_target(effort_lambda):
    rooms, alignment = _aligned_case()
    assert alignment != (0, 0)
    x = generate_stereo_input(seed=21, frames=2_000)
    taps, lookahead = 128, 64

    filters = fit_linear(
        rooms,
        x,
        lookback_ms=(taps - 1 - lookahead) / 48,
        lookahead_ms=lookahead / 48,
        linear_regularization=1e-6,
        effort_lambda=effort_lambda,
        alignment=alignment,
    )

    assert filters.alignment == alignment
    # The same fit as on rooms whose responses start later by the alignment,
    # against the target of the original first arrivals, each drive charged
    # for effort as its speaker gets it, after the alignment.
    shifted = tuple(
        Room(
            numpy.concatenate([numpy.zeros(delay), room.impulse_response]),
            room.travel_delay,
            room.sample_rate,
        )
        for room, delay in zip(rooms, alignment, strict=True)
    )
    reference = _fit_against(
        shifted, target(rooms, x, lookahead), x, taps, 1e-6, effort_lambda, alignment
    )
    got = numpy.stack([getattr(filters, p) for p in _PATHS])
    numpy.testing.assert_allclose(got, reference, rtol=0, atol=1e-8 * numpy.abs(reference).max())


def _fit_against(rooms, wanted, x, taps, regularisation, effort_lambda, alignment):
    """The dense solve of the four filters' valid-sample normal equations, with
    the effort of each drive, delayed by its alignment, averaged over both."""
    import scipy.linalg

    def convolution(signal):
        first_row = numpy.zeros(taps)
        first_row[0] = signal[0]
        return scipy.linalg.toeplitz(signal, first_row)

    paths = [rooms[0].play(x[0]), rooms[1].play(x[1]), rooms[1].play(x[0]), rooms[0].play(x[1])]
    matrix = numpy.hstack([convolution(p) for p in paths])
    energy = sum(p @ p for p in paths) / 4
    frames = x.shape[-1]
    # The error is a mean over the samples, as the effort penalty is.
    normal = (matrix.T @ matrix + regularisation * energy * numpy.eye(4 * taps)) / frames

    def late(signal, delay):
        return numpy.concatenate([numpy.zeros(delay), signal])[:frames]

    zero = numpy.zeros((frames, taps))
    left, right = ([convolution(late(x[0], d)), convolution(late(x[1], d))] for d in alignment)
    left_drive = numpy.hstack([left[0], zero, zero, left[1]])
    right_drive = numpy.hstack([zero, right[1], right[0], zero])
    for drive in (left_drive, right_drive):
        normal += effort_lambda / (2 * frames) * drive.T @ drive
    right_hand_side = matrix.T @ wanted / frames
    return scipy.linalg.solve(normal, right_hand_side, assume_a="pos").reshape(4, taps)


def test_the_score_uses_the_alignment_the_fit_used():
    rooms, alignment = _aligned_case()
    filters = fit_linear(
        rooms,
        generate_stereo_input(seed=22, frames=4_000),
        lookback_ms=255 / 48,
        lookahead_ms=256 / 48,
        alignment=alignment,
    )
    held_out = generate_stereo_input(seed=23, frames=4_000)

    corrected = held_out_error(rooms, filters, held_out)
    uncorrected = held_out_error(rooms, no_stereo_correction(256), held_out)
    # The same taps scored without the alignment they were fitted with miss.
    unaligned = LinearFilters(*(getattr(filters, p) for p in _PATHS), lookahead=256)

    assert corrected < uncorrected / 100
    assert held_out_error(rooms, unaligned, held_out) > 100 * corrected
    # The score is against the original first arrivals.
    mic = simulate_room(apply_linear(held_out, filters), rooms)
    error = numpy.mean((mic - target(rooms, held_out, 256)) ** 2)
    assert corrected == pytest.approx(error, rel=1e-12)


def test_the_fit_refuses_an_alignment_for_one_speaker():
    with pytest.raises(ValueError, match="alignment"):
        fit_linear(
            _room(2),
            generate_input(seed=24, frames=300),
            lookback_ms=8 / 48,
            lookahead_ms=3 / 48,
            alignment=(0, 1),
        )


def test_the_fit_refuses_an_alignment_beyond_the_lookahead():
    # The target keeps each speaker's original first arrival, so a delayed drive
    # must be brought that much earlier, which a causal filter can do only
    # within its lookahead.
    rooms = (generate_room(seed=0, length_s=0.01), generate_room(seed=1, length_s=0.01))
    x = generate_stereo_input(seed=25, frames=2_000)
    with pytest.raises(ValueError, match=r"alignment.*27.*lookahead.*16"):
        fit_linear(rooms, x, lookback_ms=495 / 48, lookahead_ms=16 / 48, alignment=(0, 27))
    # An alignment up to the lookahead is fitted.
    fit_linear(rooms, x, lookback_ms=484 / 48, lookahead_ms=27 / 48, alignment=(0, 27))
