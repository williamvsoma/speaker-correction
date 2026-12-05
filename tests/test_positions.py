"""Several mic positions in the listening volume (D-06): the simulated room
holds one impulse response per speaker and position, one set of filters is
fitted to the volume, and the error is reported by position, including at
positions kept out of the fit (Q-04)."""

import numpy
import pytest
import scipy.linalg
import torch

import speaker_correction
from speaker_correction.loss import (
    erb_weighting,
    error_bank,
    waveform_error,
    waveform_error_by_position,
    weight,
)
from speaker_correction.simulation import (
    LinearCorrector,
    LinearFilters,
    Room,
    SpeakerDistortion,
    apply_linear,
    fit_linear,
    generate_input,
    generate_listening_volume,
    generate_stereo_input,
    held_out_error,
    held_out_error_by_position,
    no_correction,
    simulate_room,
    target,
)

SAMPLE_RATE = 48_000


def _room(delay: int, *reflections: tuple[int, float], gain: float = 1.0, travel=None) -> Room:
    response = numpy.zeros(max([delay, *(at for at, _ in reflections)]) + 1)
    response[delay] = gain
    for at, reflection in reflections:
        response[at] += reflection
    travel_delay = delay if travel is None else travel
    return Room(impulse_response=response, travel_delay=travel_delay, sample_rate=SAMPLE_RATE)


def _two_positions() -> dict[str, Room]:
    """One speaker heard at two positions whose reflections differ."""
    return {"centre": _room(2, (5, 0.5), (9, -0.3)), "corner": _room(2, (6, -0.6), (8, 0.4))}


def _stereo_positions() -> dict[str, tuple[Room, Room]]:
    return {
        "centre": (_room(2, (5, 0.5)), _room(4, (7, -0.4))),
        "corner": (_room(2, (6, -0.6)), _room(4, (9, 0.3))),
        "above": (_room(2, (4, 0.2)), _room(4, (6, 0.5))),
    }


# simulate_room: one mic signal per requested position.


def test_one_mic_signal_per_requested_position():
    volume = _two_positions()
    u = generate_input(seed=1, frames=100)

    mics = simulate_room(u, volume, positions=["corner", "centre"])

    assert list(mics) == ["corner", "centre"]
    for position, mic in mics.items():
        numpy.testing.assert_allclose(mic, volume[position].play(u), atol=1e-12)


def test_every_position_by_default():
    volume = _two_positions()
    u = generate_input(seed=1, frames=100)

    assert list(simulate_room(u, volume)) == ["centre", "corner"]
    assert list(simulate_room(u, volume, positions=["corner"])) == ["corner"]


def test_two_speakers_at_each_position_with_their_own_distortion():
    volume = _stereo_positions()
    distortions = (SpeakerDistortion((0.2,)), SpeakerDistortion((-0.1, 0.05)))
    u = generate_stereo_input(seed=2, frames=120, rms=0.3)

    mics = simulate_room(u, volume, distortions)

    for position, rooms in volume.items():
        numpy.testing.assert_allclose(
            mics[position], simulate_room(u, rooms, distortions), atol=1e-12
        )


def test_the_positions_must_be_known_and_alike():
    volume = _two_positions()
    u = generate_input(seed=3, frames=50)
    with pytest.raises(ValueError, match="unknown position 'nowhere'"):
        simulate_room(u, volume, positions=["nowhere"])
    with pytest.raises(ValueError, match="twice"):
        simulate_room(u, volume, positions=["centre", "centre"])
    with pytest.raises(ValueError, match="no position"):
        simulate_room(u, volume, positions=[])
    with pytest.raises(ValueError, match="no position"):
        simulate_room(u, {})
    with pytest.raises(ValueError, match="position IDs"):
        simulate_room(u, _room(2), positions=["centre"])
    mixed = {"centre": _room(2), "corner": _stereo_positions()["corner"]}
    with pytest.raises(ValueError, match="same speakers"):
        simulate_room(generate_stereo_input(seed=3, frames=50), mixed)
    other_rate = {"centre": _room(2), "corner": Room(numpy.ones(1), 0, 44_100)}
    with pytest.raises(ValueError, match="sample rate"):
        simulate_room(u, other_rate)


def test_the_target_is_given_per_position():
    volume = {"centre": _room(2), "corner": _room(3, travel=2)}
    x = generate_input(seed=4, frames=30)

    wanted = target(volume, x, lookahead=1)

    # Each position's target is set by its rooms' travel delays: here both are
    # aligned to the centre's, though the corner hears the speaker later.
    numpy.testing.assert_array_equal(wanted["centre"], target(volume["centre"], x, 1))
    numpy.testing.assert_array_equal(wanted["corner"], wanted["centre"])


# The objective: the mean over positions of each position's mean error.


def test_the_error_by_position_is_each_positions_own_error():
    y = {"centre": numpy.array([1.0, 2.0, 0.0]), "corner": numpy.array([0.0, 0.0, 0.0])}
    d = {"centre": numpy.array([0.0, 1.0, 1.0]), "corner": numpy.array([0.0, 0.0, 3.0])}

    errors = waveform_error_by_position(y, d, weighting=[1.0, -1.0])

    # [1, 0, -2] and [0, 0, -3]
    assert errors == pytest.approx({"centre": 5 / 3, "corner": 9 / 3})
    assert waveform_error(y, d, weighting=[1.0, -1.0]) == pytest.approx((5 / 3 + 9 / 3) / 2)


def test_positions_count_equally_whatever_their_length():
    y = {"short": numpy.array([1.0]), "long": numpy.zeros(4)}
    d = {"short": numpy.array([0.0]), "long": numpy.array([2.0, 0.0, 0.0, 0.0])}

    assert waveform_error_by_position(y, d) == pytest.approx({"short": 1.0, "long": 1.0})
    # Pooling the five samples would give 5 / 5 = 1 too; make them differ.
    d["long"] = numpy.array([4.0, 0.0, 0.0, 0.0])
    assert waveform_error(y, d) == pytest.approx((1.0 + 4.0) / 2)


def test_band_errors_are_relative_to_each_positions_own_target():
    rng = numpy.random.default_rng(5)
    loud = rng.normal(size=2_000)
    quiet = 0.01 * rng.normal(size=2_000)
    y = {"near": 1.1 * loud, "far": 1.2 * quiet}
    d = {"near": loud, "far": quiet}
    bands = erb_weighting(SAMPLE_RATE)

    errors = waveform_error_by_position(y, d, weighting=bands)

    assert errors == pytest.approx({"near": 0.01, "far": 0.04})
    assert waveform_error(y, d, weighting=bands) == pytest.approx(0.025)


def test_the_error_by_position_backpropagates():
    y = {"a": torch.tensor([1.0, 2.0], dtype=torch.float64, requires_grad=True)}
    d = {"a": torch.tensor([0.0, 2.0], dtype=torch.float64)}

    errors = waveform_error_by_position(y, d)
    errors["a"].backward()

    assert errors["a"].item() == pytest.approx(0.5)
    numpy.testing.assert_allclose(y["a"].grad.numpy(), [1.0, 0.0])


def test_the_positions_of_signal_and_target_must_match():
    with pytest.raises(ValueError, match="positions"):
        waveform_error_by_position({"a": numpy.zeros(3)}, {"b": numpy.zeros(3)})
    with pytest.raises(ValueError, match="no position"):
        waveform_error_by_position({}, {})
    with pytest.raises(ValueError, match="by position"):
        waveform_error({"a": numpy.zeros(3)}, numpy.zeros(3))


def test_conflicting_positions_share_one_fit_at_their_mean():
    # The centre hears the speaker at gain 1, the corner at gain 0.5: alone,
    # each wants a gain of 1 / g. Together, mean_p (g_p w - 1)² has its minimum
    # at w = mean(g) / mean(g²) = 0.75 / 0.625 = 1.2, between the two.
    volume = {"centre": _room(3, gain=1.0), "corner": _room(3, gain=0.5)}
    x = generate_input(seed=6, frames=400)
    lookahead = 2

    def fitted_gain(positions) -> float:
        corrector = fit_linear(
            volume,
            x,
            lookback_ms=(7 - lookahead) / 48,
            lookahead_ms=lookahead / 48,
            linear_regularization=0.0,
            positions=positions,
        )
        expected = numpy.zeros(8)
        expected[lookahead] = corrector.taps[lookahead]
        numpy.testing.assert_allclose(corrector.taps, expected, atol=1e-10)
        return corrector.taps[lookahead]

    assert fitted_gain(["centre"]) == pytest.approx(1.0)
    assert fitted_gain(["corner"]) == pytest.approx(2.0)
    assert fitted_gain(None) == pytest.approx(1.2)

    shared = LinearCorrector(1.2 * no_correction(lookahead).taps, lookahead)
    errors = held_out_error_by_position(volume, shared, x)
    signal_energy = numpy.mean(target(volume["centre"], x, lookahead) ** 2)
    # (1.2 - 1)² and (0.6 - 1)² of the delayed input's energy, and their mean.
    assert errors == pytest.approx({"centre": 0.04 * signal_energy, "corner": 0.16 * signal_energy})
    assert held_out_error(volume, shared, x) == pytest.approx(0.1 * signal_energy)


def test_the_shared_fit_does_best_on_the_mean_of_the_positions():
    volume = _two_positions()
    fitting = generate_input(seed=7, frames=600)
    each = {
        p: fit_linear(volume, fitting, lookback_ms=4 / 48, lookahead_ms=1 / 48, positions=[p])
        for p in volume
    }
    shared = fit_linear(volume, fitting, lookback_ms=4 / 48, lookahead_ms=1 / 48)

    for own in each.values():
        assert held_out_error(volume, shared, fitting) < held_out_error(volume, own, fitting)
    # Each position pulls the shared fit away from the other's own fit.
    for position, own in each.items():
        alone = held_out_error_by_position(volume, own, fitting)[position]
        assert held_out_error_by_position(volume, shared, fitting)[position] > alone
        assert not numpy.allclose(shared.taps, own.taps, atol=1e-3)


def test_one_position_in_a_volume_fits_as_its_room_alone():
    volume = _two_positions()
    x = generate_input(seed=8, frames=300)

    for weighting in ("none", [1.0, -0.9], erb_weighting(SAMPLE_RATE)):
        alone = fit_linear(
            volume["corner"], x, lookback_ms=7 / 48, lookahead_ms=2 / 48, weighting=weighting
        )
        in_volume = fit_linear(
            volume,
            x,
            lookback_ms=7 / 48,
            lookahead_ms=2 / 48,
            weighting=weighting,
            positions=["corner"],
        )
        numpy.testing.assert_allclose(in_volume.taps, alone.taps, atol=1e-12)


# Scoring a position kept out of the fit.


def test_the_same_corrector_scores_a_position_kept_out_of_the_fit():
    volume = _stereo_positions()
    fitting = generate_stereo_input(seed=9, frames=600)
    held_out = generate_stereo_input(seed=10, frames=600)
    filters = fit_linear(
        volume,
        fitting,
        lookback_ms=5 / 48,
        lookahead_ms=2 / 48,
        linear_regularization=1e-6,
        positions=["centre", "corner"],
    )

    errors = held_out_error_by_position(volume, filters, held_out)

    assert list(errors) == ["centre", "corner", "above"]
    mics = simulate_room(apply_linear(held_out, filters), volume, positions=["above"])
    wanted = target(volume, held_out, filters.lookahead, positions=["above"])
    assert errors["above"] == pytest.approx(waveform_error_by_position(mics, wanted)["above"])
    fitted = held_out_error(volume, filters, held_out, positions=["centre", "corner"])
    assert fitted == pytest.approx((errors["centre"] + errors["corner"]) / 2)
    # The excluded position is not what the fit made small.
    assert errors["above"] > max(errors["centre"], errors["corner"])


def test_the_held_out_error_refuses_a_corrector_of_the_wrong_kind():
    with pytest.raises(ValueError, match="LinearFilters"):
        held_out_error(_stereo_positions(), no_correction(), generate_stereo_input(1, 50))
    with pytest.raises(ValueError, match="LinearCorrector"):
        held_out_error(
            _two_positions(),
            LinearFilters(*([numpy.ones(1)] * 4), lookahead=0),
            generate_input(1, 50),
        )


# The fit against a dense solve of the same objective.


def _dense_reference_fit(volume, signal, taps, lookahead, regularisation, weighting):
    """The mean over positions of each position's weighted error, solved densely,
    for one speaker: per position and error filter the valid-sample convolution
    matrix of the filtered mic signal, with the regularisation relative to the
    mean over positions of the weighted mic energy."""
    normal = numpy.zeros((taps, taps))
    right_hand_side = numpy.zeros(taps)
    energy = 0.0
    for room in volume.values():
        wanted = target(room, signal, lookahead)
        filters, gains = error_bank(weighting, wanted)
        for band, gain in zip(filters, gains / len(volume), strict=True):
            recorded = weight(room.play(signal), band)
            first_row = numpy.zeros(taps)
            first_row[0] = recorded[0]
            matrix = scipy.linalg.toeplitz(recorded, first_row)
            normal += gain * matrix.T @ matrix
            right_hand_side += gain * matrix.T @ weight(wanted, band)
            energy += gain * recorded @ recorded
    normal += regularisation * energy * numpy.eye(taps)
    return scipy.linalg.solve(normal, right_hand_side, assume_a="pos")


@pytest.mark.parametrize(
    ("weighting", "regularisation"),
    [("none", 0.0), ([1.0, -0.9], 1e-3), (erb_weighting(SAMPLE_RATE), 0.0)],
)
def test_the_volume_fit_matches_a_dense_reference_solve(weighting, regularisation):
    volume = {**_two_positions(), "late": _room(3, (7, 0.7), travel=2)}
    signal = generate_input(seed=11, frames=400)
    reference = _dense_reference_fit(volume, signal, 12, 3, regularisation, weighting)

    corrector = fit_linear(
        volume,
        signal,
        lookback_ms=8 / 48,
        lookahead_ms=3 / 48,
        linear_regularization=regularisation,
        weighting=weighting,
    )

    numpy.testing.assert_allclose(
        corrector.taps, reference, rtol=0, atol=1e-8 * numpy.abs(reference).max()
    )


def test_the_fit_refuses_unknown_positions():
    with pytest.raises(ValueError, match="unknown position"):
        fit_linear(
            _two_positions(),
            generate_input(1, 300),
            lookback_ms=4 / 48,
            lookahead_ms=1 / 48,
            positions=["x"],
        )


# A generated listening volume.

CUBE = {
    "centre": (0.0, 0.0, 0.0),
    "front": (0.15, 0.0, 0.0),
    "back": (-0.15, 0.0, 0.0),
    "above": (0.0, 0.0, 0.15),
}


def test_a_generated_volume_repeats_from_its_seed_and_delays_each_position_by_its_own_arrival():
    volume = generate_listening_volume(seed=0, positions=CUBE, speakers=2)
    again = generate_listening_volume(seed=0, positions=CUBE, speakers=2)

    assert list(volume) == list(CUBE)
    for position, rooms in volume.items():
        assert len(rooms) == 2
        for room, same in zip(rooms, again[position], strict=True):
            numpy.testing.assert_array_equal(room.impulse_response, same.impulse_response)
    # P-33: at each position each speaker is delayed by its own travel time to
    # that position, read from the first arrival.
    for rooms in volume.values():
        for room in rooms:
            assert numpy.argmax(numpy.abs(room.impulse_response)) == room.travel_delay
    for speaker in range(2):
        assert volume["front"][speaker].travel_delay != volume["back"][speaker].travel_delay


def test_the_speakers_are_in_front_so_the_back_hears_them_later():
    volume = generate_listening_volume(seed=1, positions=CUBE)

    def arrival(room: Room) -> int:
        return int(numpy.argmax(numpy.abs(room.impulse_response)))

    assert arrival(volume["front"]) < arrival(volume["centre"]) < arrival(volume["back"])
    assert not numpy.allclose(volume["above"].impulse_response, volume["centre"].impulse_response)


def test_the_package_exposes_the_positions():
    assert speaker_correction.waveform_error_by_position is waveform_error_by_position
    assert speaker_correction.held_out_error_by_position is held_out_error_by_position
    assert speaker_correction.generate_listening_volume is generate_listening_volume
