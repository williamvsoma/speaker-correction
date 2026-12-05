"""The Route A forward model (P-03, Q-13, A-04): one driver model per speaker,
shared across positions, then one linear impulse response per speaker and fitted
position, fitted to training takes only. The simulator supplies the takes and
the truth that checks the prediction; the fitted model is what a corrector
trains through, and it predicts only at the positions it was fitted at (D-31)."""

import dataclasses

import numpy
import pytest
import torch

from speaker_correction.forward_model import (
    DriverModel,
    DriverOptions,
    ForwardModel,
    fit_forward_model,
    predict_mics,
)
from speaker_correction.portions import Portion, split_takes
from speaker_correction.simulated_takes import (
    PositionGroups,
    generate_simulated_takes,
    music_like,
)
from speaker_correction.simulation import (
    Room,
    SpeakerDistortion,
    held_out_error_by_position,
    no_stereo_correction,
    simulate_room,
)

SAMPLE_RATE = 8_000
LEVELS = {"L-26": 0.05, "L-14": 0.2}
DISTORTION = (SpeakerDistortion((0.2, 0.1)), SpeakerDistortion((-0.1,)))
ROOM_TAPS = 16


def _room(delay: int, *reflections: tuple[int, float]) -> Room:
    response = numpy.zeros(ROOM_TAPS)
    response[delay] = 1.0
    for at, reflection in reflections:
        response[at] += reflection
    return Room(impulse_response=response, travel_delay=delay, sample_rate=SAMPLE_RATE)


def _volume() -> dict[str, tuple[Room, Room]]:
    """Two speakers heard at three training positions, a validation point between
    them and a point outside the volume."""
    return {
        "T0": (_room(2, (5, 0.5), (11, 0.2)), _room(4, (7, -0.4))),
        "T1": (_room(2, (6, -0.6)), _room(4, (9, 0.3), (14, -0.1))),
        "T2": (_room(3, (4, 0.2)), _room(3, (6, 0.5))),
        "H1": (_room(2, (5, -0.1)), _room(4, (8, 0.1))),
        "O1": (_room(1, (3, 0.4)), _room(5, (6, -0.2))),
    }


GROUPS = PositionGroups(
    long=("T0",),
    short=("T1", "T2"),
    held_out={"H1": "validation", "O1": "validation"},
)


def _takes():
    return generate_simulated_takes(
        _volume(),
        DISTORTION,
        sample_rate=SAMPLE_RATE,
        seed=3,
        levels=LEVELS,
        positions=GROUPS,
        long_samples=4_000,
        short_samples=1_000,
    )


def _split():
    return split_takes(_takes(), portions=GROUPS.reservations())


@pytest.fixture(scope="module")
def split():
    return _split()


@pytest.fixture(scope="module")
def fitted(split):
    return fit_forward_model(split, room_taps=ROOM_TAPS, driver_options=DriverOptions(order=3))


def _declared_training(split) -> list:
    """The split's training takes, each declaring its portion as a manifest does."""
    return [dataclasses.replace(take, portion=Portion.TRAINING) for take in split.training]


def _separate_drive(rms: float = 0.2) -> numpy.ndarray:
    """A stereo music-like drive the fit never saw, at a level it was fitted at."""
    rng = numpy.random.default_rng(99)
    return rms * numpy.stack([music_like(rng, 2_000, SAMPLE_RATE) for _ in range(2)])


# Prediction, and its gradient to the drive.


def _tiny_model() -> ForwardModel:
    return ForwardModel(
        drivers=(DriverModel((0.3, -0.2)), DriverModel((0.1,))),
        room_responses={
            "T0": numpy.array([[0.0, 1.0, 0.5], [1.0, 0.0, -0.25]]),
            "T1": numpy.array([[0.5, 0.0, 0.0], [0.0, 0.0, 2.0]]),
        },
        sample_rate=SAMPLE_RATE,
    )


def test_the_prediction_is_each_driver_then_its_room_summed_at_each_position():
    model = _tiny_model()
    u = numpy.array([[0.5, -1.0, 0.25, 0.0, 1.0], [0.0, 0.5, -0.5, 1.0, 0.25]])
    left = u[0] + 0.3 * u[0] ** 2 - 0.2 * u[0] ** 3
    right = u[1] + 0.1 * u[1] ** 2

    predicted = predict_mics(model, u)

    assert list(predicted) == ["T0", "T1"]
    for position, (left_room, right_room) in model.room_responses.items():
        expected = (
            numpy.convolve(left, left_room)[:5] + numpy.convolve(right, right_room)[:5]
        )
        numpy.testing.assert_allclose(predicted[position], expected, atol=1e-14)


def test_the_prediction_is_the_sum_of_the_two_speakers_contributions():
    model = _tiny_model()
    u = numpy.random.default_rng(0).normal(scale=0.5, size=(2, 64))
    left_only = u * [[1.0], [0.0]]
    right_only = u * [[0.0], [1.0]]

    both = predict_mics(model, u)
    left = predict_mics(model, left_only)
    right = predict_mics(model, right_only)

    for position in model.positions:
        numpy.testing.assert_allclose(both[position], left[position] + right[position], atol=1e-14)


def test_the_prediction_keeps_a_usable_gradient_to_the_drive():
    model = _tiny_model()
    u = torch.tensor(
        numpy.random.default_rng(1).normal(scale=0.5, size=(2, 12)),
        dtype=torch.float64,
        requires_grad=True,
    )

    def mics(drive):
        predicted = predict_mics(model, drive, positions=["T1", "T0"])
        return predicted["T1"], predicted["T0"]

    assert torch.autograd.gradcheck(mics, (u,))
    predicted = predict_mics(model, u)
    expected = predict_mics(model, u.detach().numpy())
    for position in model.positions:
        assert isinstance(predicted[position], torch.Tensor)
        numpy.testing.assert_allclose(
            predicted[position].detach().numpy(), expected[position], atol=1e-12
        )
    # One sample of the left drive reaches T0 through its driver's slope, then
    # its room: d y[n + k] / d u_left[n] = (1 + 0.6 u - 0.6 u²) h[k].
    predicted["T0"][4].backward()
    slope = 1 + 0.6 * u[0, 3] - 0.6 * u[0, 3] ** 2
    assert u.grad[0, 3].item() == pytest.approx(slope.item() * 1.0)
    assert u.grad[0, 5:].abs().max().item() < 1e-14  # causal: later samples do not reach it


def test_a_position_with_no_fitted_room_response_is_refused():
    model = _tiny_model()
    with pytest.raises(ValueError, match="no fitted room response.*H1"):
        predict_mics(model, numpy.zeros((2, 8)), positions=["H1"])


def test_a_drive_for_the_wrong_number_of_speakers_is_refused():
    with pytest.raises(ValueError, match="two speakers"):
        predict_mics(_tiny_model(), numpy.zeros((1, 8)))


# The fit, on generated takes, checked against the simulator's truth.


def test_the_fit_keeps_one_driver_per_speaker_and_a_room_response_per_fitted_position(fitted):
    assert fitted.positions == ("T0", "T1", "T2")
    assert len(fitted.drivers) == 2
    assert all(len(driver.coefficients) == 2 for driver in fitted.drivers)
    for position in fitted.positions:
        assert fitted.room_responses[position].shape == (2, ROOM_TAPS)
    assert fitted.sample_rate == SAMPLE_RATE


def test_the_fit_recovers_the_simulated_drivers_and_rooms(fitted):
    numpy.testing.assert_allclose(fitted.drivers[0].coefficients, (0.2, 0.1), atol=1e-6)
    numpy.testing.assert_allclose(fitted.drivers[1].coefficients, (-0.1, 0.0), atol=1e-6)
    volume = _volume()
    for position in fitted.positions:
        truth = numpy.stack([room.impulse_response for room in volume[position]])
        numpy.testing.assert_allclose(fitted.room_responses[position], truth, atol=1e-6)


def test_the_fitted_model_predicts_the_simulator_on_a_separate_drive(fitted):
    u = _separate_drive()
    predicted = predict_mics(fitted, u)
    truth = simulate_room(u, _volume(), DISTORTION, positions=list(fitted.positions))
    linear_only = simulate_room(u, _volume(), positions=list(fitted.positions))
    for position in fitted.positions:
        error = numpy.mean((predicted[position] - truth[position]) ** 2)
        distortion = numpy.mean((truth[position] - linear_only[position]) ** 2)
        # Well below the distortion the driver model is there to predict.
        assert error < 1e-6 * distortion


def test_a_linear_driver_fit_misses_the_distortion(split):
    linear = fit_forward_model(split, room_taps=ROOM_TAPS, driver_options=DriverOptions(order=1))
    assert all(driver.coefficients == () for driver in linear.drivers)
    u = _separate_drive()
    truth = simulate_room(u, _volume(), DISTORTION, positions=["T0"])["T0"]
    error = numpy.mean((predict_mics(linear, u, positions=["T0"])["T0"] - truth) ** 2)
    assert error > 1e-6


# Training data only; the simulator scores the withheld positions.


def test_the_fit_refuses_takes_held_out_of_training(split):
    assert {take.position for take in split.validation} == {"H1", "O1"}
    with pytest.raises(ValueError, match="training"):
        fit_forward_model([*split.training, *split.validation], room_taps=ROOM_TAPS)


def test_the_fit_takes_declared_training_takes_as_it_takes_the_split(split, fitted):
    declared = fit_forward_model(
        _declared_training(split), room_taps=ROOM_TAPS, driver_options=DriverOptions(3)
    )
    assert declared.positions == fitted.positions
    for position in fitted.positions:
        numpy.testing.assert_array_equal(
            declared.room_responses[position], fitted.room_responses[position]
        )


def test_the_fit_refuses_a_take_that_does_not_declare_its_portion(split):
    with pytest.raises(ValueError, match="D-31.*Split"):
        fit_forward_model(list(split.training), room_taps=ROOM_TAPS)


def test_the_fit_refuses_takes_a_kind_reservation_holds_out_at_training_positions():
    reservations = dataclasses.replace(GROUPS.reservations(), kinds={"sweep": "validation"})
    split = split_takes(_takes(), portions=reservations)
    held_out = [take for take in split.validation if take.position.startswith("T")]
    assert held_out and {take.kind for take in held_out} == {"sweep"}
    assert not any(take.kind == "sweep" for take in split.training)
    with pytest.raises(ValueError, match="D-31"):
        fit_forward_model(held_out, room_taps=ROOM_TAPS)
    declared = [dataclasses.replace(take, portion=Portion.VALIDATION) for take in held_out]
    with pytest.raises(ValueError, match="D-31"):
        fit_forward_model(declared, room_taps=ROOM_TAPS)


def test_the_simulator_scores_withheld_positions_the_model_has_no_room_for(fitted):
    u = _separate_drive()
    with pytest.raises(ValueError, match="no fitted room response"):
        predict_mics(fitted, u, positions=["H1"])
    errors = held_out_error_by_position(
        _volume(), no_stereo_correction(), u, positions=["H1", "O1"]
    )
    assert set(errors) == {"H1", "O1"}
    assert all(numpy.isfinite(error) and error > 0 for error in errors.values())


def test_the_fit_refuses_what_it_cannot_fit(split):
    training = _declared_training(split)
    with pytest.raises(ValueError, match="no take"):
        fit_forward_model([], room_taps=ROOM_TAPS)
    with pytest.raises(ValueError, match="room_taps"):
        fit_forward_model(training, room_taps=0)
    with pytest.raises(ValueError, match="room_taps"):
        fit_forward_model(training, room_taps=5_000)
    with pytest.raises(ValueError, match="order"):
        fit_forward_model(training, room_taps=ROOM_TAPS, driver_options=DriverOptions(order=0))
