"""The effort penalty (P-01, D-09): the fit is charged for the energy it sends to
the simulated speaker, which is how the boost cap works."""

import math

import numpy
import pytest
import torch

import speaker_correction
from speaker_correction.cli import main
from speaker_correction.loss import effort_penalty, waveform_error
from speaker_correction.simulation import (
    LinearCorrector,
    Room,
    fit_linear,
    generate_input,
    held_out_error,
    target,
)


def test_the_effort_penalty_is_lambda_times_the_mean_drive_energy():
    u = numpy.array([1.0, -2.0, 2.0])

    assert effort_penalty(u, effort_lambda=0.5) == pytest.approx(0.5 * 9 / 3)
    assert effort_penalty(u, effort_lambda=0.0) == 0.0


def test_the_effort_penalty_averages_over_speakers_too():
    u = numpy.array([[1.0, -2.0, 2.0], [0.0, 0.0, 3.0]])

    assert effort_penalty(u, effort_lambda=2.0) == pytest.approx(2.0 * 18 / 6)


def test_the_effort_filter_weights_the_drive_before_averaging():
    # drive [1, 1, -1] through [1, -1] from rest: [1, 0, -2]
    u = numpy.array([1.0, 1.0, -1.0])

    assert effort_penalty(u, effort_lambda=1.0, effort_filter=[1.0, -1.0]) == pytest.approx(5 / 3)


def test_an_identity_effort_filter_matches_the_unweighted_penalty():
    u = generate_input(seed=1, frames=64)

    unweighted = effort_penalty(u, effort_lambda=0.01)

    assert effort_penalty(u, effort_lambda=0.01, effort_filter="none") == unweighted
    assert effort_penalty(u, effort_lambda=0.01, effort_filter=[1.0]) == pytest.approx(unweighted)


def test_the_effort_penalty_backpropagates_to_the_drive():
    u = torch.tensor([1.0, 1.0, -1.0], dtype=torch.float64, requires_grad=True)

    penalty = effort_penalty(u, effort_lambda=0.5, effort_filter=[1.0, -1.0])
    penalty.backward()

    assert penalty.item() == pytest.approx(0.5 * 5 / 3)
    # 0.5 * d/du of mean(e²), e = [1, 0, -2]: 0.5 * 2/3 * [1 - 0, 0 + 2, -2]
    assert u.grad is not None
    numpy.testing.assert_allclose(u.grad.numpy(), [1 / 3, 2 / 3, -2 / 3])


@pytest.mark.parametrize("effort_lambda", [-0.1, float("nan"), float("inf")])
def test_a_negative_or_non_finite_effort_lambda_is_refused(effort_lambda):
    with pytest.raises(ValueError, match="effort_lambda"):
        effort_penalty(numpy.zeros(4), effort_lambda=effort_lambda)


@pytest.mark.parametrize("effort_filter", ["iso226", [], [1.0, float("nan")]])
def test_a_malformed_effort_filter_is_refused(effort_filter):
    with pytest.raises(ValueError, match="filter"):
        effort_penalty(numpy.zeros(4), effort_lambda=0.1, effort_filter=effort_filter)


def test_a_drive_with_no_samples_is_refused():
    with pytest.raises(ValueError, match="samples"):
        effort_penalty(numpy.zeros(0), effort_lambda=0.1)


def test_the_package_exposes_the_effort_penalty():
    assert speaker_correction.effort_penalty is effort_penalty


def _one_frequency_room(g: float) -> Room:
    """A room that passes a fraction g of every frequency, with no travel time: on
    white noise each frequency is the one-frequency case of training.md."""
    return Room(impulse_response=numpy.array([g]), travel_delay=0, sample_rate=48_000)


EFFORT_LAMBDA = 0.01
"""Predicted maximum boost 1 / (2 * 0.1) = 5, which is +14 dB."""

TOLERANCE = 1e-6
"""Relative, for the one-frequency room. With the room a pure gain, mic signal and
drive have the same convolution matrix, so the least squares has the prediction
as its exact solution; the fit solves it to 1e-13."""


def _fitted_gain(g: float, effort_lambda: float) -> float:
    room = _one_frequency_room(g)
    signal = generate_input(seed=2, frames=2_000)
    corrector = fit_linear(
        room,
        signal,
        lookback_ms=11 / 48,
        lookahead_ms=4 / 48,
        linear_regularization=0.0,
        effort_lambda=effort_lambda,
    )
    others = numpy.delete(corrector.taps, corrector.lookahead)
    assert numpy.abs(others).max() < TOLERANCE * abs(corrector.taps[corrector.lookahead])
    return float(corrector.taps[corrector.lookahead])


@pytest.mark.parametrize("g", [1.0, 0.5, 0.1, 0.05, 0.01, 0.001])
def test_the_fitted_gain_is_g_over_g_squared_plus_lambda(g):
    assert _fitted_gain(g, EFFORT_LAMBDA) == pytest.approx(
        g / (g**2 + EFFORT_LAMBDA), rel=TOLERANCE
    )


@pytest.mark.parametrize("effort_lambda", [0.0625, 0.01, 0.0025])
def test_the_largest_fitted_gain_is_one_over_two_root_lambda(effort_lambda):
    # training.md's table: 2x, 5x and 10x.
    root = math.sqrt(effort_lambda)
    gains = [_fitted_gain(g, effort_lambda) for g in numpy.geomspace(root / 10, root * 10, 41)]

    assert max(gains) == pytest.approx(1 / (2 * root), rel=TOLERANCE)
    assert max(gains) == pytest.approx(_fitted_gain(root, effort_lambda), rel=TOLERANCE)


def test_without_the_penalty_the_fit_fills_a_deep_null():
    assert _fitted_gain(0.001, 0.0) == pytest.approx(1000.0, rel=TOLERANCE)


def test_a_deep_null_is_left_alone():
    # A 60 dB dip: full correction would send 1000 times the amplitude. The
    # penalty leaves the gain near g / lambda = 0.1, below the input's own level.
    assert _fitted_gain(0.001, EFFORT_LAMBDA) < 0.1


def _null_room() -> Room:
    """The direct sound and an echo 0.99 as loud one sample later: a comb whose
    gain falls to 0.01 (a 40 dB null) at half the sample rate."""
    return Room(impulse_response=numpy.array([1.0, 0.99]), travel_delay=0, sample_rate=48_000)


def test_across_a_null_the_corrector_follows_the_one_frequency_prediction():
    # On finite white noise the fit sees each frequency through the noise's own
    # spectrum, and 256 taps cannot hold the exact answer, so the prediction
    # holds to 5% of the largest boost here.
    room = _null_room()
    signal = generate_input(seed=3, frames=200_000)
    corrector = fit_linear(
        room,
        signal,
        lookback_ms=127 / 48,
        lookahead_ms=128 / 48,
        linear_regularization=0.0,
        effort_lambda=EFFORT_LAMBDA,
    )

    bins = 1024
    room_gain = numpy.abs(numpy.fft.rfft(room.impulse_response, bins))
    corrector_gain = numpy.abs(numpy.fft.rfft(corrector.taps, bins))
    predicted = room_gain / (room_gain**2 + EFFORT_LAMBDA)
    largest = 1 / (2 * math.sqrt(EFFORT_LAMBDA))

    numpy.testing.assert_allclose(corrector_gain, predicted, rtol=0, atol=0.05 * largest)
    assert corrector_gain.max() == pytest.approx(largest, rel=0.05)
    # At the null itself (g = 0.01) the corrector does not boost.
    assert corrector_gain[-1] < 1.25


def _causal(x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    """x through the FIR filter h, from rest, cut to x's length."""
    padded = torch.nn.functional.pad(x, (h.numel() - 1, 0))
    return torch.nn.functional.conv1d(padded.view(1, 1, -1), h.flip(0).view(1, 1, -1)).view(-1)


@pytest.mark.parametrize(
    ("weighting", "effort_filter"),
    [("none", "none"), ([1.0, -0.9], "none"), ("none", [1.0, 1.0]), ([0.5, 0.5], [1.0, -0.5])],
)
def test_the_fit_minimises_error_plus_effort_penalty(weighting, effort_filter):
    # The objective's gradient by the fitted taps is zero.
    room = Room(
        impulse_response=numpy.array([0.0, 1.0, 0.9, -0.5, 0.3]), travel_delay=1, sample_rate=48_000
    )
    signal = generate_input(seed=4, frames=300)
    effort_lambda = 0.05
    corrector = fit_linear(
        room,
        signal,
        lookback_ms=8 / 48,
        lookahead_ms=3 / 48,
        linear_regularization=0.0,
        weighting=weighting,
        effort_lambda=effort_lambda,
        effort_filter=effort_filter,
    )
    wanted = torch.from_numpy(target(room, signal, corrector.lookahead))
    response = torch.from_numpy(room.impulse_response)

    def objective_and_gradient(start: numpy.ndarray) -> tuple[float, numpy.ndarray]:
        taps = torch.tensor(start, requires_grad=True)
        drive = _causal(torch.from_numpy(signal), taps)
        mic = _causal(drive, response)
        objective = waveform_error(mic, wanted, weighting=weighting) + effort_penalty(
            drive, effort_lambda, effort_filter=effort_filter
        )
        objective.backward()
        assert taps.grad is not None
        return objective.item(), taps.grad.numpy()

    objective, gradient = objective_and_gradient(corrector.taps)
    _, gradient_elsewhere = objective_and_gradient(corrector.taps + 0.01)

    expected = held_out_error(room, corrector, signal, weighting=weighting) + effort_penalty(
        corrector.apply(signal), effort_lambda, effort_filter=effort_filter
    )
    assert objective == pytest.approx(expected)
    assert numpy.abs(gradient).max() < 1e-8 * numpy.abs(gradient_elsewhere).max()


def test_a_stricter_effort_filter_band_draws_less_drive_there():
    # A high-pass effort filter makes boost near the null (at half the sample
    # rate) dearer than boost elsewhere.
    room = _null_room()
    signal = generate_input(seed=5, frames=20_000)

    def top_gain(effort_filter) -> float:
        corrector = fit_linear(
            room,
            signal,
            lookback_ms=127 / 48,
            lookahead_ms=128 / 48,
            linear_regularization=0.0,
            effort_lambda=EFFORT_LAMBDA,
            effort_filter=effort_filter,
        )
        return float(numpy.abs(numpy.fft.rfft(corrector.taps, 1024))[400:].max())

    assert top_gain([1.0, -1.0]) < 0.75 * top_gain("none")


def test_the_penalty_trades_error_for_drive_energy():
    room = _null_room()
    signal = generate_input(seed=5, frames=20_000)
    held_out = generate_input(seed=6, frames=20_000)

    def fit(effort_lambda: float) -> LinearCorrector:
        return fit_linear(
            room, signal, lookback_ms=127 / 48, lookahead_ms=128 / 48, effort_lambda=effort_lambda
        )

    free, charged = fit(0.0), fit(EFFORT_LAMBDA)

    def drive_energy(corrector: LinearCorrector) -> float:
        return float(numpy.mean(corrector.apply(held_out) ** 2))

    assert drive_energy(charged) < drive_energy(free)
    assert held_out_error(room, charged, held_out) > held_out_error(room, free, held_out)


def test_the_fit_refuses_a_negative_effort_lambda():
    with pytest.raises(ValueError, match="effort_lambda"):
        fit_linear(
            _one_frequency_room(0.5),
            generate_input(seed=7, frames=64),
            lookback_ms=5 / 48,
            lookahead_ms=2 / 48,
            effort_lambda=-1.0,
        )


def test_the_simulate_command_takes_the_effort_lambda(capsys):
    # With lambda = 1 the boost cap is 1 / (2 * 1) = 0.5: even the direct sound
    # is left at half its level, so the held-out error rises well above the free fit.
    assert main(["simulate", "--seconds", "0.3", "--effort-lambda", "1"]) == 0
    charged = float(capsys.readouterr().out.split()[-1])
    assert main(["simulate", "--seconds", "0.3"]) == 0
    free = float(capsys.readouterr().out.split()[-1])

    assert math.isfinite(charged)
    assert charged > 5 * free


def test_the_simulate_command_refuses_a_negative_effort_lambda(capsys):
    with pytest.raises(SystemExit):
        main(["simulate", "--seconds", "0.3", "--effort-lambda", "-1"])
    assert "effort" in capsys.readouterr().err
