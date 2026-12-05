"""The weighted time-domain error (D-02, D-12): one objective, shared by the fit
and by scoring, that squares and averages the residual after a fixed short
error filter."""

import numpy
import pytest
import scipy.linalg
import torch

import speaker_correction
from speaker_correction.loss import waveform_error, weight
from speaker_correction.simulation import (
    LinearCorrector,
    Room,
    fit_linear,
    generate_input,
    held_out_error,
    simulate_room,
    target,
)


def test_with_no_weighting_the_error_is_the_sample_mse():
    y = generate_input(seed=1, frames=50)
    d = generate_input(seed=2, frames=50)

    assert waveform_error(y, d, weighting="none") == pytest.approx(numpy.mean((y - d) ** 2))
    assert waveform_error(y, d) == waveform_error(y, d, weighting="none")


def test_a_hand_computed_weighted_error():
    # residual [1, 1, -1]; the filter [1, -1] starts from rest: [1, 0, -2]
    y = numpy.array([1.0, 2.0, 0.0])
    d = numpy.array([0.0, 1.0, 1.0])

    assert waveform_error(y, d, weighting=[1.0, -1.0]) == pytest.approx(5 / 3)
    assert waveform_error(y, d, weighting="none") == pytest.approx(1.0)


def test_the_error_averages_over_mic_positions_too():
    y = numpy.array([[1.0, 2.0, 0.0], [0.0, 0.0, 0.0]])
    d = numpy.array([[0.0, 1.0, 1.0], [0.0, 0.0, 3.0]])

    # [1, 0, -2] and [0, 0, -3]: (1 + 4 + 9) / 6
    assert waveform_error(y, d, weighting=[1.0, -1.0]) == pytest.approx(14 / 6)


def test_the_error_backpropagates_to_its_inputs():
    y = torch.tensor([1.0, 2.0, 0.0], dtype=torch.float64, requires_grad=True)
    d = torch.tensor([0.0, 1.0, 1.0], dtype=torch.float64)

    error = waveform_error(y, d, weighting=[1.0, -1.0])
    error.backward()

    assert error.item() == pytest.approx(5 / 3)
    # d/de of mean(e²) is 2e/3 = [2/3, 0, -4/3]; e[n] = r[n] - r[n-1] carries it
    # back to the residual as [2/3 - 0, 0 + 4/3, -4/3].
    assert y.grad is not None
    numpy.testing.assert_allclose(y.grad.numpy(), [2 / 3, 4 / 3, -4 / 3])


def test_tensor_and_array_inputs_give_the_same_error():
    y = generate_input(seed=3, frames=64)
    d = generate_input(seed=4, frames=64)
    weighting = [0.5, -0.3, 0.1]

    from_tensors = waveform_error(torch.from_numpy(y), torch.from_numpy(d), weighting=weighting)

    assert from_tensors.item() == pytest.approx(waveform_error(y, d, weighting=weighting))


@pytest.mark.parametrize("weighting", ["iso226", [], [[1.0, 0.0]], [1.0, float("nan")]])
def test_an_unknown_or_malformed_weighting_is_refused(weighting):
    with pytest.raises(ValueError, match="weighting"):
        waveform_error(numpy.zeros(4), numpy.zeros(4), weighting=weighting)


def test_signals_of_different_shapes_are_refused():
    with pytest.raises(ValueError, match="shape"):
        waveform_error(numpy.zeros(4), numpy.zeros(5))


def _tiny_room() -> Room:
    """A room that the corrector cannot invert with its few taps and no lookahead,
    so the fit must trade error at one frequency against another."""
    return Room(
        impulse_response=numpy.array([0.0, 1.0, 0.9, -0.5, 0.3]),
        travel_delay=1,
        sample_rate=48_000,
    )


def test_changing_the_error_filter_changes_the_fit():
    room = _tiny_room()
    signal = generate_input(seed=5, frames=400)
    high_pass = [1.0, -0.95]
    low_pass = [0.5, 0.5]

    flat = fit_linear(room, signal, taps=2, lookahead=0, weighting="none")
    bright = fit_linear(room, signal, taps=2, lookahead=0, weighting=high_pass)
    dark = fit_linear(room, signal, taps=2, lookahead=0, weighting=low_pass)

    assert not numpy.allclose(flat.taps, bright.taps, rtol=0.05)
    assert not numpy.allclose(bright.taps, dark.taps, rtol=0.05)
    # Each fit is the best of the three under its own weighting.
    for weighting, own in (("none", flat), (high_pass, bright), (low_pass, dark)):
        own_error = held_out_error(room, own, signal, weighting=weighting)
        for other in (flat, bright, dark):
            assert own_error <= held_out_error(room, other, signal, weighting=weighting) + 1e-15


def _corrected_mic_signal(room: Room, taps: torch.Tensor, signal: numpy.ndarray) -> torch.Tensor:
    """The mic signal of the corrected input, built in torch so the taps get a
    gradient: both filters causal, cut to the signal's length."""

    def causal(x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        padded = torch.nn.functional.pad(x, (h.numel() - 1, 0))
        return torch.nn.functional.conv1d(padded.view(1, 1, -1), h.flip(0).view(1, 1, -1)).view(-1)

    x = torch.from_numpy(signal)
    return causal(causal(x, taps), torch.from_numpy(room.impulse_response))


@pytest.mark.parametrize("weighting", ["none", [1.0, -0.9], [0.25, 0.5, 0.25]])
def test_the_fit_minimises_the_scored_error(weighting):
    # The scored error's gradient by the fitted taps is zero: the fit and the
    # score count the same samples with the same boundary.
    room = _tiny_room()
    signal = generate_input(seed=6, frames=300)
    corrector = fit_linear(
        room, signal, taps=12, lookahead=3, regularisation=0.0, weighting=weighting
    )

    wanted = torch.from_numpy(target(room, signal, corrector.lookahead))

    def error_and_gradient(start: numpy.ndarray) -> tuple[float, numpy.ndarray]:
        taps = torch.tensor(start, requires_grad=True)
        mic = _corrected_mic_signal(room, taps, signal)
        error = waveform_error(mic, wanted, weighting=weighting)
        error.backward()
        assert taps.grad is not None
        return error.item(), taps.grad.numpy()

    error, gradient = error_and_gradient(corrector.taps)
    _, gradient_elsewhere = error_and_gradient(corrector.taps + 0.01)

    assert error == pytest.approx(held_out_error(room, corrector, signal, weighting=weighting))
    assert numpy.abs(gradient).max() < 1e-8 * numpy.abs(gradient_elsewhere).max()


def test_the_scored_error_is_the_shared_waveform_error():
    room = _tiny_room()
    signal = generate_input(seed=7, frames=100)
    corrector = LinearCorrector(taps=numpy.array([1.0, -0.4]), lookahead=1)
    mic = room.play(corrector.apply(signal))
    wanted = target(room, signal, corrector.lookahead)

    for weighting in ("none", [1.0, -0.5]):
        assert held_out_error(room, corrector, signal, weighting=weighting) == pytest.approx(
            waveform_error(mic, wanted, weighting=weighting)
        )


def test_the_package_exposes_the_waveform_error():
    assert speaker_correction.waveform_error is waveform_error


def _dense_reference_fit(
    room: Room, signal: numpy.ndarray, taps: int, lookahead: int, regularisation: float, weighting
) -> numpy.ndarray:
    """The fit solved densely: the valid-sample convolution matrix of the weighted
    mic signal and its normal equations, with the relative regularisation."""
    recorded = weight(room.play(signal), weighting)
    wanted = weight(target(room, signal, lookahead), weighting)
    first_row = numpy.zeros(taps)
    first_row[0] = recorded[0]
    matrix = scipy.linalg.toeplitz(recorded, first_row)
    normal = matrix.T @ matrix + regularisation * (recorded @ recorded) * numpy.eye(taps)
    return scipy.linalg.solve(normal, matrix.T @ wanted, assume_a="pos")


@pytest.mark.parametrize(
    ("room", "frames", "taps", "lookahead", "regularisation", "weighting"),
    [
        (_tiny_room(), 300, 12, 3, 0.0, "none"),
        (_tiny_room(), 300, 12, 3, 1e-3, [1.0, -0.9]),
        (simulate_room(seed=0, length_s=0.01), 2_000, 256, 128, 1e-6, "none"),
        (simulate_room(seed=1, length_s=0.01), 2_000, 256, 128, 1e-6, [0.25, 0.5, 0.25]),
    ],
)
def test_the_fit_matches_a_dense_reference_solve(
    room, frames, taps, lookahead, regularisation, weighting
):
    signal = generate_input(seed=8, frames=frames)
    reference = _dense_reference_fit(room, signal, taps, lookahead, regularisation, weighting)

    corrector = fit_linear(
        room,
        signal,
        taps=taps,
        lookahead=lookahead,
        regularisation=regularisation,
        weighting=weighting,
    )

    numpy.testing.assert_allclose(
        corrector.taps, reference, rtol=0, atol=1e-8 * numpy.abs(reference).max()
    )
