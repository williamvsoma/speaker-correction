"""The weighted time-domain error (D-02, D-12): one objective, shared by the fit
and by scoring, that squares and averages the residual after a fixed short
error filter."""

import numpy
import pytest
import scipy.linalg
import scipy.signal
import torch

import speaker_correction
from speaker_correction.loss import (
    BandWeighting,
    band_errors,
    erb_hz,
    erb_number,
    erb_number_to_hz,
    erb_weighting,
    error_bank,
    waveform_error,
    weight,
)
from speaker_correction.simulation import (
    LinearCorrector,
    Room,
    fit_linear,
    generate_input,
    generate_room,
    held_out_error,
    no_correction,
    target,
)
from speaker_correction.weighting import iso226_weighting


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


def test_a_long_filter_gives_the_same_error_in_torch_as_in_numpy():
    # The ISO 226 filter is far longer than a direct convolution is quick for.
    weighting = iso226_weighting(8_000, 75)
    y = generate_input(seed=5, frames=3_000)
    d = generate_input(seed=6, frames=3_000)

    from_tensors = waveform_error(torch.from_numpy(y), torch.from_numpy(d), weighting=weighting)

    assert weighting.size > 64
    assert from_tensors.item() == pytest.approx(
        waveform_error(y, d, weighting=weighting), rel=1e-10
    )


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

    flat = fit_linear(room, signal, lookback_ms=1 / 48, lookahead_ms=0, weighting="none")
    bright = fit_linear(room, signal, lookback_ms=1 / 48, lookahead_ms=0, weighting=high_pass)
    dark = fit_linear(room, signal, lookback_ms=1 / 48, lookahead_ms=0, weighting=low_pass)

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


@pytest.mark.parametrize(
    "weighting", ["none", [1.0, -0.9], [0.25, 0.5, 0.25], erb_weighting(48_000)]
)
def test_the_fit_minimises_the_scored_error(weighting):
    # The scored error's gradient by the fitted taps is zero: the fit and the
    # score count the same samples with the same boundary.
    room = _tiny_room()
    signal = generate_input(seed=6, frames=300)
    corrector = fit_linear(
        room,
        signal,
        lookback_ms=8 / 48,
        lookahead_ms=3 / 48,
        linear_regularization=0.0,
        weighting=weighting,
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
    """The fit solved densely: per error filter, the valid-sample convolution
    matrix of the filtered mic signal; their normal equations summed with the
    filters' gains, and the regularisation relative to the weighted mic energy."""
    filters, gains = error_bank(weighting, target(room, signal, lookahead))
    normal = numpy.zeros((taps, taps))
    right_hand_side = numpy.zeros(taps)
    energy = 0.0
    for taps_of_filter, gain in zip(filters, gains, strict=True):
        recorded = weight(room.play(signal), taps_of_filter)
        wanted = weight(target(room, signal, lookahead), taps_of_filter)
        first_row = numpy.zeros(taps)
        first_row[0] = recorded[0]
        matrix = scipy.linalg.toeplitz(recorded, first_row)
        normal += gain * matrix.T @ matrix
        right_hand_side += gain * matrix.T @ wanted
        energy += gain * recorded @ recorded
    normal += regularisation * energy * numpy.eye(taps)
    return scipy.linalg.solve(normal, right_hand_side, assume_a="pos")


@pytest.mark.parametrize(
    ("room", "frames", "taps", "lookahead", "regularisation", "weighting"),
    [
        (_tiny_room(), 300, 12, 3, 0.0, "none"),
        (_tiny_room(), 300, 12, 3, 1e-3, [1.0, -0.9]),
        (generate_room(seed=0, length_s=0.01), 2_000, 256, 128, 1e-6, "none"),
        (generate_room(seed=1, length_s=0.01), 2_000, 256, 128, 1e-6, [0.25, 0.5, 0.25]),
        (_tiny_room(), 300, 12, 3, 0.0, erb_weighting(48_000)),
        (generate_room(seed=2, length_s=0.01), 2_000, 256, 128, 1e-6, erb_weighting(48_000)),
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
        lookback_ms=(taps - 1 - lookahead) / 48,
        lookahead_ms=lookahead / 48,
        linear_regularization=regularisation,
        weighting=weighting,
    )

    numpy.testing.assert_allclose(
        corrector.taps, reference, rtol=0, atol=1e-8 * numpy.abs(reference).max()
    )


# The auditory-band weighting (Q-10, P-02): error counted per ERB band, relative
# to the target in that band, each active band weighted equally.


def _tone(frequency_hz: float, sample_rate_hz: int, frames: int, amplitude: float):
    """A tone faded in and out (Hann), so its onset does not spread over other bands."""
    phase = 2 * numpy.pi * frequency_hz * numpy.arange(frames) / sample_rate_hz
    return amplitude * numpy.sin(phase) * scipy.signal.windows.hann(frames)


def test_the_erb_bands_are_one_erb_apart_from_20_hz_to_20_khz():
    bands = erb_weighting(48_000)

    numbers = erb_number(bands.centres_hz)
    assert bands.centres_hz[0] == pytest.approx(20.0)
    assert bands.centres_hz[-1] <= 20_000.0 < erb_number_to_hz(numbers[-1] + 1)
    numpy.testing.assert_allclose(numpy.diff(numbers), 1.0)
    assert len(bands.centres_hz) == 41
    # Glasberg and Moore (1990): ERB = 24.7 (4.37 f / 1000 + 1)
    assert erb_hz(1000.0) == pytest.approx(132.639)
    assert bands.filters.shape == (41, 4096)
    # Each band's filter passes most at its own centre.
    for centre, taps in zip(bands.centres_hz[::8], bands.filters[::8], strict=True):
        frequencies, response = scipy.signal.freqz(taps, worN=2**16, fs=48_000)
        assert frequencies[numpy.argmax(numpy.abs(response))] == pytest.approx(centre, rel=0.05)


def test_a_lower_sample_rate_stops_the_bands_below_its_nyquist():
    bands = erb_weighting(8_000)

    assert bands.centres_hz[-1] <= 0.45 * 8_000
    assert bands.sample_rate_hz == 8_000


@pytest.mark.parametrize("sample_rate_hz", [0, -48_000, float("nan"), 40])
def test_a_sample_rate_without_room_for_the_bands_is_refused(sample_rate_hz):
    with pytest.raises(ValueError, match="sample rate"):
        erb_weighting(sample_rate_hz)


def test_equal_relative_error_counts_the_same_in_a_loud_and_a_quiet_band():
    rate, frames = 48_000, 48_000
    bands = erb_weighting(rate)
    low, high = bands.centres_hz[10], bands.centres_hz[30]
    loud = _tone(low, rate, frames, amplitude=0.5)
    quiet = _tone(high, rate, frames, amplitude=0.005)  # 40 dB down
    d = loud + quiet

    # 10 % too loud everywhere: a relative error of 0.01 in every band, so the
    # mean over bands is 0.01 whatever the bands' levels.
    assert waveform_error(1.1 * d, d, weighting=bands) == pytest.approx(0.01, rel=1e-9)

    # 10 % too loud in one band only: that band's own error is 0.01, loud or quiet.
    too_loud_low = band_errors(d + 0.1 * loud, d, bands)
    too_loud_high = band_errors(d + 0.1 * quiet, d, bands)
    assert too_loud_low[10] == pytest.approx(0.01, rel=1e-3)
    # The loud tone, 40 dB up, still passes the quiet band's shallow lower skirt
    # with 0.1 % of that band's energy, so its error there is 0.1 % short.
    assert too_loud_high[30] == pytest.approx(0.01, rel=2e-3)
    # Unweighted, the same relative errors differ by the 40 dB between the bands.
    unweighted_ratio = waveform_error(d + 0.1 * loud, d) / waveform_error(d + 0.1 * quiet, d)
    assert unweighted_ratio == pytest.approx(1e4, rel=1e-2)


def test_a_band_where_the_target_is_silent_is_left_out():
    # Band 1 delays by two samples, so the target's last sample never reaches it:
    # its target energy is exactly zero.
    bands = BandWeighting(
        filters=numpy.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
        centres_hz=numpy.array([100.0, 200.0]),
        sample_rate_hz=1_000,
    )
    d = numpy.array([0.0, 0.0, 0.0, 2.0])
    # The residual [0, 1, 0, 1]: band 0 sees it whole, energy 2 against 4.
    # Band 1 sees [0, 0, 0, 1], but has no target to compare it with.
    y = d + numpy.array([0.0, 1.0, 0.0, 1.0])

    per_band = band_errors(y, d, bands)

    assert per_band[0] == pytest.approx(0.5)
    assert numpy.isnan(per_band[1])
    assert waveform_error(y, d, weighting=bands) == pytest.approx(0.5)


def test_a_band_far_below_the_loudest_is_left_out():
    rate, frames = 48_000, 9_600
    bands = erb_weighting(rate)
    d = _tone(4_000.0, rate, frames, amplitude=0.1)
    rumble = _tone(bands.centres_hz[0], rate, frames, amplitude=0.1)

    per_band = band_errors(1.1 * d, d, bands)

    assert numpy.isnan(per_band[0])  # 20 Hz: more than 60 dB under the 4 kHz band
    assert per_band[numpy.argmin(numpy.abs(bands.centres_hz - 4_000.0))] == pytest.approx(0.01)
    # Error where the target has next to nothing is not counted there.
    assert waveform_error(d + 1e-3 * rumble, d, weighting=bands) < 1e-6


def test_a_silent_target_has_no_band_to_compare_with():
    with pytest.raises(ValueError, match="silent"):
        waveform_error(numpy.ones(64), numpy.zeros(64), weighting=erb_weighting(8_000))


def test_the_band_error_pools_the_mic_positions_per_band():
    bands = BandWeighting(
        filters=numpy.array([[1.0, 0.0], [0.0, 1.0]]),
        centres_hz=numpy.array([100.0, 200.0]),
        sample_rate_hz=1_000,
    )
    d = numpy.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    y = d + numpy.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]])

    # Band 0 sees all of d (energy 2) and the residual (energy 1): 1/2.
    # Band 1 delays by one sample: d's energy 2, the residual's dropped: 0.
    assert waveform_error(y, d, weighting=bands) == pytest.approx(0.25)


def test_the_band_error_backpropagates_and_matches_numpy():
    bands = erb_weighting(8_000)
    y = generate_input(seed=11, frames=800)
    d = generate_input(seed=12, frames=800)

    y_tensor = torch.tensor(y, requires_grad=True)
    error = waveform_error(y_tensor, torch.from_numpy(d), weighting=bands)
    error.backward()

    assert error.item() == pytest.approx(waveform_error(y, d, weighting=bands), rel=1e-10)
    assert y_tensor.grad is not None
    assert numpy.all(numpy.isfinite(y_tensor.grad.numpy()))
    assert numpy.abs(y_tensor.grad.numpy()).max() > 0


@pytest.mark.parametrize(
    "filters",
    [numpy.zeros((0, 3)), numpy.ones(3), numpy.array([[1.0, numpy.nan]]), numpy.zeros((2, 3))],
)
def test_a_malformed_band_bank_is_refused(filters):
    with pytest.raises(ValueError, match="band"):
        BandWeighting(
            filters=filters,
            centres_hz=numpy.arange(max(len(filters), 1)) + 1.0,
            sample_rate_hz=1_000,
        )


def test_a_fit_and_its_score_with_the_erb_bands_are_finite_and_agree():
    room = generate_room(seed=0, length_s=0.02)
    bands = erb_weighting(room.sample_rate)
    fitting = generate_input(seed=1, frames=9_600)
    held_out = generate_input(seed=2, frames=9_600)

    banded = fit_linear(room, fitting, lookback_ms=255 / 48, lookahead_ms=256 / 48, weighting=bands)
    flat = fit_linear(room, fitting, lookback_ms=255 / 48, lookahead_ms=256 / 48, weighting="none")

    banded_error = held_out_error(room, banded, held_out, weighting=bands)
    uncorrected = held_out_error(room, no_correction(256), held_out, weighting=bands)
    assert numpy.isfinite(banded_error)
    assert banded_error < uncorrected
    # On the fitting input each fit is the better one under its own weighting.
    assert held_out_error(room, banded, fitting, weighting=bands) < held_out_error(
        room, flat, fitting, weighting=bands
    )
    assert held_out_error(room, flat, fitting) < held_out_error(room, banded, fitting)


def test_a_band_weighting_for_another_sample_rate_is_refused():
    room = _tiny_room()
    signal = generate_input(seed=3, frames=400)

    with pytest.raises(ValueError, match="sample rate"):
        fit_linear(
            room, signal, lookback_ms=2 / 48, lookahead_ms=1 / 48, weighting=erb_weighting(8_000)
        )
    with pytest.raises(ValueError, match="sample rate"):
        held_out_error(room, no_correction(1), signal, weighting=erb_weighting(8_000))


def test_the_package_exposes_the_erb_weighting():
    assert speaker_correction.erb_weighting is erb_weighting
