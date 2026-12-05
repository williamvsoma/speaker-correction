"""The thin end-to-end slice (ADR 0001, P-09): a simulated linear room, a linear
corrector fitted on one generated input, and its error on another."""

import math

import numpy
import pytest

import speaker_correction
from speaker_correction.cli import main
from speaker_correction.simulation import (
    LinearCorrector,
    generate_input,
    no_correction,
)

SAMPLE_RATE = 48_000


def small_room():
    return speaker_correction.generate_room(seed=1, sample_rate=SAMPLE_RATE)


def test_the_package_exposes_the_slice():
    for name in ("generate_room", "fit_linear", "held_out_error"):
        assert callable(getattr(speaker_correction, name))


def test_a_simulated_room_is_linear_and_repeats_from_its_seed():
    room = small_room()
    a = generate_input(seed=2, frames=4_800)
    b = generate_input(seed=3, frames=4_800)

    numpy.testing.assert_allclose(room.play(2 * a + b), 2 * room.play(a) + room.play(b), atol=1e-12)
    numpy.testing.assert_array_equal(room.impulse_response, small_room().impulse_response)
    assert room.play(a).shape == a.shape


def test_a_simulated_room_is_not_already_its_own_target():
    room = small_room()
    signal = generate_input(seed=2, frames=SAMPLE_RATE)

    assert speaker_correction.held_out_error(room, no_correction(), signal) > 0


def test_the_linear_fit_lowers_held_out_error_versus_no_correction():
    room = small_room()
    fitting = generate_input(seed=10, frames=2 * SAMPLE_RATE)
    held_out = generate_input(seed=11, frames=2 * SAMPLE_RATE)
    assert not numpy.array_equal(fitting, held_out)

    corrector = speaker_correction.fit_linear(room, fitting)
    corrected = speaker_correction.held_out_error(room, corrector, held_out)
    uncorrected = speaker_correction.held_out_error(
        room, no_correction(corrector.lookahead), held_out
    )

    assert math.isfinite(corrected)
    assert corrected < uncorrected / 10


def test_no_correction_passes_the_input_through_at_the_lookahead():
    signal = generate_input(seed=4, frames=100)
    delayed = no_correction(lookahead=3).apply(signal)

    numpy.testing.assert_allclose(delayed[3:], signal[:-3], atol=1e-12)
    numpy.testing.assert_allclose(delayed[:3], 0, atol=1e-12)


def test_the_fit_rejects_a_negative_lookahead():
    room = small_room()
    with pytest.raises(ValueError, match="lookahead"):
        speaker_correction.fit_linear(
            room, generate_input(seed=5, frames=4_800), lookback_ms=1.0, lookahead_ms=-1 / 48
        )


def test_a_corrector_is_a_causal_fir_filter():
    corrector = LinearCorrector(taps=numpy.array([0.0, 1.0, 0.5]), lookahead=1)
    impulse = numpy.zeros(5)
    impulse[0] = 1.0

    numpy.testing.assert_allclose(corrector.apply(impulse), [0.0, 1.0, 0.5, 0.0, 0.0], atol=1e-12)


def test_the_simulate_command_prints_one_finite_held_out_mse(capsys):
    assert main(["simulate", "--seconds", "1"]) == 0

    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 1
    name, value = lines[0].split()
    assert name == "held_out_mse"
    assert math.isfinite(float(value))


def test_the_fit_rejects_a_signal_shorter_than_the_filter():
    room = small_room()
    with pytest.raises(ValueError, match="filter"):
        speaker_correction.fit_linear(
            room, generate_input(seed=5, frames=100), lookback_ms=189 / 48, lookahead_ms=10 / 48
        )


def test_the_fit_rejects_a_signal_too_short_for_the_target():
    room = small_room()
    frames = room.travel_delay + 10
    with pytest.raises(ValueError, match="target"):
        speaker_correction.fit_linear(
            room, generate_input(seed=5, frames=frames), lookback_ms=5 / 48, lookahead_ms=10 / 48
        )


def test_the_held_out_error_rejects_a_signal_too_short_for_the_target():
    room = small_room()
    corrector = no_correction(lookahead=10)
    with pytest.raises(ValueError, match="target"):
        speaker_correction.held_out_error(
            room, corrector, generate_input(seed=5, frames=room.travel_delay + 10)
        )


@pytest.mark.parametrize(
    "arguments",
    [
        ["--seconds", "0.01"],
        ["--seconds", "0"],
        ["--seconds", "-1"],
        ["--sample-rate", "0"],
        ["--sample-rate", "-48000"],
    ],
)
def test_the_simulate_command_refuses_what_it_cannot_score(arguments, capsys):
    with pytest.raises(SystemExit) as exit:
        main(["simulate", *arguments])

    assert exit.value.code != 0
    output = capsys.readouterr()
    assert "held_out_mse" not in output.out
    assert "Traceback" not in output.err
