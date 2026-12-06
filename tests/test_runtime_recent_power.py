"""The recent-power reference the Rust corrector is tested against (ADR 0002,
corrector.md Inputs): each speaker's power history as the Python corrector
passes it to the residual, and the output with a stand-in residual that uses
it, under runtime/reference/recent-power/. Nothing here plays: the pre-check
is run on the files only to show they would pass it."""

import math
from pathlib import Path

import numpy
import pytest

from speaker_correction.cli import main
from speaker_correction.joint_training import running_power
from speaker_correction.precheck import precheck
from speaker_correction.runtime_recent_power import (
    COEFFICIENT,
    COMMITTED,
    EXPECTED,
    FILES,
    POWER,
    POWER_TOLERANCE,
    SEGMENTS,
    TIME_CONSTANT_S,
    compute_outputs,
    power_fraction,
    read_recent_power_reference,
    write_recent_power_reference,
)
from speaker_correction.runtime_reference import TOLERANCE
from speaker_correction.runtime_speaker_gain import GAINS, padded
from speaker_correction.runtime_streaming import COMMITTED as STREAMING
from speaker_correction.runtime_streaming import read_streaming_reference
from speaker_correction.simulation import PATHS, SAMPLE_RATE, LinearFilters, apply_linear
from speaker_correction.sustained import running_average

ROOT = Path(__file__).resolve().parents[1]
LAST_FLOAT32_BIT = {"rtol": 2**-23, "atol": 1e-12}
OBSERVABLE = 100 * TOLERANCE
"""How far a wrong power history must move some output sample of a speaker
for the reference to catch it."""


@pytest.fixture(scope="module")
def committed():
    return read_recent_power_reference(COMMITTED)


@pytest.fixture(scope="module")
def linear(committed) -> numpy.ndarray:
    """Each speaker's linear drive v for the input and tail, float64."""
    filters = LinearFilters(
        **{name: committed.filters[name].astype(numpy.float64) for name in PATHS},
        lookahead=committed.metadata["lookahead"],
        alignment=committed.alignment,
    )
    return apply_linear(padded(committed.input, committed.metadata["tail"]), filters)


def column(values) -> numpy.ndarray:
    return numpy.asarray(values, dtype=numpy.float64)[:, None]


def history(scaled: numpy.ndarray, time_constant_s: float = TIME_CONSTANT_S) -> numpy.ndarray:
    """Each row's power history, sample by sample, from rest."""
    return numpy.stack(
        [running_average(row**2, SAMPLE_RATE, time_constant_s) for row in scaled]
    )


def drives(linear: numpy.ndarray, power: numpy.ndarray) -> numpy.ndarray:
    """The stand-in corrector's drives v + c·(g·v)·p / g, given the powers."""
    g = column(GAINS)
    return linear + COEFFICIENT * (g * linear) * power / g


def power_differs(actual, expected) -> numpy.ndarray:
    """Each speaker's largest power difference relative to the power (or 1e-6)."""
    return (numpy.abs(actual - expected) / numpy.maximum(numpy.abs(expected), 1e-6)).max(axis=1)


def test_the_committed_reference_is_what_the_generator_writes(tmp_path, committed):
    write_recent_power_reference(tmp_path)

    assert COMMITTED == ROOT / "runtime" / "reference" / "recent-power"
    stale = "is stale: regenerate it with `uv run speaker-correction runtime-reference`"
    fresh = read_recent_power_reference(tmp_path)
    for name in FILES:
        if name in (EXPECTED, POWER):
            continue
        assert (COMMITTED / name).read_bytes() == (tmp_path / name).read_bytes(), (
            f"runtime/reference/recent-power/{name} {stale}"
        )
    for name, ours, theirs in (
        (POWER, committed.power, fresh.power),
        (EXPECTED, committed.expected, fresh.expected),
    ):
        numpy.testing.assert_allclose(
            ours, theirs, **LAST_FLOAT32_BIT, err_msg=f"recent-power/{name} {stale}"
        )
    assert sorted(path.name for path in COMMITTED.iterdir()) == sorted([*FILES, "README.md"])


def test_the_command_writes_the_recent_power_reference(tmp_path, capsys):
    assert main(["runtime-reference", "--output-dir", str(tmp_path)]) == 0

    folder = tmp_path / "recent-power"
    assert sorted(path.name for path in folder.iterdir()) == sorted(FILES)
    assert str(folder) in capsys.readouterr().out


def test_the_metadata_fixes_the_gains_and_the_time_constant(committed):
    metadata = committed.metadata

    assert tuple(metadata["speaker_gains"]) == GAINS
    assert metadata["power_time_constant_s"] == TIME_CONSTANT_S
    assert metadata["power_fraction"] == -math.expm1(-1 / (TIME_CONSTANT_S * SAMPLE_RATE))
    assert metadata["power_fraction"] == power_fraction()
    assert metadata["sample_rate"] == SAMPLE_RATE
    assert metadata["residual"]["coefficient"] == COEFFICIENT
    assert metadata["power_tolerance"] == POWER_TOLERANCE
    assert committed.power.shape == committed.expected.shape
    assert committed.expected.shape == (2, metadata["frames"] + metadata["tail"])
    assert metadata["emitted"] == committed.expected.shape[1]


def test_the_two_channels_differ(committed):
    left, right = committed.input
    for channel, segments in zip(committed.input, SEGMENTS, strict=True):
        for start, end, rms in segments:
            assert channel[start:end].std() == pytest.approx(rms, rel=0.1)
    assert not right[:800].any() and not left[1600:3200].any() and not right[4000:].any()
    # Each history leads at some frame: neither follows the other.
    ratio = committed.power[1] / numpy.maximum(committed.power[0], 1e-12)
    assert ratio.max() > 10 and ratio[committed.power[0] > 0].min() < 0.2


def test_the_linear_part_is_the_streaming_references(committed):
    streaming = read_streaming_reference(STREAMING)

    for name in PATHS:
        numpy.testing.assert_array_equal(committed.filters[name], streaming.filters[name])
    assert committed.alignment == streaming.alignment
    assert committed.alignment[0] != committed.alignment[1]


def test_the_power_is_each_speakers_running_average_of_its_own_gain_scaled_drive(
    committed, linear
):
    expected = history(column(GAINS) * linear)

    numpy.testing.assert_allclose(committed.power, expected, rtol=2**-22, atol=1e-15)
    # The torch convolution the corrector uses agrees with the sample-by-sample average.
    import torch

    convolved = running_power(
        torch.from_numpy(column(GAINS) * linear), SAMPLE_RATE, TIME_CONSTANT_S
    ).numpy()
    numpy.testing.assert_allclose(convolved, expected, rtol=1e-9, atol=1e-15)


def test_the_expected_output_uses_the_power(committed, linear):
    model = drives(linear, history(column(GAINS) * linear))

    numpy.testing.assert_allclose(model, committed.expected, rtol=0, atol=TOLERANCE)
    assert all(numpy.abs(committed.expected - linear).max(axis=1) > 0.001)


@pytest.mark.parametrize(
    "wrong",
    [
        "shared history",
        "the drive before the gain",
        "the gain squared twice",
        "the RMS, not the mean square",
        "the gains swapped",
        "the time constant in samples of 44.1 kHz",
        "the previous frame's power",
    ],
)
def test_a_wrong_power_history_is_observable_on_each_side(committed, linear, wrong):
    g = column(GAINS)
    scaled = g * linear
    power = {
        "shared history": lambda: numpy.broadcast_to(
            history(numpy.sqrt((scaled**2).mean(axis=0, keepdims=True))), scaled.shape
        ),
        "the drive before the gain": lambda: history(linear),
        "the gain squared twice": lambda: history(g * scaled),
        "the RMS, not the mean square": lambda: numpy.sqrt(history(scaled)),
        "the gains swapped": lambda: history(g[::-1] * linear),
        "the time constant in samples of 44.1 kHz": lambda: numpy.stack(
            [running_average(row**2, 44_100, TIME_CONSTANT_S) for row in scaled]
        ),
        "the previous frame's power": lambda: numpy.pad(history(scaled), ((0, 0), (1, 0)))[
            :, :-1
        ],
    }[wrong]()

    assert all(power_differs(power, committed.power) > 100 * POWER_TOLERANCE), wrong
    differences = numpy.abs(drives(linear, power) - committed.expected).max(axis=1)
    assert all(differences > OBSERVABLE), (wrong, differences)


def test_a_history_shared_by_both_speakers_fed_from_either_side_is_observable(
    committed, linear
):
    scaled = column(GAINS) * linear
    # One history fed both speakers' squares in turn, frame by frame.
    fraction = power_fraction()
    shared = numpy.zeros_like(scaled)
    average = 0.0
    for frame in range(scaled.shape[1]):
        for speaker in (0, 1):
            average += fraction * (scaled[speaker, frame] ** 2 - average)
            shared[speaker, frame] = average

    assert all(power_differs(shared, committed.power) > 100 * POWER_TOLERANCE)


def test_the_power_starts_cold(committed, linear):
    # The right speaker's drive is silent for its first frames (its alignment):
    # its power is exactly 0 there, as from rest. The power is never negative.
    silent = numpy.flatnonzero(linear[1])[0]
    assert silent > 0
    assert not committed.power[1, :silent].any()
    assert committed.power[1, silent] > 0
    assert (committed.power >= 0).all()


def test_compute_outputs_catches_the_feature_at_the_residuals_call(committed, linear):
    power, expected = compute_outputs(
        committed.input,
        committed.filters,
        committed.alignment,
        committed.metadata["tail"],
        gains=(1.0, 1.0),
        time_constant_s=0.002,
    )

    numpy.testing.assert_allclose(power, history(linear, 0.002), rtol=2**-22, atol=1e-15)
    assert power_differs(power, committed.power).min() > 0.1


def test_the_files_would_pass_the_pre_check(committed):
    for signal in (committed.input, committed.expected):
        verdict = precheck(signal.T, committed.metadata["sample_rate"])
        assert verdict.plays, str(verdict)


def test_a_reference_that_would_fail_the_pre_check_writes_nothing(tmp_path, monkeypatch):
    import speaker_correction.runtime_recent_power as runtime_recent_power

    # A correction this large drives the output past full scale.
    monkeypatch.setattr(runtime_recent_power, "COEFFICIENT", 400.0)

    with pytest.raises(ValueError, match="expected output fails the pre-check"):
        runtime_recent_power.write_recent_power_reference(tmp_path)
    assert not any(tmp_path.iterdir())
