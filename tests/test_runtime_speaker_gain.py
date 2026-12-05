"""The speaker gain reference the Rust corrector is tested against (ADR 0002,
P-30): the Python corrector's output with unequal speaker gains around a
stand-in residual, under runtime/reference/speaker-gain/. Nothing here plays:
the pre-check is run on the files only to show they would pass it."""

from pathlib import Path

import numpy
import pytest

from speaker_correction.cli import main
from speaker_correction.joint_training import apply_corrector
from speaker_correction.precheck import precheck
from speaker_correction.runtime_reference import TOLERANCE
from speaker_correction.runtime_speaker_gain import (
    COEFFICIENTS,
    COMMITTED,
    EXPECTED,
    FILES,
    GAINS,
    LINEAR,
    corrector,
    padded,
    read_speaker_gain_reference,
    stand_in_correction,
    write_speaker_gain_reference,
)
from speaker_correction.runtime_streaming import COMMITTED as STREAMING
from speaker_correction.runtime_streaming import read_streaming_reference
from speaker_correction.simulation import PATHS, LinearFilters, apply_linear

ROOT = Path(__file__).resolve().parents[1]
LAST_FLOAT32_BIT = {"rtol": 2**-23, "atol": 1e-12}
OBSERVABLE = 1000 * TOLERANCE
"""How far a wrong placement of the gains must move some sample of each
speaker for the reference to catch it: a thousand times the tolerance."""


@pytest.fixture(scope="module")
def committed():
    return read_speaker_gain_reference(COMMITTED)


def linear_drives(reference, alignment=None, only=None) -> numpy.ndarray:
    """apply_linear of the input and tail, in float64; `only` keeps those
    paths and makes the others silent."""
    filters = LinearFilters(
        **{
            name: reference.filters[name].astype(numpy.float64)
            * (1.0 if only is None or name in only else 0.0)
            for name in PATHS
        },
        lookahead=reference.metadata["lookahead"],
        alignment=reference.alignment if alignment is None else alignment,
    )
    return apply_linear(padded(reference.input, reference.metadata["tail"]), filters)


def column(values) -> numpy.ndarray:
    return numpy.asarray(values, dtype=numpy.float64)[:, None]


def test_the_committed_reference_is_what_the_generator_writes(tmp_path, committed):
    write_speaker_gain_reference(tmp_path)

    assert COMMITTED == ROOT / "runtime" / "reference" / "speaker-gain"
    stale = "is stale: regenerate it with `uv run speaker-correction runtime-reference`"
    fresh = read_speaker_gain_reference(tmp_path)
    for name in FILES:
        if name in (EXPECTED, LINEAR):
            continue
        assert (COMMITTED / name).read_bytes() == (tmp_path / name).read_bytes(), (
            f"runtime/reference/speaker-gain/{name} {stale}"
        )
    for name, ours, theirs in (
        (LINEAR, committed.linear, fresh.linear),
        (EXPECTED, committed.expected, fresh.expected),
    ):
        numpy.testing.assert_allclose(
            ours, theirs, **LAST_FLOAT32_BIT, err_msg=f"speaker-gain/{name} {stale}"
        )
    assert sorted(path.name for path in COMMITTED.iterdir()) == sorted([*FILES, "README.md"])


def test_the_command_writes_the_speaker_gain_reference(tmp_path, capsys):
    assert main(["runtime-reference", "--output-dir", str(tmp_path)]) == 0

    folder = tmp_path / "speaker-gain"
    assert sorted(path.name for path in folder.iterdir()) == sorted(FILES)
    assert str(folder) in capsys.readouterr().out


def test_the_gains_are_unequal_and_neither_is_one_or_the_others_inverse(committed):
    left, right = committed.gains

    assert (left, right) == GAINS
    assert left != right
    assert 1.0 not in (left, right)
    assert left * right != 1.0
    assert committed.metadata["residual"]["coefficients"] == list(COEFFICIENTS)
    assert all(coefficient != 0 for coefficient in COEFFICIENTS)


def test_the_linear_part_is_the_streaming_references(committed):
    streaming = read_streaming_reference(STREAMING)

    numpy.testing.assert_array_equal(committed.input, streaming.input)
    for name in PATHS:
        numpy.testing.assert_array_equal(committed.filters[name], streaming.filters[name])
        assert numpy.count_nonzero(committed.filters[name]) == committed.filters[name].size
    assert committed.alignment == streaming.alignment
    assert committed.alignment[0] != committed.alignment[1]
    numpy.testing.assert_array_equal(committed.linear, streaming.expected)


def test_the_linear_output_is_apply_linear_of_the_input_and_its_tail(committed):
    tail = committed.metadata["tail"]
    assert committed.linear.shape == committed.expected.shape
    assert committed.expected.shape == (2, committed.input.shape[1] + tail)
    numpy.testing.assert_allclose(
        linear_drives(committed).astype(numpy.float32), committed.linear, **LAST_FLOAT32_BIT
    )


def test_the_expected_output_is_the_python_correctors(committed):
    built = corrector(committed.filters, committed.alignment)
    whole = padded(committed.input, committed.metadata["tail"])

    numpy.testing.assert_allclose(built.speaker_gains, GAINS, rtol=1e-15)
    numpy.testing.assert_allclose(
        apply_corrector(whole, built).astype(numpy.float32), committed.expected, **LAST_FLOAT32_BIT
    )


def test_the_scaled_drive_is_fed_and_the_rescaled_correction_added_on_each_side(committed):
    linear = linear_drives(committed)
    gains = column(GAINS)

    model = linear + stand_in_correction(gains * linear) / gains

    numpy.testing.assert_allclose(model, committed.expected, rtol=0, atol=TOLERANCE)
    for speaker in (0, 1):
        assert numpy.abs(committed.expected[speaker] - committed.linear[speaker]).max() > 0.01


@pytest.mark.parametrize(
    "placement",
    [
        "no gain",
        "multiplied only",
        "divided only",
        "inverted",
        "divided by the square",
        "gains swapped",
        "the left gain on both",
        "the right gain on both",
    ],
)
def test_a_wrong_placement_of_the_gains_is_observable_on_each_side(committed, placement):
    linear = linear_drives(committed)
    g = column(GAINS)
    residual = stand_in_correction
    correction = {
        "no gain": lambda: residual(linear),
        "multiplied only": lambda: residual(g * linear),
        "divided only": lambda: residual(linear) / g,
        "inverted": lambda: residual(linear / g) * g,
        "divided by the square": lambda: residual(g * linear) / g**2,
        "gains swapped": lambda: residual(g[::-1] * linear) / g[::-1],
        "the left gain on both": lambda: residual(g[0] * linear) / g[0],
        "the right gain on both": lambda: residual(g[1] * linear) / g[1],
    }[placement]()

    wrong = linear + correction

    differences = numpy.abs(wrong - committed.expected).max(axis=1)
    if placement == "the left gain on both":
        assert differences[1] > OBSERVABLE
    elif placement == "the right gain on both":
        assert differences[0] > OBSERVABLE
    else:
        assert all(differences > OBSERVABLE), differences


def test_the_residual_sees_the_full_linear_drive_cross_feed_included(committed):
    gains = column(GAINS)
    linear = linear_drives(committed)
    direct = linear_drives(committed, only=("left_to_left", "right_to_right"))

    # Fed only the direct paths, or added to them only, the result is caught.
    fed_direct = linear + stand_in_correction(gains * direct) / gains
    added_to_direct = direct + stand_in_correction(gains * linear) / gains
    for wrong in (fed_direct, added_to_direct):
        assert all(numpy.abs(wrong - committed.expected).max(axis=1) > OBSERVABLE)

    # Where only the cross path reaches the right speaker (the left impulse at
    # 959, the right input silent there), its correction is still there.
    frame = 959 + committed.alignment[1]
    assert not committed.input[1, 959 - 60 : 960].any()
    assert committed.linear[1, frame] != 0
    assert committed.expected[1, frame] != committed.linear[1, frame]


def test_a_zero_residual_leaves_the_linear_drive_unchanged_on_both_sides(committed):
    built = corrector(committed.filters, committed.alignment, coefficients=(0.0, 0.0))
    whole = padded(committed.input, committed.metadata["tail"])

    output = apply_corrector(whole, built).astype(numpy.float32)

    numpy.testing.assert_array_equal(output, linear_drives(committed).astype(numpy.float32))
    numpy.testing.assert_allclose(output, committed.linear, **LAST_FLOAT32_BIT)


def test_the_files_would_pass_the_pre_check(committed):
    for signal in (committed.input, committed.linear, committed.expected):
        verdict = precheck(signal.T, committed.metadata["sample_rate"])
        assert verdict.plays, str(verdict)


def test_a_reference_that_would_fail_the_pre_check_writes_nothing(tmp_path, monkeypatch):
    import speaker_correction.runtime_speaker_gain as runtime_speaker_gain

    # A correction this large drives the output past full scale.
    monkeypatch.setattr(runtime_speaker_gain, "COEFFICIENTS", (40.0, 0.0))

    with pytest.raises(ValueError, match="expected output fails the pre-check"):
        runtime_speaker_gain.write_speaker_gain_reference(tmp_path)
    assert not any(tmp_path.iterdir())
