"""The reference files the Rust corrector is tested against (ADR 0002): a fixed
generated stereo input, its four-path filter fixture with only left_to_left
active, and the Python system's output for them, under runtime/reference/linear/.
Nothing here plays: the pre-check is run on the files only to show they would
pass it."""

import json
from pathlib import Path

import numpy
import pytest

from speaker_correction.cli import main
from speaker_correction.precheck import precheck
from speaker_correction.runtime_reference import (
    COMMITTED,
    EXPECTED,
    FILES,
    IMPULSE_AMPLITUDE,
    TOLERANCE,
    read_reference,
    write_reference,
)
from speaker_correction.simulation import PATHS, LinearFilters, apply_linear

ROOT = Path(__file__).resolve().parents[1]

# The FFT's rounding may differ by machine in the last float64 bits, which can
# tip a float32 rounding: the expected output may differ by that, no more.
LAST_FLOAT32_BIT = {"rtol": 2**-23, "atol": 1e-12}


def test_the_committed_reference_is_what_the_generator_writes(tmp_path):
    write_reference(tmp_path)

    assert COMMITTED == ROOT / "runtime" / "reference" / "linear"
    stale = "is stale: regenerate it with `uv run speaker-correction runtime-reference`"
    for name in FILES:
        if name == EXPECTED:
            continue
        assert (COMMITTED / name).read_bytes() == (tmp_path / name).read_bytes(), (
            f"runtime/reference/linear/{name} {stale}"
        )
    committed, fresh = read_reference(COMMITTED).expected, read_reference(tmp_path).expected
    numpy.testing.assert_allclose(
        committed, fresh, **LAST_FLOAT32_BIT, err_msg=f"{EXPECTED} {stale}"
    )
    assert sorted(path.name for path in COMMITTED.iterdir()) == sorted([*FILES, "README.md"])


def test_the_command_writes_the_reference(tmp_path, capsys):
    assert main(["runtime-reference", "--output-dir", str(tmp_path)]) == 0

    assert sorted(path.name for path in tmp_path.iterdir()) == sorted(FILES)
    assert str(tmp_path) in capsys.readouterr().out


def test_the_expected_output_is_apply_linear_of_the_stored_input_and_filters():
    reference = read_reference(COMMITTED)
    filters = LinearFilters(**reference.filters, lookahead=reference.lookahead)

    computed = apply_linear(reference.input, filters)

    assert reference.input.dtype == reference.expected.dtype == numpy.float32
    assert reference.input.shape == reference.expected.shape == (2, reference.frames)
    numpy.testing.assert_allclose(
        computed.astype(numpy.float32), reference.expected, **LAST_FLOAT32_BIT
    )


def test_only_left_to_left_is_active():
    reference = read_reference(COMMITTED)

    assert set(reference.filters) == set(PATHS)
    assert numpy.any(reference.filters["left_to_left"] != 0)
    for name in ("right_to_right", "left_to_right", "right_to_left"):
        assert not numpy.any(reference.filters[name]), name
    assert not numpy.any(reference.expected[1]), "the right output is silent"
    assert numpy.any(reference.input[1] != 0), "the right input is not, so a leak would show"


def test_the_impulse_gives_back_every_tap_in_order_and_scale():
    reference = read_reference(COMMITTED)
    taps = reference.filters["left_to_left"]

    assert reference.input[0, 0] == IMPULSE_AMPLITUDE
    assert not numpy.any(reference.input[0, 1 : reference.seeded_start])
    assert reference.seeded_start > taps.size
    assert len(set(taps.tolist())) == taps.size, "distinct taps, so order shows"
    numpy.testing.assert_array_equal(
        reference.expected[0, : taps.size], (IMPULSE_AMPLITUDE * taps).astype(numpy.float32)
    )
    assert numpy.all(numpy.abs(reference.expected[0, taps.size : reference.seeded_start]) < 1e-12)
    assert numpy.any(reference.input[0, reference.seeded_start :] != 0)


def test_the_metadata_states_representation_order_alignment_and_tolerance():
    metadata = json.loads((COMMITTED / "metadata.json").read_text())

    assert metadata["sample_format"] == "float32 little-endian"
    assert metadata["layout"] == "interleaved frames"
    assert metadata["channels"] == ["left", "right"]
    assert metadata["alignment"] == [0, 0]
    assert metadata["tolerance"] == TOLERANCE == 1e-6
    assert metadata["regenerate"] == "uv run speaker-correction runtime-reference"
    assert metadata["paths"]["left_to_left"]["file"] == "left_to_left.f32"


def test_the_input_and_expected_output_would_pass_the_pre_check():
    reference = read_reference(COMMITTED)

    for signal in (reference.input, reference.expected):
        verdict = precheck(signal.T, reference.sample_rate)
        assert verdict.plays, str(verdict)


def test_a_reference_that_would_fail_the_pre_check_is_not_written(tmp_path, monkeypatch):
    import speaker_correction.runtime_reference as runtime_reference

    monkeypatch.setattr(runtime_reference, "IMPULSE_AMPLITUDE", 2.0)

    with pytest.raises(ValueError, match="pre-check"):
        runtime_reference.write_reference(tmp_path)
    assert not any(tmp_path.iterdir())
