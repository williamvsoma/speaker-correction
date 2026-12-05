"""The reference files the Rust corrector is tested against (ADR 0002), under
runtime/reference/linear/: a fixed generated stereo input, its four-path filter
fixture with only left_to_left active and the Python system's output for them;
the same for left_to_right alone on left-only input (left_to_right/); and both
paths together on the stereo input (combined/). Nothing here plays: the
pre-check is run on the files only to show they would pass it."""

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
    FIXTURES,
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

SUBFOLDERS = [fixture.folder for fixture in FIXTURES.values() if fixture.folder]


def test_the_fixtures_are_the_original_the_cross_path_and_the_combined():
    assert {name: (f.folder, f.active, f.right_input) for name, f in FIXTURES.items()} == {
        "left_to_left": ("", ("left_to_left",), True),
        "left_to_right": ("left_to_right", ("left_to_right",), False),
        "combined": ("combined", ("left_to_left", "left_to_right"), True),
    }


def test_the_committed_reference_is_what_the_generator_writes(tmp_path):
    write_reference(tmp_path)

    assert COMMITTED == ROOT / "runtime" / "reference" / "linear"
    stale = "is stale: regenerate it with `uv run speaker-correction runtime-reference`"
    for fixture in FIXTURES.values():
        committed_folder, fresh_folder = COMMITTED / fixture.folder, tmp_path / fixture.folder
        for name in FILES:
            where = f"runtime/reference/linear/{Path(fixture.folder) / name}"
            if name == EXPECTED:
                numpy.testing.assert_allclose(
                    read_reference(committed_folder).expected,
                    read_reference(fresh_folder).expected,
                    **LAST_FLOAT32_BIT,
                    err_msg=f"{where} {stale}",
                )
            else:
                assert (committed_folder / name).read_bytes() == (
                    fresh_folder / name
                ).read_bytes(), f"{where} {stale}"
        if fixture.folder:
            assert sorted(path.name for path in committed_folder.iterdir()) == sorted(FILES)
    assert sorted(path.name for path in COMMITTED.iterdir()) == sorted(
        [*FILES, "README.md", *SUBFOLDERS]
    )


def test_the_command_writes_the_reference(tmp_path, capsys):
    assert main(["runtime-reference", "--output-dir", str(tmp_path)]) == 0

    assert sorted(path.name for path in tmp_path.iterdir()) == sorted([*FILES, *SUBFOLDERS])
    for folder in SUBFOLDERS:
        assert sorted(path.name for path in (tmp_path / folder).iterdir()) == sorted(FILES)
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


def test_a_cross_path_too_loud_for_the_pre_check_stops_every_fixture_being_written(
    tmp_path, monkeypatch
):
    import speaker_correction.runtime_reference as runtime_reference

    peaks = dict(runtime_reference.PEAKS, left_to_right=(14, -4.0))
    monkeypatch.setattr(runtime_reference, "PEAKS", peaks)

    with pytest.raises(ValueError, match="left_to_right.*pre-check"):
        runtime_reference.write_reference(tmp_path)
    assert not any(tmp_path.iterdir())


# The left-to-right cross path (#335): its own fixture with left-only input and
# a filter of its own, and a combined fixture with every path supported so far.


def test_the_left_to_right_fixture_holds_left_only_input_and_one_distinct_cross_path():
    reference = read_reference(COMMITTED / "left_to_right")
    original = read_reference(COMMITTED)

    assert not numpy.any(reference.input[1]), "left-only input"
    numpy.testing.assert_array_equal(reference.input[0], original.input[0])
    for name in ("left_to_left", "right_to_right", "right_to_left"):
        assert not numpy.any(reference.filters[name]), name
    cross, direct = reference.filters["left_to_right"], original.filters["left_to_left"]
    assert cross.size == direct.size
    assert len(set(cross.tolist())) == cross.size, "distinct taps, so order shows"
    assert not set(cross.tolist()) & set(direct.tolist()), "no tap shared with left_to_left"
    assert numpy.argmax(numpy.abs(cross)) != numpy.argmax(numpy.abs(direct))
    assert numpy.sign(cross[numpy.argmax(numpy.abs(cross))]) == -1


def test_the_left_to_right_response_lands_on_the_right_output_only():
    reference = read_reference(COMMITTED / "left_to_right")
    taps = reference.filters["left_to_right"]

    assert not numpy.any(reference.expected[0]), "nothing reaches the left output"
    numpy.testing.assert_array_equal(
        reference.expected[1, : taps.size], (IMPULSE_AMPLITUDE * taps).astype(numpy.float32)
    )
    assert numpy.all(numpy.abs(reference.expected[1, taps.size : reference.seeded_start]) < 1e-12)
    assert numpy.any(reference.expected[1, reference.seeded_start :] != 0)


def test_the_combined_fixture_runs_left_to_left_and_left_to_right_on_stereo_input():
    reference = read_reference(COMMITTED / "combined")
    original = read_reference(COMMITTED)
    cross = read_reference(COMMITTED / "left_to_right")

    numpy.testing.assert_array_equal(reference.input, original.input)
    numpy.testing.assert_array_equal(
        reference.filters["left_to_left"], original.filters["left_to_left"]
    )
    numpy.testing.assert_array_equal(
        reference.filters["left_to_right"], cross.filters["left_to_right"]
    )
    for name in ("right_to_right", "right_to_left"):
        assert not numpy.any(reference.filters[name]), name
    assert numpy.any(reference.input[1] != 0), "the right input is not silent, so a leak would show"
    for channel, name in ((0, "left_to_left"), (1, "left_to_right")):
        taps = reference.filters[name]
        numpy.testing.assert_array_equal(
            reference.expected[channel, : taps.size],
            (IMPULSE_AMPLITUDE * taps).astype(numpy.float32),
        )
    numpy.testing.assert_allclose(reference.expected[0], original.expected[0], **LAST_FLOAT32_BIT)
    numpy.testing.assert_allclose(reference.expected[1], cross.expected[1], **LAST_FLOAT32_BIT)


@pytest.mark.parametrize("fixture", FIXTURES)
def test_every_fixture_is_apply_linear_and_would_pass_the_pre_check(fixture):
    folder = COMMITTED / FIXTURES[fixture].folder
    reference = read_reference(folder)
    filters = LinearFilters(**reference.filters, lookahead=reference.lookahead)
    metadata = json.loads((folder / "metadata.json").read_text())

    numpy.testing.assert_allclose(
        apply_linear(reference.input, filters).astype(numpy.float32),
        reference.expected,
        **LAST_FLOAT32_BIT,
    )
    assert metadata["fixture"] == fixture
    assert metadata["tolerance"] == TOLERANCE
    assert {name for name, path in metadata["paths"].items() if path["active"]} == {
        name for name, taps in reference.filters.items() if numpy.any(taps)
    }
    for signal in (reference.input, reference.expected):
        verdict = precheck(signal.T, reference.sample_rate)
        assert verdict.plays, str(verdict)
