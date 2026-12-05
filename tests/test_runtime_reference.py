"""The reference files the Rust corrector is tested against (ADR 0002), under
runtime/reference/linear/: fixed generated stereo inputs, their four-path filter
fixtures and the Python system's output for them. One fixture per supported
path (left_to_left, right_to_left), each fed only from that path's input
channel, and a combined fixture with every supported path active at once.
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
    FIXTURES,
    IMPULSE_AMPLITUDE,
    TOLERANCE,
    fixture_folder,
    read_reference,
    write_reference,
)
from speaker_correction.simulation import PATHS, LinearFilters, apply_linear

ROOT = Path(__file__).resolve().parents[1]
FIXTURE_NAMES = [fixture.name for fixture in FIXTURES]

# The FFT's rounding may differ by machine in the last float64 bits, which can
# tip a float32 rounding: the expected output may differ by that, no more.
LAST_FLOAT32_BIT = {"rtol": 2**-23, "atol": 1e-12}


def test_the_committed_reference_is_what_the_generator_writes(tmp_path):
    write_reference(tmp_path)

    assert COMMITTED == ROOT / "runtime" / "reference" / "linear"
    stale = "is stale: regenerate it with `uv run speaker-correction runtime-reference`"
    for fixture in FIXTURE_NAMES:
        committed_folder = fixture_folder(COMMITTED, fixture)
        fresh_folder = fixture_folder(tmp_path, fixture)
        for name in FILES:
            if name == EXPECTED:
                continue
            assert (committed_folder / name).read_bytes() == (fresh_folder / name).read_bytes(), (
                f"{committed_folder.relative_to(ROOT)}/{name} {stale}"
            )
        numpy.testing.assert_allclose(
            read_reference(committed_folder).expected,
            read_reference(fresh_folder).expected,
            **LAST_FLOAT32_BIT,
            err_msg=f"{committed_folder.relative_to(ROOT)}/{EXPECTED} {stale}",
        )
    subfolders = [fixture.folder for fixture in FIXTURES if fixture.folder]
    assert sorted(path.name for path in COMMITTED.iterdir()) == sorted(
        [*FILES, "README.md", *subfolders]
    )
    for subfolder in subfolders:
        assert sorted(path.name for path in (COMMITTED / subfolder).iterdir()) == sorted(FILES)


def test_the_command_writes_the_reference(tmp_path, capsys):
    assert main(["runtime-reference", "--output-dir", str(tmp_path)]) == 0

    subfolders = [fixture.folder for fixture in FIXTURES if fixture.folder]
    assert sorted(path.name for path in tmp_path.iterdir()) == sorted([*FILES, *subfolders])
    assert str(tmp_path) in capsys.readouterr().out


@pytest.mark.parametrize("fixture", FIXTURE_NAMES)
def test_every_fixture_is_apply_linear_of_its_files_and_would_pass_the_pre_check(fixture):
    folder = fixture_folder(COMMITTED, fixture)
    reference = read_reference(folder)
    metadata = json.loads((folder / "metadata.json").read_text())
    filters = LinearFilters(**reference.filters, lookahead=reference.lookahead)

    assert metadata["fixture"] == fixture
    assert set(reference.filters) == set(PATHS)
    assert [name for name in PATHS if metadata["paths"][name]["active"]] == [
        name for name in PATHS if numpy.any(reference.filters[name])
    ]
    assert reference.input.dtype == reference.expected.dtype == numpy.float32
    assert reference.input.shape == reference.expected.shape == (2, reference.frames)
    numpy.testing.assert_allclose(
        apply_linear(reference.input, filters).astype(numpy.float32),
        reference.expected,
        **LAST_FLOAT32_BIT,
    )
    for signal in (reference.input, reference.expected):
        verdict = precheck(signal.T, reference.sample_rate)
        assert verdict.plays, str(verdict)


def test_only_left_to_left_is_active():
    reference = read_reference(COMMITTED)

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


def test_the_right_to_left_fixture_feeds_the_right_input_to_the_left_speaker_only():
    reference = read_reference(fixture_folder(COMMITTED, "right_to_left"))
    taps = reference.filters["right_to_left"]

    assert not numpy.any(reference.input[0]), "right-only input: the left input is silent"
    assert reference.input[1, 0] == IMPULSE_AMPLITUDE
    assert reference.seeded_start > taps.size
    assert not numpy.any(reference.input[1, 1 : reference.seeded_start])
    assert numpy.any(reference.input[1, reference.seeded_start :] != 0)
    for name in ("left_to_left", "right_to_right", "left_to_right"):
        assert not numpy.any(reference.filters[name]), name
    assert len(set(taps.tolist())) == taps.size, "distinct taps, so order shows"
    left_to_left = read_reference(COMMITTED).filters["left_to_left"]
    assert taps.size == left_to_left.size and numpy.all(taps != left_to_left), (
        "distinguishable from left_to_left, so a swapped path would show"
    )

    # The response arrives on the destination channel, the left speaker...
    numpy.testing.assert_array_equal(
        reference.expected[0, : taps.size], (IMPULSE_AMPLITUDE * taps).astype(numpy.float32)
    )
    assert numpy.all(numpy.abs(reference.expected[0, taps.size : reference.seeded_start]) < 1e-12)
    assert numpy.any(reference.expected[0, reference.seeded_start :] != 0)
    # ...and nothing reaches the right one.
    assert not numpy.any(reference.expected[1]), "the right output is silent"


def test_the_combined_fixture_sums_every_supported_path_into_the_left_speaker():
    combined = read_reference(fixture_folder(COMMITTED, "combined"))
    alone = {
        name: read_reference(fixture_folder(COMMITTED, name)).filters[name]
        for name in ("left_to_left", "right_to_left")
    }

    assert numpy.all(combined.input != 0), "both inputs carry noise throughout"
    for name in PATHS:
        if name in alone:
            numpy.testing.assert_array_equal(combined.filters[name], alone[name], err_msg=name)
        else:
            assert not numpy.any(combined.filters[name]), name

    def through(name):
        only = {path: numpy.zeros_like(taps) for path, taps in combined.filters.items()}
        only[name] = combined.filters[name]
        return apply_linear(combined.input, LinearFilters(**only, lookahead=combined.lookahead))

    left_to_left, right_to_left = through("left_to_left"), through("right_to_left")
    numpy.testing.assert_allclose(
        combined.expected[0],
        (left_to_left[0] + right_to_left[0]).astype(numpy.float32),
        **LAST_FLOAT32_BIT,
    )
    for part in (left_to_left[0], right_to_left[0]):
        assert numpy.sqrt(numpy.mean(part**2)) > 0.05, "each path contributes audibly"
    assert not numpy.any(combined.expected[1]), "the right output is silent"


def test_the_metadata_states_representation_order_alignment_and_tolerance():
    for fixture in FIXTURE_NAMES:
        metadata = json.loads((fixture_folder(COMMITTED, fixture) / "metadata.json").read_text())

        assert metadata["sample_format"] == "float32 little-endian"
        assert metadata["layout"] == "interleaved frames"
        assert metadata["channels"] == ["left", "right"]
        assert metadata["alignment"] == [0, 0]
        assert metadata["tolerance"] == TOLERANCE == 1e-6
        assert metadata["regenerate"] == "uv run speaker-correction runtime-reference"
        assert metadata["paths"]["right_to_left"]["file"] == "right_to_left.f32"


def test_a_reference_that_would_fail_the_pre_check_is_not_written(tmp_path, monkeypatch):
    import speaker_correction.runtime_reference as runtime_reference

    monkeypatch.setattr(runtime_reference, "IMPULSE_AMPLITUDE", 2.0)

    with pytest.raises(ValueError, match="pre-check"):
        runtime_reference.write_reference(tmp_path)
    assert not any(tmp_path.iterdir())
