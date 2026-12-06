"""The reference files the Rust corrector is tested against (ADR 0002): fixed
generated stereo inputs, their four-path filter fixtures and the Python
system's output for them, under runtime/reference/linear/<fixture>/. The
left_to_left, right_to_right, left_to_right and right_to_left fixtures each
have one active path and an input that shows it; the combined fixture has every
path active at once. Nothing here plays: the pre-check is run on the files
only to show they would pass it."""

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

LEFT, RIGHT = 0, 1
SINGLE_PATH = {
    "left_to_left": (LEFT, LEFT),
    "right_to_right": (RIGHT, RIGHT),
    "left_to_right": (LEFT, RIGHT),
    "right_to_left": (RIGHT, LEFT),
}
"""The one-path fixtures and the channels each path reads and drives."""


def test_the_fixtures_are_each_path_and_their_combination():
    assert FIXTURES == (
        "left_to_left",
        "right_to_right",
        "left_to_right",
        "right_to_left",
        "combined",
    )


def test_the_committed_reference_is_what_the_generator_writes(tmp_path):
    write_reference(tmp_path)

    assert COMMITTED == ROOT / "runtime" / "reference" / "linear"
    stale = "is stale: regenerate it with `uv run speaker-correction runtime-reference`"
    for fixture in FIXTURES:
        for name in FILES:
            if name == EXPECTED:
                continue
            assert (COMMITTED / fixture / name).read_bytes() == (
                tmp_path / fixture / name
            ).read_bytes(), f"runtime/reference/linear/{fixture}/{name} {stale}"
        committed = read_reference(COMMITTED, fixture).expected
        fresh = read_reference(tmp_path, fixture).expected
        numpy.testing.assert_allclose(
            committed, fresh, **LAST_FLOAT32_BIT, err_msg=f"{fixture}/{EXPECTED} {stale}"
        )
        assert sorted(path.name for path in (COMMITTED / fixture).iterdir()) == sorted(FILES)
    assert sorted(path.name for path in COMMITTED.iterdir()) == sorted([*FIXTURES, "README.md"])


def test_the_command_writes_the_reference(tmp_path, capsys):
    assert main(["runtime-reference", "--output-dir", str(tmp_path)]) == 0

    folders = sorted(path.name for path in tmp_path.iterdir())
    assert folders == [
        "bypass",
        "export-linear",
        "linear",
        "output-check",
        "precheck",
        "recent-power",
        "speaker-gain",
        "streaming",
        "timing",
    ]
    linear = tmp_path / "linear"
    assert sorted(path.name for path in linear.iterdir()) == sorted(FIXTURES)
    for fixture in FIXTURES:
        assert sorted(path.name for path in (linear / fixture).iterdir()) == sorted(FILES)
    assert str(linear) in capsys.readouterr().out


@pytest.mark.parametrize("fixture", FIXTURES)
def test_the_expected_output_is_apply_linear_of_the_stored_input_and_filters(fixture):
    reference = read_reference(COMMITTED, fixture)
    filters = LinearFilters(**reference.filters, lookahead=reference.lookahead)

    computed = apply_linear(reference.input, filters)

    assert reference.input.dtype == reference.expected.dtype == numpy.float32
    assert reference.input.shape == reference.expected.shape == (2, reference.frames)
    numpy.testing.assert_allclose(
        computed.astype(numpy.float32), reference.expected, **LAST_FLOAT32_BIT
    )


@pytest.mark.parametrize("fixture", FIXTURES)
def test_the_metadata_names_the_active_paths(fixture):
    reference = read_reference(COMMITTED, fixture)
    metadata = json.loads((COMMITTED / fixture / "metadata.json").read_text())

    assert metadata["fixture"] == fixture
    assert set(reference.filters) == set(PATHS)
    for name in PATHS:
        active = metadata["paths"][name]["active"]
        assert active == bool(numpy.any(reference.filters[name])), name
        assert active == (name in reference.active), name


@pytest.mark.parametrize("fixture", SINGLE_PATH)
def test_a_single_path_fixture_has_only_its_path_active(fixture):
    reference = read_reference(COMMITTED, fixture)

    assert reference.active == (fixture,)
    for name in PATHS:
        assert bool(numpy.any(reference.filters[name])) == (name == fixture), name


@pytest.mark.parametrize("fixture", SINGLE_PATH)
def test_the_impulse_gives_back_every_tap_in_order_and_scale_on_its_speakers_output(fixture):
    source, speaker = SINGLE_PATH[fixture]
    reference = read_reference(COMMITTED, fixture)
    taps = reference.filters[fixture]

    assert reference.impulse_channel == source
    assert reference.input[source, 0] == IMPULSE_AMPLITUDE
    assert not numpy.any(reference.input[source, 1 : reference.seeded_start])
    assert reference.seeded_start > taps.size
    assert len(set(taps.tolist())) == taps.size, "distinct taps, so order shows"
    numpy.testing.assert_array_equal(
        reference.expected[speaker, : taps.size],
        (IMPULSE_AMPLITUDE * taps).astype(numpy.float32),
    )
    assert numpy.all(
        numpy.abs(reference.expected[speaker, taps.size : reference.seeded_start]) < 1e-12
    )
    assert numpy.any(reference.input[source, reference.seeded_start :] != 0)


def test_the_left_to_left_fixture_leaves_the_right_output_silent_under_a_live_right_input():
    reference = read_reference(COMMITTED, "left_to_left")

    assert not numpy.any(reference.expected[RIGHT]), "the right output is silent"
    assert numpy.any(reference.input[RIGHT] != 0), "the right input is not, so a leak would show"


def test_the_right_to_right_fixture_has_right_only_input_and_output():
    reference = read_reference(COMMITTED, "right_to_right")

    assert not numpy.any(reference.input[LEFT]), "right-only input"
    assert not numpy.any(reference.expected[LEFT]), "nothing reaches the left output"
    assert numpy.any(reference.expected[RIGHT] != 0)


def test_the_right_to_right_filter_is_distinguishable_from_the_left_to_left_one():
    left = read_reference(COMMITTED, "left_to_left").filters["left_to_left"]
    right = read_reference(COMMITTED, "right_to_right").filters["right_to_right"]

    assert left.size == right.size
    assert not numpy.any(left == right), "no tap in common"
    assert not numpy.allclose(right, left[::-1]), "not the left filter reversed"
    assert numpy.argmax(numpy.abs(right)) == numpy.argmax(numpy.abs(left)) == 8
    assert numpy.sign(right[8]) != numpy.sign(left[8]), "opposite polarity at the peak"


def test_the_left_to_right_fixture_has_left_only_input_and_right_only_output():
    reference = read_reference(COMMITTED, "left_to_right")
    left = read_reference(COMMITTED, "left_to_left")

    assert not numpy.any(reference.input[RIGHT]), "left-only input"
    numpy.testing.assert_array_equal(reference.input[LEFT], left.input[LEFT])
    assert not numpy.any(reference.expected[LEFT]), "nothing reaches the left output"
    assert numpy.any(reference.expected[RIGHT, reference.seeded_start :] != 0)


def test_the_left_to_right_filter_is_distinguishable_from_the_direct_ones():
    cross = read_reference(COMMITTED, "left_to_right").filters["left_to_right"]
    left = read_reference(COMMITTED, "left_to_left").filters["left_to_left"]
    right = read_reference(COMMITTED, "right_to_right").filters["right_to_right"]

    assert cross.size == left.size == right.size
    assert not set(cross.tolist()) & set(left.tolist()), "no tap shared with left_to_left"
    for direct in (left, right):
        assert not numpy.any(cross == direct), "no tap in the same place"
        assert numpy.argmax(numpy.abs(cross)) != numpy.argmax(numpy.abs(direct))
    assert numpy.sign(cross[numpy.argmax(numpy.abs(cross))]) == -1


def test_the_right_to_left_fixture_has_right_only_input_and_left_only_output():
    reference = read_reference(COMMITTED, "right_to_left")
    right = read_reference(COMMITTED, "right_to_right")

    assert not numpy.any(reference.input[LEFT]), "right-only input"
    numpy.testing.assert_array_equal(reference.input[RIGHT], right.input[RIGHT])
    assert not numpy.any(reference.expected[RIGHT]), "nothing reaches the right output"
    assert numpy.any(reference.expected[LEFT, reference.seeded_start :] != 0)


def test_the_right_to_left_filter_is_distinguishable_from_every_other_path():
    cross = read_reference(COMMITTED, "right_to_left").filters["right_to_left"]
    others = {
        name: read_reference(COMMITTED, name).filters[name]
        for name in ("left_to_left", "right_to_right", "left_to_right")
    }

    for name, other in others.items():
        assert cross.size == other.size, name
        assert not set(cross.tolist()) & set(other.tolist()), f"no tap shared with {name}"
        assert not numpy.allclose(cross, other[::-1]), f"not {name} reversed"
        assert numpy.argmax(numpy.abs(cross)) != numpy.argmax(numpy.abs(other)), name
    assert numpy.sign(cross[numpy.argmax(numpy.abs(cross))]) == 1


def test_the_combined_fixture_is_every_single_path_fixture_at_once():
    combined = read_reference(COMMITTED, "combined")
    left = read_reference(COMMITTED, "left_to_left")
    right = read_reference(COMMITTED, "right_to_right")
    cross = read_reference(COMMITTED, "left_to_right")
    back = read_reference(COMMITTED, "right_to_left")

    assert combined.active == ("left_to_left", "right_to_right", "left_to_right", "right_to_left")
    for name, single in (
        ("left_to_left", left),
        ("right_to_right", right),
        ("left_to_right", cross),
        ("right_to_left", back),
    ):
        numpy.testing.assert_array_equal(combined.filters[name], single.filters[name], name)
    numpy.testing.assert_array_equal(combined.input[LEFT], left.input[LEFT])
    numpy.testing.assert_array_equal(combined.input[RIGHT], right.input[RIGHT])
    numpy.testing.assert_allclose(
        combined.expected[LEFT],
        left.expected[LEFT] + back.expected[LEFT],
        rtol=0,
        atol=TOLERANCE,
    )
    left_taps = combined.filters["left_to_left"] + combined.filters["right_to_left"]
    numpy.testing.assert_allclose(
        combined.expected[LEFT, : left_taps.size],
        IMPULSE_AMPLITUDE * left_taps,
        rtol=0,
        atol=TOLERANCE,
        err_msg="both impulses' taps add on the left",
    )
    numpy.testing.assert_allclose(
        combined.expected[RIGHT],
        right.expected[RIGHT] + cross.expected[RIGHT],
        rtol=0,
        atol=TOLERANCE,
    )
    taps = combined.filters["right_to_right"] + combined.filters["left_to_right"]
    numpy.testing.assert_allclose(
        combined.expected[RIGHT, : taps.size],
        IMPULSE_AMPLITUDE * taps,
        rtol=0,
        atol=TOLERANCE,
        err_msg="both impulses' taps add on the right",
    )


def test_the_metadata_states_representation_order_alignment_and_tolerance():
    for fixture in FIXTURES:
        metadata = json.loads((COMMITTED / fixture / "metadata.json").read_text())

        assert metadata["sample_format"] == "float32 little-endian"
        assert metadata["layout"] == "interleaved frames"
        assert metadata["channels"] == ["left", "right"]
        assert metadata["alignment"] == [0, 0]
        assert metadata["tolerance"] == TOLERANCE == 1e-6
        assert metadata["regenerate"] == "uv run speaker-correction runtime-reference"
        assert metadata["paths"]["right_to_right"]["file"] == "right_to_right.f32"


@pytest.mark.parametrize("fixture", FIXTURES)
def test_the_input_and_expected_output_would_pass_the_pre_check(fixture):
    reference = read_reference(COMMITTED, fixture)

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
