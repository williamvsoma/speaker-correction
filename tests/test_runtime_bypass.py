"""The bypass reference the Rust corrector's on and off control is tested
against (ADR 0002, R-15): under runtime/reference/bypass/. Nothing here plays:
the pre-check is run on the files only to show they would pass it."""

from pathlib import Path

import numpy
import pytest

from speaker_correction import runtime_bypass
from speaker_correction.cli import main
from speaker_correction.precheck import precheck
from speaker_correction.runtime_bypass import (
    COMMITTED,
    EXPECTED,
    FILES,
    FRAMES,
    SWITCHES,
    VOLUME_DB,
    bypass_filters,
    generate_source,
    read_bypass_reference,
    write_bypass_reference,
)
from speaker_correction.runtime_streaming import COMMITTED as STREAMING
from speaker_correction.runtime_streaming import LOOKAHEAD, read_streaming_reference
from speaker_correction.simulation import PATHS, SAMPLE_RATE, LinearFilters, apply_linear

ROOT = Path(__file__).resolve().parents[1]
LAST_FLOAT32_BIT = {"rtol": 2**-23, "atol": 1e-12}


@pytest.fixture(scope="module")
def committed():
    return read_bypass_reference(COMMITTED)


def padded(reference) -> numpy.ndarray:
    tail = reference.metadata["tail"]
    return numpy.concatenate([reference.input, numpy.zeros((2, tail), numpy.float32)], axis=1)


def test_the_committed_reference_is_what_the_generator_writes(tmp_path, committed):
    write_bypass_reference(tmp_path)

    assert COMMITTED == ROOT / "runtime" / "reference" / "bypass"
    stale = "is stale: regenerate it with `uv run speaker-correction runtime-reference`"
    fresh = read_bypass_reference(tmp_path)
    for name in FILES:
        if name in (EXPECTED, "switched.f32"):
            continue
        assert (COMMITTED / name).read_bytes() == (tmp_path / name).read_bytes(), (
            f"runtime/reference/bypass/{name} {stale}"
        )
    for name in ("expected", "switched"):
        numpy.testing.assert_allclose(
            getattr(committed, name), getattr(fresh, name), **LAST_FLOAT32_BIT, err_msg=stale
        )
    assert sorted(path.name for path in COMMITTED.iterdir()) == sorted([*FILES, "README.md"])


def test_the_command_writes_the_bypass_reference(tmp_path, capsys):
    assert main(["runtime-reference", "--output-dir", str(tmp_path)]) == 0

    bypass = tmp_path / "bypass"
    assert sorted(path.name for path in bypass.iterdir()) == sorted(FILES)
    assert str(bypass) in capsys.readouterr().out


def test_the_input_is_the_source_after_the_volume(committed):
    gain = 10 ** (VOLUME_DB / 20)

    assert committed.metadata["volume_db"] == VOLUME_DB
    assert committed.input.shape == (2, FRAMES)
    numpy.testing.assert_array_equal(
        committed.input, (generate_source() * gain).astype(numpy.float32)
    )
    assert numpy.all(committed.input != 0)


def test_the_paths_and_alignment_are_the_streaming_references(committed):
    streaming = read_streaming_reference(STREAMING)

    for name in PATHS:
        numpy.testing.assert_array_equal(committed.filters[name], streaming.filters[name])
    assert committed.alignment == streaming.alignment
    assert committed.alignment[0] != committed.alignment[1]
    assert committed.metadata["delays"] == streaming.metadata["delays"]
    assert committed.metadata["latency"] == committed.metadata["tail"] == 10


def test_bypass_is_the_plain_volume_adjusted_input_at_the_corresponding_output_frames(
    committed,
):
    delay = committed.metadata["bypass_delay"]
    emitted = committed.metadata["emitted"]

    assert delay == LOOKAHEAD
    assert committed.bypass.shape == (2, emitted)
    # Drive frame n of each speaker is input frame n - lookahead of its own
    # channel, bit for bit; silence before it, and the tail's silence after.
    numpy.testing.assert_array_equal(committed.bypass[:, :delay], 0)
    numpy.testing.assert_array_equal(committed.bypass[:, delay : delay + FRAMES], committed.input)
    numpy.testing.assert_array_equal(committed.bypass[:, delay + FRAMES :], 0)
    for n in (delay, 959, 960, 1919, 1920, emitted - 1):
        for speaker in (0, 1):
            source_frame = n - delay
            wanted = committed.input[speaker, source_frame] if source_frame < FRAMES else 0
            assert committed.bypass[speaker, n] == wanted


def test_bypass_is_the_python_systems_no_stereo_correction(committed):
    python = apply_linear(padded(committed).astype(numpy.float64), bypass_filters())

    numpy.testing.assert_allclose(committed.bypass, python, rtol=0, atol=1e-12)
    assert bypass_filters().alignment == (0, 0)


def test_expected_is_the_corrected_whole_file_output(committed):
    filters = LinearFilters(
        **{name: committed.filters[name].astype(numpy.float64) for name in PATHS},
        lookahead=LOOKAHEAD,
        alignment=committed.alignment,
    )
    python = apply_linear(padded(committed).astype(numpy.float64), filters).astype(numpy.float32)

    numpy.testing.assert_allclose(committed.expected, python, **LAST_FLOAT32_BIT)
    assert not numpy.allclose(committed.expected, committed.bypass, atol=1e-3)


def test_switched_is_corrected_then_bypass_then_corrected_at_the_switch_frames(committed):
    off, on = SWITCHES
    metadata = committed.metadata

    assert metadata["switches"] == [{"frame": off, "to": "off"}, {"frame": on, "to": "on"}]
    assert metadata["block_sizes"] == [64, 192, 480]
    for size in metadata["block_sizes"]:
        assert off % size == 0 and on % size == 0
    numpy.testing.assert_array_equal(committed.switched[:, :off], committed.expected[:, :off])
    numpy.testing.assert_array_equal(committed.switched[:, off:on], committed.bypass[:, off:on])
    numpy.testing.assert_array_equal(committed.switched[:, on:], committed.expected[:, on:])
    # The frames either side of each switch are from the two different outputs.
    for frame in (off, on):
        assert not numpy.array_equal(committed.switched[:, frame - 1], committed.switched[:, frame])


def test_the_switch_skips_and_repeats_each_speakers_alignment_in_moments(committed):
    metadata = committed.metadata
    alignment = list(committed.alignment)

    assert metadata["skipped_at_off"] == metadata["repeated_at_on"] == alignment
    off = SWITCHES[0]
    for speaker, delay in enumerate(metadata["delays"]):
        last_corrected_moment = off - 1 - delay
        first_bypass_moment = off - LOOKAHEAD
        assert first_bypass_moment - last_corrected_moment - 1 == alignment[speaker]


def test_every_file_that_could_play_passes_the_precheck(committed):
    for samples in (committed.input, committed.expected, committed.bypass, committed.switched):
        assert precheck(samples.T, SAMPLE_RATE).plays


def test_nothing_is_written_when_an_output_fails_the_precheck(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime_bypass, "VOLUME_DB", 14.0)

    with pytest.raises(ValueError, match="fails the pre-check"):
        write_bypass_reference(tmp_path / "bypass")
    assert not (tmp_path / "bypass").exists()
