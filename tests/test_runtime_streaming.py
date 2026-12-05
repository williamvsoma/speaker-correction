"""The streaming reference the Rust corrector is tested against block by block
(ADR 0002): the Python system's whole-file output, under
runtime/reference/streaming/. Nothing here plays: the pre-check is run on the
files only to show they would pass it."""

from pathlib import Path

import numpy
import pytest

from speaker_correction.cli import main
from speaker_correction.precheck import precheck
from speaker_correction.runtime_streaming import (
    BLOCK_SIZES,
    BOUNDARIES,
    COMMITTED,
    EXPECTED,
    FILES,
    FRAMES,
    IMPULSE_AMPLITUDE,
    IMPULSES,
    LOOKAHEAD,
    read_streaming_reference,
    write_streaming_reference,
)
from speaker_correction.simulation import PATHS, LinearFilters, apply_linear

ROOT = Path(__file__).resolve().parents[1]
LAST_FLOAT32_BIT = {"rtol": 2**-23, "atol": 1e-12}
SPEAKERS = ("left", "right")


@pytest.fixture(scope="module")
def committed():
    return read_streaming_reference(COMMITTED)


def filters_of(reference, alignment=None) -> LinearFilters:
    return LinearFilters(
        **{name: reference.filters[name].astype(numpy.float64) for name in PATHS},
        lookahead=reference.metadata["lookahead"],
        alignment=reference.alignment if alignment is None else alignment,
    )


def test_the_committed_reference_is_what_the_generator_writes(tmp_path, committed):
    write_streaming_reference(tmp_path)

    assert COMMITTED == ROOT / "runtime" / "reference" / "streaming"
    stale = "is stale: regenerate it with `uv run speaker-correction runtime-reference`"
    for name in FILES:
        if name == EXPECTED:
            continue
        assert (COMMITTED / name).read_bytes() == (tmp_path / name).read_bytes(), (
            f"runtime/reference/streaming/{name} {stale}"
        )
    numpy.testing.assert_allclose(
        committed.expected,
        read_streaming_reference(tmp_path).expected,
        **LAST_FLOAT32_BIT,
        err_msg=f"streaming/{EXPECTED} {stale}",
    )
    assert sorted(path.name for path in COMMITTED.iterdir()) == sorted([*FILES, "README.md"])


def test_the_command_writes_the_streaming_reference(tmp_path, capsys):
    assert main(["runtime-reference", "--output-dir", str(tmp_path)]) == 0

    streaming = tmp_path / "streaming"
    assert sorted(path.name for path in streaming.iterdir()) == sorted(FILES)
    assert str(streaming) in capsys.readouterr().out


def test_all_four_paths_are_active_and_end_at_unequal_offsets(committed):
    paths = committed.metadata["paths"]

    for name in PATHS:
        taps = committed.filters[name]
        assert taps.size == paths[name]["taps"]
        assert paths[name]["offsets"] == [-LOOKAHEAD, taps.size - 1 - LOOKAHEAD]
        assert numpy.count_nonzero(taps) == taps.size
    assert len({committed.filters[name].size for name in PATHS}) == 4
    assert committed.metadata["lookback"] == max(paths[name]["offsets"][1] for name in PATHS)


def test_the_speakers_are_delayed_unequally_by_the_fits_alignment(committed):
    metadata = committed.metadata
    arrivals = metadata["arrival_times"]

    assert metadata["alignment"] == [max(arrivals) - arrival for arrival in arrivals]
    assert metadata["alignment"][0] != metadata["alignment"][1]
    assert max(metadata["alignment"]) <= LOOKAHEAD
    assert metadata["delays"] == [LOOKAHEAD + delay for delay in metadata["alignment"]]
    assert metadata["latency"] == metadata["tail"] == max(metadata["delays"])


def test_impulses_sit_on_both_sides_of_boundaries_every_block_size_shares(committed):
    for boundary in BOUNDARIES:
        assert all(boundary % size == 0 for size in BLOCK_SIZES)
        frames = {frame for _, frame in IMPULSES}
        assert {boundary - 1, boundary} <= frames
    channels_before = [channel for channel, frame in IMPULSES if frame + 1 in BOUNDARIES]
    channels_after = [channel for channel, frame in IMPULSES if frame in BOUNDARIES]
    assert sorted(channels_before) == sorted(channels_after) == ["left", "right"]
    for channel, frame in IMPULSES:
        assert committed.input[SPEAKERS.index(channel), frame] == IMPULSE_AMPLITUDE


def test_the_input_starts_with_signal_and_ends_inside_a_block_for_every_size(committed):
    assert committed.input.shape == (2, FRAMES)
    assert numpy.all(committed.input[:, 0] != 0)
    assert numpy.all(committed.input[:, -1] != 0)
    for size in BLOCK_SIZES:
        assert FRAMES % size != 0, size
    partition = committed.metadata["partition"]
    assert len(set(partition)) > 1
    # The changing partition's last block is cut short by the input's end too.
    cuts, end = [], 0
    while end < FRAMES:
        end += partition[len(cuts) % len(partition)]
        cuts.append(end)
    assert cuts[-1] > FRAMES


def test_the_expected_output_is_the_whole_file_output_of_the_input_and_its_tail(committed):
    tail = committed.metadata["tail"]
    padded = numpy.concatenate([committed.input, numpy.zeros((2, tail), numpy.float32)], axis=1)

    computed = apply_linear(padded, filters_of(committed))

    assert committed.expected.shape == (2, FRAMES + tail) == (2, committed.metadata["emitted"])
    numpy.testing.assert_allclose(
        computed.astype(numpy.float32), committed.expected, **LAST_FLOAT32_BIT
    )
    # Up to the input's end it is apply_linear of the input alone: the tail adds frames only.
    numpy.testing.assert_allclose(
        apply_linear(committed.input, filters_of(committed)).astype(numpy.float32),
        committed.expected[:, :FRAMES],
        **LAST_FLOAT32_BIT,
    )


def test_each_speakers_valid_span_answers_to_every_moment_of_the_input_once(committed):
    metadata = committed.metadata
    emitted = metadata["emitted"]

    for speaker, delay in enumerate(metadata["delays"]):
        assert metadata["valid"][speaker] == [delay, FRAMES + delay]
        moments = numpy.arange(delay, FRAMES + delay) - delay
        numpy.testing.assert_array_equal(moments, numpy.arange(FRAMES))
        assert FRAMES + delay <= emitted
    assert metadata["startup"] == metadata["alignment"]
    assert metadata["rust_output_origin"] == 0


def test_the_startup_is_silent_and_the_end_is_the_last_moments_answer(committed):
    alignment = committed.alignment
    unaligned = filters_of(committed, alignment=(0, 0))
    tail = committed.metadata["tail"]
    padded = numpy.concatenate([committed.input, numpy.zeros((2, tail), numpy.float32)], axis=1)
    drives = apply_linear(padded, unaligned)

    for speaker, delay in enumerate(alignment):
        expected = committed.expected[speaker]
        assert not expected[:delay].any(), "the startup is silent"
        assert expected[delay] != 0
        numpy.testing.assert_allclose(
            expected[delay : FRAMES + tail],
            drives[speaker, : FRAMES + tail - delay],
            **LAST_FLOAT32_BIT,
        )


def test_impulses_either_side_of_a_boundary_reach_both_speakers_in_turn(committed):
    alignment = committed.alignment
    half = IMPULSE_AMPLITUDE
    taps = committed.filters
    channel_at = {frame: channel for channel, frame in IMPULSES}

    for boundary in BOUNDARIES:
        before, after = channel_at[boundary - 1], channel_at[boundary]
        assert before != after
        for speaker, name in enumerate(SPEAKERS):
            path_of = {channel: taps[f"{channel}_to_{name}"] for channel in SPEAKERS}
            start = boundary - 1 + alignment[speaker]
            # The frame before the boundary holds only the first impulse's first tap.
            assert committed.expected[speaker, start] == half * path_of[before][0]
            # The next holds the first impulse's second tap and the second's first.
            numpy.testing.assert_allclose(
                committed.expected[speaker, start + 1],
                half * (path_of[before][1] + path_of[after][0]),
                **LAST_FLOAT32_BIT,
            )


def test_the_input_and_expected_output_would_pass_the_pre_check(committed):
    for signal in (committed.input, committed.expected):
        verdict = precheck(signal.T, committed.metadata["sample_rate"])
        assert verdict.plays, str(verdict)


def test_a_reference_that_would_fail_the_pre_check_writes_nothing(tmp_path, monkeypatch):
    import speaker_correction.runtime_streaming as runtime_streaming

    monkeypatch.setattr(runtime_streaming, "IMPULSE_AMPLITUDE", 2.0)

    with pytest.raises(ValueError, match="pre-check"):
        runtime_streaming.write_streaming_reference(tmp_path)
    assert not any(tmp_path.iterdir())
