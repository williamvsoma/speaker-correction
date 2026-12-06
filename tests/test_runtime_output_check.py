"""The output check's nonfinite branch (P-22) and its reference for the Rust
corrector, runtime/reference/output-check/nonfinite/: a block with NaN or
infinity goes out uncorrected, and the residual memory and power history
start again from rest. Generated signals and a stand-in residual only: no
audio device, no fitted network. Nothing here plays: the pre-check is run on
the files only to show they would pass it."""

import math
from pathlib import Path

import numpy
import pytest
import torch

from speaker_correction.cli import main
from speaker_correction.joint_training import apply_corrector, running_power
from speaker_correction.precheck import precheck
from speaker_correction.runtime_output_check import (
    BLOCK,
    COMMITTED,
    FILES,
    GAINS,
    INPUT,
    SCENARIOS,
    TRIGGER,
    TRIGGER_MARGIN,
    UNCORRECTED,
    check_block,
    checked_stream,
    corrector,
    read_output_check_reference,
    stand_in_correction,
    trigger_distance,
    write_output_check_reference,
)
from speaker_correction.runtime_recent_power import COEFFICIENT, TIME_CONSTANT_S
from speaker_correction.runtime_reference import TOLERANCE
from speaker_correction.runtime_speaker_gain import padded
from speaker_correction.simulation import PATHS, SAMPLE_RATE, LinearFilters, apply_linear

ROOT = Path(__file__).resolve().parents[1]
LAST_FLOAT32_BIT = {"rtol": 2**-23, "atol": 1e-12}
STALE = "is stale: regenerate it with `uv run speaker-correction runtime-reference`"


@pytest.fixture(scope="module")
def committed():
    return read_output_check_reference(COMMITTED)


@pytest.fixture(scope="module")
def filters(committed) -> dict[str, numpy.ndarray]:
    return {name: committed.filters[name].astype(numpy.float64) for name in PATHS}


@pytest.fixture(scope="module")
def linear(committed, filters) -> numpy.ndarray:
    """Each speaker's linear drive v for the input and tail, float64."""
    return apply_linear(
        padded(committed.input, committed.metadata["tail"]),
        LinearFilters(
            **filters,
            lookahead=committed.metadata["lookahead"],
            alignment=committed.alignment,
        ),
    )


def from_rest(built):
    """The corrector's correction of a stretch of linear drive from rest."""

    def correction(drives):
        with torch.no_grad():
            return built.correction(torch.from_numpy(numpy.ascontiguousarray(drives))).numpy()

    return correction


def blocks(frames: int, block: int = BLOCK):
    return [slice(start, min(start + block, frames)) for start in range(0, frames, block)]


def test_the_committed_reference_is_what_the_generator_writes(tmp_path, committed):
    write_output_check_reference(tmp_path)

    assert COMMITTED == ROOT / "runtime" / "reference" / "output-check" / "nonfinite"
    fresh = read_output_check_reference(tmp_path)
    for name in (INPUT, UNCORRECTED, "metadata.json", *(f"{path}.f32" for path in PATHS)):
        assert (COMMITTED / name).read_bytes() == (tmp_path / name).read_bytes(), (
            f"runtime/reference/output-check/nonfinite/{name} {STALE}"
        )
    numpy.testing.assert_allclose(committed.normal, fresh.normal, **LAST_FLOAT32_BIT)
    for name in SCENARIOS:
        numpy.testing.assert_allclose(
            committed.expected[name], fresh.expected[name], **LAST_FLOAT32_BIT, err_msg=STALE
        )
    assert sorted(path.name for path in COMMITTED.iterdir()) == sorted([*FILES, "README.md"])


def test_the_command_writes_the_output_check_reference(tmp_path, capsys):
    assert main(["runtime-reference", "--output-dir", str(tmp_path)]) == 0

    folder = tmp_path / "output-check" / "nonfinite"
    assert sorted(path.name for path in folder.iterdir()) == sorted(FILES)
    assert str(folder) in capsys.readouterr().out


def test_the_metadata_states_the_block_the_stand_in_and_the_tolerance(committed):
    metadata = committed.metadata

    assert metadata["block"] == BLOCK
    assert metadata["tolerance"] == TOLERANCE
    assert tuple(metadata["speaker_gains"]) == GAINS
    assert metadata["power_time_constant_s"] == TIME_CONSTANT_S
    assert metadata["residual"]["trigger"] == TRIGGER
    assert metadata["residual"]["coefficient"] == COEFFICIENT
    assert metadata["trigger_distance"] >= TRIGGER_MARGIN
    assert committed.normal.shape == (2, metadata["emitted"])
    for name, value in SCENARIOS.items():
        scenario = metadata["scenarios"][name]
        assert float(scenario["fault_value"]) == value or math.isnan(value)
        assert [fault["speakers"] for fault in scenario["faults"]] == [
            ["left"],
            ["right"],
            ["left", "right"],
        ]


def test_each_spike_reaches_the_trigger_on_its_own_speaker_only(committed, linear):
    scaled = numpy.asarray(GAINS)[:, None] * linear
    over = numpy.abs(scaled) >= TRIGGER
    assert trigger_distance(linear) >= TRIGGER_MARGIN
    delays = committed.metadata["delays"]
    channel = {"left": 0, "right": 1}
    for spike in committed.metadata["spikes"]:
        speaker = channel[spike["channel"]]
        assert over[speaker, spike["frame"] + delays[speaker]]
    assert sorted(numpy.flatnonzero(over[0])) == [1106, 3906]
    assert sorted(numpy.flatnonzero(over[1])) == [2550, 3940]


def test_a_finite_block_leaves_the_check_untouched():
    rng = numpy.random.default_rng(1)
    corrected = rng.normal(size=(2, 64)).astype(numpy.float32) * 1e30
    output, fault = check_block(corrected, numpy.zeros((2, 64), dtype=numpy.float32))
    assert fault is None
    assert output is corrected


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize("speaker", [0, 1])
def test_nan_or_either_infinity_on_either_speaker_gives_the_uncorrected_block(value, speaker):
    rng = numpy.random.default_rng(2)
    corrected = rng.normal(size=(2, 16)).astype(numpy.float32)
    uncorrected = rng.normal(size=(2, 16)).astype(numpy.float32)
    corrected[speaker, 5:7] = value
    output, fault = check_block(corrected, uncorrected)
    assert fault == ((2, 0) if speaker == 0 else (0, 2))
    assert numpy.array_equal(output, uncorrected)
    assert output is not uncorrected


def test_finite_normal_output_passes_the_stream_bit_for_bit(committed, filters, linear):
    built = corrector(filters, committed.alignment)
    whole = apply_corrector(padded(committed.input, committed.metadata["tail"]), built)

    assert numpy.array_equal(committed.normal, whole.astype(numpy.float32))
    for block in (BLOCK, 1000, linear.shape[1]):
        output, faults = checked_stream(linear, committed.uncorrected, from_rest(built), block)
        assert faults == []
        assert numpy.array_equal(output, committed.normal)


def test_the_stand_in_turns_the_scenarios_value_before_output(committed, filters, linear):
    for name, value in SCENARIOS.items():
        built = corrector(filters, committed.alignment, value)
        reset = 0
        for fault in committed.metadata["scenarios"][name]["faults"]:
            # The corrected block, unchecked, from the last reset on.
            stretch = linear[:, reset:]
            unchecked = (stretch + from_rest(built)(stretch)).astype(numpy.float32)
            block = unchecked[:, fault["start"] - reset : fault["end"] - reset]
            reset = fault["end"]
            for speaker, count in enumerate(fault["nonfinite"]):
                bad = block[speaker][~numpy.isfinite(block[speaker])]
                assert bad.size == count
                if math.isnan(value):
                    assert numpy.isnan(bad).all()
                else:
                    assert (bad == value).all()
        # Unchecked, the fault stays in the network's memory to the end.
        assert not numpy.isfinite(unchecked[:, -1]).any()


def test_faulted_blocks_are_the_uncorrected_samples(committed):
    for name in SCENARIOS:
        expected = committed.expected[name]
        assert numpy.isfinite(expected).all()
        for fault in committed.metadata["scenarios"][name]["faults"]:
            span = slice(fault["start"], fault["end"])
            assert numpy.array_equal(expected[:, span], committed.uncorrected[:, span])


def test_the_uncorrected_samples_are_the_input_delayed_by_the_lookahead(committed):
    lookahead = committed.metadata["lookahead"]
    frames = committed.metadata["frames"]
    assert not committed.uncorrected[:, :lookahead].any()
    assert numpy.array_equal(
        committed.uncorrected[:, lookahead : frames + lookahead], committed.input
    )


def test_the_blocks_after_a_fault_are_the_corrector_rerun_from_rest(committed, filters, linear):
    for name, value in SCENARIOS.items():
        expected = committed.expected[name]
        built = corrector(filters, committed.alignment, value)
        faults = committed.metadata["scenarios"][name]["faults"]
        resets = [0, *(fault["end"] for fault in faults)]
        ends = [*(fault["start"] for fault in faults), linear.shape[1]]
        for reset, end in zip(resets, ends, strict=True):
            rerun = linear[:, reset:end] + from_rest(built)(linear[:, reset:])[:, : end - reset]
            numpy.testing.assert_array_equal(expected[:, reset:end], rerun.astype(numpy.float32))
        # The reset shows: after each fault the stream departs from the
        # unreset normal one by more than the tolerance.
        for reset in resets[1:]:
            after = slice(reset, reset + BLOCK)
            assert numpy.abs(expected[:, after] - committed.normal[:, after]).max() > 10 * TOLERANCE


def test_both_the_memory_and_the_recent_power_reset_show(committed, linear):
    # Rerun the stand-in after the first fault with only one of the two reset:
    # each moves an output sample by more than the tolerance.
    # The stand-in's correction is c·u·p + k·m: with p = 0 it is k·m alone.
    expected = committed.expected["nan"]
    first, second = committed.metadata["scenarios"]["nan"]["faults"][:2]
    reset, end = first["end"], second["start"]
    gains = numpy.asarray(GAINS)[:, None]
    scaled = gains * linear
    after = scaled[:, reset:]
    power_cold = running_power(torch.from_numpy(after), SAMPLE_RATE, TIME_CONSTANT_S).numpy()
    power_warm = running_power(torch.from_numpy(scaled), SAMPLE_RATE, TIME_CONSTANT_S).numpy()
    memory_warm = stand_in_correction(scaled, numpy.zeros_like(scaled), None)[:, reset:]
    memory_cold = stand_in_correction(after, numpy.zeros_like(after), None)

    def drive(correction):
        return (linear[:, reset:end] + correction[:, : end - reset] / gains).astype(numpy.float32)

    both = stand_in_correction(after, power_cold, None)
    numpy.testing.assert_allclose(drive(both), expected[:, reset:end], rtol=0, atol=TOLERANCE)
    power_kept = stand_in_correction(after, power_warm[:, reset:], None)
    assert numpy.abs(drive(power_kept) - expected[:, reset:end]).max() > TOLERANCE
    memory_kept = both + memory_warm - memory_cold
    assert numpy.abs(drive(memory_kept) - expected[:, reset:end]).max() > TOLERANCE


def test_without_the_reset_every_later_block_faults(committed, filters, linear):
    built = corrector(filters, committed.alignment, math.nan)
    whole = from_rest(built)(linear)

    def never_reset(drives):
        # The network's memory carried on: its correction from where the
        # whole file stands, whatever stretch it is asked for.
        return whole[:, linear.shape[1] - drives.shape[1] :]

    output, faults = checked_stream(linear, committed.uncorrected, never_reset)
    first = committed.metadata["scenarios"]["nan"]["faults"][0]["block"]
    assert [fault.block for fault in faults] == list(range(first, len(blocks(linear.shape[1]))))
    assert numpy.array_equal(
        output[:, faults[0].start :], committed.uncorrected[:, faults[0].start :]
    )


def test_every_file_passes_the_pre_check(committed):
    for samples in (
        committed.input,
        committed.uncorrected,
        committed.normal,
        *committed.expected.values(),
    ):
        assert precheck(samples.T, SAMPLE_RATE).plays


def test_a_stream_needs_a_block_of_a_frame_or_more(linear):
    with pytest.raises(ValueError, match="at least one frame"):
        checked_stream(linear, linear, lambda drives: drives, 0)


def test_a_reference_that_would_fail_the_pre_check_writes_nothing(tmp_path, monkeypatch):
    import speaker_correction.runtime_output_check as runtime_output_check

    monkeypatch.setattr(runtime_output_check, "MEMORY_WEIGHT", 2000.0)
    with pytest.raises(ValueError, match="fails the pre-check"):
        runtime_output_check.write_output_check_reference(tmp_path)
    assert not any(tmp_path.iterdir())


def test_a_drive_near_the_trigger_writes_nothing(tmp_path, monkeypatch):
    import speaker_correction.runtime_output_check as runtime_output_check

    monkeypatch.setattr(runtime_output_check, "TRIGGER", 0.25)
    with pytest.raises(ValueError, match="of the trigger"):
        runtime_output_check.write_output_check_reference(tmp_path)
    assert not any(tmp_path.iterdir())
