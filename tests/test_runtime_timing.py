"""The timing cases the Rust corrector is tested against (ADR 0002): the
lookahead (D-07) and the time alignment (D-05) as the Python system applies
them, under runtime/reference/timing/<case>/. Nothing here plays: the
pre-check is run on the files only to show they would pass it."""

from pathlib import Path

import numpy
import pytest

from speaker_correction.cli import main
from speaker_correction.precheck import precheck
from speaker_correction.runtime_timing import (
    CASES,
    COMMITTED,
    EXPECTED,
    FILES,
    FRAMES,
    IMPULSE_AMPLITUDE,
    RIGHT_IMPULSE,
    read_timing_reference,
    write_timing_reference,
)
from speaker_correction.simulation import PATHS, LinearFilters, apply_linear

ROOT = Path(__file__).resolve().parents[1]
LAST_FLOAT32_BIT = {"rtol": 2**-23, "atol": 1e-12}
LEFT, RIGHT = 0, 1


def committed(case: str):
    return read_timing_reference(COMMITTED, case)


def filters_of(reference, alignment=None) -> LinearFilters:
    return LinearFilters(
        **{name: reference.filters[name].astype(numpy.float64) for name in PATHS},
        lookahead=reference.lookahead,
        alignment=reference.alignment if alignment is None else alignment,
    )


def test_the_committed_cases_are_what_the_generator_writes(tmp_path):
    write_timing_reference(tmp_path)

    assert COMMITTED == ROOT / "runtime" / "reference" / "timing"
    stale = "is stale: regenerate it with `uv run speaker-correction runtime-reference`"
    for case in CASES:
        for name in FILES:
            if name == EXPECTED:
                continue
            assert (COMMITTED / case / name).read_bytes() == (
                tmp_path / case / name
            ).read_bytes(), f"runtime/reference/timing/{case}/{name} {stale}"
        numpy.testing.assert_allclose(
            committed(case).expected,
            read_timing_reference(tmp_path, case).expected,
            **LAST_FLOAT32_BIT,
            err_msg=f"{case}/{EXPECTED} {stale}",
        )
        assert sorted(path.name for path in (COMMITTED / case).iterdir()) == sorted(FILES)
    assert sorted(path.name for path in COMMITTED.iterdir()) == sorted([*CASES, "README.md"])


def test_the_command_writes_the_timing_cases(tmp_path, capsys):
    assert main(["runtime-reference", "--output-dir", str(tmp_path)]) == 0

    timing = tmp_path / "timing"
    assert sorted(path.name for path in timing.iterdir()) == sorted(CASES)
    for case in CASES:
        assert sorted(path.name for path in (timing / case).iterdir()) == sorted(FILES)
    assert str(timing) in capsys.readouterr().out


def test_the_cases_use_zero_and_positive_lookahead_and_delay_each_speaker_in_turn():
    lookaheads = {case: committed(case).lookahead for case in CASES}
    alignments = {case: committed(case).alignment for case in CASES}

    assert lookaheads == {"zero_lookahead": 0, "left_delayed": 9, "right_delayed": 9}
    assert alignments == {"zero_lookahead": (0, 0), "left_delayed": (7, 0), "right_delayed": (0, 5)}


def test_the_lookahead_and_the_lookback_each_change_alone():
    zero, left, right = (committed(case).metadata for case in CASES)

    assert zero["lookback"] == left["lookback"] == 31
    assert zero["lookahead"] != left["lookahead"]
    assert left["lookahead"] == right["lookahead"]
    assert right["lookback"] == 19
    for metadata in (zero, left, right):
        assert metadata["taps"] == metadata["lookahead"] + metadata["lookback"] + 1
        assert metadata["offsets"] == [-metadata["lookahead"], metadata["lookback"]]


@pytest.mark.parametrize("case", CASES)
def test_the_alignment_is_the_fits_from_the_arrival_times(case):
    metadata = committed(case).metadata

    assert metadata["arrival_times"] == list(CASES[case].arrivals)
    latest = max(metadata["arrival_times"])
    assert metadata["alignment"] == [latest - arrival for arrival in metadata["arrival_times"]]
    assert max(metadata["alignment"]) <= metadata["lookahead"]


@pytest.mark.parametrize("case", CASES)
def test_the_expected_output_is_apply_linear_with_the_lookahead_and_alignment(case):
    reference = committed(case)

    computed = apply_linear(reference.input, filters_of(reference))

    assert reference.input.shape == reference.expected.shape == (2, FRAMES)
    for name in PATHS:
        assert reference.filters[name].size == reference.metadata["taps"]
    numpy.testing.assert_allclose(
        computed.astype(numpy.float32), reference.expected, **LAST_FLOAT32_BIT
    )


@pytest.mark.parametrize("case", CASES)
def test_the_metadata_states_delays_span_origin_startup_and_valid_span(case):
    metadata = committed(case).metadata
    lookahead, alignment = metadata["lookahead"], metadata["alignment"]
    delays = [lookahead + delay for delay in alignment]

    assert metadata["delays"] == delays
    assert metadata["python_span"] == [0, FRAMES]
    assert metadata["rust_output_origin"] == 0
    assert metadata["startup"] == alignment
    assert metadata["valid"] == [[delay, FRAMES] for delay in delays]
    assert metadata["tolerance"] == 1e-6


@pytest.mark.parametrize("case", CASES)
def test_each_speakers_startup_is_silent_and_its_impulse_lands_at_its_delay(case):
    reference = committed(case)
    lookahead, alignment = reference.lookahead, reference.alignment
    half = IMPULSE_AMPLITUDE

    for speaker, (direct, cross) in enumerate(
        [("left_to_left", "right_to_left"), ("right_to_right", "left_to_right")]
    ):
        drive = reference.expected[speaker]
        delay = alignment[speaker]
        own_impulse, other_impulse = (0, RIGHT_IMPULSE) if speaker == LEFT else (RIGHT_IMPULSE, 0)
        own, other = reference.filters[direct], reference.filters[cross]
        taps = own.size
        assert not drive[:delay].any(), "the startup is silent"
        # Each impulse gives its path's taps, halved, from the impulse plus the alignment.
        numpy.testing.assert_array_equal(
            drive[own_impulse + delay : own_impulse + delay + taps], half * own
        )
        numpy.testing.assert_array_equal(
            drive[other_impulse + delay : other_impulse + delay + taps], half * other
        )
        # The tap at the target's moment lands at the impulse plus the speaker's delay.
        assert drive[own_impulse + lookahead + delay] == half * own[lookahead]


def test_the_alignment_is_applied_once_not_twice():
    for case in ("left_delayed", "right_delayed"):
        reference = committed(case)
        twice = tuple(2 * delay for delay in reference.alignment)
        unaligned = apply_linear(reference.input, filters_of(reference, alignment=(0, 0)))
        doubled = apply_linear(reference.input, filters_of(reference, alignment=twice))

        for speaker, delay in enumerate(reference.alignment):
            expected = reference.expected[speaker]
            numpy.testing.assert_allclose(
                expected[delay:], unaligned[speaker, : FRAMES - delay], **LAST_FLOAT32_BIT
            )
            if delay:
                assert numpy.abs(doubled[speaker] - expected).max() > 0.1
                assert numpy.abs(unaligned[speaker] - expected).max() > 0.1


def test_the_two_speakers_are_delayed_differently_in_each_aligned_case():
    for case in ("left_delayed", "right_delayed"):
        alignment = committed(case).alignment
        assert alignment[0] != alignment[1]


@pytest.mark.parametrize("case", CASES)
def test_the_input_and_expected_output_would_pass_the_pre_check(case):
    reference = committed(case)

    for signal in (reference.input, reference.expected):
        verdict = precheck(signal.T, reference.metadata["sample_rate"])
        assert verdict.plays, str(verdict)


def test_a_case_that_would_fail_the_pre_check_writes_nothing(tmp_path, monkeypatch):
    import speaker_correction.runtime_timing as runtime_timing

    monkeypatch.setattr(runtime_timing, "IMPULSE_AMPLITUDE", 2.0)

    with pytest.raises(ValueError, match="pre-check"):
        runtime_timing.write_timing_reference(tmp_path)
    assert not any(tmp_path.iterdir())


def test_an_alignment_beyond_the_lookahead_is_refused_as_the_fit_refuses_it():
    import speaker_correction.runtime_timing as runtime_timing

    case = runtime_timing.Case(lookahead=0, lookback=31, arrivals=(113, 120), about="")

    with pytest.raises(ValueError, match="beyond the lookahead"):
        runtime_timing.fitted_alignment(case)
