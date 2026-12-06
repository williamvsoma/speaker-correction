"""The sustained pre-check reference the Rust core is tested against (ADR 0002,
level-limits.md The check): candidate spans and rests with the Python
playback check's verdicts, maxima and history, under
runtime/reference/precheck/sustained/. Fixture limits only: nothing here
reads rig/measured.toml, and nothing plays."""

import json
import math
from pathlib import Path

import numpy
import pytest

import speaker_correction.precheck as precheck_module
from speaker_correction.cli import main
from speaker_correction.precheck import STARTING_SUSTAINED_LIMITS, precheck
from speaker_correction.runtime_sustained import (
    COMMITTED,
    FILES,
    LEVELS,
    LIMITS,
    MARGIN_DB,
    SAMPLE_RATE,
    STEPS,
    STEPS_FILE,
    Candidate,
    Rest,
    candidate_samples,
    generate_input,
    judge,
    write_sustained_reference,
)
from speaker_correction.sustained import measure_sustained

ROOT = Path(__file__).resolve().parents[1]
STALE = "is stale: regenerate it with `uv run speaker-correction runtime-reference`"


def read_steps(folder: Path) -> list[list[str]]:
    lines = (folder / STEPS_FILE).read_text().splitlines()
    return [line.split("\t") for line in lines]


def numbers(row: list[str]) -> list[float]:
    return [float(value) for value in row[6:] if value != "-"]


@pytest.fixture(scope="module")
def judged():
    return judge()


def by_name(judged, name):
    (row,) = [row for row in judged if row.step.name == name]
    return row


def test_the_committed_reference_is_what_the_generator_writes(tmp_path):
    write_sustained_reference(tmp_path)

    assert COMMITTED == ROOT / "runtime" / "reference" / "precheck" / "sustained"
    assert (COMMITTED / "input.f32").read_bytes() == (tmp_path / "input.f32").read_bytes(), (
        f"precheck/sustained/input.f32 {STALE}"
    )
    ours, theirs = read_steps(COMMITTED), read_steps(tmp_path)
    assert [row[:6] for row in ours] == [row[:6] for row in theirs], f"steps.tsv {STALE}"
    for mine, fresh in zip(ours[1:], theirs[1:], strict=True):
        numpy.testing.assert_allclose(numbers(mine), numbers(fresh), rtol=1e-12, atol=0)
    committed_metadata = json.loads((COMMITTED / "metadata.json").read_text())
    fresh_metadata = json.loads((tmp_path / "metadata.json").read_text())
    sections = ("woofer_section", "tweeter_section")
    for name in sections:
        numpy.testing.assert_allclose(
            committed_metadata.pop(name), fresh_metadata.pop(name), rtol=1e-15, atol=0
        )
    assert committed_metadata == fresh_metadata, f"precheck/sustained/metadata.json {STALE}"
    assert sorted(path.name for path in COMMITTED.iterdir()) == sorted([*FILES, "README.md"])


def test_the_command_writes_the_sustained_reference(tmp_path, capsys):
    assert main(["runtime-reference", "--output-dir", str(tmp_path)]) == 0

    folder = tmp_path / "precheck" / "sustained"
    assert sorted(path.name for path in folder.iterdir()) == sorted(FILES)
    assert str(folder) in capsys.readouterr().out


def test_the_limits_are_fixture_values_and_rig_measured_is_never_read(tmp_path, monkeypatch):
    assert LIMITS != STARTING_SUSTAINED_LIMITS
    for level in LEVELS:
        assert getattr(LIMITS, level) != getattr(STARTING_SUSTAINED_LIMITS, level)

    def refuse(*_args, **_kwargs):
        raise AssertionError("the reference must not read rig/measured.toml")

    monkeypatch.setattr(precheck_module, "load_sustained_limits", refuse)
    write_sustained_reference(tmp_path)
    metadata = json.loads((tmp_path / "metadata.json").read_text())
    assert metadata["limits"] == {f"{level}_dbfs": getattr(LIMITS, level) for level in LEVELS}


def test_the_input_holds_each_candidate_in_turn_with_the_speakers_signals_apart():
    signal = generate_input()
    candidates = [step for step in STEPS if isinstance(step, Candidate)]
    assert signal.shape == (2, sum(step.frames for step in candidates))
    assert signal.dtype == numpy.float32
    start = 0
    differ = 0
    for step in candidates:
        span = signal[:, start : start + step.frames]
        numpy.testing.assert_array_equal(span, candidate_samples(step))
        differ += not numpy.array_equal(span[0], span[1])
        start += step.frames
    assert differ == len(candidates) - 1  # all but the silent candidate


def test_each_limit_refuses_a_candidate_on_either_speaker(judged):
    failures = [f for row in judged if row.verdict for f in row.verdict.failures]
    assert {(f.band, f.average) for f in failures} == {
        ("woofer", "fast"),
        ("woofer", "slow"),
        ("tweeter", "fast"),
        ("tweeter", "slow"),
    }
    assert {f.speaker for f in failures} == {0, 1}
    assert all(f.band is not None for f in failures)  # never a peak


def test_the_steps_are_the_python_checks_verdicts_and_maxima(judged):
    rows = read_steps(COMMITTED)[1:]
    assert [row[0] for row in rows] == [step.name for step in STEPS]
    for row, judged_row in zip(rows, judged, strict=True):
        if isinstance(judged_row.step, Rest):
            assert row[1:3] == ["rest", "-"]
            continue
        assert row[4] == ("yes" if judged_row.verdict.plays else "no")
        maxima = [float(value) for value in row[6:14]]
        expected = [getattr(levels, level) for levels in judged_row.levels for level in LEVELS]
        numpy.testing.assert_allclose(maxima, expected, rtol=1e-12)
        for value, level in zip(maxima, LEVELS * 2, strict=True):
            assert not math.isfinite(value) or abs(value - getattr(LIMITS, level)) >= MARGIN_DB


def test_a_refused_candidate_leaves_the_history_and_the_next_relies_on_it(judged):
    before = by_name(judged, "short rest").history
    refused = by_name(judged, "woofer fast refused")
    assert not refused.verdict.plays
    assert refused.history == before

    after = by_name(judged, "after the refusal")
    assert after.verdict.plays
    samples = candidate_samples(after.step).astype(numpy.float64).T
    as_if_played = precheck(samples, SAMPLE_RATE, LIMITS, refused.verdict.projected)
    assert not as_if_played.plays, "the reference would not catch a refusal that advanced"


def test_the_history_carries_on_through_silence_and_rests(judged):
    warm = by_name(judged, "warm").history
    rested = by_name(judged, "short rest").history
    for speaker in range(2):
        for level in LEVELS:
            assert getattr(rested[speaker], level) < getattr(warm[speaker], level)
    silence = by_name(judged, "silence")
    assert silence.verdict.plays
    assert all(math.isfinite(getattr(silence.levels[0], level)) for level in LEVELS)
    left_alone = by_name(judged, "left alone")
    assert all(getattr(left_alone.levels[1], level) == -math.inf for level in LEVELS)
    # The second slow candidate is the first again; only the history differs.
    first, second = by_name(judged, "slow first"), by_name(judged, "slow refused")
    assert first.verdict.plays and not second.verdict.plays


def test_a_span_measured_in_pieces_reads_as_the_whole(judged):
    row = by_name(judged, "warm")
    samples = candidate_samples(row.step).astype(numpy.float64)
    start = by_name(judged, "left alone").history
    for speaker in range(2):
        state, highest = start[speaker], {level: -math.inf for level in LEVELS}
        for piece in numpy.array_split(samples[speaker], [1, 8, 72, 552, 4000]):
            measured = measure_sustained(piece, SAMPLE_RATE, state)
            state = measured.state
            for level in LEVELS:
                highest[level] = max(highest[level], getattr(measured.levels, level))
        for level in LEVELS:
            assert highest[level] == pytest.approx(getattr(row.levels[speaker], level), abs=1e-9)


def test_a_maximum_too_near_its_limit_writes_nothing(tmp_path, monkeypatch):
    import speaker_correction.runtime_sustained as runtime_sustained

    near = by_name(judge(), "warm").levels[0].woofer_fast + 0.01
    monkeypatch.setattr(
        runtime_sustained,
        "LIMITS",
        precheck_module.SustainedLimits(near, LIMITS.woofer_slow, LIMITS.tweeter_fast, -37.0),
    )
    with pytest.raises(ValueError, match="within"):
        runtime_sustained.write_sustained_reference(tmp_path)
    assert not any(tmp_path.iterdir())
