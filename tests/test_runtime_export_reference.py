"""The export reference the Rust corrector is tested against (ADR 0002): a
generated Stage 1 linear fit in the runtime export format, a held-out input and
the Python system's output, under runtime/reference/export-linear/. Nothing
here plays: the pre-check is run on the files only to show they would pass it."""

import json
from pathlib import Path

import numpy
import pytest

from speaker_correction.cli import export_runtime
from speaker_correction.precheck import precheck
from speaker_correction.runtime_export import MANIFEST, fit_generated
from speaker_correction.runtime_export_reference import (
    COMMITTED,
    EXPECTED,
    EXPORT,
    EXPORT_FILES,
    FILES,
    FRAMES,
    INPUT,
    METADATA,
    compute_expected,
    float32_taps,
    padded,
    read_export_reference,
    write_export_reference,
)
from speaker_correction.runtime_reference import TOLERANCE
from speaker_correction.simulation import PATHS, apply_linear

ROOT = Path(__file__).resolve().parents[1]
LAST_FLOAT32_BIT = {"rtol": 2**-23, "atol": 1e-12}
STALE = "is stale: regenerate it with `uv run speaker-correction runtime-reference`"


@pytest.fixture(scope="module")
def committed():
    return read_export_reference(COMMITTED)


@pytest.fixture(scope="module")
def fresh(tmp_path_factory):
    folder = tmp_path_factory.mktemp("export-linear")
    write_export_reference(folder)
    return folder


def _without_checksums(manifest: dict) -> dict:
    return {
        **manifest,
        "paths": [{k: v for k, v in path.items() if k != "sha256"} for path in manifest["paths"]],
    }


def test_the_committed_reference_is_what_the_generator_writes(fresh, committed):
    assert COMMITTED == ROOT / "runtime" / "reference" / "export-linear"
    assert sorted(p.name for p in COMMITTED.iterdir()) == sorted([*FILES, EXPORT, "README.md"])
    assert sorted(p.name for p in (COMMITTED / EXPORT).iterdir()) == sorted(EXPORT_FILES)
    assert sorted(p.name for p in fresh.iterdir()) == sorted([*FILES, EXPORT])
    assert (COMMITTED / INPUT).read_bytes() == (fresh / INPUT).read_bytes(), f"input {STALE}"
    # The fit's last bits may differ between machines' linear algebra, so the
    # taps and what depends on their checksums are compared within a bound.
    ours = json.loads((COMMITTED / EXPORT / MANIFEST).read_text())
    theirs = json.loads((fresh / EXPORT / MANIFEST).read_text())
    assert _without_checksums(ours) == _without_checksums(theirs), f"export.json {STALE}"
    again = read_export_reference(fresh)
    for name in PATHS:
        numpy.testing.assert_allclose(
            getattr(committed.filters, name),
            getattr(again.filters, name),
            rtol=1e-9,
            atol=1e-12,
            err_msg=f"{name}.f64 {STALE}",
        )
    numpy.testing.assert_allclose(
        committed.expected, again.expected, **LAST_FLOAT32_BIT, err_msg=f"{EXPECTED} {STALE}"
    )
    metadata = {k: v for k, v in committed.metadata.items() if k != "float32_taps_difference"}
    assert metadata == {
        k: v for k, v in again.metadata.items() if k != "float32_taps_difference"
    }, f"{METADATA} {STALE}"


def test_the_export_is_the_stage_1_generated_fit_as_export_runtime_writes_it(tmp_path, committed):
    fit = fit_generated(seed=0)
    assert export_runtime(fit, tmp_path) == 0
    assert json.loads((tmp_path / MANIFEST).read_text())["configuration"] == fit.configuration
    for name in PATHS:
        numpy.testing.assert_allclose(
            getattr(committed.filters, name), getattr(fit.filters, name), rtol=1e-9, atol=1e-12
        )
    assert committed.configuration_id == committed.metadata["configuration_id"]
    manifest = json.loads((COMMITTED / EXPORT / MANIFEST).read_text())
    assert manifest["kind"] == "linear" and manifest["residual"] is None
    assert manifest["configuration_id"] == committed.configuration_id


def test_both_cross_paths_and_both_speakers_carry_signal(committed):
    filters = committed.filters
    for name in PATHS:
        assert numpy.abs(getattr(filters, name)).max() > 0.1, name
    assert filters.alignment[0] != filters.alignment[1], "the speakers are delayed unequally"
    assert 0 < filters.lookahead < filters.left_to_left.size


def test_expected_is_apply_linear_of_the_input_and_tail_with_the_exported_taps(committed):
    filters = committed.filters
    metadata = committed.metadata
    assert committed.input.shape == (2, FRAMES)
    assert committed.input.dtype == numpy.float32
    assert metadata["latency"] == filters.lookahead + max(filters.alignment)
    assert metadata["delays"] == [filters.lookahead + a for a in filters.alignment]
    assert metadata["tail"] == metadata["latency"]
    assert committed.expected.shape == (2, FRAMES + metadata["tail"])
    whole = apply_linear(padded(committed.input, metadata["tail"]), filters)
    numpy.testing.assert_array_equal(committed.expected, whole.astype(numpy.float32))
    numpy.testing.assert_array_equal(committed.expected, compute_expected(committed.input, filters))
    # Up to the input's end it is the whole-file output of the input alone.
    alone = apply_linear(committed.input.astype(numpy.float64), filters)
    numpy.testing.assert_allclose(committed.expected[:, :FRAMES], alone, atol=1e-7)


def test_float32_taps_stay_well_within_the_tolerance(committed):
    rounded = apply_linear(
        padded(committed.input, committed.metadata["tail"]), float32_taps(committed.filters)
    )
    difference = numpy.abs(rounded - committed.expected).max()
    assert difference < TOLERANCE / 2
    assert committed.metadata["float32_taps_difference"] < TOLERANCE / 2
    assert committed.metadata["tolerance"] == TOLERANCE


def test_the_startup_is_silent_for_each_speakers_alignment(committed):
    for speaker, delay in enumerate(committed.filters.alignment):
        assert not committed.expected[speaker, :delay].any()
        assert committed.expected[speaker, delay:].any()


def test_the_input_and_expected_output_pass_the_pre_check(committed):
    for samples in (committed.input, committed.expected):
        assert precheck(samples.T, committed.metadata["sample_rate"]).plays


def test_a_reference_that_would_fail_the_pre_check_writes_nothing(tmp_path, monkeypatch):
    import speaker_correction.runtime_export_reference as reference

    monkeypatch.setattr(reference, "INPUT_RMS", 0.2)

    with pytest.raises(ValueError, match="pre-check"):
        reference.write_export_reference(tmp_path)
    assert not any(tmp_path.iterdir())
