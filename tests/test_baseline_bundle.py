"""The frozen linear baseline bundle (P-05, P-32, D-31): Route A's joint
training starts from the linear-only baseline's files, `linear-baseline.npz`
and `baseline.json` (as in `results/stage-3/`), and with a zero residual
gives the baseline's aligned drive sample for sample. Every bundle here is
generated."""

import copy
import dataclasses
import hashlib
import json
from pathlib import Path

import numpy
import pytest
import torch

from speaker_correction import baseline_bundle
from speaker_correction.baseline_bundle import (
    FILTERS_FILE,
    FORMAT,
    FORMAT_VERSION,
    RECORD_FILE,
    STAGE_3_FOLDER,
    BaselineBundle,
    BundleRefused,
    read_baseline_bundle,
    taps_sha256,
    write_baseline_bundle,
)
from speaker_correction.joint_training import (
    apply_corrector,
    build_residual,
    initialize_corrector,
)
from speaker_correction.simulation import (
    PATHS,
    LinearFilters,
    Room,
    apply_linear,
    fit_linear,
    generate_stereo_input,
)

SAMPLE_RATE = 8_000
ROOM_TAPS = 16
TARGET = "a" * 64
FORWARD_MODEL = "b" * 64


def _room(delay: int, *reflections: tuple[int, float]) -> Room:
    response = numpy.zeros(ROOM_TAPS)
    response[delay] = 1.0
    for at, reflection in reflections:
        response[at] += reflection
    return Room(impulse_response=response, travel_delay=delay, sample_rate=SAMPLE_RATE)


@pytest.fixture(scope="module")
def fitted() -> LinearFilters:
    """A least-squares fit through two rooms whose reflections make every one
    of the four paths nonzero, the right speaker delayed by its alignment."""
    filters = fit_linear(
        (_room(2, (5, 0.5), (11, 0.2)), _room(4, (7, -0.4))),
        generate_stereo_input(1, 2_000),
        lookback_ms=4.0,
        lookahead_ms=2.0,
        sample_rate_hz=SAMPLE_RATE,
        linear_regularization=1e-4,
        alignment=(0, 3),
    )
    for name in ("left_to_right", "right_to_left"):
        assert numpy.max(numpy.abs(getattr(filters, name))) > 1e-2
    return filters


def _write(filters: LinearFilters, folder, **changes):
    settings = {
        "fit": {"lookback_ms": 4.0, "lookahead_ms": 2.0, "linear_smoothing": 0.0},
        "output": {"cross_feed_cap": "stage-3", "effort_lambda": 1e-3},
        "target_sha256": TARGET,
        "forward_model_sha256": FORWARD_MODEL,
        "validation_take_ids": ("v-music-01", "v-speech-02"),
    }
    settings.update(changes)
    return write_baseline_bundle(filters, folder, **settings)


@pytest.fixture
def bundle_folder(fitted, tmp_path):
    folder = tmp_path / "stage-3"
    _write(fitted, folder)
    return folder


def _record(folder) -> dict:
    return json.loads((folder / RECORD_FILE).read_text())


def _rewrite(folder, record: dict) -> None:
    (folder / RECORD_FILE).write_text(json.dumps(record, indent=2))


# The bundle's files.


def test_the_bundle_is_the_two_stage_3_files(fitted, bundle_folder):
    assert sorted(p.name for p in bundle_folder.iterdir()) == sorted([FILTERS_FILE, RECORD_FILE])
    assert (FILTERS_FILE, RECORD_FILE) == ("linear-baseline.npz", "baseline.json")
    record = _record(bundle_folder)
    raw = (bundle_folder / FILTERS_FILE).read_bytes()
    assert record["format"] == FORMAT
    assert record["version"] == FORMAT_VERSION
    assert record["filters"] == {
        "file": FILTERS_FILE,
        "sha256": hashlib.sha256(raw).hexdigest(),
    }
    assert record["timing"] == {
        "sample_rate": SAMPLE_RATE,
        "lookahead": fitted.lookahead,
        "lookback": fitted.lookback,
        "alignment": [0, 3],
    }
    assert list(record["paths"]) == list(PATHS)
    for name in PATHS:
        taps = getattr(fitted, name)
        assert record["paths"][name] == {"taps": taps.size, "sha256": taps_sha256(taps)}
    assert record["target_sha256"] == TARGET
    assert record["forward_model_sha256"] == FORWARD_MODEL
    assert record["validation"]["take_ids"] == ["v-music-01", "v-speech-02"]
    assert record["validation"]["manifest"] == "rig/takes.toml"
    assert record["validation"]["playback"] == "results/real-linear-validation/playback.json"
    assert record["fit"]["lookback_ms"] == 4.0
    assert record["output"]["effort_lambda"] == 1e-3
    with numpy.load(bundle_folder / FILTERS_FILE, allow_pickle=False) as arrays:
        assert sorted(arrays.files) == sorted([*PATHS, "lookahead", "sample_rate", "alignment"])


def test_reading_gives_back_the_exact_filters_and_their_record(fitted, bundle_folder):
    bundle = read_baseline_bundle(bundle_folder)
    assert isinstance(bundle, BaselineBundle)
    for name in PATHS:
        numpy.testing.assert_array_equal(getattr(bundle.filters, name), getattr(fitted, name))
        assert not getattr(bundle.filters, name).flags.writeable
    assert bundle.filters.lookahead == fitted.lookahead
    assert bundle.filters.sample_rate == SAMPLE_RATE
    assert bundle.filters.alignment == (0, 3)
    assert bundle.filters_sha256 == _record(bundle_folder)["filters"]["sha256"]
    assert bundle.record == _record(bundle_folder)
    assert bundle.folder == bundle_folder


# The Route A start from the bundle (P-05).


def test_the_start_from_the_bundle_carries_all_four_paths_alignment_and_lookahead(
    fitted, bundle_folder
):
    for start in (bundle_folder, read_baseline_bundle(bundle_folder)):
        corrector = initialize_corrector(start, residual=build_residual("tcn", seed=0))
        held = corrector.linear_filters()
        for name in PATHS:
            numpy.testing.assert_array_equal(getattr(held, name), getattr(fitted, name))
        assert held.alignment == (0, 3)
        assert held.lookahead == fitted.lookahead
        assert held.lookback == fitted.lookback
        assert held.sample_rate == SAMPLE_RATE
        assert corrector.baseline_sha256 == _record(bundle_folder)["filters"]["sha256"]
    assert initialize_corrector(fitted, residual=build_residual()).baseline_sha256 is None


def test_a_zero_residual_gives_the_baseline_s_aligned_drive_sample_for_sample(bundle_folder):
    """A stereo input followed by silence, so the drive's start (before the
    alignment and lookahead let anything through), its body and the tail the
    filters ring out after the input all count, on both speakers."""
    baseline = read_baseline_bundle(bundle_folder)
    corrector = initialize_corrector(bundle_folder, residual=build_residual("tcn", seed=3))
    music = generate_stereo_input(7, 1_200, rms=0.3)
    music[1] = 0.6 * music[1] - 0.4 * music[0]  # the channels differ and correlate in part
    x = numpy.concatenate([music, numpy.zeros((2, 200))], axis=1)
    linear = apply_linear(x, baseline.filters)
    corrected = apply_corrector(x, corrector)
    numpy.testing.assert_array_equal(corrected, linear)
    through_torch = apply_corrector(torch.from_numpy(x), corrector).detach().numpy()
    numpy.testing.assert_allclose(through_torch, linear, rtol=0, atol=1e-12)

    # The start: the right speaker's 3 samples of alignment are silent.
    assert numpy.all(corrected[1, :3] == 0.0)
    assert numpy.any(corrected[0, :3] != 0.0)
    # The tail after the input: the filters still ring on both speakers.
    tail = corrected[:, 1_200:]
    assert numpy.all(numpy.max(numpy.abs(tail[:, :10]), axis=1) > 1e-3)
    # The cross paths reach each speaker: without them the drive differs.
    direct_only = LinearFilters(
        baseline.filters.left_to_left,
        baseline.filters.right_to_right,
        numpy.zeros(1),
        numpy.zeros(1),
        baseline.filters.lookahead,
        sample_rate=SAMPLE_RATE,
        alignment=baseline.filters.alignment,
    )
    for speaker in (0, 1):
        assert (
            numpy.max(numpy.abs(corrected[speaker] - apply_linear(x, direct_only)[speaker])) > 1e-2
        )


def test_updating_the_corrector_leaves_the_baseline_and_its_files_unchanged(bundle_folder):
    bundle = read_baseline_bundle(bundle_folder)
    before = {name: numpy.array(getattr(bundle.filters, name)) for name in PATHS}
    raw = {p.name: p.read_bytes() for p in bundle_folder.iterdir()}
    corrector = initialize_corrector(bundle, residual=build_residual("polynomial", order=3))
    with torch.no_grad():
        for name in PATHS:
            corrector.linear[name].add_(0.25)
        corrector.residual.coefficients.fill_(0.5)
        corrector.log_gains.add_(0.1)
    for name in PATHS:
        numpy.testing.assert_array_equal(getattr(bundle.filters, name), before[name])
        assert not numpy.array_equal(getattr(corrector.linear_filters(), name), before[name])
    assert {p.name: p.read_bytes() for p in bundle_folder.iterdir()} == raw
    again = read_baseline_bundle(bundle_folder)
    for name in PATHS:
        numpy.testing.assert_array_equal(getattr(again.filters, name), before[name])
    # A second start from the same bundle is the baseline again.
    x = generate_stereo_input(9, 600, rms=0.3)
    fresh = initialize_corrector(bundle, residual=build_residual("tcn"))
    numpy.testing.assert_array_equal(apply_corrector(x, fresh), apply_linear(x, again.filters))


# Provenance: what is refused.


def test_filters_changed_after_the_record_are_refused(fitted, bundle_folder):
    other = LinearFilters(
        *(numpy.array(getattr(fitted, name)) * 1.001 for name in PATHS),
        fitted.lookahead,
        sample_rate=SAMPLE_RATE,
        alignment=fitted.alignment,
    )
    record = _record(bundle_folder)
    _write(other, bundle_folder)
    _rewrite(bundle_folder, record)
    with pytest.raises(BundleRefused, match="sha256"):
        read_baseline_bundle(bundle_folder)
    with pytest.raises(BundleRefused, match="sha256"):
        initialize_corrector(bundle_folder, residual=build_residual())


def test_a_bundle_whose_filters_no_longer_match_its_record_is_refused_at_the_start(
    fitted, bundle_folder
):
    bundle = read_baseline_bundle(bundle_folder)
    swapped = BaselineBundle(
        filters=LinearFilters(
            fitted.left_to_left,
            fitted.right_to_right,
            fitted.right_to_left,  # the cross paths swapped
            fitted.left_to_right,
            fitted.lookahead,
            sample_rate=SAMPLE_RATE,
            alignment=fitted.alignment,
        ),
        record=bundle.record,
        filters_sha256=bundle.filters_sha256,
        folder=bundle.folder,
    )
    with pytest.raises(BundleRefused, match="left_to_right"):
        initialize_corrector(swapped, residual=build_residual())
    realigned = BaselineBundle(
        filters=LinearFilters(
            *(getattr(fitted, name) for name in PATHS),
            fitted.lookahead,
            sample_rate=SAMPLE_RATE,
            alignment=(3, 0),
        ),
        record=bundle.record,
        filters_sha256=bundle.filters_sha256,
        folder=bundle.folder,
    )
    with pytest.raises(BundleRefused, match="alignment"):
        initialize_corrector(realigned, residual=build_residual())


def test_a_bundle_whose_filters_sha256_is_not_its_record_s_is_refused_at_the_start(
    bundle_folder,
):
    bundle = read_baseline_bundle(bundle_folder)
    renamed = dataclasses.replace(bundle, filters_sha256="0" * 64)
    with pytest.raises(BundleRefused, match="sha256"):
        initialize_corrector(renamed, residual=build_residual())


@pytest.mark.parametrize("field", ["timing", "paths", "filters", "format"])
def test_a_bundle_whose_record_lacks_a_field_is_refused_at_the_start(bundle_folder, field):
    bundle = read_baseline_bundle(bundle_folder)
    record = copy.deepcopy(bundle.record)
    del record[field]
    with pytest.raises(BundleRefused):
        initialize_corrector(
            dataclasses.replace(bundle, record=record), residual=build_residual()
        )


def test_the_default_stage_3_folder_is_under_the_checkout_whatever_the_working_directory(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    checkout = Path(baseline_bundle.__file__).resolve().parents[2]
    assert STAGE_3_FOLDER.is_absolute()
    assert STAGE_3_FOLDER == checkout / "results" / "stage-3"
    assert (checkout / "pyproject.toml").is_file()


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        (lambda r: r.update(format="something else"), "format"),
        (lambda r: r.update(version=2), "version"),
        (lambda r: r["filters"].update(sha256="0" * 64), "sha256"),
        (lambda r: r["filters"].update(file="../linear-baseline.npz"), "file"),
        (lambda r: r["timing"].update(lookahead=r["timing"]["lookahead"] + 1), "lookahead"),
        (lambda r: r["timing"].update(lookback=r["timing"]["lookback"] - 1), "lookback"),
        (lambda r: r["timing"].update(alignment=[3, 0]), "alignment"),
        (lambda r: r["timing"].update(sample_rate=48_000), "sample rate"),
        (lambda r: r["paths"]["right_to_left"].update(taps=3), "right_to_left"),
        (lambda r: r["paths"]["left_to_right"].update(sha256="0" * 64), "left_to_right"),
        (lambda r: r["paths"].pop("right_to_left"), "paths"),
        (lambda r: r.update(target_sha256="not a checksum"), "target_sha256"),
        (lambda r: r.pop("forward_model_sha256"), "forward_model_sha256"),
        (lambda r: r["validation"].update(take_ids=[]), "validation"),
        (lambda r: r["validation"].update(take_ids=["v1", "v1"]), "validation"),
        (lambda r: r.update(fit="lookback 4 ms"), "fit"),
        (lambda r: r.pop("output"), "output"),
    ],
)
def test_a_record_that_does_not_hold_together_is_refused(bundle_folder, change, problem):
    record = _record(bundle_folder)
    change(record)
    _rewrite(bundle_folder, record)
    with pytest.raises(BundleRefused, match=problem):
        read_baseline_bundle(bundle_folder)


def test_missing_or_unreadable_files_are_refused(fitted, tmp_path):
    with pytest.raises(BundleRefused, match=RECORD_FILE):
        read_baseline_bundle(tmp_path)
    folder = tmp_path / "b"
    _write(fitted, folder)
    (folder / FILTERS_FILE).unlink()
    with pytest.raises(BundleRefused, match=FILTERS_FILE):
        read_baseline_bundle(folder)
    folder = tmp_path / "c"
    _write(fitted, folder)
    (folder / RECORD_FILE).write_text("{not json")
    with pytest.raises(BundleRefused, match="JSON"):
        read_baseline_bundle(folder)


def test_an_npz_with_other_arrays_is_refused(fitted, tmp_path):
    """Even with the record's checksum made to match, the file must hold the
    four paths and their timing and nothing else."""
    folder = tmp_path / "stage-3"
    _write(fitted, folder)
    arrays = {name: getattr(fitted, name) for name in PATHS}
    arrays.update(
        lookahead=numpy.int64(fitted.lookahead),
        sample_rate=numpy.int64(SAMPLE_RATE),
        alignment=numpy.array([0, 3]),
        extra=numpy.zeros(2),
    )
    numpy.savez(folder / FILTERS_FILE, **arrays)
    record = _record(folder)
    record["filters"]["sha256"] = hashlib.sha256((folder / FILTERS_FILE).read_bytes()).hexdigest()
    _rewrite(folder, record)
    with pytest.raises(BundleRefused, match="extra"):
        read_baseline_bundle(folder)


def test_writing_refuses_what_the_bundle_cannot_hold(fitted, tmp_path):
    unrated = LinearFilters(
        *(getattr(fitted, name) for name in PATHS), fitted.lookahead, alignment=(0, 3)
    )
    with pytest.raises(ValueError, match="sample rate"):
        _write(unrated, tmp_path / "a")
    with pytest.raises(ValueError, match="target_sha256"):
        _write(fitted, tmp_path / "b", target_sha256="abc")
    with pytest.raises(ValueError, match="validation"):
        _write(fitted, tmp_path / "c", validation_take_ids=())
    with pytest.raises(ValueError, match="fit"):
        _write(fitted, tmp_path / "d", fit={"bad": float("nan")})
    for folder in "abcd":
        assert not (tmp_path / folder).exists()
