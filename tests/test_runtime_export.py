"""The Python-to-Rust runtime export (runtime/export-format.md, ADR 0002): the
four fitted linear paths, their timing and the configuration's identity are
written in a versioned format and read back to the same values, so the
runtime runs what Python fitted."""

import hashlib
import json

import numpy
import pytest

from speaker_correction import cli
from speaker_correction.alignment import align_speakers
from speaker_correction.linear_baseline import (
    BaselineSetting,
    LinearBaseline,
    TunedLinearBaseline,
)
from speaker_correction.runtime_export import (
    FORMAT_VERSION,
    MANIFEST,
    ExportRefused,
    configuration_id,
    export_corrector,
    export_linear,
    export_linear_baseline,
    fit_generated,
    read_runtime_export,
)
from speaker_correction.simulation import (
    PATHS,
    LinearCorrector,
    LinearFilters,
    apply_linear,
    fit_linear,
    generate_room,
    generate_stereo_input,
)

LOOKAHEAD = 32
LOOKBACK = 47
CONFIGURATION = {"fit": "test", "seed": 9, "lookahead": LOOKAHEAD, "lookback": LOOKBACK}


@pytest.fixture(scope="module")
def fitted() -> LinearFilters:
    """A generated stereo fit with a nonzero lookahead and alignment: two small
    rooms, the left speaker farther, so the right speaker's drive is delayed."""
    rooms = (generate_room(seed=1, length_s=0.01), generate_room(seed=7, length_s=0.01))
    alignment = align_speakers([[room.travel_delay for room in rooms]], 0)
    return fit_linear(
        rooms,
        generate_stereo_input(seed=9, frames=4_000),
        lookback_ms=LOOKBACK / 48,
        lookahead_ms=LOOKAHEAD / 48,
        alignment=alignment,
    )


def test_the_generated_fit_uses_both_cross_paths_lookahead_and_alignment(fitted):
    assert fitted.lookahead == LOOKAHEAD
    assert fitted.lookback == LOOKBACK
    assert fitted.sample_rate == 48_000
    assert fitted.alignment != (0, 0)
    for name in PATHS:
        assert numpy.abs(getattr(fitted, name)).max() > 0.01, name


def test_an_export_reads_back_to_identical_fitted_values(fitted, tmp_path):
    export_linear(fitted, tmp_path, configuration=CONFIGURATION)

    exported = read_runtime_export(tmp_path)

    for name in PATHS:
        assert numpy.array_equal(getattr(exported.filters, name), getattr(fitted, name)), name
        assert getattr(exported.filters, name).dtype == numpy.float64
    assert exported.filters.lookahead == fitted.lookahead
    assert exported.filters.lookback == fitted.lookback
    assert exported.filters.alignment == fitted.alignment
    assert exported.filters.sample_rate == fitted.sample_rate
    assert exported.configuration == CONFIGURATION
    assert exported.configuration_id == configuration_id(CONFIGURATION)
    assert exported.kind == "linear"
    assert exported.residual is None


@pytest.mark.parametrize("channels", ["both", "left only", "right only"])
def test_the_read_back_filters_reproduce_apply_linear(fitted, tmp_path, channels):
    export_linear(fitted, tmp_path, configuration=CONFIGURATION)
    x = generate_stereo_input(seed=41, frames=3_000)
    if channels == "left only":
        x[1] = 0.0  # the right drive is then left_to_right alone
    elif channels == "right only":
        x[0] = 0.0  # the left drive is then right_to_left alone

    drives = apply_linear(x, read_runtime_export(tmp_path).filters)

    expected = apply_linear(x, fitted)
    assert numpy.array_equal(drives, expected)
    assert numpy.abs(expected).max() > 0.01
    # Each speaker's drive is silent until its alignment has passed.
    for speaker, delay in enumerate(fitted.alignment):
        assert not numpy.any(drives[speaker, :delay])


def test_the_files_are_as_the_format_describes(fitted, tmp_path):
    written = export_linear(fitted, tmp_path, configuration=CONFIGURATION)

    assert sorted(p.name for p in written) == sorted([MANIFEST, *(f"{n}.f64" for n in PATHS)])
    manifest = json.loads((tmp_path / MANIFEST).read_text())
    assert manifest["format"] == "speaker-correction runtime export"
    assert manifest["version"] == FORMAT_VERSION == 1
    assert manifest["kind"] == "linear"
    assert manifest["sample_rate"] == 48_000
    assert manifest["channels"] == ["left", "right"]
    assert [path["name"] for path in manifest["paths"]] == list(PATHS)
    assert manifest["coefficients"] == {"type": "float64", "byte_order": "little-endian"}
    for path in manifest["paths"]:
        name = path["name"]
        assert (path["input"], path["speaker"]) == tuple(name.split("_to_"))
        raw = (tmp_path / path["file"]).read_bytes()
        assert path["taps"] * 8 == len(raw)
        assert path["sha256"] == hashlib.sha256(raw).hexdigest()
        # Tap 0 first, little-endian float64, read without the reader.
        assert numpy.array_equal(numpy.frombuffer(raw, "<f8"), getattr(fitted, name))
    timing = manifest["timing"]
    assert timing["lookahead"] == LOOKAHEAD
    assert timing["lookback"] == LOOKBACK
    assert timing["alignment"] == {"left": fitted.alignment[0], "right": fitted.alignment[1]}
    assert timing["lookahead_ms"] == LOOKAHEAD / 48
    assert manifest["configuration"] == CONFIGURATION
    assert manifest["configuration_id"] == configuration_id(CONFIGURATION)
    assert manifest["residual"] is None


def test_the_configuration_identity_is_the_sha256_of_its_canonical_json():
    reordered = {key: CONFIGURATION[key] for key in reversed(list(CONFIGURATION))}
    canonical = json.dumps(CONFIGURATION, sort_keys=True, separators=(",", ":"))

    assert configuration_id(reordered) == configuration_id(CONFIGURATION)
    assert configuration_id(CONFIGURATION) == (
        "sha256:" + hashlib.sha256(canonical.encode()).hexdigest()
    )
    assert configuration_id({**CONFIGURATION, "seed": 10}) != configuration_id(CONFIGURATION)


def test_paths_of_different_lengths_keep_their_own_lengths(tmp_path):
    filters = LinearFilters(
        left_to_left=[0.0, 0.0, 1.0, 0.25],
        right_to_right=[0.0, 0.0, 0.5],
        left_to_right=[0.125],
        right_to_left=[0.0, -0.5, 0.0, 0.0, 0.1],
        lookahead=2,
        sample_rate=48_000,
        alignment=(3, 0),
    )
    export_linear(filters, tmp_path, configuration={"fit": "by hand"})

    exported = read_runtime_export(tmp_path).filters

    for name in PATHS:
        assert numpy.array_equal(getattr(exported, name), getattr(filters, name)), name
    assert exported.lookback == filters.lookback == 2


@pytest.mark.parametrize(
    "tamper, reason",
    [
        (lambda m, d: m.update(version=2), "version 2"),
        (lambda m, d: m.update(format="something else"), "not a speaker-correction"),
        (lambda m, d: m["configuration"].update(seed=10), "configuration_id"),
        (lambda m, d: m["paths"].reverse(), "order"),
        (lambda m, d: (d / "left_to_right.f64").write_bytes(b"\0" * 8), "sha256"),
        (lambda m, d: m["coefficients"].update(type="float32"), "float64"),
        (lambda m, d: m["timing"].update(lookahead=10_000), "lookahead"),
        (lambda m, d: m.update(paths=list(PATHS)), "paths"),
        (lambda m, d: m.update(timing=[1]), "timing"),
    ],
)
def test_a_changed_or_unknown_export_is_refused(fitted, tmp_path, tamper, reason):
    export_linear(fitted, tmp_path, configuration=CONFIGURATION)
    manifest = json.loads((tmp_path / MANIFEST).read_text())
    tamper(manifest, tmp_path)
    (tmp_path / MANIFEST).write_text(json.dumps(manifest))

    with pytest.raises(ExportRefused, match=reason):
        read_runtime_export(tmp_path)


def test_the_alignment_reads_back_whatever_order_its_keys_are_in(fitted, tmp_path):
    export_linear(fitted, tmp_path, configuration=CONFIGURATION)
    manifest = json.loads((tmp_path / MANIFEST).read_text())
    left, right = fitted.alignment
    manifest["timing"]["alignment"] = {"right": right, "left": left}
    (tmp_path / MANIFEST).write_text(json.dumps(manifest))

    assert read_runtime_export(tmp_path).filters.alignment == fitted.alignment


def test_filters_without_a_sample_rate_or_a_bad_configuration_are_refused(fitted, tmp_path):
    unrated = LinearFilters(*(getattr(fitted, n) for n in PATHS), lookahead=LOOKAHEAD)
    with pytest.raises(ValueError, match="sample rate"):
        export_linear(unrated, tmp_path, configuration=CONFIGURATION)
    with pytest.raises(ValueError, match="JSON"):
        export_linear(fitted, tmp_path, configuration={"bad": float("nan")})
    assert not list(tmp_path.iterdir())


def test_the_frozen_linear_baseline_hands_over_its_filters_and_setting(fitted, tmp_path):
    setting = BaselineSetting(
        lookback_ms=LOOKBACK / 48, lookahead_ms=LOOKAHEAD / 48, linear_smoothing=0.5
    )
    baseline = TunedLinearBaseline(
        setting=setting, validation_scores={setting: 0.1}, filters=fitted
    )

    export_linear_baseline(baseline, tmp_path, configuration={"seed": 9})

    exported = read_runtime_export(tmp_path)
    for name in PATHS:
        assert numpy.array_equal(getattr(exported.filters, name), getattr(fitted, name))
    assert exported.kind == "linear"
    assert exported.residual is None
    assert exported.configuration == {
        "seed": 9,
        "corrector": "linear-only baseline",
        "lookback_ms": setting.lookback_ms,
        "lookahead_ms": setting.lookahead_ms,
        "linear_smoothing": 0.5,
    }


def _linear_baseline(corrector) -> LinearBaseline:
    return LinearBaseline(
        corrector=corrector,
        lookback_ms=LOOKBACK / 48,
        linear_smoothing=0.25,
        lookahead_ms=LOOKAHEAD / 48,
        validation_errors={(LOOKBACK / 48, 0.25): 0.1},
    )


def test_a_linear_baseline_hands_over_its_filters_and_setting(fitted, tmp_path):
    export_linear_baseline(_linear_baseline(fitted), tmp_path, configuration={"seed": 9})

    exported = read_runtime_export(tmp_path)
    for name in PATHS:
        assert numpy.array_equal(getattr(exported.filters, name), getattr(fitted, name)), name
    assert exported.filters.lookahead == fitted.lookahead
    assert exported.filters.alignment == fitted.alignment
    assert exported.kind == "linear"
    assert exported.residual is None
    assert exported.configuration == {
        "seed": 9,
        "corrector": "linear-only baseline",
        "lookback_ms": LOOKBACK / 48,
        "lookahead_ms": LOOKAHEAD / 48,
        "linear_smoothing": 0.25,
    }


def test_a_linear_baseline_of_one_path_is_refused(fitted, tmp_path):
    single = LinearCorrector(fitted.left_to_left, lookahead=LOOKAHEAD, sample_rate=48_000)

    with pytest.raises(ValueError, match="left_to_left, right_to_right, left_to_right"):
        export_linear_baseline(_linear_baseline(single), tmp_path)
    assert not list(tmp_path.iterdir())


def test_the_chosen_corrector_hands_over_its_linear_paths_and_names_its_residual(fitted, tmp_path):
    import torch

    from speaker_correction.joint_training import build_residual, initialize_corrector

    corrector = initialize_corrector(
        fitted, residual=build_residual("polynomial", order=3), speaker_gains=(1.5, 0.75)
    )
    with torch.no_grad():
        corrector.residual.coefficients[:] = torch.tensor([0.01, -0.02])
        corrector.linear["left_to_right"][3] += 0.125  # trained away from the baseline

    export_corrector(corrector, tmp_path, configuration={"seed": 9})

    exported = read_runtime_export(tmp_path, residual_allowed=True)
    trained = corrector.linear_filters()
    for name in PATHS:
        assert numpy.array_equal(getattr(exported.filters, name), getattr(trained, name)), name
    assert exported.filters.alignment == fitted.alignment
    assert exported.kind == "corrector"
    residual = exported.residual
    assert residual["kind"] == "polynomial"
    assert residual["architecture"] == "polynomial order=3"
    assert residual["parameters"]["speaker_gains"] == pytest.approx([1.5, 0.75])
    assert residual["parameters"]["power_time_constant_s"] == 0.8
    assert residual["weights"] is None
    assert residual["weights_sha256"].startswith("sha256:")
    assert exported.configuration["corrector"] == "joint"
    # A reader that runs the linear form only refuses it, never dropping the residual.
    with pytest.raises(ExportRefused, match="residual"):
        read_runtime_export(tmp_path)


def test_export_runtime_writes_a_generated_fit_to_the_documented_place(tmp_path, capsys):
    folder = tmp_path / "export"
    code = cli.main(
        [
            "export-runtime",
            "--output-dir",
            str(folder),
            "--seconds",
            "0.1",
            "--lookahead-ms",
            "1",
            "--lookback-ms",
            "0.5",
            "--room-length-s",
            "0.01",
        ]
    )

    assert code == 0
    exported = read_runtime_export(folder)
    assert exported.filters.lookahead == 48
    assert exported.filters.lookback == 24
    assert exported.filters.alignment != (0, 0)
    assert exported.configuration["fit"] == "generated"
    again = fit_generated(
        seed=0, seconds=0.1, lookahead_ms=1.0, lookback_ms=0.5, room_length_s=0.01
    )
    for name in PATHS:
        assert numpy.array_equal(getattr(exported.filters, name), getattr(again.filters, name))
    assert exported.configuration == again.configuration
    out = capsys.readouterr().out
    assert str(folder / MANIFEST) in out
    assert exported.configuration_id in out
    assert "round trip: identical" in out


def test_export_runtime_defaults_to_runs_runtime_export():
    assert cli.EXPORT_FOLDER.as_posix() == ".runs/runtime-export"
