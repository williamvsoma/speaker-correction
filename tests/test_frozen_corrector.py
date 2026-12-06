"""The freeze bundle and `load_frozen_corrector` (ADR 0002, P-24, P-05,
P-32): the one reference inference path the Stage 6 parity work and the
Stage 7 renderer read. Every bundle here is generated; nothing plays."""

import hashlib
import json
import shutil

import numpy
import pytest
import torch

from speaker_correction.baseline_bundle import (
    read_baseline_bundle,
    write_baseline_bundle,
)
from speaker_correction.cross_feed_cap import cross_feed_cap
from speaker_correction.frozen_corrector import (
    CONFIGURATION_FILE,
    CORRECTOR_FILE,
    FORMAT,
    FORMAT_VERSION,
    LINEAR_BASELINE_FILE,
    MATCHED_LINEAR_FILE,
    RECENT_POWER_RESET,
    FreezeRefused,
    FrozenCorrector,
    load_frozen_corrector,
    write_freeze_bundle,
)
from speaker_correction.joint_training import (
    Corrector,
    apply_corrector,
    build_residual,
    initialize_corrector,
)
from speaker_correction.precheck import SustainedLimits, cold_state, precheck
from speaker_correction.processed_output import InvalidProcessedOutput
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
GAINS = (0.8, 1.6)
LIMITS = SustainedLimits(
    woofer_fast=-11.0, woofer_slow=-14.0, tweeter_fast=-24.0, tweeter_slow=-27.0
)


def _room(delay: int, *reflections: tuple[int, float]) -> Room:
    response = numpy.zeros(ROOM_TAPS)
    response[delay] = 1.0
    for at, reflection in reflections:
        response[at] += reflection
    return Room(impulse_response=response, travel_delay=delay, sample_rate=SAMPLE_RATE)


def _fit(lookahead_ms: float, seed: int = 1) -> LinearFilters:
    return fit_linear(
        (_room(2, (5, 0.5), (11, 0.2)), _room(4, (7, -0.4))),
        generate_stereo_input(seed, 2_000),
        lookback_ms=4.0,
        lookahead_ms=lookahead_ms,
        sample_rate_hz=SAMPLE_RATE,
        linear_regularization=1e-4,
        alignment=(0, 3),
    )


@pytest.fixture(scope="module")
def baseline() -> LinearFilters:
    """The linear-only baseline: every path nonzero, the right speaker aligned
    3 samples later."""
    return _fit(2.0)


def _trained(baseline: LinearFilters, model: str = "tcn", **settings) -> Corrector:
    """A corrector as joint training leaves it: its own linear paths moved off
    the baseline, unequal speaker gains and a residual whose correction is not
    zero, set from a fixed generator (no training run, so the test is fast)."""
    corrector = initialize_corrector(
        baseline,
        residual=build_residual(model, seed=2, **settings),
        speaker_gains=GAINS,
        power_time_constant_s=0.004,
    )
    generator = torch.Generator().manual_seed(5)
    with torch.no_grad():
        for parameter in corrector.residual.parameters():
            parameter.copy_(0.3 * torch.randn(parameter.shape, generator=generator).double())
        for name in PATHS:
            corrector.linear[name].mul_(1.05).add_(
                1e-3 * torch.randn(corrector.linear[name].shape, generator=generator).double()
            )
    return corrector


@pytest.fixture(scope="module")
def corrector(baseline) -> Corrector:
    return _trained(baseline, "tcn", context_samples=12, model_options={"channels": 4})


def _input() -> numpy.ndarray:
    """Deterministic generated stereo: correlated channels, then silence, so
    the start, the body and the ringing tail all count."""
    music = generate_stereo_input(7, 1_500, rms=0.2)
    music[1] = 0.6 * music[1] - 0.4 * music[0]
    return numpy.concatenate([music, numpy.zeros((2, 300))], axis=1)


def _write(corrector, baseline, folder, **changes):
    settings = {"cross_feed": None, "effort_lambda": 1e-3, "effort_filter": "none"}
    settings.update(changes)
    return write_freeze_bundle(corrector, baseline, folder, **settings)


@pytest.fixture
def bundle(corrector, baseline, tmp_path):
    folder = tmp_path / "freeze"
    _write(corrector, baseline, folder)
    return folder


def _configuration(folder) -> dict:
    return json.loads((folder / CONFIGURATION_FILE).read_text())


def _rewrite(folder, configuration: dict) -> None:
    (folder / CONFIGURATION_FILE).write_text(json.dumps(configuration, indent=2))


def _rehash(folder, key: str) -> None:
    """Make the configuration's hash of `key`'s file match the file again, so
    only what the file holds is wrong."""
    configuration = _configuration(folder)
    entry = configuration["files"][key]
    entry["sha256"] = hashlib.sha256((folder / entry["file"]).read_bytes()).hexdigest()
    _rewrite(folder, configuration)


# The round trip.


def test_a_reloaded_bundle_reproduces_the_checkpoint_and_the_comparator_sample_for_sample(
    corrector, baseline, bundle
):
    x = _input()
    saved = apply_corrector(x, corrector)
    assert numpy.max(numpy.abs(saved - apply_linear(x, corrector.linear_filters()))) > 1e-3

    frozen = load_frozen_corrector(bundle)
    assert isinstance(frozen, FrozenCorrector)
    assert isinstance(frozen.corrector, Corrector)
    numpy.testing.assert_array_equal(apply_corrector(x, frozen.corrector), saved)
    numpy.testing.assert_array_equal(
        apply_linear(x, frozen.linear_comparator), apply_linear(x, baseline)
    )
    for name in PATHS:
        numpy.testing.assert_array_equal(
            getattr(frozen.linear_comparator, name), getattr(baseline, name)
        )
    assert frozen.corrector.speaker_gains == corrector.speaker_gains
    assert frozen.corrector.power_time_constant_s == 0.004
    assert frozen.corrector.alignment == (0, 3)
    # The reloaded corrector is a copy: it shares nothing with the saved one.
    assert frozen.corrector is not corrector
    with torch.no_grad():
        frozen.corrector.log_gains.add_(1.0)
    numpy.testing.assert_array_equal(apply_corrector(x, corrector), saved)


def test_a_polynomial_corrector_round_trips_too(baseline, tmp_path):
    corrector = _trained(baseline, "polynomial", order=4)
    _write(corrector, baseline, tmp_path / "freeze")
    frozen = load_frozen_corrector(tmp_path / "freeze")
    x = _input()
    numpy.testing.assert_array_equal(
        apply_corrector(x, frozen.corrector), apply_corrector(x, corrector)
    )
    assert frozen.configuration["model"]["kind"] == "polynomial"
    assert frozen.configuration["model"]["options"] == {"order": 4}


# The schema.


def test_the_configuration_records_every_field_and_hash(corrector, baseline, bundle):
    assert sorted(p.name for p in bundle.iterdir()) == sorted(
        [CONFIGURATION_FILE, LINEAR_BASELINE_FILE, CORRECTOR_FILE]
    )
    configuration = _configuration(bundle)
    assert configuration["format"] == FORMAT
    assert configuration["version"] == FORMAT_VERSION
    for key, name in (("linear_baseline", LINEAR_BASELINE_FILE), ("corrector", CORRECTOR_FILE)):
        assert configuration["files"][key] == {
            "file": name,
            "sha256": hashlib.sha256((bundle / name).read_bytes()).hexdigest(),
        }
    assert configuration["files"]["matched_linear"] is None
    assert configuration["sample_rate"] == SAMPLE_RATE
    assert configuration["effective_lookahead"] == {
        "samples": baseline.lookahead,
        "ms": baseline.lookahead * 1000 / SAMPLE_RATE,
    }
    assert configuration["lookback"] == baseline.lookback
    assert configuration["alignment"] == [0, 3]
    assert configuration["model"] == {
        "kind": "tcn",
        "context_samples": 12,
        "options": {"channels": 4},
        "architecture": corrector.residual.architecture,
    }
    assert configuration["weights"] == "shared"
    assert configuration["speaker_gains"] == list(corrector.speaker_gains)
    assert configuration["speaker_gains"] == pytest.approx(list(GAINS), rel=1e-12)
    assert configuration["recent_power"] == {
        "time_constant_s": 0.004,
        "reset": RECENT_POWER_RESET,
    }
    assert configuration["joint_module"] is None
    assert configuration["caps"] == {
        "cross_feed": None,
        "boost": {"effort_lambda": 1e-3, "effort_filter": "none"},
    }
    assert configuration["linear_comparator"] == "linear-baseline"
    assert configuration["baseline_sha256"] is None


def test_the_matched_linear_filters_can_be_the_comparator(baseline, tmp_path):
    """A corrector at a shorter lookahead than the baseline's, compared
    against linear filters fitted at its own timing."""
    corrector = _trained(_fit(1.0), "tcn", context_samples=6)
    matched = _fit(1.0, seed=3)
    folder = _write(
        corrector,
        baseline,
        tmp_path / "freeze",
        matched_linear=matched,
        linear_comparator="matched-linear",
    )
    assert (folder / MATCHED_LINEAR_FILE).is_file()
    frozen = load_frozen_corrector(folder)
    x = _input()
    numpy.testing.assert_array_equal(
        apply_linear(x, frozen.linear_comparator), apply_linear(x, matched)
    )
    numpy.testing.assert_array_equal(
        apply_linear(x, frozen.linear_baseline), apply_linear(x, baseline)
    )
    numpy.testing.assert_array_equal(
        apply_corrector(x, frozen.corrector), apply_corrector(x, corrector)
    )
    assert frozen.configuration["effective_lookahead"]["samples"] == 8
    assert frozen.linear_baseline.lookahead == 16

    # The matched filters are matched to the corrector's timing.
    with pytest.raises(ValueError, match="lookahead"):
        _write(corrector, baseline, tmp_path / "other", matched_linear=baseline)
    with pytest.raises(ValueError, match="give them"):
        _write(corrector, baseline, tmp_path / "other", linear_comparator="matched-linear")


def test_a_corrector_started_from_the_stage_3_bundle_keeps_its_npz(baseline, tmp_path):
    stage_3 = tmp_path / "stage-3"
    write_baseline_bundle(
        baseline,
        stage_3,
        fit={"lookback_ms": 4.0},
        output={"effort_lambda": 1e-3},
        target_sha256="a" * 64,
        forward_model_sha256="b" * 64,
        validation_take_ids=["v-01"],
    )
    frozen_baseline = read_baseline_bundle(stage_3)
    corrector = initialize_corrector(stage_3, residual=build_residual("tcn", context_samples=4))
    folder = _write(corrector, frozen_baseline, tmp_path / "freeze")
    assert (folder / LINEAR_BASELINE_FILE).read_bytes() == (
        stage_3 / "linear-baseline.npz"
    ).read_bytes()
    frozen = load_frozen_corrector(folder)
    assert frozen.corrector.baseline_sha256 == frozen_baseline.filters_sha256
    assert frozen.configuration["baseline_sha256"] == frozen_baseline.filters_sha256
    x = _input()
    numpy.testing.assert_array_equal(
        apply_corrector(x, frozen.corrector), apply_linear(x, baseline)
    )

    # Another baseline than the one the corrector started from is refused.
    with pytest.raises(ValueError, match="started from the frozen baseline"):
        _write(corrector, _fit(2.0, seed=4), tmp_path / "other")


# Refusals: a missing file, a hash that differs, a component it cannot load.


@pytest.mark.parametrize("name", [CONFIGURATION_FILE, LINEAR_BASELINE_FILE, CORRECTOR_FILE])
def test_a_missing_file_is_refused(bundle, name):
    (bundle / name).unlink()
    with pytest.raises(FreezeRefused, match="there is no"):
        load_frozen_corrector(bundle)


def test_a_missing_matched_linear_file_is_refused(baseline, tmp_path):
    corrector = _trained(baseline)
    folder = _write(corrector, baseline, tmp_path / "freeze", matched_linear=_fit(2.0, seed=3))
    (folder / MATCHED_LINEAR_FILE).unlink()
    with pytest.raises(FreezeRefused, match=f"there is no {MATCHED_LINEAR_FILE}"):
        load_frozen_corrector(folder)


@pytest.mark.parametrize("name", [LINEAR_BASELINE_FILE, CORRECTOR_FILE])
def test_a_file_whose_hash_differs_is_refused(bundle, name):
    raw = bytearray((bundle / name).read_bytes())
    raw[len(raw) // 2] ^= 0x01
    (bundle / name).write_bytes(bytes(raw))
    with pytest.raises(FreezeRefused, match=f"{name} does not match its sha256"):
        load_frozen_corrector(bundle)


def test_a_configuration_hash_that_differs_is_refused(bundle):
    configuration = _configuration(bundle)
    configuration["files"]["corrector"]["sha256"] = "0" * 64
    _rewrite(bundle, configuration)
    with pytest.raises(FreezeRefused, match="does not match its sha256"):
        load_frozen_corrector(bundle)


class _Code:
    """An object torch would have to unpickle by running code."""


def _save(folder, value) -> None:
    torch.save(value, folder / CORRECTOR_FILE)
    _rehash(folder, "corrector")


def _checkpoint(folder) -> dict:
    return torch.load(folder / CORRECTOR_FILE, weights_only=True)


@pytest.mark.parametrize(
    "change, problem",
    [
        (lambda c: b"not a checkpoint", "not a file of plain tensors"),
        (lambda c: {**c, "code": _Code()}, "not a file of plain tensors"),
        (lambda c: c["tensors"], "tensors and settings"),
        (
            lambda c: {**c, "tensors": {k: v.float() for k, v in c["tensors"].items()}},
            "must be float64",
        ),
        (
            lambda c: {
                **c,
                "tensors": {k: v for k, v in c["tensors"].items() if k != "log_gains"},
            },
            "does not fit the configured corrector",
        ),
        (
            lambda c: {**c, "tensors": {**c["tensors"], "extra": torch.zeros(1).double()}},
            "does not fit the configured corrector",
        ),
        (
            lambda c: {
                **c,
                "tensors": {
                    **c["tensors"],
                    "residual.output.weight": torch.zeros(1, 5, 1).double(),
                },
            },
            "does not fit the configured corrector",
        ),
        (
            lambda c: {
                **c,
                "tensors": {k: v for k, v in c["tensors"].items() if k != "linear.left_to_right"},
            },
            "left_to_right path",
        ),
        (lambda c: {**c, "settings": {**c["settings"], "alignment": [3, 0]}}, "was saved with"),
    ],
)
def test_a_corrector_file_it_cannot_load_is_refused(bundle, change, problem):
    checkpoint = _checkpoint(bundle)
    changed = change(checkpoint)
    if isinstance(changed, bytes):
        (bundle / CORRECTOR_FILE).write_bytes(changed)
        _rehash(bundle, "corrector")
    else:
        _save(bundle, changed)
    with pytest.raises(FreezeRefused, match=problem):
        load_frozen_corrector(bundle)


def test_a_linear_file_it_cannot_load_is_refused(bundle):
    (bundle / LINEAR_BASELINE_FILE).write_bytes(b"PK not an npz")
    _rehash(bundle, "linear_baseline")
    with pytest.raises(FreezeRefused, match="not a NumPy npz"):
        load_frozen_corrector(bundle)
    buffer = bundle / "extra.npz"
    numpy.savez(buffer, left_to_left=numpy.zeros(3))
    shutil.move(buffer, bundle / LINEAR_BASELINE_FILE)
    _rehash(bundle, "linear_baseline")
    with pytest.raises(FreezeRefused, match="must hold the four paths"):
        load_frozen_corrector(bundle)


def _edit(path: str, value):
    def edit(configuration):
        *parents, last = path.split(".")
        table = configuration
        for key in parents:
            table = table[key]
        if value is _DELETE:
            del table[last]
        else:
            table[last] = value

    return edit


_DELETE = object()


@pytest.mark.parametrize(
    "edit, problem",
    [
        (_edit("format", "something else"), "the format"),
        (_edit("version", 2), "the version"),
        (_edit("weights", "split"), "split"),
        (_edit("weights", "both"), "the weights must be one of"),
        (_edit("joint_module", {"kind": "tcn"}), "joint module"),
        (_edit("joint_module", _DELETE), "whether there is a joint module"),
        (_edit("model.kind", "gru"), "not one this reader can build"),
        (_edit("model.kind", ["tcn"]), "the model must give"),
        (_edit("model.kind", {"tcn": 1}), "the model must give"),
        (_edit("model.options", {"channels": 5}), "build"),
        (_edit("model.options", {"wings": 2}), "cannot be built"),
        (_edit("model.options", {"channels": 10**12}), "cannot be built"),
        (_edit("model.architecture", "tcn channels=9"), "the configuration says"),
        (_edit("speaker_gains", [1.0, 1.0]), "speaker gains"),
        (_edit("speaker_gains", [1.0, -1.0]), "two numbers above 0"),
        (_edit("recent_power.reset", "never"), "reset"),
        (_edit("recent_power.time_constant_s", 0.8), "was saved with"),
        (_edit("alignment", [3, 0]), "was saved with"),
        (_edit("sample_rate", 16_000), "effective lookahead"),
        (_edit("effective_lookahead", {"samples": 8, "ms": 1.0}), "was saved with"),
        (_edit("lookback", 2), "lookback"),
        (_edit("linear_comparator", "matched-linear"), "there are none"),
        (_edit("linear_comparator", "bypass"), "linear comparator"),
        (_edit("caps.cross_feed", {"mode": "strict"}), "cross-feed cap"),
        (_edit("caps.boost", {"effort_lambda": -1.0, "effort_filter": "none"}), "boost cap"),
        (_edit("caps.boost.effort_filter", {"a": 1}), "boost cap"),
        (_edit("caps.boost.effort_lambda", True), "boost cap"),
        (_edit("caps", _DELETE), "caps"),
        (_edit("baseline_sha256", "0" * 64), "frozen baseline"),
        (_edit("files.linear_baseline.file", "../linear-baseline.npz"), "linear_baseline"),
        (_edit("files.matched_linear", _DELETE), "components"),
    ],
)
def test_a_configuration_it_cannot_take_is_refused(bundle, edit, problem):
    configuration = _configuration(bundle)
    edit(configuration)
    _rewrite(bundle, configuration)
    with pytest.raises(FreezeRefused, match=problem):
        load_frozen_corrector(bundle)


def test_a_configuration_that_is_not_json_is_refused(bundle):
    (bundle / CONFIGURATION_FILE).write_text("{")
    with pytest.raises(FreezeRefused, match="not JSON"):
        load_frozen_corrector(bundle)


def test_the_writer_refuses_a_residual_it_could_not_build_again(baseline, tmp_path):
    corrector = _trained(baseline)
    corrector.residual.settings = None
    with pytest.raises(ValueError, match="build_residual"):
        _write(corrector, baseline, tmp_path / "freeze")
    assert not (tmp_path / "freeze").exists()


# The cross-feed cap.


@pytest.fixture(scope="module")
def capped() -> LinearFilters:
    """A fit within the strict cross-feed cap."""
    return fit_linear(
        (_room(2, (5, 0.5), (11, 0.2)), _room(4, (7, -0.4))),
        generate_stereo_input(1, 2_000),
        lookback_ms=4.0,
        lookahead_ms=2.0,
        sample_rate_hz=SAMPLE_RATE,
        linear_regularization=1e-4,
        alignment=(0, 3),
        cross_feed_cap=cross_feed_cap("strict"),
    )


@pytest.fixture
def capped_bundle(capped, tmp_path):
    corrector = initialize_corrector(capped, residual=build_residual("polynomial"))
    return _write(corrector, capped, tmp_path / "capped", cross_feed=cross_feed_cap("strict"))


def test_filters_within_the_cap_load_and_filters_beyond_it_are_refused(
    baseline, capped_bundle, tmp_path
):
    cap = cross_feed_cap("strict")
    folder = capped_bundle
    frozen = load_frozen_corrector(folder)
    assert frozen.configuration["caps"]["cross_feed"]["mode"] == "strict"
    assert frozen.configuration["caps"]["cross_feed"]["tolerance"] == 1e-4

    # The uncapped fit is beyond it: the writer refuses, and so does the
    # loader when the cap is written into an uncapped bundle's configuration.
    uncapped = initialize_corrector(baseline, residual=build_residual("polynomial"))
    with pytest.raises(ValueError, match="exceed the strict cross-feed cap"):
        _write(uncapped, baseline, tmp_path / "uncapped", cross_feed=cap)
    folder = _write(uncapped, baseline, tmp_path / "uncapped")
    configuration = _configuration(folder)
    configuration["caps"]["cross_feed"] = _configuration(tmp_path / "capped")["caps"]["cross_feed"]
    _rewrite(folder, configuration)
    with pytest.raises(FreezeRefused, match="exceed the strict cross-feed cap"):
        load_frozen_corrector(folder)


@pytest.mark.parametrize(
    "field, value",
    [
        ("mode", ["strict"]),
        ("mode", {"strict": 1}),
        ("mode", "tight"),
        ("bass_cap_db", "3"),
        ("bass_cap_db", []),
        ("bass_edge_hz", None),
        ("distance_m", None),
        ("distance_m", "1.0"),
        ("distance_m", []),
        ("distance_m", {}),
        ("distance_m", True),
        ("distance_m", 1e300),
        ("cube_m", None),
        ("speaker_angle_deg", {}),
        ("speed_of_sound_m_s", []),
        ("tolerance", None),
        ("tolerance", "1e-4"),
    ],
)
def test_a_malformed_cross_feed_cap_is_refused(capped_bundle, field, value):
    configuration = _configuration(capped_bundle)
    configuration["caps"]["cross_feed"][field] = value
    _rewrite(capped_bundle, configuration)
    with pytest.raises(FreezeRefused, match="cross-feed cap"):
        load_frozen_corrector(capped_bundle)


# What this path supplies for playback passes the pre-check first.


def test_what_is_rendered_for_playback_passes_the_pre_check_first(corrector, bundle):
    frozen = load_frozen_corrector(bundle)
    x = _input()
    for version, drives in (
        ("corrector", apply_corrector(x, corrector)),
        ("linear", apply_linear(x, frozen.linear_comparator)),
    ):
        check = frozen.render(x, version, limits=LIMITS)
        assert check.valid
        numpy.testing.assert_array_equal(check.for_playback(), drives.T)
        assert check.verdict == precheck(drives.T, SAMPLE_RATE, LIMITS)

    # Too loud: refused, its samples kept, nothing for playback.
    loud = frozen.render(8 * x, limits=LIMITS)
    assert not loud.valid
    assert any(f.limit == "sample peak" for f in loud.failures)
    with pytest.raises(InvalidProcessedOutput):
        loud.for_playback()
    # The playback history is the caller's and is judged from.
    warm = frozen.render(x, limits=LIMITS, state=cold_state(SAMPLE_RATE))
    assert warm.verdict == precheck(apply_corrector(x, corrector).T, SAMPLE_RATE, LIMITS)
    with pytest.raises(ValueError, match="render"):
        frozen.render(x, "bypass")
