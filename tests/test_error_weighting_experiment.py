"""The error-weighting comparison (Q-10, P-02) is a queued experiment: its
`run.py`, called as the job runner calls it, trains the same small TCN with no
weighting, ISO 226 and auditory bands, and scores every fit on the same
validation takes with every measure."""

import json
import math
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from speaker_correction.weighting_comparison import MEASURES, WEIGHTINGS

EXPERIMENT = Path(__file__).resolve().parents[1] / "experiments" / "error-weighting"

TINY = """
seed = 1
sample_rate = 8000
weightings = ["none", "iso226", "erb"]
listening_level_phon = 75.0
band_floor_db = -60.0

[volume]
seed = 7
length_s = 0.02
reflections = 4

[positions]
long = ["T0"]

[positions.training]
T0 = [0.0, 0.0, 0.0]
T1 = [0.15, 0.15, 0.15]
T2 = [-0.15, -0.15, 0.15]

[positions.validation]
H1 = [0.075, 0.075, 0.0]
H2 = [-0.075, 0.0, -0.075]

[speakers]
distortion_left = [0.3, 0.15]
distortion_right = [-0.2]
bass_rolloff_hz = 200.0

[takes]
levels = { "L-20" = 0.1 }
long_samples = 1200
short_samples = 400

[forward_model]
room_taps = 48
driver_order = 3
iterations = 5

[corrector]
lookahead_ms = 1.0
lookback_ms = 4.0
linear_regularization = 1e-6
effort_lambda = 0.01
context_samples = 4
channels = 2
residual_seed = 0

[training]
steps = 2
linear_learning_rate = 1e-5
residual_learning_rate = 1e-3
gain_learning_rate = 1e-3
"""


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    folder = tmp_path_factory.mktemp("error-weighting")
    config = folder / "tiny.toml"
    config.write_text(TINY)
    output = folder / "output"
    finished = subprocess.run(
        [
            sys.executable,
            str(EXPERIMENT / "run.py"),
            "--config",
            str(config),
            "--output-dir",
            str(output),
            "--device",
            "cpu",
        ],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert finished.returncode == 0, finished.stderr
    return json.loads((output / "result.json").read_text())


def test_the_experiment_is_queued_with_its_script_and_normal_configuration():
    assert tomllib.loads((EXPERIMENT / "job.toml").read_text()) == {"queued": True}
    config = tomllib.loads((EXPERIMENT / "config.toml").read_text())
    assert config["weightings"] == list(WEIGHTINGS)
    assert 20 <= config["listening_level_phon"] <= 90
    # A constrained setting: finite lookahead, an effort penalty, several
    # training positions and validation positions apart from them.
    assert config["corrector"]["lookahead_ms"] > 0
    assert config["corrector"]["effort_lambda"] > 0
    assert len(config["positions"]["training"]) > 1
    assert config["positions"]["validation"]
    assert not set(config["positions"]["validation"]) & set(config["positions"]["training"])


def test_the_result_names_the_experiment_and_holds_the_comparison_matrix(result):
    assert result["name"] == "error-weighting"
    metrics = result["metrics"]
    assert metrics["fits"] == list(WEIGHTINGS)
    assert metrics["measures"] == list(MEASURES)
    # Every fit, and the bypass reference, has every measure.
    for name in (*WEIGHTINGS, "bypass"):
        for measure in MEASURES:
            value = metrics["matrix"][name][measure]
            assert math.isfinite(value) and value > 0
            assert metrics["matrix_db"][name][measure] == pytest.approx(10 * math.log10(value))


def test_every_fit_is_scored_on_the_same_validation_takes(result):
    # No self-reported flag stands in for the check: the result's takes are it.
    assert "same_takes" not in result["metrics"]
    assert "scored_takes" not in result["metrics"]
    # Only validation takes, at the validation positions, each scored once.
    takes = result["takes"]
    ids = [t["take_id"] for t in takes]
    assert ids and len(set(ids)) == len(ids)
    assert {t["position"] for t in takes} == {"H1", "H2"}
    assert len(takes) == result["setting"]["validation_takes"]
    # Every take holds an error for every fit and the bypass on every measure.
    for take in takes:
        assert set(take["errors"]) == {*WEIGHTINGS, "bypass"}
        for errors in take["errors"].values():
            assert set(errors) == set(MEASURES)
            assert all(math.isfinite(v) and v > 0 for v in errors.values())


def test_differences_are_matched_by_position_and_take(result):
    metrics = result["metrics"]
    takes = result["takes"]
    assert set(metrics["differences_db"]) == {"iso226 - none", "erb - none", "erb - iso226"}
    difference = metrics["differences_db"]["erb - none"]
    assert set(difference) == {"H1", "H2"}
    for position, by_measure in difference.items():
        here = [t for t in takes if t["position"] == position]
        for measure in MEASURES:
            paired = [
                10 * math.log10(t["errors"]["erb"][measure] / t["errors"]["none"][measure])
                for t in here
            ]
            summary = by_measure[measure]
            assert summary["takes"] == len(here)
            assert summary["mean"] == pytest.approx(sum(paired) / len(paired))
            assert summary["min"] == pytest.approx(min(paired))
            assert summary["max"] == pytest.approx(max(paired))
    # Each fit's error at each validation position.
    for name in (*WEIGHTINGS, "bypass"):
        assert set(metrics["by_position_db"][name]) == {"H1", "H2"}


def test_the_band_errors_cover_every_auditory_band(result):
    bands = result["metrics"]["band_error_db"]
    centres = bands["centres_hz"]
    assert len(centres) == result["setting"]["erb_bands"]
    assert centres == sorted(centres) and centres[0] == pytest.approx(20.0)
    for name in (*WEIGHTINGS, "bypass"):
        assert len(bands[name]) == len(centres)
        assert any(value is not None for value in bands[name])


def test_the_fits_share_everything_but_the_objective(result):
    setting = result["setting"]
    assert setting["listening_level_phon"] == 75.0
    assert setting["training_positions"] == ["T0", "T1", "T2"]
    assert setting["validation_positions"] == ["H1", "H2"]
    training = result["training"]
    assert set(training) == set(WEIGHTINGS)
    architectures = {fit["architecture"] for fit in training.values()}
    assert len(architectures) == 1 and "tcn" in architectures.pop()
    assert {fit["parameters"] for fit in training.values()} == {training["none"]["parameters"]}
    assert {fit["effective_context"] for fit in training.values()} == {4}
    for fit in training.values():
        assert fit["device"].startswith("cpu")
        assert math.isfinite(fit["loss_start"]) and math.isfinite(fit["loss_end"])
