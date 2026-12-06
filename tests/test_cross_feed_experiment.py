"""The cross-feed sensitivity check (D-26, Q-05, P-23) is a queued experiment:
its `run.py`, called as the job runner calls it, fits strict, loose and
uncapped linear filters (and the strict one with a bass cap) through one
forward model, scores them on the same validation takes overall and in the
80-250 Hz band, and probes each fit's outputs with one input at a time."""

import json
import math
import subprocess
import sys
import tomllib
from pathlib import Path

import numpy
import pytest

from speaker_correction.cross_feed_cap import cross_feed_cap
from speaker_correction.cross_feed_comparison import (
    band_mean_square,
    output_excess,
    probe_outputs,
)
from speaker_correction.simulation import LinearFilters

EXPERIMENT = Path(__file__).resolve().parents[1] / "experiments" / "cross-feed"

# One training position: one mic leaves each input's split between the two
# speakers open, so the uncapped fit puts cross-feed at every frequency,
# above the upper limit too.
TINY = """
seed = 1
sample_rate = 8000
fits = ["strict", "loose", "none"]

[geometry]
distance_m = 1.2
cube_m = 0.3
speaker_angle_deg = 30.0
bass_edge_hz = 80.0

[bass_cap]
fit = "strict"
cap_db = -33.0

[scoring]
band_hz = [80.0, 250.0]

[volume]
seed = 7
length_s = 0.02
reflections = 4

[positions]
long = ["T0"]

[positions.training]
T0 = [0.0, 0.0, 0.0]

[positions.validation]
H1 = [0.075, 0.075, 0.0]
H2 = [-0.075, 0.0, -0.075]

[speakers]
distortion_left = [0.3]
distortion_right = []
bass_rolloff_hz = 60.0

[takes]
levels = { "L-26" = 0.05, "L-20" = 0.1 }
long_samples = 1600
short_samples = 800

[forward_model]
room_taps = 160
driver_order = 2
iterations = 5

[corrector]
lookahead_ms = 5.0
lookback_ms = 20.0
linear_regularization = 1e-6
effort_lambda = 0.01
cross_feed_tolerance_db = -80.0

[training]
steps = 2
learning_rate = 1e-3
"""

ARMS = ["strict", "loose", "none", "strict+bass-cap"]


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    folder = tmp_path_factory.mktemp("cross-feed")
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
    return json.loads((output / "result.json").read_text()), output, finished.stdout


@pytest.fixture(scope="module")
def result(run):
    return run[0]


def test_the_experiment_is_queued_with_its_script_and_normal_configuration():
    assert tomllib.loads((EXPERIMENT / "job.toml").read_text()) == {"queued": True}
    config = tomllib.loads((EXPERIMENT / "config.toml").read_text())
    assert config["fits"] == ["strict", "loose", "none"]
    assert config["bass_cap"]["fit"] == "strict"
    assert config["scoring"]["band_hz"] == [80.0, 250.0]
    # The documented geometry: 1.2 m, a 30 cm cube, ±30°.
    assert config["geometry"] == {
        "distance_m": 1.2,
        "cube_m": 0.3,
        "speaker_angle_deg": 30.0,
        "bass_edge_hz": 80.0,
    }
    assert config["sample_rate"] / 2 > 2 * 514
    assert len(config["positions"]["training"]) > 1
    assert not set(config["positions"]["validation"]) & set(config["positions"]["training"])


def test_the_result_names_the_experiment_and_every_setting(result):
    assert result["name"] == "cross-feed"
    setting = result["setting"]
    assert setting["arms"] == ARMS
    assert setting["limits_hz"]["upper_limit"] == pytest.approx(514, abs=1)
    assert setting["limits_hz"]["taper_start"] == pytest.approx(257, abs=0.5)
    assert setting["cross_feed_tolerance"] == pytest.approx(1e-4)
    fitting = result["fitting"]
    assert fitting["none"]["cap"]["given_to_fit"] is False
    assert fitting["strict"]["cap"]["cap_db"] == -33.0
    assert fitting["loose"]["cap"]["cap_db"] == -20.0
    assert fitting["strict"]["cap"]["bass_cap_db"] is None
    assert fitting["strict+bass-cap"]["cap"]["bass_cap_db"] == -33.0


def test_every_fit_is_scored_per_take_and_position_overall_and_in_the_band(result):
    metrics = result["metrics"]
    takes = result["takes"]
    ids = [t["take_id"] for t in takes]
    assert ids and len(set(ids)) == len(ids) == result["setting"]["validation_takes"]
    assert {t["position"] for t in takes} == {"H1", "H2"}
    for take in takes:
        assert set(take["errors"]) == {*ARMS, "bypass"}
        for errors in take["errors"].values():
            assert set(errors) == {"total", "band"}
            # The band is part of the whole residual.
            assert 0 < errors["band"] < errors["total"]
    for name in (*ARMS, "bypass"):
        for measure in ("total", "band"):
            mean = numpy.mean([t["errors"][name][measure] for t in takes])
            assert metrics["mean_db"][name][measure] == pytest.approx(10 * math.log10(mean))
        assert set(metrics["by_position_db"][name]) == {"H1", "H2"}


def test_differences_are_paired_on_the_take_with_their_variation_kept(result):
    differences = result["metrics"]["differences_db"]
    assert set(differences) == {
        "strict - none",
        "loose - none",
        "strict - loose",
        "strict+bass-cap - strict",
    }
    takes = result["takes"]
    for pair, rows in differences.items():
        a, b = pair.split(" - ")
        for measure in ("total", "band"):
            paired = [
                10 * math.log10(t["errors"][a][measure] / t["errors"][b][measure]) for t in takes
            ]
            summary = rows["all"][measure]
            assert summary["paired"] == pytest.approx(paired)
            assert summary["mean"] == pytest.approx(numpy.mean(paired))
            assert summary["std"] == pytest.approx(numpy.std(paired, ddof=1))
            assert summary["min"] == pytest.approx(min(paired))
            assert summary["max"] == pytest.approx(max(paired))
            for position in ("H1", "H2"):
                here = rows["by_position"][position][measure]
                assert here["takes"] == sum(t["position"] == position for t in takes)
    p23 = result["metrics"]["p23"]
    assert p23["band_hz"] == [80.0, 250.0]
    assert set(p23["by_fit"]) == {"strict", "loose"}
    assert p23["by_fit"]["strict"]["capped_over_uncapped_db"] == pytest.approx(
        differences["strict - none"]["all"]["band"]["mean"]
    )


def test_capped_fits_are_within_the_enforcement_tolerance_at_both_outputs(result):
    cross_feed = result["metrics"]["cross_feed"]
    for arm in ("strict", "loose", "strict+bass-cap"):
        assert cross_feed[arm]["within_cap"] is True
        assert cross_feed[arm]["excess_at_outputs"] <= 0
        assert cross_feed[arm]["excess_on_filters"] <= 0
        for direction in ("left", "right"):
            above = cross_feed[arm]["regions"][direction]["above_upper_limit"]
            # No cross path above the upper limit: the opposite output stays
            # under the -80 dB floor there.
            assert above["largest_opposite_db"] is None or above["largest_opposite_db"] <= -80
    assert "within_cap" not in cross_feed["none"]
    # The bass cap holds the bass: under -33 dB re the direct output plus floor.
    for direction in ("left", "right"):
        bass = cross_feed["strict+bass-cap"]["regions"][direction]["below_bass_edge"]
        assert bass["power_ratio_db"] is None or bass["power_ratio_db"] < -30


def test_the_uncapped_fit_puts_cross_feed_above_the_upper_limit_in_both_directions(result):
    # The fixture's one mic position leaves the split open, so the uncapped
    # optimiser uses both speakers there: its opposite output above 514 Hz
    # is far above the capped fits' floor, and visible on the curves.
    regions = result["metrics"]["cross_feed"]["none"]["regions"]
    curves = result["curves"]
    upper = curves["limits_hz"]["upper_limit"]
    above = [i for i, f in enumerate(curves["frequency_hz"]) if f > upper]
    for direction in ("left", "right"):
        assert regions[direction]["above_upper_limit"]["power_ratio_db"] > -20
        values = [curves["opposite_to_direct_db"]["none"][direction][i] for i in above]
        assert sum(v is not None and v > -20 for v in values) > len(values) / 2
        strict = [curves["opposite_to_direct_db"]["strict"][direction][i] for i in above]
        assert all(v is None or v < -40 for v in strict)


def test_the_plot_draws_both_directions_and_the_cap_curves(run):
    result, output, stdout = run
    svg = (output / "plot.svg").read_text()
    assert svg.startswith("<svg")
    assert "left input alone" in svg and "right input alone" in svg
    for arm in ARMS:
        assert f"<title>{arm}</title>" in svg
        if arm != "none":
            assert f"<title>cap: {arm}</title>" in svg
    curves = result["curves"]
    assert set(curves["caps_db"]) == {"strict", "loose", "strict+bass-cap"}
    assert len(curves["caps_db"]["strict"]) == len(curves["frequency_hz"])
    assert "uncapped opposite over direct above the upper limit" in stdout


def test_the_probe_reads_a_planted_ratio_and_the_band_measure_adds_up():
    rate = 8000
    direct = numpy.zeros(64)
    direct[3] = 1.0
    cross = numpy.zeros(64)
    cross[10] = 0.1  # -20 dB at every frequency
    filters = LinearFilters(direct, direct * 0.5, cross, cross * 0.01, 3, rate, (2, 0))
    probe = probe_outputs(filters)
    assert numpy.allclose(probe["left"]["opposite"] / probe["left"]["direct"], 0.1)
    assert numpy.allclose(probe["right"]["opposite"] / probe["right"]["direct"], 0.002)
    loose = cross_feed_cap("loose")
    # The left input's flat -20 dB cross-feed breaks the loose cap's taper and
    # the no-cross-path band; the exempt bass is not counted.
    assert output_excess(probe, loose, 1e-4) == pytest.approx(0.1 - 1e-4)
    noise = numpy.random.default_rng(0).normal(size=4000)
    parts = [band_mean_square(noise, rate, b) for b in ((0, 80), (80, 250), (250, 4001))]
    assert sum(parts) == pytest.approx(numpy.mean(noise**2))
