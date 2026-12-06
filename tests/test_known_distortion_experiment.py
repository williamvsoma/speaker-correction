"""The known-distortion run (P-09, P-03, P-05, P-32, D-04) is a queued
experiment: its `run.py`, called as the job runner calls it, aligns the
speakers, fits the forward model, trains Route A's corrector through it from
the aligned least-squares start, tunes the linear-only baseline on validation,
then opens one locked batch and scores bypass, linear and joint on the
simulator's truth, with the planted distortion and what remains of it kept
apart."""

import dataclasses
import json
import math
import subprocess
import sys
import tomllib
from pathlib import Path

import numpy
import pytest
import torch

from speaker_correction.alignment import estimate_arrival_times
from speaker_correction.joint_training import build_residual, initialize_corrector
from speaker_correction.known_distortion import (
    METHODS,
    distortion_by_method,
    run_known_distortion,
    whitened,
)
from speaker_correction.shared_target import (
    TargetSettings,
    synthetic_bass_rolloff,
    with_bass_rolloff,
)
from speaker_correction.simulated_scoring import score_simulated_corrector
from speaker_correction.simulated_takes import PositionGroups, generate_simulated_takes, sweep
from speaker_correction.simulation import (
    Room,
    SpeakerDistortion,
    apply_linear,
    generate_listening_volume,
    no_stereo_correction,
    simulate_room,
)

EXPERIMENT = Path(__file__).resolve().parents[1] / "experiments" / "known-distortion"

TINY = """
seed = 1
sample_rate = 8000
weighting = "none"

[volume]
seed = 7
length_s = 0.02
reflections = 4

[positions]
long = ["T0"]
reference = "T0"

[positions.training]
T0 = [0.1, 0.05, 0.0]
T1 = [0.15, 0.15, 0.15]
T2 = [-0.15, -0.15, 0.15]

[positions.validation]
H1 = [0.075, 0.075, 0.0]

[positions.locked_test]
L1 = [-0.075, 0.0, -0.075]
L2 = [0.0, -0.075, 0.075]

[speakers]
distortion_left = [0.3, 0.15]
distortion_right = [-0.2]
bass_rolloff_hz = 45.0

[takes]
levels = { "L-26" = 0.05, "L-14" = 0.2 }
long_samples = 3000
short_samples = 2000

[fresh]
seed = 11
excerpts = 2
samples = 600

[forward_model]
room_taps = 160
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
steps = 3
linear_learning_rate = 1e-5
residual_learning_rate = 1e-3
gain_learning_rate = 1e-3
profile_repeats = 1

[linear_baseline]
lookbacks_ms = [2.0, 4.0]
smoothings = [0.0]
steps = 2
learning_rate = 1e-3
"""


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    folder = tmp_path_factory.mktemp("known-distortion")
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


# The queued experiment and its representative GPU workload.


def test_the_experiment_is_queued_with_its_script_and_its_gpu_workload():
    assert tomllib.loads((EXPERIMENT / "job.toml").read_text()) == {"queued": True}
    config = tomllib.loads((EXPERIMENT / "config.toml").read_text())
    # The representative workload: 48 kHz, several training positions, held-out
    # validation and locked test positions apart from them, a TCN with its
    # context, and the full training budget.
    assert config["sample_rate"] == 48_000
    training = set(config["positions"]["training"])
    assert len(training) > 1
    assert config["positions"]["validation"] and config["positions"]["locked_test"]
    assert not training & set(config["positions"]["validation"])
    assert not training & set(config["positions"]["locked_test"])
    assert config["corrector"]["context_samples"] >= 32
    assert config["training"]["steps"] >= 1000
    # The baseline searches under the joint corrector's one lookahead.
    assert "lookaheads_ms" not in config["linear_baseline"]
    assert config["speakers"]["distortion_left"] and config["speakers"]["distortion_right"]
    # The tiny CPU fixture is not the queued workload.
    tiny = tomllib.loads(TINY)
    assert tiny["sample_rate"] != config["sample_rate"]
    assert tiny["training"]["steps"] < config["training"]["steps"]


def test_the_result_records_the_workload_it_ran(result):
    assert result["name"] == "known-distortion"
    workload = result["workload"]
    assert workload["sample_rate"] == 8000
    # 1 ms of lookahead and 4 ms of lookback at 8 kHz: 8 + 32 + 1 taps.
    assert workload["filter_taps"] == 41
    assert workload["lookahead_samples"] == 8
    assert workload["room_taps"] == 160
    assert workload["context_samples"] == 4
    assert workload["training_positions"] == ["T0", "T1", "T2"]
    assert workload["training_steps"] == 3
    channels, frames = workload["batch_shape"]
    assert channels == 2 and frames > 0
    assert workload["device"] == "cpu"
    assert workload["parameters"] > 0


# Alignment before fitting, and the objective on the aligned case.


def test_arrivals_are_recovered_from_the_sweeps_and_the_speakers_aligned(result):
    arrivals = result["metrics"]["arrivals"]
    assert set(arrivals["by_position"]) == {"T0", "T1", "T2"}
    for found in arrivals["by_position"].values():
        assert len(found["planted"]) == len(found["recovered"]) == 2
        assert found["difference"] == [
            r - p for r, p in zip(found["recovered"], found["planted"], strict=True)
        ]
    assert arrivals["largest_difference"] == max(
        abs(d) for found in arrivals["by_position"].values() for d in found["difference"]
    )
    # The generated rooms' first arrivals are found exactly.
    assert arrivals["largest_difference"] == 0
    reference = arrivals["by_position"][arrivals["reference_position"]]["recovered"]
    latest = max(reference)
    assert arrivals["alignment"] == [latest - a for a in reference]
    # T0 is off centre, so one speaker is delayed.
    assert max(arrivals["alignment"]) > 0


def test_the_objective_is_the_weighted_error_plus_the_effort_penalty(result):
    check = result["metrics"]["objective"]
    start = check["start"]
    assert start["waveform_error"] > 0 and start["effort_penalty"] > 0
    assert start["total"] == pytest.approx(start["waveform_error"] + start["effort_penalty"])
    # The NumPy objective on the aligned start is what training measured first.
    assert check["training_first_loss"] == pytest.approx(start["total"], rel=1e-9)
    assert check["effort_lambda"] == 0.01
    assert check["weighting"] == "none"


# The Route A start and joint training.


def test_the_joint_corrector_starts_at_the_aligned_least_squares_fit(result):
    start = result["metrics"]["start"]
    assert start["max_difference_from_least_squares"] == 0.0
    assert start["max_difference_from_least_squares_torch"] < 1e-9
    assert start["alignment"] == result["metrics"]["arrivals"]["alignment"]


def test_initial_and_final_loss_terms_are_recorded(result):
    training = result["metrics"]["training"]
    for when in ("initial", "final"):
        terms = training[when]
        assert set(terms) == {"waveform_error", "effort_penalty", "total"}
        assert all(math.isfinite(v) and v >= 0 for v in terms.values())
    assert training["initial"] == result["metrics"]["objective"]["start"]
    assert training["losses"][0] == pytest.approx(training["initial"]["total"], rel=1e-9)
    assert len(training["losses"]) == 4
    assert training["final"]["total"] == pytest.approx(training["losses"][-1], rel=1e-9)
    assert "tcn" in training["architecture"]


def test_predicted_and_true_improvement_are_compared_on_fresh_excerpts(result):
    fresh = result["metrics"]["fresh"]
    rows = fresh["rows"]
    # Two excerpts at two levels at every modelled position.
    assert len(rows) == 2 * 2 * 3
    assert {r["position"] for r in rows} == {"T0", "T1", "T2"}
    assert {r["level"] for r in rows} == {"L-26", "L-14"}
    keys = [(r["excerpt"], r["level"], r["position"]) for r in rows]
    assert len(set(keys)) == len(keys)
    for row in rows:
        for where in ("predicted", "truth"):
            errors = row[where]
            assert set(errors) == {"bypass", "start", "linear", "joint"}
            assert row["joint_over_start_db"][where] == pytest.approx(
                10 * math.log10(errors["joint"] / errors["start"])
            )
            assert row["joint_over_bypass_db"][where] == pytest.approx(
                10 * math.log10(errors["joint"] / errors["bypass"])
            )
    for name in ("joint_over_start_db", "joint_over_bypass_db"):
        for where in ("predicted", "truth"):
            assert fresh["mean"][name][where] == pytest.approx(
                sum(r[name][where] for r in rows) / len(rows)
            )


# The linear-only baseline, validation, and the one locked batch.


def test_the_linear_baseline_is_tuned_on_validation_under_the_same_limits(result):
    baseline = result["metrics"]["linear_baseline"]
    assert baseline["setting"]["lookahead_ms"] == 1.0
    scores = baseline["validation_scores"]
    assert {s["lookback_ms"] for s in scores} == {2.0, 4.0}
    assert {s["lookahead_ms"] for s in scores} == {1.0}
    best = min(scores, key=lambda s: s["score"])
    assert baseline["setting"]["lookback_ms"] == best["lookback_ms"]
    assert baseline["effort_lambda"] == 0.01


def test_choices_are_frozen_on_validation_before_the_locked_batch(result):
    metrics = result["metrics"]
    validation = metrics["validation"]
    assert {r["position"] for r in validation["rows"]} == {"H1"}
    assert set(validation["mean_total_error"]) == set(METHODS)
    frozen = metrics["frozen_choices"]
    assert frozen["methods"] == list(METHODS)
    assert frozen["record"]
    assert result["order"].index("validation") < result["order"].index("locked_test")


def test_the_locked_batch_pairs_every_method_by_excerpt_level_and_position(result):
    locked = result["metrics"]["locked_test"]
    rows = locked["rows"]
    assert rows and {r["position"] for r in rows} == {"L1", "L2"}
    keys = [(r["excerpt"], r["level"], r["position"]) for r in rows]
    assert len(set(keys)) == len(keys)
    for row in rows:
        assert set(row["total_error"]) == set(METHODS)
        assert all(v > 0 for v in row["total_error"].values())
    pairs = locked["paired_total_error_db"]
    assert set(pairs) == {"joint - linear", "joint - bypass", "linear - bypass"}
    paired = [10 * math.log10(r["total_error"]["joint"] / r["total_error"]["linear"]) for r in rows]
    summary = pairs["joint - linear"]
    assert summary["takes"] == len(rows)
    assert summary["mean"] == pytest.approx(sum(paired) / len(paired))
    assert summary["lower"] == sum(p < 0 for p in paired)
    for method in METHODS:
        assert locked["mean_total_error"][method] == pytest.approx(
            sum(r["total_error"][method] for r in rows) / len(rows)
        )


def test_planted_and_remaining_distortion_are_reported_apart(result):
    distortion = result["metrics"]["locked_test"]["distortion"]
    assert set(distortion) == set(METHODS)
    for method in METHODS:
        assert distortion[method]["planted_nonlinear_energy"] > 0
    # Linear methods cannot cancel what the speakers add.
    for method in ("bypass", "linear"):
        assert distortion[method]["remaining_energy"] == pytest.approx(
            distortion[method]["planted_nonlinear_energy"]
        )


def test_room_taps_that_do_not_reach_the_simulated_response_are_refused():
    config = tomllib.loads(TINY)
    config["forward_model"]["room_taps"] = 48  # 6 ms of a 20 ms response
    with pytest.raises(ValueError, match="room taps"):
        run_known_distortion(config, log=lambda line: None)


@pytest.mark.parametrize("rate", [8_000, 48_000])
def test_a_whitened_sweep_gives_the_planted_arrival_where_the_bare_sweep_comes_early(rate):
    rooms = generate_listening_volume(
        7, positions={"T2": (-0.15, -0.15, 0.15)}, speakers=2, sample_rate=rate, length_s=0.05
    )
    volume = with_bass_rolloff(rooms, synthetic_bass_rolloff(45.0, rate))
    room = volume["T2"][1]
    played = 0.05 * sweep(rate // 4, rate)
    heard = simulate_room(played, room, SpeakerDistortion((0.3, 0.15)))
    # The bare sweep's correlation is broad: its first lag within 20 dB is early.
    (bare,) = estimate_arrival_times([played], [heard])
    assert bare < room.travel_delay - 5
    (found,) = estimate_arrival_times(*([signal] for signal in whitened(played, heard, rate)))
    assert found == room.travel_delay


# The two distortion quantities, told apart on a corrector that cancels.

RATE = 8000
DISTORTION = (SpeakerDistortion((0.3, 0.15)), SpeakerDistortion((0.2,)))


def _room(delay: int, *reflections: tuple[int, float]) -> Room:
    response = numpy.zeros(max([delay, *(at for at, _ in reflections)]) + 1)
    response[delay] = 1.0
    for at, reflection in reflections:
        response[at] += reflection
    return Room(impulse_response=response, travel_delay=delay, sample_rate=RATE)


def test_a_residual_that_cancels_the_distortion_leaves_little_though_the_speakers_still_make_it():
    volume = {
        "T0": (_room(2, (5, 0.3)), _room(4, (7, -0.25))),
        "L1": (_room(2, (5, -0.1)), _room(4, (8, 0.15))),
    }
    groups = PositionGroups(long=("T0",), short=(), held_out={"L1": "locked_test"})
    takes = generate_simulated_takes(
        volume,
        DISTORTION,
        sample_rate=RATE,
        seed=3,
        levels={"L-26": 0.05},
        positions=groups,
        long_samples=800,
        short_samples=400,
    )
    scored = [t for t in takes if t.position == "L1"]
    linear = dataclasses.replace(no_stereo_correction(4), sample_rate=RATE)
    # A polynomial residual set to the inverse of each speaker's first terms:
    # it pre-distorts the drive, so the speakers' distortion cancels at the mic.
    # One residual is shared by both speakers (D-30): its correction of a
    # drive v at gain g is -0.3 g v^2 - 0.15 g^2 v^3, so a gain of 2/3 suits
    # the right speaker's 0.2 u^2.
    cancelling = initialize_corrector(
        linear, residual=build_residual("polynomial", order=3), speaker_gains=(1.0, 2 / 3)
    )
    with torch.no_grad():
        cancelling.residual.coefficients.copy_(torch.tensor([-0.3, -0.15], dtype=torch.float64))
    methods = {"bypass": linear, "joint": cancelling}
    scores = score_simulated_corrector(scored, volume, methods, TargetSettings(volume))
    report = distortion_by_method(scores)
    # The speakers still produce their distortion with the pre-distorted drive.
    planted = report["joint"]["planted_nonlinear_energy"]
    remaining = report["joint"]["remaining_energy"]
    assert planted > 0.5 * report["bypass"]["planted_nonlinear_energy"]
    # What is left at the mic, against the distortion-free response to the
    # linear drive, is far smaller: the cancellation counts.
    assert remaining < 0.2 * planted
    # And for linear filters the two are the same quantity.
    assert report["bypass"]["remaining_energy"] == pytest.approx(
        report["bypass"]["planted_nonlinear_energy"]
    )
    # Computed by hand: the mic less the distortion-free response to the
    # corrector's linear drive.
    by_hand = []
    for take in scored:
        rooms = volume[take.position]
        drives = cancelling(torch.from_numpy(take.x)).detach().numpy()
        mic = simulate_room(drives, rooms, DISTORTION)
        clean = simulate_room(apply_linear(take.x, cancelling.linear_filters()), rooms)
        by_hand.append(float(numpy.mean((mic - clean) ** 2)))
    assert remaining == pytest.approx(float(numpy.mean(by_hand)), rel=1e-6)
