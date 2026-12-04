"""The experiment command runs `experiments/<name>/run.py` and collects its result
into `results/<name>/` only when the run finished (ADR 0004)."""

import json
from pathlib import Path

import pytest

from speaker_correction.cli import main
from speaker_correction.experiment import ExperimentFailed, run_experiment


def test_the_script_gets_the_normal_config_an_output_dir_and_the_device(checkout):
    run_experiment("tiny", "cpu", root=checkout)

    result = json.loads((checkout / "results/tiny/result.json").read_text())
    arguments = result["arguments"]
    assert Path(arguments["config"]) == checkout / "experiments/tiny/config.toml"
    assert Path(arguments["output_dir"]) == checkout / ".runs/tiny"
    assert arguments["device"] == "cpu"


def test_a_finished_run_leaves_its_result_and_plot_and_nothing_else(checkout):
    result_path = run_experiment("tiny", "cpu", root=checkout)

    assert result_path == checkout / "results/tiny/result.json"
    result = json.loads(result_path.read_text())
    assert result["name"] == "tiny"
    assert result["metrics"] == {"error_db": -12.5}
    assert sorted(p.name for p in (checkout / "results/tiny").iterdir()) == [
        "plot.png",
        "result.json",
    ]


def test_another_config_and_output_dir_can_be_named(checkout, tmp_path):
    other = tmp_path / "other.toml"
    other.write_text('name = "tiny"\n')
    output = tmp_path / "elsewhere"

    run_experiment("tiny", "cuda", root=checkout, config=other, output_dir=output)

    arguments = json.loads((checkout / "results/tiny/result.json").read_text())["arguments"]
    assert Path(arguments["config"]) == other
    assert Path(arguments["output_dir"]) == output
    assert arguments["device"] == "cuda"


@pytest.mark.parametrize(
    ("name", "reason"),
    [
        ("fails", "exited with status 1"),
        ("writes-nothing", "wrote no result.json"),
        ("no-metrics", "metrics"),
    ],
)
def test_a_failed_or_incomplete_run_leaves_no_completion_file(checkout, name, reason):
    with pytest.raises(ExperimentFailed, match=reason):
        run_experiment(name, "cpu", root=checkout)

    assert not (checkout / "results" / name).exists()


def test_a_result_naming_another_experiment_is_refused(checkout):
    (checkout / "experiments/tiny/config.toml").write_text('name = "someone-else"\n')

    with pytest.raises(ExperimentFailed, match="someone-else"):
        run_experiment("tiny", "cpu", root=checkout)

    assert not (checkout / "results/tiny").exists()


def test_an_unknown_experiment_names_the_missing_script(checkout):
    with pytest.raises(ExperimentFailed, match="experiments/absent/run.py"):
        run_experiment("absent", "cpu", root=checkout)


def test_a_stale_output_dir_is_cleared_before_the_run(checkout):
    stale = checkout / ".runs/writes-nothing"
    stale.mkdir(parents=True)
    (stale / "result.json").write_text(json.dumps({"name": "writes-nothing", "metrics": {}}))

    with pytest.raises(ExperimentFailed, match="wrote no result.json"):
        run_experiment("writes-nothing", "cpu", root=checkout)


def test_the_command_runs_from_the_checkout_and_reports_a_failure(checkout, monkeypatch, capsys):
    monkeypatch.chdir(checkout)

    assert main(["experiment", "tiny", "--device", "cpu"]) == 0
    assert (checkout / "results/tiny/result.json").exists()

    assert main(["experiment", "fails", "--device", "cpu"]) == 1
    assert "exited with status 1" in capsys.readouterr().err
