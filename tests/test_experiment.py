"""The experiment command runs `experiments/<name>/run.py` and collects its result
into `results/<name>/` only when the run finished (ADR 0004)."""

import json
import subprocess
from pathlib import Path

import pytest

from speaker_correction.cli import main
from speaker_correction.experiment import ExperimentFailed, run_experiment
from speaker_correction.jobs import run_one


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

    result_path = run_experiment(
        "tiny", "cuda", root=checkout, config=other, output_dir=output, probe=lambda _: None
    )

    assert result_path == output / "result.json"
    arguments = json.loads(result_path.read_text())["arguments"]
    assert Path(arguments["config"]) == other
    assert Path(arguments["output_dir"]) == output
    assert arguments["device"] == "cuda"


def test_with_an_output_dir_the_result_and_plot_stay_there_and_nothing_is_collected(
    checkout, tmp_path, git
):
    output = tmp_path / "by-hand"
    output.mkdir()
    (output / "notes.txt").write_text("kept")
    (output / "plot.svg").write_text("a stale plot")

    run_experiment("tiny", "cpu", root=checkout, output_dir=output)

    assert json.loads((output / "result.json").read_text())["metrics"] == {"error_db": -12.5}
    assert sorted(p.name for p in output.iterdir()) == [
        "checkpoint.pt",
        "notes.txt",
        "plot.png",
        "result.json",
    ]
    assert not (checkout / "results").exists()
    assert git(checkout, "status", "--porcelain") == ""


def test_the_command_by_hand_matches_the_job_runner(checkout, second_checkout, git):
    """Parity with the host path: the command William types on the MacBook writes
    the same result and plot as the job runner commits on the desktop, and
    commits nothing itself."""
    by_hand, by_runner = checkout, second_checkout
    before = git(by_hand, "rev-parse", "HEAD")

    process = subprocess.run(
        ["uv", "run", "speaker-correction", "experiment", "tiny", "--device", "cpu"],
        cwd=by_hand,
        capture_output=True,
        text=True,
    )
    run_one("tiny", "cpu", root=by_runner)

    assert process.returncode == 0, process.stderr
    assert git(by_hand, "rev-parse", "HEAD") == before
    assert git(by_hand, "status", "--porcelain") == "?? results/"

    def written(root: Path) -> dict:
        folder = root / "results/tiny"
        result = json.loads((folder / "result.json").read_text())
        arguments = result["arguments"]
        for key in ("config", "output_dir"):
            arguments[key] = str(Path(arguments[key]).relative_to(root))
        return {"result": result, "plot": (folder / "plot.png").read_bytes()}

    assert written(by_hand) == written(by_runner)
    assert sorted(p.name for p in (by_hand / "results/tiny").iterdir()) == [
        "plot.png",
        "result.json",
    ]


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


def test_a_relative_config_is_read_from_the_current_folder(checkout, monkeypatch):
    mine = checkout / "experiments/mine.toml"
    mine.write_text((checkout / "experiments/tiny/config.toml").read_text())
    monkeypatch.chdir(checkout / "experiments")

    assert main(["experiment", "tiny", "--device", "cpu", "--config", "mine.toml"]) == 0

    result = json.loads((checkout / "results/tiny/result.json").read_text())
    assert Path(result["arguments"]["config"]) == mine
