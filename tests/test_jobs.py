"""The job runner runs one named pending experiment from a host checkout and
commits its result (ADR 0004). No Sandcastle sandbox is involved: the job is a
plain process in a Git checkout."""

import fcntl
import signal
import subprocess
import sys
import time

import pytest

from speaker_correction.cli import main
from speaker_correction.jobs import JobFailed, experiment_command, run_one


def test_the_job_is_the_command_william_runs_by_hand():
    assert experiment_command("tiny", "cuda") == [
        "uv",
        "run",
        "speaker-correction",
        "experiment",
        "tiny",
        "--device",
        "cuda",
    ]


def test_a_finished_job_commits_the_result_and_plot_and_nothing_else(checkout, git):
    before = git(checkout, "rev-parse", "HEAD")

    commit = run_one("tiny", "cpu", root=checkout)

    assert git(checkout, "rev-parse", "HEAD") == commit
    assert git(checkout, "rev-parse", f"{commit}^") == before
    files = git(checkout, "show", "--name-only", "--format=", commit).splitlines()
    assert sorted(files) == ["results/tiny/plot.png", "results/tiny/result.json"]
    assert "tiny" in git(checkout, "log", "-1", "--format=%s")
    assert git(checkout, "status", "--porcelain") == ""


def test_a_job_commits_only_its_result_even_with_other_changes_staged(checkout, git):
    (checkout / "notes.md").write_text("work in progress\n")
    git(checkout, "add", "notes.md")

    commit = run_one("tiny", "cpu", root=checkout)

    files = git(checkout, "show", "--name-only", "--format=", commit).splitlines()
    assert "notes.md" not in files
    assert git(checkout, "diff", "--cached", "--name-only") == "notes.md"


@pytest.mark.parametrize("name", ["fails", "writes-nothing", "no-metrics"])
def test_a_failed_or_incomplete_job_leaves_no_result_and_no_commit(checkout, git, name):
    before = git(checkout, "rev-parse", "HEAD")

    with pytest.raises(JobFailed, match=name):
        run_one(name, "cpu", root=checkout)

    assert git(checkout, "rev-parse", "HEAD") == before
    assert not (checkout / "results" / name).exists()


def test_an_experiment_with_a_committed_result_is_not_pending(checkout, git):
    run_one("tiny", "cpu", root=checkout)
    before = git(checkout, "rev-parse", "HEAD")

    with pytest.raises(JobFailed, match="not pending"):
        run_one("tiny", "cpu", root=checkout)

    assert git(checkout, "rev-parse", "HEAD") == before


def test_the_command_runs_from_anywhere_in_the_checkout(checkout, git, monkeypatch, capsys):
    monkeypatch.chdir(checkout / "experiments")

    assert main(["jobs", "run-one", "tiny", "--device", "cpu"]) == 0

    assert git(checkout, "show", "--name-only", "--format=", "HEAD").splitlines()
    assert git(checkout, "rev-parse", "HEAD") in capsys.readouterr().out


def test_the_command_reports_a_failed_job(checkout, git, monkeypatch, capsys):
    monkeypatch.chdir(checkout)

    assert main(["jobs", "run-one", "fails", "--device", "cpu"]) == 1
    assert "no result committed" in capsys.readouterr().err


def test_a_job_whose_commit_fails_leaves_the_experiment_pending(checkout, git):
    before = git(checkout, "rev-parse", "HEAD")
    hook = checkout / ".git" / "hooks" / "pre-commit"
    hook.parent.mkdir(parents=True, exist_ok=True)
    hook.write_text("#!/bin/sh\necho refused by hook >&2\nexit 1\n")
    hook.chmod(0o755)

    with pytest.raises(JobFailed, match="refused by hook"):
        run_one("tiny", "cpu", root=checkout)

    assert git(checkout, "rev-parse", "HEAD") == before
    assert not (checkout / "results" / "tiny").exists()
    assert git(checkout, "diff", "--cached", "--name-only") == ""

    hook.unlink()
    commit = run_one("tiny", "cpu", root=checkout)

    files = git(checkout, "show", "--name-only", "--format=", commit).splitlines()
    assert sorted(files) == ["results/tiny/plot.png", "results/tiny/result.json"]


def test_a_runner_stopped_by_sigterm_leaves_no_experiment_running(checkout, git):
    before = git(checkout, "rev-parse", "HEAD")
    runner = subprocess.Popen(
        [sys.executable, "-m", "speaker_correction.cli", "jobs", "run-one", "waits"]
        + ["--device", "cpu"],
        cwd=checkout,
        stderr=subprocess.PIPE,
        text=True,
    )
    deadline = time.monotonic() + 30
    while not (checkout / "started").exists():
        assert runner.poll() is None and time.monotonic() < deadline
        time.sleep(0.02)

    runner.send_signal(signal.SIGTERM)

    assert runner.wait(timeout=10) == 130
    # The script held the running lock while it lived; it is free, so it is gone.
    with open(checkout / ".runs" / "running.lock", "a") as running:
        fcntl.flock(running, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert "no result collected" in runner.stderr.read()
    assert git(checkout, "rev-parse", "HEAD") == before
    assert not (checkout / "results" / "waits").exists()
