"""The job runner serves the queue one job at a time (ADR 0004).

Each test has a temporary checkout tracking a bare repository, its `origin`,
and serves it in a thread. The jobs are a few lines of plain Python: nothing
trains, plays or records."""

import json
import shutil
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from speaker_correction.cli import main
from speaker_correction.jobs import run_one, serve
from speaker_correction.queue import declared_jobs, pending_jobs
from speaker_correction.runner import RunnerBusy, runner_status
from speaker_correction.takes import MicInput, write_take

# Notes its start and end in .runs/serial.log; with .runs/hold present it holds
# on after starting until the file is removed.
SERIAL = """\
import argparse, json, pathlib, sys, time, tomllib
parser = argparse.ArgumentParser()
for option in ("--config", "--output-dir", "--device"):
    parser.add_argument(option)
arguments = parser.parse_args()
name = tomllib.loads(pathlib.Path(arguments.config).read_text())["name"]
log = pathlib.Path(".runs/serial.log")
with log.open("a") as file:
    file.write(f"start {name}\\n")
deadline = time.monotonic() + 30
while pathlib.Path(".runs/hold").exists():
    if time.monotonic() > deadline:
        sys.exit("held too long")
    time.sleep(0.01)
time.sleep(0.2)
output = pathlib.Path(arguments.output_dir)
(output / "result.json").write_text(json.dumps({"name": name, "metrics": {}}))
with log.open("a") as file:
    file.write(f"end {name}\\n")
"""

# Notes its start in .runs/serial.log and exits with status 3.
CRASHES = """\
import argparse, pathlib, sys, tomllib
parser = argparse.ArgumentParser()
for option in ("--config", "--output-dir", "--device"):
    parser.add_argument(option)
arguments = parser.parse_args()
name = tomllib.loads(pathlib.Path(arguments.config).read_text())["name"]
with pathlib.Path(".runs/serial.log").open("a") as file:
    file.write(f"start {name}\\n")
sys.exit(3)
"""



def run_git(root: Path, *arguments: str) -> str:
    return subprocess.run(
        ["git", *arguments], cwd=root, check=True, capture_output=True, text=True
    ).stdout.strip()


@pytest.fixture
def origin(tmp_path: Path) -> Path:
    remote = tmp_path / "origin.git"
    run_git(tmp_path, "init", "--quiet", "--bare", "--initial-branch=main", str(remote))
    return remote


@pytest.fixture
def host(checkout: Path, origin: Path) -> Path:
    """The runner's checkout: `checkout` with its main pushed to and tracking `origin`."""
    (checkout / ".runs").mkdir()
    run_git(checkout, "remote", "add", "origin", str(origin))
    run_git(checkout, "push", "--quiet", "--set-upstream", "origin", "main")
    return checkout


def declare(root: Path, name: str, script: str = SERIAL) -> None:
    folder = root / "experiments" / name
    folder.mkdir(parents=True)
    (folder / "run.py").write_text(script)
    (folder / "config.toml").write_text(f"name = \"{name}\"\n")
    (folder / "job.toml").write_text("queued = true\n")
    run_git(root, "add", f"experiments/{name}")
    run_git(root, "commit", "--quiet", "-m", f"Queue {name}")
    # A declaration reaches the runner through the tracked branch, as on main.
    run_git(root, "push", "--quiet", "origin", "main")


class Serving:
    """`serve` running in a thread, as `jobs serve` runs in its terminal."""

    def __init__(self, root: Path, data_root: Path | None = None):
        self.root = root
        self.data_root = data_root
        self.stop = threading.Event()
        self.messages: list[str] = []
        self.errors: list[BaseException] = []
        self.thread = threading.Thread(target=self._serve, daemon=True)
        self.thread.start()

    def _serve(self) -> None:
        try:
            serve(
                "cpu",
                root=self.root,
                interval=0.05,
                data_root=self.data_root,
                stop=self.stop,
                log=self.messages.append,
            )
        except BaseException as error:
            self.errors.append(error)

    def until(self, condition, what: str, timeout: float = 60.0) -> None:
        deadline = time.monotonic() + timeout
        while not condition():
            assert not self.errors, self.errors
            assert time.monotonic() < deadline, f"{what}; runner said: {self.messages}"
            time.sleep(0.02)

    def close(self) -> None:
        self.stop.set()
        self.thread.join(timeout=60)
        assert not self.thread.is_alive()
        assert not self.errors, self.errors


@pytest.fixture
def serving():
    started: list[Serving] = []

    def start(root: Path, data_root: Path | None = None) -> Serving:
        started.append(Serving(root, data_root))
        return started[-1]

    yield start
    for running in started:
        running.stop.set()
        running.thread.join(timeout=60)


def log_of(root: Path) -> list[str]:
    path = root / ".runs" / "serial.log"
    return path.read_text().splitlines() if path.exists() else []


def complete(root: Path, *names: str):
    def check() -> bool:
        states = {job.name: job.state for job in declared_jobs(root)}
        return all(states.get(name) == "complete" for name in names)

    return check


def files_on(remote: Path) -> list[str]:
    return run_git(remote, "ls-tree", "-r", "--name-only", "main").splitlines()


def test_two_jobs_run_one_after_the_other_and_their_results_are_pushed(host, origin, serving):
    declare(host, "first")
    declare(host, "second")

    runner = serving(host)
    runner.until(complete(host, "first", "second"), "both jobs complete")
    runner.close()

    assert log_of(host) == ["start first", "end first", "start second", "end second"]
    subjects = run_git(host, "log", "--format=%s", "-2").splitlines()
    assert subjects == ["Result of experiment second", "Result of experiment first"]
    assert {"results/first/result.json", "results/second/result.json"} <= set(files_on(origin))
    assert run_git(host, "status", "--porcelain") == ""


def test_a_second_runner_cannot_launch_a_job_while_one_serves(
    host, serving, monkeypatch, capsys
):
    declare(host, "first")
    declare(host, "second")
    (host / ".runs" / "hold").write_text("")

    runner = serving(host)
    runner.until(lambda: log_of(host) == ["start first"], "the first job starts")

    status = runner_status(host)
    assert status is not None and status.command == "serve" and status.job == "first"
    with pytest.raises(RunnerBusy, match="jobs serve"):
        run_one("second", "cpu", root=host)
    with pytest.raises(RunnerBusy):
        serve("cpu", root=host, interval=0.05, stop=threading.Event(), log=print)
    monkeypatch.chdir(host)
    capsys.readouterr()
    assert main(["jobs", "list"]) == 0
    listed = capsys.readouterr().out
    assert "running first" in listed
    assert [line.split()[1] for line in listed.splitlines()[1:]].count("running") == 1
    # Another process, as a second terminal on the desktop would be.
    other = subprocess.run(
        ["uv", "run", "speaker-correction", "jobs", "run-one", "second", "--device", "cpu"],
        cwd=host,
        capture_output=True,
        text=True,
    )
    assert other.returncode == 1
    assert "already runs jobs" in other.stderr

    (host / ".runs" / "hold").unlink()
    runner.until(complete(host, "first", "second"), "both jobs complete")
    runner.close()

    assert log_of(host) == ["start first", "end first", "start second", "end second"]
    assert runner_status(host) is None


def test_a_failed_job_is_shown_failed_and_later_jobs_still_run(host, origin, serving):
    declare(host, "a-broken", CRASHES)
    declare(host, "b-later")

    runner = serving(host)
    runner.until(complete(host, "b-later"), "the later job completes")
    runner.close()

    broken = {job.name: job for job in declared_jobs(host)}["a-broken"]
    assert broken.state == "failed"
    assert "did not finish" in broken.problem
    assert not (host / "results" / "a-broken").exists()
    assert "results/b-later/result.json" in files_on(origin)
    assert any(message.startswith("failed a-broken") for message in runner.messages)


def test_a_restart_runs_neither_a_completed_nor_a_failed_job_again(host, serving):
    declare(host, "a-broken", CRASHES)
    declare(host, "b-done")
    first = serving(host)
    first.until(complete(host, "b-done"), "the job completes")
    first.close()
    runs = log_of(host)

    again = serving(host)
    again.until(
        lambda: "no pending job; waiting" in again.messages, "the restarted runner waits"
    )
    again.close()

    assert log_of(host) == runs == ["start a-broken", "start b-done", "end b-done"]


def test_a_changed_failed_job_is_pending_again(host, serving):
    declare(host, "broken", CRASHES)
    runner = serving(host)
    runner.until(
        lambda: [job.state for job in declared_jobs(host)] == ["failed"], "the job fails"
    )
    runner.close()

    (host / "experiments" / "broken" / "run.py").write_text(SERIAL)
    run_git(host, "commit", "--quiet", "-am", "Fix broken")

    assert [job.name for job in pending_jobs(host)] == ["broken"]


def test_a_result_left_uncommitted_by_a_crash_is_neither_rerun_nor_published(
    host, origin, serving
):
    declare(host, "crashed")
    declare(host, "next")
    # As if the runner died between collecting the result and committing it.
    results = host / "results" / "crashed"
    results.mkdir(parents=True)
    (results / "result.json").write_text(json.dumps({"name": "crashed", "metrics": {}}))

    runner = serving(host)
    runner.until(complete(host, "next"), "the next job completes")
    runner.close()

    assert log_of(host) == ["start next", "end next"]
    assert "results/crashed/result.json" not in files_on(origin)
    assert {job.name: job.state for job in declared_jobs(host)}["crashed"] == "invalid"


def test_a_job_pushed_while_serving_is_discovered_and_run(host, origin, tmp_path, serving):
    runner = serving(host)
    runner.until(lambda: "no pending job; waiting" in runner.messages, "the runner waits")

    elsewhere = tmp_path / "elsewhere"
    run_git(tmp_path, "clone", "--quiet", str(origin), str(elsewhere))
    run_git(elsewhere, "config", "user.name", "Agent")
    run_git(elsewhere, "config", "user.email", "agent@example.invalid")
    run_git(elsewhere, "config", "commit.gpgsign", "false")
    declare(elsewhere, "pushed-later")
    run_git(elsewhere, "push", "--quiet", "origin", "main")

    runner.until(complete(host, "pushed-later"), "the pushed job completes")
    runner.close()

    assert log_of(host) == ["start pushed-later", "end pushed-later"]
    assert "results/pushed-later/result.json" in files_on(origin)
    assert run_git(origin, "log", "--format=%s", "-1", "main") == (
        "Result of experiment pushed-later"
    )


def test_serving_needs_a_tracked_branch(checkout, capsys, monkeypatch):
    monkeypatch.chdir(checkout)

    assert main(["jobs", "serve", "--device", "cpu"]) == 1

    assert "tracks no remote branch" in capsys.readouterr().err


def test_serving_waits_while_quiet_is_reserved(host, serving):
    from speaker_correction.quiet import release, reserve

    declare(host, "first")
    reserve(host, "session-1")
    runner = serving(host)
    runner.until(
        lambda: any("quiet reserved by session-1" in m for m in runner.messages),
        "the runner waits for quiet",
    )
    assert log_of(host) == []

    release(host, "session-1")
    runner.until(complete(host, "first"), "the job runs once quiet is released")
    runner.close()


def test_a_job_refused_for_quiet_taken_as_it_launches_stays_pending(host, serving, monkeypatch):
    from speaker_correction import jobs
    from speaker_correction.quiet import release, reserve

    declare(host, "first")
    taken: list[bool] = []

    def pending_then_reserve(root, **options):
        found = pending_jobs(root, **options)
        if found and not taken:
            # A collection session reserves quiet just as the job launches.
            reserve(root, "session-1")
            taken.append(True)
        return found

    monkeypatch.setattr(jobs, "pending_jobs", pending_then_reserve)
    runner = serving(host)
    runner.until(
        lambda: any("first stays pending" in m for m in runner.messages),
        "the refused job is left pending",
    )

    assert {job.name: job.state for job in declared_jobs(host)}["first"] == "pending"
    assert not any(m.startswith("failed first") for m in runner.messages)
    assert not (host / ".runs" / "failed" / "first.json").exists()

    release(host, "session-1")
    runner.until(complete(host, "first"), "the job runs once quiet is released")
    runner.close()
    assert log_of(host) == ["start first", "end first"]


def test_a_local_commit_that_is_not_a_result_is_never_pushed(host, origin, serving):
    declare(host, "first")
    (host / "notes.txt").write_text("a hand edit\n")
    run_git(host, "add", "notes.txt")
    run_git(host, "commit", "--quiet", "-m", "Hand edit")

    runner = serving(host)
    runner.until(complete(host, "first"), "the job completes")
    runner.until(
        lambda: any("Hand edit" in m and "pushes nothing" in m for m in runner.messages),
        "the runner says which commit blocks the push",
    )
    runner.close()

    assert "notes.txt" not in files_on(origin)
    assert "results/first/result.json" not in files_on(origin)


# Reads the take from the data folder it is given and notes where that was.
READS_A_TAKE = """\
import argparse, json, pathlib, tomllib
parser = argparse.ArgumentParser()
for option in ("--config", "--output-dir", "--device", "--data-root"):
    parser.add_argument(option, required=True)
arguments = parser.parse_args()
name = tomllib.loads(pathlib.Path(arguments.config).read_text())["name"]
flac = pathlib.Path(arguments.data_root) / "takes" / "t1" / "room.flac"
output = pathlib.Path(arguments.output_dir)
(output / "result.json").write_text(json.dumps(
    {"name": name, "metrics": {"bytes": flac.stat().st_size}, "data_root": arguments.data_root}
))
"""


def test_a_job_waiting_for_its_take_lets_the_queue_go_on_and_runs_once_it_is_copied(
    host, origin, serving, tmp_path
):
    recorder, data = tmp_path / "recorder", tmp_path / "data"
    manifest = host / "rig" / "takes.toml"
    manifest.parent.mkdir()
    write_take(
        "t1",
        position="T0",
        level="listening",
        day="2027-01-10",
        stimulus="multitone",
        portion="training",
        inputs=[
            MicInput(
                role="room",
                mic="UMIK-1",
                samples=np.arange(4800, dtype=np.int16),
                sample_rate=48000,
            )
        ],
        manifest=manifest,
        data_folder=recorder,
    )
    folder = host / "experiments" / "a-recorded"
    folder.mkdir(parents=True)
    (folder / "run.py").write_text(READS_A_TAKE)
    (folder / "config.toml").write_text('name = "a-recorded"\n')
    (folder / "job.toml").write_text('queued = true\nrequired_takes = ["t1"]\n')
    run_git(host, "add", "rig", "experiments")
    run_git(host, "commit", "--quiet", "-m", "List t1 and queue a-recorded")
    run_git(host, "push", "--quiet", "origin", "main")
    declare(host, "b-generated")

    runner = serving(host, data_root=data)
    runner.until(complete(host, "b-generated"), "the generated-data job runs")
    runner.until(
        lambda: any("a-recorded waiting: take 't1'" in m for m in runner.messages),
        "the runner says why a-recorded waits",
    )
    assert log_of(host) == ["start b-generated", "end b-generated"]
    assert {job.name: job.state for job in declared_jobs(host, data_folder=data)} == {
        "a-recorded": "waiting",
        "b-generated": "complete",
    }

    shutil.copytree(recorder / "takes" / "t1", data / "takes" / "t1")
    runner.until(complete(host, "a-recorded"), "a-recorded runs once its take is copied")
    runner.close()

    result = json.loads((host / "results" / "a-recorded" / "result.json").read_text())
    assert result["data_root"] == str(data.resolve())
    assert "results/a-recorded/result.json" in files_on(origin)
    assert not [name for name in files_on(origin) if name.endswith(".flac")]

