"""A checkout holding tiny CPU experiments, for the experiment command and the job runner.

Each experiment's `run.py` is a few lines of plain Python: nothing trains, plays
or records.
"""

import subprocess
from pathlib import Path

import pytest
from serving import Serving

SUCCEEDS = """\
import argparse, json, pathlib, tomllib
parser = argparse.ArgumentParser()
parser.add_argument("--config", required=True)
parser.add_argument("--output-dir", required=True)
parser.add_argument("--device", required=True)
arguments = parser.parse_args()
config = tomllib.loads(pathlib.Path(arguments.config).read_text())
output = pathlib.Path(arguments.output_dir)
output.mkdir(parents=True, exist_ok=True)
(output / "plot.png").write_bytes(b"not really a png")
(output / "checkpoint.pt").write_bytes(b"large and not committed")
(output / "result.json").write_text(json.dumps({
    "name": config["name"],
    "metrics": {"error_db": -12.5},
    "arguments": {
        "config": arguments.config,
        "output_dir": arguments.output_dir,
        "device": arguments.device,
    },
}))
"""

FAILS_AFTER_WRITING = """\
import argparse, json, pathlib, sys
parser = argparse.ArgumentParser()
for option in ("--config", "--output-dir", "--device"):
    parser.add_argument(option)
arguments = parser.parse_args()
output = pathlib.Path(arguments.output_dir)
output.mkdir(parents=True, exist_ok=True)
(output / "result.json").write_text(json.dumps({"name": "fails", "metrics": {}}))
sys.exit("ran out of memory")
"""

WRITES_NOTHING = """\
import argparse
parser = argparse.ArgumentParser()
for option in ("--config", "--output-dir", "--device"):
    parser.add_argument(option)
parser.parse_args()
"""

WRITES_NO_METRICS = """\
import argparse, json, pathlib
parser = argparse.ArgumentParser()
for option in ("--config", "--output-dir", "--device"):
    parser.add_argument(option)
arguments = parser.parse_args()
output = pathlib.Path(arguments.output_dir)
output.mkdir(parents=True, exist_ok=True)
(output / "result.json").write_text(json.dumps({"name": "no-metrics"}))
"""

# Writes `started` in the checkout, then holds on until a test writes `go` there.
WAITS = """\
import argparse, json, pathlib, sys, time
parser = argparse.ArgumentParser()
for option in ("--config", "--output-dir", "--device"):
    parser.add_argument(option)
arguments = parser.parse_args()
pathlib.Path("started").write_text("")
deadline = time.monotonic() + 30
while not pathlib.Path("go").exists():
    if time.monotonic() > deadline:
        sys.exit("never told to go")
    time.sleep(0.01)
output = pathlib.Path(arguments.output_dir)
(output / "result.json").write_text(json.dumps({"name": "waits", "metrics": {}}))
"""


def add_experiment(root: Path, name: str, script: str, job: str | None = None) -> Path:
    """An experiment folder; with `job`, also its queue declaration `job.toml`."""
    folder = root / "experiments" / name
    folder.mkdir(parents=True)
    (folder / "run.py").write_text(script, encoding="utf-8")
    (folder / "config.toml").write_text(f'name = "{name}"\n', encoding="utf-8")
    if job is not None:
        (folder / "job.toml").write_text(job, encoding="utf-8")
    return folder


def run_git(root: Path, *arguments: str) -> str:
    return subprocess.run(
        ["git", *arguments], cwd=root, check=True, capture_output=True, text=True
    ).stdout.strip()


def make_checkout(root: Path) -> Path:
    """A Git repository with one commit and the five experiments above."""
    root.mkdir(parents=True, exist_ok=True)
    run_git(root, "init", "--quiet", "--initial-branch=main")
    run_git(root, "config", "user.name", "Job runner test")
    run_git(root, "config", "user.email", "job-runner@example.invalid")
    run_git(root, "config", "commit.gpgsign", "false")
    (root / ".gitignore").write_text(".runs/\n", encoding="utf-8")
    add_experiment(root, "tiny", SUCCEEDS)
    add_experiment(root, "fails", FAILS_AFTER_WRITING)
    add_experiment(root, "writes-nothing", WRITES_NOTHING)
    add_experiment(root, "no-metrics", WRITES_NO_METRICS)
    add_experiment(root, "waits", WAITS)
    run_git(root, "add", ".")
    run_git(root, "commit", "--quiet", "-m", "Queue the experiments")
    return root


@pytest.fixture
def checkout(tmp_path: Path) -> Path:
    return make_checkout(tmp_path / "checkout")


@pytest.fixture
def second_checkout(tmp_path: Path) -> Path:
    """Another checkout like the first: the other machine."""
    return make_checkout(tmp_path / "second")


@pytest.fixture
def repository(tmp_path: Path) -> Path:
    """A checkout declaring four jobs: one queued, one completed (its result
    committed), one unqueued and one invalid. `tiny` has no job.toml."""
    root = make_checkout(tmp_path / "repository")
    add_experiment(root, "queued", SUCCEEDS, job="queued = true\n")
    add_experiment(root, "completed", SUCCEEDS, job="queued = true\n")
    add_experiment(root, "unqueued", SUCCEEDS, job="queued = false\n")
    add_experiment(root, "invalid", SUCCEEDS, job='queued = "yes"\n')
    run_git(root, "add", ".")
    run_git(root, "commit", "--quiet", "-m", "Declare four jobs")
    results = root / "results" / "completed"
    results.mkdir(parents=True)
    (results / "result.json").write_text('{"name": "completed", "metrics": {}}\n')
    run_git(root, "add", "results")
    run_git(root, "commit", "--quiet", "-m", "Result of experiment completed")
    return root


@pytest.fixture
def git():
    """Run git in a checkout and return what it prints."""
    return run_git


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
