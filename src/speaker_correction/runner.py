"""Who runs jobs in a checkout, and which jobs failed (ADR 0004).

One job runner at a time owns a checkout: `jobs serve` for as long as it serves
the queue, `jobs run-one` for its one job. Ownership is an exclusive lock on
`.runs/runner.lock`, so a second `serve` or `run-one` in the same checkout is
refused instead of launching a second job, and the lock goes with the process
however it ends.

The owner describes itself in `.runs/runner.json` (its process, command,
device, the job it is running and that job's process group), which `jobs
list` shows and a pause reads to stop the job. A job whose run failed is
recorded in `.runs/failed/<name>.json`, against the committed version of its
experiment folder: it is shown as failed and not launched again by `serve`
until the folder changes or the record is removed. All of this lives
under `.runs/`, which Git ignores.
"""

import fcntl
import json
import os
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

RUNS_FOLDER = ".runs"
LOCK_NAME = "runner.lock"
STATE_NAME = "runner.json"
FAILED_FOLDER = "failed"


class RunnerBusy(RuntimeError):
    """Another job runner owns the checkout, so no job was launched."""


@dataclass(frozen=True)
class RunnerStatus:
    pid: int
    command: str
    device: str
    started_at: str
    job: str | None = None
    """The job running now; None between jobs."""
    group: int | None = None
    """The process group of the job's experiment once it is dispatched, so a
    pause can stop it; None before and after."""


class Owner:
    """The job runner owning a checkout; it records the job it runs."""

    def __init__(self, folder: Path, status: RunnerStatus):
        self._folder = folder
        self.status = status
        self._write()

    def running(self, job: str | None, group: int | None = None) -> None:
        """Record the job running now (None between jobs) and, once its
        experiment is dispatched, the experiment's process group."""
        self.status = RunnerStatus(
            self.status.pid,
            self.status.command,
            self.status.device,
            self.status.started_at,
            job,
            group,
        )
        self._write()

    def _write(self) -> None:
        partial = self._folder / (STATE_NAME + ".partial")
        partial.write_text(json.dumps(self.status.__dict__) + "\n", encoding="utf-8")
        os.replace(partial, self._folder / STATE_NAME)


@contextmanager
def owning(root: Path, command: str, device: str) -> Iterator[Owner]:
    """Own the checkout at `root` as the job runner for the `with` block.

    Raises `RunnerBusy`, naming the owner, when another runner owns it.
    """
    folder = _folder(root)
    with open(folder / LOCK_NAME, "a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            current = runner_status(root)
            who = (
                f"jobs {current.command} (process {current.pid})" if current else "another runner"
            )
            raise RunnerBusy(
                f"{who} already runs jobs in this checkout; no second job is launched"
            ) from None
        status = RunnerStatus(os.getpid(), command, device, datetime.now(UTC).isoformat())
        try:
            yield Owner(folder, status)
        finally:
            (folder / STATE_NAME).unlink(missing_ok=True)


def runner_status(root: Path) -> RunnerStatus | None:
    """The runner owning the checkout at `root`, if one is alive."""
    path = Path(root).resolve() / RUNS_FOLDER / STATE_NAME
    try:
        status = RunnerStatus(**json.loads(path.read_text(encoding="utf-8")))
    except (FileNotFoundError, json.JSONDecodeError, TypeError):
        return None
    try:
        os.kill(status.pid, 0)
    except ProcessLookupError:
        return None  # Left by a runner that was killed outright.
    except PermissionError:
        pass
    return status


def record_failure(root: Path, name: str, reason: str) -> None:
    """Record that the job `name` failed, against its committed experiment folder."""
    folder = _folder(root) / FAILED_FOLDER
    folder.mkdir(exist_ok=True)
    record = {
        "experiment": _experiment_version(root, name),
        "reason": reason,
        "failed_at": datetime.now(UTC).isoformat(),
    }
    partial = folder / f"{name}.json.partial"
    partial.write_text(json.dumps(record) + "\n", encoding="utf-8")
    os.replace(partial, folder / f"{name}.json")


def clear_failure(root: Path, name: str) -> None:
    (Path(root).resolve() / RUNS_FOLDER / FAILED_FOLDER / f"{name}.json").unlink(missing_ok=True)


def failure(root: Path, name: str) -> str | None:
    """Why the job `name` failed, if it failed in the version of its experiment
    folder committed now; None when it has not, or its folder changed since."""
    path = Path(root).resolve() / RUNS_FOLDER / FAILED_FOLDER / f"{name}.json"
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except json.JSONDecodeError:
        return f"{path} cannot be read; remove it to run the job again"
    if record.get("experiment") != _experiment_version(root, name):
        return None
    return str(record.get("reason", "failed"))


def _experiment_version(root: Path, name: str) -> str | None:
    process = subprocess.run(
        ["git", "rev-parse", f"HEAD:experiments/{name}"],
        cwd=root,
        capture_output=True,
        text=True,
    )
    return process.stdout.strip() if process.returncode == 0 else None


def _folder(root: Path) -> Path:
    folder = Path(root).resolve() / RUNS_FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    return folder
