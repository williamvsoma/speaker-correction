"""The job runner: run pending experiments from a host checkout and commit their
results (ADR 0004).

The runner works in an ordinary Git checkout on the Linux desktop, outside any
Sandcastle sandbox. It runs the same `uv run speaker-correction experiment`
command William runs by hand, and when that leaves `results/<name>/result.json`
it commits the result and the plot beside it, and nothing else.

`run_one` runs one named experiment. `serve` serves the queue: between jobs it
brings the checkout up to date with its tracked branch and pushes the results
it committed, then runs the first pending job, one at a time. Either owns the
checkout while it runs (`runner.owning`), so a second `serve` or `run-one`
cannot launch a second job. A run that fails is recorded (`runner.record_failure`)
and `serve` goes on to the next pending job. See `docs/agents/job-runner.md`.
"""

import os
import shutil
import signal
import subprocess
import threading
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from speaker_correction.experiment import PLOT_NAMES, RESULT_NAME, result_folder
from speaker_correction.queue import INVALID, job_state, pending_jobs
from speaker_correction.quiet import QuietRefused, holder
from speaker_correction.runner import clear_failure, owning, record_failure

STOP_GRACE_SECONDS = 30.0
"""How long a stopped runner gives its experiment to end before killing it."""


class JobFailed(RuntimeError):
    """The job did not finish with a result, so nothing was committed."""


class JobDeferred(JobFailed):
    """A collection session reserved quiet as the job launched, so it did not
    start. It is not recorded as failed: the job stays pending."""


def _quiet_held(root: Path) -> bool:
    try:
        return holder(root) is not None
    except QuietRefused:
        # An unreadable reservation also keeps every experiment from starting.
        return True


def experiment_command(name: str, device: str) -> list[str]:
    """The command the runner dispatches, the same one William can type."""
    return ["uv", "run", "speaker-correction", "experiment", name, "--device", device]


def checkout_root(start: Path) -> Path:
    """The top of the Git checkout holding `start`."""
    return Path(_git(Path(start), "rev-parse", "--show-toplevel"))


def run_one(name: str, device: str, *, root: Path) -> str:
    """Run the pending experiment `name` in the checkout at `root` and commit its result.

    Returns the commit's hash. Raises `RunnerBusy` when another runner owns the
    checkout, and `JobFailed`, with no commit made, when the experiment already
    has a result (it is not pending), its queue declaration `job.toml` is
    invalid, it does not finish with a result, or its result cannot be
    committed, in which case the collected result is removed again so the
    experiment stays pending. A failed job, run again by name, is run.
    """
    root = Path(root).resolve()
    with owning(root, "run-one", device) as owner:
        owner.running(name)
        return _run_owned(name, device, root)


def _run_owned(name: str, device: str, root: Path) -> str:
    results = result_folder(root, name)
    result = results / RESULT_NAME
    if result.exists():
        raise JobFailed(f"experiment {name!r} is not pending: {result} already exists")
    job = job_state(root, name)
    if job.state == INVALID:
        raise JobFailed(f"experiment {name!r} is invalid and is not launched: {job.problem}")

    try:
        status = _dispatch(experiment_command(name, device), root)
        if status != 0 and _quiet_held(root):
            # The experiment refuses to start once a collection session holds
            # quiet, which it may have taken after the runner last looked. Such
            # a run is not a failure: the job stays pending.
            raise JobDeferred(
                f"quiet was reserved as {name} launched, so it did not start; "
                f"{name} stays pending"
            )
        if status != 0 or not result.is_file():
            raise JobFailed(
                f"experiment {name!r} did not finish (status {status}); no result committed"
            )
        commit = _commit_result(name, root)
    except JobDeferred:
        raise
    except JobFailed as error:
        record_failure(root, name, str(error))
        raise
    clear_failure(root, name)
    return commit


def _dispatch(command: list[str], root: Path) -> int:
    """Run the experiment; if the runner is stopped meanwhile, stop it too.

    The experiment runs in a process group of its own, `uv`, the experiment
    command and its script together, so a stop reaches every one of them and
    no script is left training after the runner has gone.
    """
    process = subprocess.Popen(command, cwd=root, start_new_session=True)
    try:
        return process.wait()
    except BaseException:
        _signal_group(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=STOP_GRACE_SECONDS)
        except subprocess.TimeoutExpired:
            pass
        # Whatever of the group is still there is killed.
        _signal_group(process.pid, signal.SIGKILL)
        process.wait()
        raise


def _signal_group(group: int, signum: int) -> None:
    try:
        os.killpg(group, signum)
    except ProcessLookupError:
        pass


def _commit_result(name: str, root: Path) -> str:
    results = result_folder(root, name)
    result = results / RESULT_NAME
    paths = [str(p.relative_to(root)) for p in (results / plot for plot in PLOT_NAMES)]
    paths = [p for p in paths if (root / p).is_file()] + [str(result.relative_to(root))]
    try:
        _git(root, "add", "--", *paths)
        # Naming the paths commits only them, whatever else is staged in the checkout.
        _git(root, "commit", "--quiet", "-m", f"Result of experiment {name}", "--", *paths)
    except JobFailed as error:
        # Without a commit the result must not stay behind: the experiment is
        # pending again and the next run starts it afresh.
        subprocess.run(["git", "reset", "-q", "--", *paths], cwd=root, capture_output=True)
        shutil.rmtree(results, ignore_errors=True)
        raise JobFailed(f"experiment {name!r} result not committed: {error}") from error
    return _git(root, "rev-parse", "HEAD")


def serve(
    device: str,
    *,
    root: Path,
    interval: float = 60.0,
    stop: threading.Event | None = None,
    log: Callable[[str], None] | None = None,
) -> None:
    """Serve the queue of the checkout at `root` on `device`, one job at a time,
    until `stop` is set (or the process is interrupted).

    Before each job, and every `interval` seconds while no job is pending, the
    checkout is brought up to date with its tracked branch and the results
    committed here are pushed to it. Raises `RunnerBusy` when another runner
    owns the checkout, and `JobFailed` when its branch tracks no remote branch.
    """
    root = Path(root).resolve()
    stop = stop or threading.Event()
    log = log or _print
    remote, branch = tracked_branch(root)
    with owning(root, "serve", device) as owner:
        log(f"serving the queue on {device}, tracking {remote}/{branch}")
        waiting = ""
        while not stop.is_set():
            _update(root, remote, branch, log)
            try:
                quiet = holder(root)
            except QuietRefused as error:
                quiet = str(error)
            jobs = [] if quiet else pending_jobs(root)
            if not jobs:
                note = f"quiet reserved by {quiet}; waiting" if quiet else "no pending job; waiting"
                if note != waiting:
                    log(note)
                    waiting = note
                stop.wait(interval)
                continue
            waiting = ""
            name = jobs[0].name
            log(f"running {name}")
            owner.running(name)
            try:
                commit = _run_owned(name, device, root)
            except JobDeferred as error:
                log(str(error))
            except JobFailed as error:
                log(f"failed {name}: {error}")
            else:
                log(f"committed the result of {name}: {commit}")
                _publish(root, remote, branch, log)
            finally:
                owner.running(None)


def tracked_branch(root: Path) -> tuple[str, str]:
    """The remote and the branch on it that the checkout's branch tracks."""
    branch = _git(root, "symbolic-ref", "--short", "HEAD")
    try:
        remote = _git(root, "config", f"branch.{branch}.remote")
        merge = _git(root, "config", f"branch.{branch}.merge")
    except JobFailed:
        raise JobFailed(
            f"branch {branch!r} tracks no remote branch; "
            f"set it with git branch --set-upstream-to=origin/{branch}"
        ) from None
    return remote, merge.removeprefix("refs/heads/")


def _update(root: Path, remote: str, branch: str, log: Callable[[str], None]) -> None:
    """Bring the checkout up to date, keeping and pushing its own result commits."""
    try:
        _git(root, "pull", "--quiet", "--rebase", remote, branch)
    except JobFailed as error:
        subprocess.run(["git", "rebase", "--abort"], cwd=root, capture_output=True)
        log(f"could not update the checkout; serving it as it is: {error}")
        return
    _publish(root, remote, branch, log)


def _publish(root: Path, remote: str, branch: str, log: Callable[[str], None]) -> None:
    """Push the result commits the remote branch lacks.

    Only result commits are pushed: when any commit the remote branch lacks is
    a merge or changes a path outside `results/`, nothing is pushed and the
    first such commit is named, for the owner to deal with by hand.
    """
    try:
        lacking = _git(root, "rev-list", "--reverse", f"{remote}/{branch}..HEAD").split()
        if not lacking:
            return
        for commit in lacking:
            blocking = _not_a_result(root, commit)
            if blocking:
                subject = _git(root, "log", "-1", "--format=%h %s", commit)
                log(
                    f"commit {subject} {blocking}, so the runner pushes nothing; "
                    f"push or drop it by hand"
                )
                return
        _git(root, "push", "--quiet", remote, f"HEAD:refs/heads/{branch}")
    except JobFailed as error:
        # The commit stays here; the next update rebases it and pushes again.
        log(f"could not push the results yet: {error}")


def _not_a_result(root: Path, commit: str) -> str:
    """Why `commit` is not a result commit, or "" when it changes only `results/`."""
    parents = _git(root, "rev-list", "--parents", "-n", "1", commit).split()[1:]
    if len(parents) > 1:
        return "is a merge"
    paths = _git(
        root, "diff-tree", "--root", "--no-commit-id", "--name-only", "-r", "-z", commit
    ).split("\0")
    outside = [path for path in paths if path and not path.startswith("results/")]
    if outside:
        return f"changes {outside[0]}, outside results/"
    return ""


def _print(message: str) -> None:
    print(f"{datetime.now().isoformat(timespec='seconds')} {message}", flush=True)


def _git(root: Path, *arguments: str) -> str:
    process = subprocess.run(["git", *arguments], cwd=root, capture_output=True, text=True)
    if process.returncode != 0:
        raise JobFailed(f"git {' '.join(arguments)} failed: {process.stderr.strip()}")
    return process.stdout.strip()
