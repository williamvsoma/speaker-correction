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
from speaker_correction.queue import (
    INVALID,
    REFUSED,
    WAITING,
    declared_jobs,
    job_state,
    pending_jobs,
)
from speaker_correction.quiet import QuietRefused, holder, pause_holds
from speaker_correction.readiness import MANIFEST, READY, check_takes, resolve_data_root
from speaker_correction.runner import Owner, clear_failure, owning, record_failure

STOP_GRACE_SECONDS = 30.0
"""How long a stopped runner gives its experiment to end before killing it."""


class JobFailed(RuntimeError):
    """The job did not finish with a result, so nothing was committed."""


class JobDeferred(JobFailed):
    """A collection session reserved quiet or paused the runner as the job
    launched, so it did not start, or the pause stopped it. It is not recorded
    as failed and nothing of it is committed: the job stays pending."""


def _quiet_held(root: Path) -> bool:
    """Whether the quiet reservation or a hold on the runner's pause keeps
    experiments from starting in the checkout."""
    return bool(quiet_reasons(root))


def quiet_reasons(root: Path) -> list[str]:
    """What keeps the runner from launching: each hold on its pause, and the
    quiet reservation. An unreadable pause or reservation keeps every
    experiment from starting too, and is named."""
    held = []
    try:
        held += [f"paused by {hold.holder}" for hold in pause_holds(root)]
    except QuietRefused as error:
        held.append(str(error))
    try:
        session = holder(root)
    except QuietRefused as error:
        held.append(str(error))
    else:
        if session is not None:
            held.append(f"quiet reserved by {session}")
    return held


def experiment_command(name: str, device: str, data_root: Path | None = None) -> list[str]:
    """The command the runner dispatches, the same one William can type; with
    the data folder for an experiment that reads takes."""
    command = ["uv", "run", "speaker-correction", "experiment", name, "--device", device]
    if data_root is not None:
        command += ["--data-root", str(data_root)]
    return command


def checkout_root(start: Path) -> Path:
    """The top of the Git checkout holding `start`."""
    return Path(_git(Path(start), "rev-parse", "--show-toplevel"))


def run_one(name: str, device: str, *, root: Path, data_root: Path | None = None) -> str:
    """Run the pending experiment `name` in the checkout at `root` and commit its result.

    Returns the commit's hash. Raises `RunnerBusy` when another runner owns the
    checkout, and `JobFailed`, with no commit made, when the experiment already
    has a result (it is not pending), its queue declaration `job.toml` is
    invalid, it names a take in the locked test without declaring
    opens_locked_test, a take it names is not in the data folder `data_root`
    (`~/data/speaker-correction/` by default) yet, it does not finish with a
    result, or its result cannot be committed, in which case the collected
    result is removed again so the experiment stays pending. A failed job, run
    again by name, is run.
    """
    root = Path(root).resolve()
    data_root = resolve_data_root(data_root)
    with owning(root, "run-one", device) as owner:
        owner.running(name)
        return _run_owned(name, device, root, data_root, owner)


def _run_owned(name: str, device: str, root: Path, data_root: Path, owner: Owner) -> str:
    held = quiet_reasons(root)
    if held:
        raise JobDeferred(f"{'; '.join(held)}, so {name} is not launched; {name} stays pending")
    results = result_folder(root, name)
    result = results / RESULT_NAME
    if result.exists():
        raise JobFailed(f"experiment {name!r} is not pending: {result} already exists")
    job = job_state(root, name, data_folder=data_root)
    if job.state in (INVALID, REFUSED, WAITING):
        raise JobFailed(f"experiment {name!r} is {job.state} and is not launched: {job.problem}")
    if job.required_takes:
        # A job run by name is checked as a pending one is, queued or not.
        takes = check_takes(
            job.required_takes,
            manifest=root / MANIFEST,
            data_folder=data_root,
            opens_locked_test=job.opens_locked_test,
        )
        if takes.state != READY:
            raise JobFailed(
                f"experiment {name!r} is {takes.state} and is not launched: {takes.reason}"
            )

    command = experiment_command(name, device, data_root if job.required_takes else None)
    try:
        status = _dispatch(command, root, lambda group: owner.running(name, group))
        owner.running(name)  # Its group is gone: nothing is left to stop.
        if status != 0 and _quiet_held(root):
            # The experiment refuses to start once quiet is reserved or the
            # runner paused, which may have happened after the runner last
            # looked, and a pause stops one already running. Neither is a
            # failure: nothing of the run is kept and the job stays pending.
            _discard_result(results)
            raise JobDeferred(
                f"quiet was taken as {name} ran, so it did not start or was stopped; "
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


def _discard_result(results: Path) -> None:
    """Remove a result a stopped run may have collected before it was stopped:
    the job is pending, so no result of it is committed."""
    for name in (RESULT_NAME, RESULT_NAME + ".partial"):
        (results / name).unlink(missing_ok=True)


def _dispatch(
    command: list[str], root: Path, started: Callable[[int], None] | None = None
) -> int:
    """Run the experiment; if the runner is stopped meanwhile, stop it too.

    The experiment runs in a process group of its own, `uv`, the experiment
    command and its script together, so a stop reaches every one of them and
    no script is left training after the runner has gone. `started` is told
    the group as soon as it exists, so a pause can stop it too.
    """
    process = subprocess.Popen(command, cwd=root, start_new_session=True)
    try:
        if started is not None:
            started(process.pid)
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
    data_root: Path | None = None,
    stop: threading.Event | None = None,
    log: Callable[[str], None] | None = None,
) -> None:
    """Serve the queue of the checkout at `root` on `device`, one job at a time,
    until `stop` is set (or the process is interrupted).

    Before each job, and every `interval` seconds while no job is pending, the
    checkout is brought up to date with its tracked branch and the results
    committed here are pushed to it. A job naming takes waits until they are in
    the data folder `data_root` (`~/data/speaker-correction/` by default), while
    the jobs after it run. Raises `RunnerBusy` when another runner
    owns the checkout, and `JobFailed` when its branch tracks no remote branch.
    """
    root = Path(root).resolve()
    data_root = resolve_data_root(data_root)
    stop = stop or threading.Event()
    log = log or _print
    remote, branch = tracked_branch(root)
    with owning(root, "serve", device) as owner:
        log(
            f"serving the queue on {device}, tracking {remote}/{branch}, "
            f"takes from {data_root}"
        )
        waiting = ""
        while not stop.is_set():
            _update(root, remote, branch, log)
            quiet = "; ".join(quiet_reasons(root))
            jobs = [] if quiet else pending_jobs(root, data_folder=data_root)
            if not jobs:
                note = f"{quiet}; waiting" if quiet else "no pending job; waiting"
                if not quiet:
                    note += _held_back(root, data_root)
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
                commit = _run_owned(name, device, root, data_root, owner)
            except JobDeferred as error:
                log(str(error))
            except JobFailed as error:
                log(f"failed {name}: {error}")
            else:
                log(f"committed the result of {name}: {commit}")
                _publish(root, remote, branch, log)
            finally:
                owner.running(None)


def _held_back(root: Path, data_root: Path) -> str:
    """The jobs waiting for their takes or refused, with why, one per line."""
    held = [
        f"\n  {job.name} {job.state}: {job.problem}"
        for job in declared_jobs(root, data_folder=data_root)
        if job.state in (WAITING, REFUSED)
    ]
    return "".join(held)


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
