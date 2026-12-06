"""Pausing the job runner for a collection session (ADR 0004, Quiet).

Before the first take of a session the collection program runs, over SSH in the
runner's checkout on the desktop, `speaker-correction jobs pause --holder <id>`,
and `jobs resume --holder <id>` when the session ends.

A pause is held by holders (`quiet.hold_pause`). While any hold remains, neither
`jobs serve` nor `jobs run-one` launches an experiment, and the experiment
command itself refuses to start, so a launch racing the pause either starts
first or is refused. The pause then stops a job the runner already runs: it
sends the job's process group SIGTERM, and SIGKILL after a grace period, and
waits until no process holds the running lock, that is until nothing can still
train. Only then does it report success. A job stopped this way stays pending:
the runner records no failure and commits nothing of it, and runs it again from
the start once every hold is released.

Holds are in `.runs/runner-pause.json`, a plain file: they outlive the
collection program, survive a runner restart and never expire. A holder's own
`resume` removes only its hold, and is safe to repeat; the runner stays paused
while another hold, or the quiet reservation, remains.
"""

import os
import signal
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from speaker_correction.quiet import (
    QuietRefused,
    experiment_runs,
    hold_pause,
    release_pause,
)
from speaker_correction.quiet import (
    holder as quiet_holder,
)
from speaker_correction.runner import runner_status

CONFIRM_TIMEOUT_SECONDS = 60.0
"""How long a pause waits for the running experiment to end before it reports
that quiet is not confirmed."""
STOP_GRACE_SECONDS = 30.0
"""How long a stopped experiment is given to end on SIGTERM before it is killed."""
QUIET_UNCONFIRMED = 3
"""The exit status of `jobs pause` when the pause is held but quiet is not
confirmed, so the collection program can tell it from any other failure (1)."""


class QuietUnconfirmed(RuntimeError):
    """The pause is held, so nothing new starts, but an experiment still runs."""


@dataclass(frozen=True)
class Paused:
    """A pause confirmed quiet: no experiment runs in the checkout."""

    holder: str
    acquired: bool
    """True when the runner was not paused before this holder paused it."""
    already: tuple[str, ...]
    """What already kept the runner quiet: each earlier hold (this holder's own
    included, when it paused again) and the quiet reservation."""
    stopped: str | None
    """The job the pause stopped; it stays pending. None when none ran."""

    @property
    def held_by_others(self) -> tuple[str, ...]:
        """What kept the runner quiet before, less this holder's own earlier hold."""
        return tuple(what for what in self.already if what != f"paused by {self.holder}")

    def report(self) -> str:
        if self.acquired:
            said = f"paused for {self.holder}"
        else:
            said = f"already paused ({'; '.join(self.already)}); {self.holder} holds it too"
        if self.stopped:
            said += f"; stopped {self.stopped}, which stays pending"
        return said + "; quiet confirmed: no experiment is running"


@dataclass(frozen=True)
class Resumed:
    holder: str
    released: bool
    """False when the holder held no pause: resuming again is safe."""
    remaining: tuple[str, ...]
    """What still keeps the runner quiet: other holds and the quiet reservation."""

    def report(self) -> str:
        said = (
            f"pause released by {self.holder}"
            if self.released
            else f"{self.holder} held no pause"
        )
        if self.remaining:
            return said + f"; the runner stays paused ({'; '.join(self.remaining)})"
        return said + "; the queue resumes"


def pause(
    root: Path,
    holder: str,
    *,
    timeout: float = CONFIRM_TIMEOUT_SECONDS,
    grace: float = STOP_GRACE_SECONDS,
    poll: float = 0.05,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> Paused:
    """Pause the job runner of the checkout at `root` for `holder`, stop the job
    it runs, and confirm that no experiment runs.

    The hold is taken first, so from then on nothing starts. Raises
    `QuietUnconfirmed` when an experiment still runs `timeout` seconds later
    (one started by hand, which the pause does not stop, or one that outlived
    SIGKILL); the hold stays, so the caller can stop it and pause again, or
    resume. Raises `QuietRefused` for an empty holder or an unreadable pause.
    """
    root = Path(root).resolve()
    earlier = hold_pause(root, holder)
    holder = holder.strip()
    already = [f"paused by {hold.holder}" for hold in earlier] + _reservation(root)

    deadline = clock() + timeout
    terminated: dict[int, float] = {}
    killed: set[int] = set()
    stopped = None
    while experiment_runs(root):
        status = runner_status(root)
        if status is not None and status.job is not None and status.group is not None:
            group = status.group
            if group not in terminated:
                _signal_group(group, signal.SIGTERM)
                terminated[group] = clock()
                stopped = status.job
            elif group not in killed and clock() - terminated[group] >= grace:
                _signal_group(group, signal.SIGKILL)
                killed.add(group)
        if clock() >= deadline:
            raise QuietUnconfirmed(_unconfirmed(holder, timeout, status, terminated, stopped))
        sleep(poll)
    return Paused(holder, not already, tuple(already), stopped)


def resume(root: Path, holder: str) -> Resumed:
    """Release `holder`'s hold on the job runner's pause in the checkout at
    `root`. Other holds, and the quiet reservation, keep it paused."""
    root = Path(root).resolve()
    released, remaining = release_pause(root, holder)
    left = [f"paused by {hold.holder}" for hold in remaining] + _reservation(root)
    return Resumed(holder.strip(), released, tuple(left))


def _reservation(root: Path) -> list[str]:
    try:
        session = quiet_holder(root)
    except QuietRefused as error:
        return [str(error)]
    return [] if session is None else [f"quiet reserved by {session}"]


def _signal_group(group: int, signum: int) -> None:
    try:
        os.killpg(group, signum)
    except (ProcessLookupError, PermissionError):
        # Gone already, or not ours to stop: the running lock tells which.
        pass


def _unconfirmed(
    holder: str, timeout: float, status, terminated: dict[int, float], stopped: str | None
) -> str:
    """What still runs, as the runner and the running lock tell it now."""
    if status is not None and status.job is not None and status.group in terminated:
        what = f"{status.job}, stopped by the pause, still runs after {timeout:g} s"
    elif status is not None and status.job is not None:
        what = f"jobs {status.command} (process {status.pid}) is launching {status.job}"
    else:
        what = (
            "an experiment the job runner did not start (by hand, say) runs in this "
            "checkout; the pause does not stop it"
        )
        if stopped is not None:
            what += f" (it stopped the runner's {stopped}, which stays pending)"
    return (
        f"quiet not confirmed: {what}. The pause stays held by {holder}, so nothing new "
        f"starts: stop the experiment and pause again, or release it with "
        f"jobs resume --holder {holder}"
    )
