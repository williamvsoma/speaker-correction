"""Pausing both desktop workers for a collection session (ADR 0004, Quiet).

Before the first take of a session the collection program on the MacBook runs,
over SSH in the desktop checkout, `speaker-correction desktop pause --session
<id>`, and `desktop resume --session <id>` when the session ends, however it
ends. The pair coordinates the two workers that run on the desktop outside
their sandboxes:

- the job runner, in its own checkout: the session takes its hold on the
  runner's pause (`speaker_correction.pause`), which stops a running job and
  confirms that no experiment runs;
- Sandcastle, in its checkout: through `.sandcastle/collection-control.sh`,
  whose pause is confirmed once no ticket work is active.

`pause` exits 0 only once both are confirmed paused. Whatever the outcome it
prints one JSON object on standard output, giving each worker's state:

- `acquired`: this session paused it;
- `already_paused`: something else had paused it before this session;
- `failed`, with the reason.

Each worker also carries `held`: whether this session holds something on it
that its resume must release. The runner's pause is held by holders, so the
session takes a hold of its own even when the runner was already paused: it
then stays paused if the earlier holder resumes first. Sandcastle's pause is
one request: the session holds it only when it made the request. A worker
paused before another failed stays paused; nothing is rolled back.

What the session holds is also kept on the desktop, in
`.runs/desktop-sessions/<id>.json` of the checkout the command runs in, written
before each worker is asked and again once it has answered. So the pause holds
when the SSH connection drops (the command ignores the hangup and goes on to the
end) or the collection program fails, and `resume` finds what to release even
when the reply never reached the MacBook. `resume` releases only what the
record says the session holds: an `already_paused` worker stays paused, a repeat
releases nothing more, and a worker that fails to resume is named. The reply
from `pause` can be given back to it on standard input (`--state -`); it counts
only where the desktop has no record of the session.

A pause and a resume of one session never run at once: each holds the
session's lock, `<id>.lock` beside its record, from start to end, and every
change to the record is made under it. A `resume` that comes while the pause is
still waiting on a worker (the MacBook gave up on it, or the connection dropped
and the pause went on) ends that pause: it signals the pause, whose process id
the record holds, which asks no further worker and stops waiting, then releases
what the pause took. The resume marks the record released, so the session is
over: a later `pause` with its id pauses nothing.
"""

import fcntl
import json
import os
import re
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from speaker_correction.pause import (
    CONFIRM_TIMEOUT_SECONDS,
    QuietUnconfirmed,
    pause,
    resume,
)
from speaker_correction.quiet import QUIET_FOLDER, QuietRefused, pause_holds

RUNNER = "runner"
SANDCASTLE = "sandcastle"
WORKERS = (RUNNER, SANDCASTLE)

ACQUIRED = "acquired"
ALREADY_PAUSED = "already_paused"
FAILED = "failed"
REQUESTED = "requested"
"""In the record only, while a worker is being asked: the session may hold it."""

RESUMED = "resumed"
LEFT_PAUSED = "left_paused"
NOT_HELD = "not_held"

DEFAULT_RUNNER = Path.home() / "selfhost" / "job-runner" / "speaker-correction"
DEFAULT_SANDCASTLE = Path.home() / "selfhost" / "sandcastle" / "speaker-correction"
SANDCASTLE_WAIT_SECONDS = 600.0
"""How long `pause` waits for Sandcastle to finish the work it has started."""
CONTROL = Path(".sandcastle") / "collection-control.sh"
RECORDS = Path(QUIET_FOLDER) / "desktop-sessions"

UNCONFIRMED = 3
"""`desktop pause`'s exit status when every pause asked for stands but a worker
has not confirmed it yet (work still runs); 1 for any other failure."""

_SESSION = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")

CANCEL = signal.SIGUSR1
"""What a resume sends the session's pause still running, to end it."""
CANCELLED = "the session's resume came while the pause was still waiting; it asked no more"


class DesktopRefused(ValueError):
    """The session id or the state given back is not usable."""


class _Cancelled(Exception):
    """The session's resume ended the pause."""


class _Cancel:
    """The pause's side of a resume ending it: the signal handler marks the
    pause cancelled and stops the control script it waits on."""

    def __init__(self) -> None:
        self.cancelled = False
        self.child: subprocess.Popen | None = None

    def __call__(self, signum, frame) -> None:
        self.cancelled = True
        self.stop_child()

    def stop_child(self) -> None:
        child = self.child
        if child is not None and child.poll() is None:
            try:
                os.killpg(child.pid, signal.SIGTERM)
            except OSError:
                pass

    def sleep(self, seconds: float) -> None:
        """The runner pause's sleep: it ends the wait once cancelled."""
        if self.cancelled:
            raise _Cancelled
        time.sleep(seconds)
        if self.cancelled:
            raise _Cancelled


@dataclass(frozen=True)
class Desktop:
    """Where the two workers and the session records are on the desktop."""

    runner: Path = DEFAULT_RUNNER
    sandcastle: Path = DEFAULT_SANDCASTLE
    records: Path = Path(RECORDS)
    runner_timeout: float = CONFIRM_TIMEOUT_SECONDS
    sandcastle_wait: float = SANDCASTLE_WAIT_SECONDS


Say = Callable[[str], None]


def check_session(session: str) -> str:
    if not _SESSION.fullmatch(session or ""):
        raise DesktopRefused(
            f"a session id is letters, digits, '.', '_' and '-', starting with a letter "
            f"or digit, not {session!r}"
        )
    return session


def pause_desktop(session: str, desktop: Desktop, say: Say = lambda _: None) -> dict:
    """Pause the job runner, then Sandcastle, for `session`, and return the
    reply: each worker's state, whether the session holds it, and the detail."""
    session = check_session(session)
    cancel = _Cancel()
    # The handler is in place before the record names this process, so a
    # resume's signal never finds the default action, which would end it.
    try:
        previous = signal.signal(CANCEL, cancel)
    except ValueError:  # not the main thread: nothing can signal it anyway
        previous = None
    try:
        with _session_lock(desktop.records, session):
            record = _load(desktop.records, session) or _new_record(session)
            if record.get("released"):
                return _closed_reply(record)
            record["pausing"] = os.getpid()
            _save(desktop.records, record)
            try:
                _pause_runner(session, desktop, record, say, cancel)
                _pause_sandcastle(session, desktop, record, say, cancel)
            finally:
                record.pop("pausing", None)
                _save(desktop.records, record)
            return _reply("pause", record)
    finally:
        if previous is not None:
            signal.signal(CANCEL, previous)


def pause_exit(reply: Mapping) -> int:
    states = [reply["workers"][name] for name in WORKERS]
    failed = [worker for worker in states if worker["state"] == FAILED]
    if not failed:
        return 0
    return UNCONFIRMED if all(worker.get("unconfirmed") for worker in failed) else 1


def resume_desktop(
    session: str, desktop: Desktop, state: Mapping | None = None, say: Say = lambda _: None
) -> dict:
    """Release what `session` holds on each worker, and return the reply: each
    worker `resumed`, `left_paused` (paused by something else), `not_held`, or
    `failed` with the reason."""
    session = check_session(session)
    signalled: set[int] = set()

    def end_pause() -> None:
        """The lock is held: end the session's pause, if one is running."""
        try:
            record = _load(desktop.records, session)
        except DesktopRefused:
            return
        pid = record.get("pausing") if record else None
        if not isinstance(pid, int) or pid in signalled or pid == os.getpid():
            return
        signalled.add(pid)
        say(f"resume: ending {session}'s pause still running (process {pid})")
        try:
            os.kill(pid, CANCEL)
        except OSError:
            pass

    with _session_lock(desktop.records, session, busy=end_pause):
        record = _load(desktop.records, session)
        if record is None:
            record = _new_record(session)
            if state is not None:
                record["workers"] = _given_workers(session, state)
        elif "pausing" in record:
            # Holding the lock, no pause of the session runs: one that still
            # names itself was killed outright. Its id goes before any worker
            # is asked, so a resume run meanwhile never signals whoever has it.
            record.pop("pausing")
            _save(desktop.records, record)
        results = {
            RUNNER: _resume_runner(session, desktop, record, say),
            SANDCASTLE: _resume_sandcastle(desktop, record, say),
        }
        record["released"] = True
        record.pop("pausing", None)
        record["updated_at"] = datetime.now(UTC).isoformat()
        _save(desktop.records, record)
    return {
        "session": session,
        "command": "resume",
        "ok": all(result["state"] != FAILED for result in results.values()),
        "workers": results,
    }


def resume_exit(reply: Mapping) -> int:
    return 0 if reply["ok"] else 1


def summary(reply: Mapping) -> str:
    """One line per worker, for a person reading the SSH session."""
    lines = []
    for name in WORKERS:
        worker = reply["workers"][name]
        text = worker.get("reason") or worker.get("detail") or ""
        lines.append(f"{name}: {worker['state']}" + (f": {text}" if text else ""))
    return "\n".join(lines)


# The job runner.


def _pause_runner(
    session: str, desktop: Desktop, record: dict, say: Say, cancel: _Cancel
) -> None:
    before = record["workers"].get(RUNNER, {})
    root = desktop.runner
    if cancel.cancelled:
        _set(record, desktop, RUNNER, FAILED, held=bool(before.get("held")), reason=CANCELLED)
        return
    if not (root / ".git").exists():
        _set(record, desktop, RUNNER, FAILED, held=bool(before.get("held")),
             reason=f"no job runner checkout at {root}")
        return
    # The hold is taken inside pause(); from the moment it is asked for, the
    # session may hold it, and its resume releases it.
    _set(record, desktop, RUNNER, REQUESTED, held=True)
    say(f"runner: pausing in {root}")
    try:
        paused = pause(root, session, timeout=desktop.runner_timeout, sleep=cancel.sleep)
    except _Cancelled:
        _set(record, desktop, RUNNER, FAILED, held=True, reason=CANCELLED)
        return
    except QuietUnconfirmed as error:
        _set(record, desktop, RUNNER, FAILED, held=True, reason=str(error), unconfirmed=True)
        return
    except (QuietRefused, OSError) as error:
        _set(record, desktop, RUNNER, FAILED, held=_holds(root, session), reason=str(error))
        return
    others = paused.held_by_others
    # This session's own earlier hold (a repeated pause) is not something else's.
    state = ALREADY_PAUSED if others else ACQUIRED
    _set(record, desktop, RUNNER, state, held=True, detail=paused.report())


def _resume_runner(session: str, desktop: Desktop, record: dict, say: Say) -> dict:
    worker = record["workers"].get(RUNNER)
    if not worker or not worker.get("held"):
        return _untouched(worker)
    say(f"runner: releasing {session}'s hold in {desktop.runner}")
    try:
        resumed = resume(desktop.runner, session)
    except (QuietRefused, OSError) as error:
        return {"state": FAILED, "reason": f"the runner did not resume: {error}"}
    worker["held"] = False
    if not resumed.released:
        return {"state": NOT_HELD, "detail": resumed.report()}
    state = LEFT_PAUSED if resumed.remaining else RESUMED
    return {"state": state, "detail": resumed.report()}


def _holds(root: Path, session: str) -> bool:
    try:
        return any(hold.holder == session for hold in pause_holds(root))
    except (QuietRefused, OSError):
        # Cannot tell: the resume releases it, which is safe when there is none.
        return True


# Sandcastle.


def _pause_sandcastle(
    session: str, desktop: Desktop, record: dict, say: Say, cancel: _Cancel
) -> None:
    before = record["workers"].get(SANDCASTLE, {})
    ours = bool(before.get("held"))
    control = desktop.sandcastle / CONTROL
    if cancel.cancelled:
        _set(record, desktop, SANDCASTLE, FAILED, held=ours, reason=CANCELLED)
        return
    if not control.exists():
        _set(record, desktop, SANDCASTLE, FAILED, held=ours,
             reason=f"no {CONTROL} in {desktop.sandcastle}")
        return
    code, text = _control(desktop, ["status"], say, cancel)
    if cancel.cancelled:
        _set(record, desktop, SANDCASTLE, FAILED, held=ours, reason=CANCELLED)
        return
    if code == 4:
        ours = True  # no pause is requested: this session requests it
    elif code not in (0, 3):
        _set(record, desktop, SANDCASTLE, FAILED, held=ours,
             reason=f"its status could not be read (exit {code}): {text}")
        return
    _set(record, desktop, SANDCASTLE, REQUESTED if ours else ALREADY_PAUSED, held=ours)
    code, text = _control(
        desktop, ["pause", "--wait", f"{desktop.sandcastle_wait:g}"], say, cancel
    )
    if ours and not before.get("held") and "already requested" in text:
        ours = False  # another request came in between the status and the pause
    if cancel.cancelled:
        # The request may stand: the resume, waiting on the lock, clears it.
        _set(record, desktop, SANDCASTLE, FAILED, held=ours, reason=CANCELLED)
    elif code == 0:
        state = ACQUIRED if ours else ALREADY_PAUSED
        _set(record, desktop, SANDCASTLE, state, held=ours, detail=_last(text))
    elif code == 3:
        _set(record, desktop, SANDCASTLE, FAILED, held=ours, unconfirmed=True,
             reason=f"not confirmed after {desktop.sandcastle_wait:g} s: {_last(text)}")
    else:
        _set(record, desktop, SANDCASTLE, FAILED, held=ours,
             reason=f"the pause failed (exit {code}): {text}")


def _resume_sandcastle(desktop: Desktop, record: dict, say: Say) -> dict:
    worker = record["workers"].get(SANDCASTLE)
    if not worker or not worker.get("held"):
        return _untouched(worker)
    code, text = _control(desktop, ["resume"], say)
    if code != 0:
        return {"state": FAILED, "reason": f"Sandcastle did not resume (exit {code}): {text}"}
    worker["held"] = False
    return {"state": RESUMED, "detail": _last(text)}


def _control(
    desktop: Desktop, arguments: list[str], say: Say, cancel: _Cancel | None = None
) -> tuple[int, str]:
    """Run collection-control.sh in the Sandcastle checkout, passing on what it
    says as it says it, and return its exit status and output. A cancelled
    pause stops it, with whatever it started, in its own process group."""
    command = [str(desktop.sandcastle / CONTROL), *arguments]
    try:
        process = subprocess.Popen(
            command,
            cwd=desktop.sandcastle,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            text=True,
            start_new_session=True,
        )
    except OSError as error:
        return 1, f"{command[0]} could not be run: {error}"
    if cancel is not None:
        cancel.child = process
        if cancel.cancelled:  # the signal came before the child was known
            cancel.stop_child()
    lines = []
    assert process.stdout is not None
    for line in process.stdout:
        lines.append(line.rstrip("\n"))
        say(f"sandcastle: {lines[-1]}")
    code = process.wait()
    if cancel is not None:
        cancel.child = None
    return code, "\n".join(lines).strip()


# Common to both.


def _untouched(worker: Mapping | None) -> dict:
    if worker and worker.get("state") == ALREADY_PAUSED:
        return {"state": LEFT_PAUSED, "detail": "paused before this session; not its to release"}
    return {"state": NOT_HELD, "detail": "this session holds no pause on it"}


def _set(record: dict, desktop: Desktop, name: str, state: str, *, held: bool, **more) -> None:
    record["workers"][name] = {"state": state, "held": held, **more}
    record["updated_at"] = datetime.now(UTC).isoformat()
    _save(desktop.records, record)


def _reply(command: str, record: Mapping) -> dict:
    workers = {}
    for name in WORKERS:
        worker = dict(record["workers"].get(name) or {"state": FAILED, "held": False})
        if worker["state"] == REQUESTED:
            worker.update(state=FAILED, reason="the pause did not answer")
        workers[name] = worker
    return {
        "session": record["session"],
        "command": command,
        "ok": all(worker["state"] != FAILED for worker in workers.values()),
        "workers": workers,
    }


def _given_workers(session: str, state: Mapping) -> dict:
    """The workers of a pause reply given back to resume."""
    try:
        if state["session"] != session:
            raise DesktopRefused(
                f"the state given is session {state['session']!r}'s, not {session!r}'s"
            )
        workers = state["workers"]
        return {
            name: {"state": str(workers[name]["state"]), "held": bool(workers[name]["held"])}
            for name in WORKERS
            if name in workers
        }
    except (KeyError, TypeError) as error:
        raise DesktopRefused(f"the state given is not a desktop pause reply ({error})") from error


def read_state(text: str) -> dict:
    try:
        state = json.loads(text)
    except json.JSONDecodeError as error:
        raise DesktopRefused(f"the state given is not JSON ({error})") from error
    if not isinstance(state, dict):
        raise DesktopRefused("the state given is not a desktop pause reply")
    return state


def _closed_reply(record: Mapping) -> dict:
    """The pause of a session already resumed: it asks no worker."""
    reason = (
        f"session {record['session']} was already resumed and is over; "
        "a new session pauses with a new id"
    )
    workers = {
        name: {
            "state": FAILED,
            "held": bool((record["workers"].get(name) or {}).get("held")),
            "reason": reason,
        }
        for name in WORKERS
    }
    return {"session": record["session"], "command": "pause", "ok": False, "workers": workers}


@contextmanager
def _session_lock(
    records: Path, session: str, busy: Callable[[], None] | None = None
) -> Iterator[None]:
    """Hold the session's lock, so that its pause and its resume never run at
    once. While another holds it, `busy` is called every 50 ms, if given."""
    records.mkdir(parents=True, exist_ok=True)
    with open(records / f"{session}.lock", "a") as lock:
        if busy is None:
            fcntl.flock(lock, fcntl.LOCK_EX)
        else:
            while True:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    busy()
                    time.sleep(0.05)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def _new_record(session: str) -> dict:
    return {"session": session, "workers": {}}


def _load(records: Path, session: str) -> dict | None:
    path = records / f"{session}.json"
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, json.JSONDecodeError) as error:
        raise DesktopRefused(f"the session record {path} cannot be read ({error})") from error
    if not isinstance(record, dict) or not isinstance(record.get("workers"), dict):
        raise DesktopRefused(f"the session record {path} cannot be read")
    return record


def _save(records: Path, record: Mapping) -> None:
    records.mkdir(parents=True, exist_ok=True)
    path = records / f"{record['session']}.json"
    partial = path.with_name(path.name + f".{os.getpid()}.partial")
    partial.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    os.replace(partial, path)


def _last(text: str) -> str:
    return text.strip().splitlines()[-1] if text.strip() else ""


def emit(text: str, stream=None) -> None:
    """Write a line, carrying on when nobody reads any more (a dropped SSH
    connection): the pause and its record matter, not who sees them."""
    try:
        print(text, file=stream or sys.stdout, flush=True)
    except OSError:
        pass
