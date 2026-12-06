"""Ending a collection session: what it paused on the desktop is resumed and
the MacBook's quiet reservation is released (ADR 0004, Quiet).

A session holds both from its admission (`admission.admit`) until it ends, through
every break between takes: a mic move and a latched stop keep them, so no training
and no ticket work on either machine can spoil a later take of the session. It
ends, once playback and capture have ended, in one of three ways:

- `completed`: `collect` ends it itself once the plan's last take is recorded;
- `cancelled`: the agent ends it before the plan is complete;
- `failed`: the agent ends a session that could not go on, a start that was
  never admitted (a partial desktop pause, an unreachable desktop) among them.

`end_session` reads the session's record (`sessions/<id>.json` in the data
folder, written by admission). Where it says the session may hold a desktop
worker, on any admission attempt, it runs `desktop resume --session <id>` over
SSH (`speaker_correction.desktop`). The desktop releases only what its own record
of the session says the session holds, so an `already_paused` worker stays
paused, and a repeat releases nothing more. Where the MacBook has the desktop's
pause reply, it is given back with `--state -`, for a desktop that has lost its
record; where it has none, nothing is given in its place. Each worker comes back
`resumed`, `left_paused` (paused by something else, left so), `not_held` or
`failed` with the desktop's reason; a reply that cannot be read for certain, or
no reply, leaves the worker held (`unreachable`, `ambiguous`).

Then the MacBook's quiet reservation is released, whatever the desktop said:
playback and capture have ended. One held by another session (a start refused
because of it) is not this session's, and is left alone. A worker still held is kept in the record
(`holds`), with every end attempt, and the summary names it and the command to
run again once it is fixed; the repeat asks the desktop only while something is
still held. An ended session is over: `admit` refuses it, so a new session takes
a new id.

`collect` holds the session's lock (`sessions/<id>.lock`) while it runs takes,
and checks under it that the session still holds its reservation; the end
refuses while it is held, so a session never ends under a take. The collect
command admits the session under the same lock, so an admission and an end
never write the record at once.
"""

import fcntl
import json
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from speaker_correction.admission import (
    AMBIGUOUS,
    SERVICES,
    UNREACHABLE,
    UNREACHABLE_EXIT,
    DesktopLink,
    _ask,
    _json_or_none,
    _last,
    _load,
    _now,
    _save,
    record_path,
)
from speaker_correction.desktop import (
    FAILED as WORKER_FAILED,
)
from speaker_correction.desktop import (
    LEFT_PAUSED,
    NOT_HELD,
    RESUMED,
    WORKERS,
    check_session,
)
from speaker_correction.quiet import QuietHeldByOther, QuietRefused, release

COMPLETED = "completed"
CANCELLED = "cancelled"
FAILED = "failed"
OUTCOMES = (COMPLETED, CANCELLED, FAILED)

RELEASED = (RESUMED, LEFT_PAUSED, NOT_HELD)
"""What the desktop says of a worker the session no longer holds."""

Say = Callable[[str], None]


class SessionBusy(RuntimeError):
    """A collect run of the session still runs, so it is not ended under it."""


@dataclass(frozen=True)
class WorkerRelease:
    """One desktop worker at the session's end: what the desktop said
    (`resumed`, `left_paused`, `not_held`, `failed`) or why nothing usable came
    back (`unreachable`, `ambiguous`), whether the session may still hold it,
    and the desktop's reason or detail."""

    name: str
    state: str
    held: bool
    reason: str = ""


@dataclass(frozen=True)
class SessionEnd:
    """What `end_session` did."""

    session: str
    outcome: str
    workers: tuple[WorkerRelease, ...]
    quiet_released: bool
    """Whether this end released the reservation (False when none was held)."""
    quiet_problem: str
    """Why a reservation this session may hold could not be released."""
    record: Path
    quiet_holder: str = ""
    """Another session holding the reservation, left alone: it is not this one's."""

    @property
    def released(self) -> bool:
        """Nothing is held for the session any more, on either machine."""
        return not self.quiet_problem and not any(w.held for w in self.workers)

    def summary(self) -> str:
        lines = [f"session {self.session} ended ({self.outcome})"]
        for worker in self.workers:
            lines.append(
                f"{worker.name}: {worker.state}" + (f": {worker.reason}" if worker.reason else "")
            )
        if self.quiet_released:
            lines.append(f"MacBook: quiet released by session {self.session}")
        elif self.quiet_holder:
            lines.append(
                f"MacBook: the quiet reservation is held by session {self.quiet_holder!r}, not "
                f"{self.session}; it was left alone"
            )
        elif self.quiet_problem:
            lines.append(f"MacBook: the quiet reservation was not released: {self.quiet_problem}")
        else:
            lines.append(f"MacBook: session {self.session} held no quiet reservation")
        retry = (
            f"speaker-correction session end --session {self.session} --outcome {self.outcome}"
        )
        for worker in self.workers:
            if worker.held:
                service = SERVICES[worker.name]
                # A failed resume leaves the pause; no usable reply may have.
                still = "is still" if worker.state == WORKER_FAILED else "may still be"
                lines.append(
                    f"{service[:1].upper()}{service[1:]} ({worker.name}) {still} paused for "
                    f"session {self.session}: {worker.state}"
                    + (f": {worker.reason}" if worker.reason else "")
                    + f". Fix it, then run '{retry}' again: the desktop keeps what the session "
                    f"holds, and a repeat releases nothing more"
                )
        if self.quiet_problem:
            lines.append(f"Fix the MacBook's reservation, then run '{retry}' again")
        return "\n".join(lines)


@contextmanager
def collecting(session: str, data_folder: Path) -> Iterator[None]:
    """Hold the session's lock while a collect run of it runs takes. Raises
    `SessionBusy` if another holds it, and `DesktopRefused` for a session id
    that cannot name a record."""
    with _lock(check_session(session), data_folder):
        yield


def end_session(
    session: str,
    *,
    outcome: str,
    checkout: Path,
    data_folder: Path,
    link: DesktopLink | None = None,
    say: Say = lambda _: None,
) -> SessionEnd:
    """End `session` as `outcome` (`completed`, `cancelled` or `failed`): resume
    over `link` what its record says it may hold on the desktop, and release its
    quiet reservation in `checkout`. Safe to repeat. Raises `SessionBusy` while
    a collect run of it runs, `ValueError` for an outcome not in the list and
    `DesktopRefused` for a session id that cannot name a record."""
    session = check_session(session)
    if outcome not in OUTCOMES:
        raise ValueError(f"a session ends completed, cancelled or failed, not {outcome!r}")
    link = link or DesktopLink()
    checkout = Path(checkout).resolve()
    path = record_path(session, data_folder)
    with _lock(session, data_folder):
        record = _load(path) or {"session": session, "attempts": []}
        record.setdefault("ended", {"outcome": outcome, "at": _now()})
        holds = _holds(record)
        record["holds"] = holds
        _save(path, record)

        attempt: dict = {"outcome": outcome, "at": _now()}
        if any(holds.values()):
            state = _state(session, record, holds)
            say(f"asking {link.host} to resume what session {session} paused")
            reply = _ask(
                link,
                session,
                say,
                verb="resume",
                state=None if state is None else json.dumps(state),
                timeout=link.resume_timeout,
            )
            workers = read_resume(
                reply.code, reply.stdout, reply.stderr, session, holds,
                timed_out=reply.timed_out, error=reply.error, timeout=link.resume_timeout,
            )
            attempt.update(
                host=link.host,
                exit=reply.code,
                reply=_json_or_none(reply.stdout),
                stderr_tail=reply.lines[-20:],
            )
        else:
            workers = tuple(
                WorkerRelease(name, NOT_HELD, False, "the session holds no pause on it")
                for name in WORKERS
            )
        holds = {w.name: w.held for w in workers}
        record["holds"] = holds
        attempt["workers"] = {
            w.name: {"state": w.state, "held": w.held, **({"reason": w.reason} if w.reason else {})}
            for w in workers
        }

        # Playback and capture have ended: the MacBook is released whatever the
        # desktop said.
        # A reservation another session holds is not this one's: it is left
        # alone, as when none is held.
        quiet_holder = ""
        try:
            quiet_released, quiet_problem = release(checkout, session), ""
        except QuietHeldByOther as error:
            quiet_released, quiet_problem, quiet_holder = False, "", error.held
        except (QuietRefused, OSError) as error:
            quiet_released, quiet_problem = False, str(error)
        quiet = record.setdefault("quiet", {"checkout": str(checkout)})
        if quiet_released or not quiet_problem:
            quiet["released"] = True
        quiet["release_problem"] = quiet_problem
        attempt["quiet"] = {
            "released": quiet_released,
            "problem": quiet_problem,
            **({"held_by": quiet_holder} if quiet_holder else {}),
        }

        record.setdefault("end_attempts", []).append(attempt)
        record["updated_at"] = _now()
        _save(path, record)
    return SessionEnd(
        session=session,
        outcome=record["ended"]["outcome"],
        workers=workers,
        quiet_released=quiet_released,
        quiet_problem=quiet_problem,
        record=path,
        quiet_holder=quiet_holder,
    )


def read_resume(
    code: int | None,
    stdout: str,
    stderr: str,
    session: str,
    holds: Mapping[str, bool],
    *,
    timed_out: bool = False,
    error: str = "",
    timeout: float = 0.0,
) -> tuple[WorkerRelease, ...]:
    """Each desktop worker as `desktop resume`'s exit status and reply say. A
    worker is released only where the reply says `resumed`, `left_paused` or
    `not_held` and the exit status agrees (0 with none failed, 1 with one
    failed); otherwise what `holds` said of it stands."""

    def every(problem: str, reason: str) -> tuple[WorkerRelease, ...]:
        return tuple(
            WorkerRelease(name, problem if holds[name] else NOT_HELD, holds[name],
                          reason if holds[name] else "")
            for name in WORKERS
        )

    if error:
        return every(UNREACHABLE, f"ssh could not be run: {error}")
    if timed_out:
        return every(AMBIGUOUS, f"no reply from the desktop within {timeout:g} s")
    reply = _json_or_none(stdout)
    if code == UNREACHABLE_EXIT and reply is None:
        said = _last(stderr) or "no reason given"
        return every(UNREACHABLE, f"the desktop could not be reached over SSH: {said}")
    if not isinstance(reply, dict):
        shown = stdout.strip()[:200] or "nothing"
        return every(
            AMBIGUOUS, f"the reply (exit {code}) is not the desktop resume's JSON: {shown!r}"
        )
    if reply.get("session") != session or reply.get("command") != "resume":
        return every(
            AMBIGUOUS,
            f"the reply (exit {code}) is not this session's resume: session "
            f"{reply.get('session')!r}, command {reply.get('command')!r}",
        )
    given = reply.get("workers")
    if not isinstance(given, dict):
        return every(AMBIGUOUS, f"the reply (exit {code}) names no workers")
    states = {}
    for name in WORKERS:
        worker = given.get(name)
        state = worker.get("state") if isinstance(worker, dict) else None
        if state not in (*RELEASED, WORKER_FAILED):
            return every(AMBIGUOUS, f"the reply gives no usable state for {name}: {worker!r}")
        states[name] = (state, str(worker.get("reason") or worker.get("detail") or ""))
    failed = any(state == WORKER_FAILED for state, _ in states.values())
    if code != (1 if failed else 0):
        return every(
            AMBIGUOUS,
            f"the exit status {code} and the reply disagree "
            f"({', '.join(f'{name} {state}' for name, (state, _) in states.items())})",
        )
    return tuple(
        WorkerRelease(name, state, state == WORKER_FAILED, reason)
        for name, (state, reason) in states.items()
    )


def _holds(record: Mapping) -> dict[str, bool]:
    """Whether the session may hold each desktop worker: what an earlier end
    left, else whether any admission attempt recorded it held."""
    kept = record.get("holds")
    if isinstance(kept, dict) and all(isinstance(kept.get(n), bool) for n in WORKERS):
        return {name: kept[name] for name in WORKERS}
    holds = dict.fromkeys(WORKERS, False)
    for desktop in _desktop_attempts(record):
        for name in WORKERS:
            worker = (desktop.get("workers") or {}).get(name)
            if isinstance(worker, dict) and worker.get("held") is not False:
                holds[name] = True
    return holds


def _state(session: str, record: Mapping, holds: Mapping[str, bool]) -> dict | None:
    """The desktop's own pause reply, given back to its resume, with what the
    session still holds; None where the desktop never replied."""
    replies = [
        desktop["reply"]
        for desktop in _desktop_attempts(record)
        if isinstance(desktop.get("reply"), dict)
        and desktop["reply"].get("session") == session
        and desktop["reply"].get("command") == "pause"
        and isinstance(desktop["reply"].get("workers"), dict)
    ]
    if not replies:
        return None
    workers = {}
    for name in WORKERS:
        given = [r["workers"][name] for r in replies if isinstance(r["workers"].get(name), dict)]
        if given:
            workers[name] = {"state": str(given[-1].get("state")), "held": holds[name]}
    return {"session": session, "command": "pause", "workers": workers}


def _desktop_attempts(record: Mapping) -> list[dict]:
    attempts = [a for a in record.get("attempts") or [] if isinstance(a, dict)]
    if isinstance(record.get("desktop"), dict):
        attempts.append(record["desktop"])
    return attempts


@contextmanager
def _lock(session: str, data_folder: Path) -> Iterator[None]:
    path = record_path(session, data_folder).with_suffix(".lock")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SessionBusy(
                f"a collect run of session {session} is still running; it is not ended "
                f"under a take. Let the run stop (Ctrl-C stops playback), then end it"
            ) from None
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)
