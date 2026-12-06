"""Admitting a collection session: nothing trains on either machine while a take
is recorded (ADR 0004, Quiet).

Before the first take of a session, supervised one-take or unattended alike, the
collection program on the MacBook runs `admit`, and `collection.collect` plays
nothing for a session that is not admitted. Admission does two things:

1. It takes the MacBook's quiet reservation for the session in this checkout
   (`quiet.reserve`). That fails while a manual experiment is running here; once
   taken, no experiment starts here until the session's end releases it
   (`session_end`). A reservation that cannot be taken is not asked of the desktop.
2. It asks the desktop over SSH to pause both its workers, the job runner and
   Sandcastle, with the one command that does so (`speaker-correction desktop
   pause --session <id>`, `speaker_correction.desktop`), and reads its reply.
   A worker counts as paused only where the reply says `acquired` (this session
   paused it) or `already_paused` (something else had), which the desktop says
   only once the worker is confirmed idle, and only where the exit status agrees
   with the reply.

The session is admitted when the reservation is held and both desktop workers
are confirmed. Anything else, a pending pause (a job or a ticket still runs), an
unreachable host, a failed worker or a reply that cannot be read for certain,
leaves it waiting, with a question for William naming each unconfirmed service.
The collection agent asks it through Remote Control (Q-23). William can answer
that he has verified desktop quiet himself, but only in so many words: the
answer must be `desktop quiet verified: <services>`, naming every unconfirmed
service (`runner`, `sandcastle`). A generic acknowledgement ("ok", "go on")
leaves the session waiting. The answer counts once, and only for the services
the outstanding question named (kept as `outstanding` in the session's record):
a run it does not admit asks again about every unconfirmed service, and once
the session is admitted no question is outstanding, so the same answer passed
on a later run does not cover a failure William never saw. Nothing stands in
for the MacBook's reservation; where another collection session holds it, the
question names that session and its release.

What admission found is recorded on every outcome, a partial failure included,
in `sessions/<id>.json` in the data folder: the reservation, the desktop's exit
status and reply, and each worker's state as the reply gives it (`acquired`,
`already_paused`, `failed`) with whether the session holds it (True, "may hold",
where the reply gives no usable answer: the desktop's pause carries on after a
hangup), before the desktop is asked (`requested`) and again once it has answered. The session's
end (`session_end.end_session`) reads it to resume exactly what the session
paused. An ended session is not admitted again: a new session takes a new id.
"""

import json
import os
import shlex
import subprocess
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path

from speaker_correction.desktop import (
    ACQUIRED,
    ALREADY_PAUSED,
    FAILED,
    REQUESTED,
    RUNNER,
    SANDCASTLE,
    UNCONFIRMED,
    WORKERS,
    DesktopRefused,
    check_session,
)
from speaker_correction.quiet import QuietRefused, holder, reserve

SESSIONS_DIR = "sessions"
"""Each session's admission is kept in `sessions/<id>.json` in the data folder."""

SERVICES = {RUNNER: "the job runner", SANDCASTLE: "Sandcastle"}
"""How a question names each desktop worker."""

VERIFIED = "desktop quiet verified:"
"""How William's answer begins when he has verified desktop quiet himself."""

SSH = "ssh"
"""The ssh program the command runs."""

UNREACHABLE_EXIT = 255
"""ssh's exit status when it could not reach the host or log in."""

PENDING = "pending"
UNREACHABLE = "unreachable"
AMBIGUOUS = "ambiguous"
UNKNOWN = "unknown"


@dataclass(frozen=True)
class DesktopLink:
    """How the MacBook reaches the desktop's Sandcastle checkout over SSH."""

    host: str = "desktop"
    checkout: str = "selfhost/sandcastle/speaker-correction"
    uv: str = "~/.local/bin/uv"
    """An SSH command gets no login shell's PATH, so uv is named by its path."""
    ssh: str = "ssh"
    connect_timeout: int = 15
    timeout: float = 900.0
    """Longer than the desktop's own waits (60 s for the runner, 600 s for
    Sandcastle): a reply later than this is no reply."""
    resume_timeout: float = 300.0
    """How long the session's end waits for `desktop resume`'s reply: it waits on
    nothing but the two releases (and a pause of the session it ends)."""

    def command(self, session: str, verb: str = "pause", state: bool = False) -> list[str]:
        """The ssh command running `desktop <verb>` for `session`; with `state`,
        `--state -`, the pause's reply given on standard input."""
        remote = (
            f"cd {shlex.quote(self.checkout)} && {self.uv} run --locked "
            f"speaker-correction desktop {verb} --session {shlex.quote(session)}"
            + (" --state -" if state else "")
        )
        return [
            self.ssh,
            "-o",
            "BatchMode=yes",
            "-o",
            f"ConnectTimeout={self.connect_timeout}",
            self.host,
            remote,
        ]


@dataclass(frozen=True)
class WorkerPause:
    """One desktop worker as admission read it: the state and `held` the reply
    gives (`unknown` where it gives no state; `held` True, "may hold", where the
    reply gives no usable `held` or cannot be trusted; None where the desktop was
    not asked), whether it counts as confirmed, and if not, why: `pending`,
    `failed`, `unreachable` or `ambiguous`."""

    name: str
    state: str
    held: bool | None
    confirmed: bool
    problem: str = ""
    reason: str = ""


@dataclass(frozen=True)
class Admission:
    """What `admit` found. `admitted` only when the quiet reservation is held and
    every desktop worker is confirmed paused, over SSH or by William's explicit
    verification; otherwise `question` is what to ask William."""

    session: str
    admitted: bool
    checkout: Path
    quiet_reserved: bool
    workers: tuple[WorkerPause, ...]
    record: Path
    quiet_problem: str = ""
    quiet_holder: str | None = None
    """The other collection session holding the reservation, when that is why
    it could not be taken."""
    verified: tuple[str, ...] = ()
    question: str | None = None

    def unconfirmed(self) -> tuple[str, ...]:
        return tuple(
            w.name for w in self.workers if not w.confirmed and w.name not in self.verified
        )


@dataclass
class _Reply:
    code: int | None
    stdout: str
    stderr: str
    timed_out: bool = False
    error: str = ""
    lines: list[str] = field(default_factory=list)


Say = Callable[[str], None]


def admit(
    session: str,
    *,
    checkout: Path,
    data_folder: Path,
    link: DesktopLink | None = None,
    verification: str | None = None,
    say: Say = lambda _: None,
) -> Admission:
    """Admit `session` for its first take: take the MacBook's quiet reservation
    in `checkout`, then pause the desktop's workers over `link`, recording what
    each answered in `sessions/<session>.json` under `data_folder`.

    `verification` is William's answer to an earlier question, if any: it counts
    only as `desktop quiet verified: <services>`, only for the services it names
    that the outstanding question in the record named, and once. Raises
    `DesktopRefused` for a session id that cannot name a record, and for a
    session that has ended."""
    session = check_session(session)
    link = link or DesktopLink()
    checkout = Path(checkout).resolve()
    path = record_path(session, data_folder)
    record = _load(path) or {"session": session, "attempts": []}
    if record.get("ended"):
        raise DesktopRefused(
            f"collection session {session} has ended ({record['ended'].get('outcome')}); "
            f"nothing is reserved or paused for it again. A new session takes a new id"
        )
    # The services the question William was last asked names: an answer counts
    # for these only, and once.
    outstanding = [name for name in record.get("outstanding") or [] if name in WORKERS]

    other = None
    try:
        reserve(checkout, session)
        reserved, quiet_problem = True, ""
    except (QuietRefused, OSError) as error:
        reserved, quiet_problem = False, str(error)
        try:
            other = holder(checkout)
        except (QuietRefused, OSError):
            other = None
        if other == session:
            other = None
    record["quiet"] = {
        "checkout": str(checkout),
        "reserved": reserved,
        "problem": quiet_problem,
        **({"held_by": other} if other else {}),
    }

    if not reserved:
        workers = tuple(
            WorkerPause(name, UNKNOWN, None, False, "", "not asked") for name in WORKERS
        )
        record.setdefault("desktop", None)
        return _finish(
            path, record, session, checkout, False, quiet_problem, workers, (), verification,
            quiet_holder=other,
        )

    previous = record.get("desktop")
    if previous:
        record["attempts"].append(previous)
    # Before the desktop is asked, the session may come to hold either worker:
    # the session's end resumes them if the answer never arrives.
    record["desktop"] = {
        "host": link.host,
        "asked_at": _now(),
        "exit": None,
        "workers": {name: {"state": REQUESTED, "held": True} for name in WORKERS},
    }
    record["admitted"] = False
    _save(path, record)

    say(f"asking {link.host} to pause the job runner and Sandcastle for {session}")
    reply = _ask(link, session, say)
    workers = read_reply(reply.code, reply.stdout, reply.stderr, session,
                         timed_out=reply.timed_out, error=reply.error, timeout=link.timeout)
    record["desktop"] = {
        "host": link.host,
        "asked_at": record["desktop"]["asked_at"],
        "answered_at": _now(),
        "exit": reply.code,
        "reply": _json_or_none(reply.stdout),
        "stdout": reply.stdout if _json_or_none(reply.stdout) is None else "",
        "stderr_tail": reply.lines[-20:],
        "workers": {
            w.name: {
                "state": w.state,
                "held": w.held,
                "confirmed": w.confirmed,
                **({"problem": w.problem} if w.problem else {}),
                **({"reason": w.reason} if w.reason else {}),
            }
            for w in workers
        },
    }
    verified = read_verification(
        verification, [w.name for w in workers if not w.confirmed and w.name in outstanding]
    )
    return _finish(path, record, session, checkout, True, "", workers, verified, verification)


def read_verification(answer: str | None, unconfirmed: list[str]) -> tuple[str, ...]:
    """The unconfirmed services William's `answer` explicitly verifies as quiet:
    `desktop quiet verified: runner, sandcastle`. Anything else verifies none."""
    if not answer:
        return ()
    text = " ".join(answer.split()).lower()
    if not text.startswith(VERIFIED):
        return ()
    named = {
        word
        for word in text[len(VERIFIED):].replace(",", " ").replace(" and ", " ").split()
    }
    if not named or not named <= set(WORKERS):
        return ()
    return tuple(name for name in unconfirmed if name in named)


def read_reply(
    code: int | None,
    stdout: str,
    stderr: str,
    session: str,
    *,
    timed_out: bool = False,
    error: str = "",
    timeout: float = 0.0,
) -> tuple[WorkerPause, ...]:
    """Each desktop worker as `desktop pause`'s exit status and reply say. A
    worker is confirmed only when the reply says `acquired` or `already_paused`
    and the exit status agrees; where the two disagree, or the reply cannot be
    read, it is `ambiguous`."""

    # Where the reply gives no usable `held`, the session may hold the worker:
    # the desktop's pause carries on after a hangup, so the session's end resumes it.
    def every(problem: str, reason: str) -> tuple[WorkerPause, ...]:
        return tuple(WorkerPause(name, UNKNOWN, True, False, problem, reason) for name in WORKERS)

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
            AMBIGUOUS,
            f"the reply (exit {code}) is not the desktop pause's JSON: {shown!r}",
        )
    if reply.get("session") != session or reply.get("command") != "pause":
        return every(
            AMBIGUOUS,
            f"the reply (exit {code}) is not this session's pause: session "
            f"{reply.get('session')!r}, command {reply.get('command')!r}",
        )
    given = reply.get("workers")
    if not isinstance(given, dict):
        return every(AMBIGUOUS, f"the reply (exit {code}) names no workers")

    read: dict[str, WorkerPause] = {}
    for name in WORKERS:
        worker = given.get(name)
        state = worker.get("state") if isinstance(worker, dict) else None
        held = worker.get("held") if isinstance(worker, dict) else None
        if state not in (ACQUIRED, ALREADY_PAUSED, FAILED) or not isinstance(held, bool):
            read[name] = WorkerPause(
                name,
                str(state) if state is not None else UNKNOWN,
                held if isinstance(held, bool) else True,
                False,
                AMBIGUOUS,
                f"the reply gives no usable state for it: {worker!r}",
            )
            continue
        if state == FAILED:
            pending = worker.get("unconfirmed") is True
            read[name] = WorkerPause(
                name,
                state,
                held,
                False,
                PENDING if pending else FAILED,
                str(worker.get("reason") or "no reason given"),
            )
        else:
            read[name] = WorkerPause(
                name, state, held, True, "", str(worker.get("detail") or "")
            )

    # Exit 0 only once both are confirmed, 3 only when what is not confirmed
    # is pending, 1 when anything else is not (desktop.pause_exit).
    unconfirmed = [w for w in read.values() if not w.confirmed]
    agrees = (
        (code == 0 and not unconfirmed and reply.get("ok") is True)
        or (code == UNCONFIRMED and unconfirmed and all(w.problem == PENDING for w in unconfirmed))
        or (code == 1 and unconfirmed)
    )
    if not agrees:
        reason = (
            f"the exit status {code} and the reply disagree "
            f"({', '.join(f'{w.name} {w.state}' for w in read.values())})"
        )
        return tuple(
            WorkerPause(w.name, w.state, True, False, AMBIGUOUS, reason) for w in read.values()
        )
    return tuple(read[name] for name in WORKERS)


def question(admission: Admission) -> str | None:
    """What the collection agent asks William, or None when the session is admitted."""
    if admission.admitted:
        return None
    parts = []
    if not admission.quiet_reserved and admission.quiet_holder:
        other = admission.quiet_holder
        parts.append(
            f"The MacBook's quiet reservation for session {admission.session} could not be "
            f"taken: {admission.quiet_problem}. If collection session {other!r} is over, run "
            f"its end ('speaker-correction session end --session {other} "
            f"--outcome cancelled'), "
            f"or release its reservation with 'speaker-correction experiment "
            f"release-quiet --session {other}' in the MacBook's checkout, then tell me to "
            f"try again."
        )
    elif not admission.quiet_reserved:
        parts.append(
            f"The MacBook's quiet reservation for session {admission.session} could not be "
            f"taken: {admission.quiet_problem}. Stop the experiment running on the MacBook "
            f"(Ctrl-C in its terminal), then tell me to try again."
        )
    else:
        # An answer counts for one run's question only, so a run it did not
        # admit asks about every service the desktop left unconfirmed.
        unconfirmed = asked_about(admission)
        lines = "; ".join(
            f"{SERVICES[w.name]} ({w.name}) is not confirmed paused, {w.problem}: "
            f"{w.reason.rstrip('.')}"
            for w in unconfirmed
        )
        lines = lines[:1].upper() + lines[1:]
        names = ", ".join(w.name for w in unconfirmed)
        parts.append(
            f"The desktop pause for session {admission.session} is not confirmed. {lines}. "
            f"Check on the desktop that no job and no ticket work is running, then reply "
            f"exactly '{VERIFIED} {names}' to go on, or tell me to try the pause again."
        )
    return (
        "Question for William: "
        + " ".join(parts)
        + " Nothing has played, and nothing plays until this is answered."
    )


def asked_about(admission: Admission) -> list[WorkerPause]:
    """The desktop workers a question about `admission` names: each one the
    desktop left unconfirmed on this run, verified or not."""
    return [w for w in admission.workers if not w.confirmed]


def record_path(session: str, data_folder: Path) -> Path:
    return Path(data_folder) / SESSIONS_DIR / f"{session}.json"


def check_admitted(admission: Admission) -> None:
    """Raise `NotAdmitted` unless `admission` admits its session and the session
    still holds the MacBook's quiet reservation."""
    if not admission.admitted:
        raise NotAdmitted(
            f"session {admission.session} is not admitted; nothing played. "
            + (admission.question or "")
        )
    try:
        held = holder(admission.checkout)
    except QuietRefused as error:
        raise NotAdmitted(f"session {admission.session}: {error}; nothing played") from error
    if held != admission.session:
        raise NotAdmitted(
            f"session {admission.session} no longer holds the MacBook's quiet reservation "
            f"in {admission.checkout} (held by {held or 'nobody'}); nothing played. "
            f"Admit the session again"
        )


class NotAdmitted(RuntimeError):
    """The session was not admitted, so nothing plays."""


def _finish(
    path: Path,
    record: dict,
    session: str,
    checkout: Path,
    reserved: bool,
    quiet_problem: str,
    workers: tuple[WorkerPause, ...],
    verified: tuple[str, ...],
    answer: str | None,
    quiet_holder: str | None = None,
) -> Admission:
    confirmed = all(w.confirmed or w.name in verified for w in workers)
    admission = Admission(
        session=session,
        admitted=reserved and confirmed,
        checkout=checkout,
        quiet_reserved=reserved,
        workers=workers,
        record=path,
        quiet_problem=quiet_problem,
        quiet_holder=quiet_holder,
        verified=verified,
    )
    asked = question(admission)
    admission = replace(admission, question=asked)
    record["admitted"] = admission.admitted
    record["verified"] = (
        {"by": "William", "services": list(verified), "answer": answer} if verified else None
    )
    if answer and not verified:
        record["answer_not_taken"] = answer
    else:
        record.pop("answer_not_taken", None)
    record["question"] = asked
    # What the question just asked names replaces what an earlier one named, so
    # an answer is used once; an admitted session has none outstanding.
    record["outstanding"] = (
        [w.name for w in asked_about(admission)] if reserved and asked else []
    )
    record["updated_at"] = _now()
    _save(path, record)
    return admission


def _ask(
    link: DesktopLink,
    session: str,
    say: Say,
    *,
    verb: str = "pause",
    state: str | None = None,
    timeout: float | None = None,
) -> _Reply:
    """Run `desktop <verb>` over SSH, passing on what the desktop says as it
    says it, and return its exit status and output. `state` is given on its
    standard input as `--state -`."""
    timeout = link.timeout if timeout is None else timeout
    try:
        process = subprocess.Popen(
            link.command(session, verb, state is not None),
            stdin=subprocess.DEVNULL if state is None else subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
    except OSError as error:
        return _Reply(None, "", "", error=str(error))
    if state is not None:
        assert process.stdin is not None
        try:
            process.stdin.write(state)
            process.stdin.close()
        except OSError:  # the command ended without reading it
            pass
    out: list[str] = []
    reader = threading.Thread(target=lambda: out.append(process.stdout.read()), daemon=True)
    reader.start()
    timed_out = threading.Event()

    def expire() -> None:
        timed_out.set()
        process.kill()

    timer = threading.Timer(timeout, expire)
    timer.start()
    lines: list[str] = []
    try:
        assert process.stderr is not None
        for line in process.stderr:
            lines.append(line.rstrip("\n"))
            say(f"desktop: {lines[-1]}")
        code = process.wait()
    finally:
        timer.cancel()
    reader.join()
    return _Reply(
        None if timed_out.is_set() else code,
        "".join(out),
        "\n".join(lines),
        timed_out=timed_out.is_set(),
        lines=lines,
    )


def _json_or_none(text: str) -> object | None:
    text = text.strip()
    if not text:
        return None
    for candidate in (text, text.splitlines()[-1]):
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            continue
    return None


def _last(text: str) -> str:
    text = text.strip()
    return text.splitlines()[-1] if text else ""


def _load(path: Path) -> dict | None:
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, json.JSONDecodeError) as error:
        raise DesktopRefused(f"the session record {path} cannot be read ({error})") from error
    if not isinstance(record, dict) or not isinstance(record.get("attempts", []), list):
        raise DesktopRefused(f"the session record {path} cannot be read")
    record.setdefault("attempts", [])
    return record


def _save(path: Path, record: Mapping) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    with open(partial, "w", encoding="utf-8") as file:
        json.dump(record, file, indent=1)
        file.write("\n")
        file.flush()
        os.fsync(file.fileno())
    os.replace(partial, path)


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")
