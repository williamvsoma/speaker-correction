"""The quiet reservation: a collection session holds the machine quiet so that
nothing trains while a take is recorded (ADR 0004, Quiet).

On the MacBook the collection program runs `speaker-correction experiment
reserve-quiet --session <id>` before the first take and `release-quiet` when
the session ends. While the reservation is held no experiment starts in the
checkout, and it cannot be taken while one is running.

Three files under `.runs/` (ignored by Git) hold the state:

- `quiet-reservation.json` names the holding session. It is a plain file, so it
  outlives the collection program, whether that exits, crashes or is cancelled,
  and it never expires: only `release-quiet` removes it.
- `running.lock` is locked (shared) by every running experiment, and handed to
  its script, so the lock lasts as long as the experiment does and goes when it
  ends however it ends. A reservation is taken only if it can lock it
  exclusively, that is when no experiment runs.
- `quiet.lock` is held for a moment while a launch checks the reservation and
  marks itself running, or a reservation checks for running experiments and is
  written. So a launch racing a reservation either starts first, and the
  reservation fails, or finds it and is refused. Never both.
"""

import fcntl
import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

QUIET_FOLDER = ".runs"
"""Where the state lives, beside the experiments' runs. Git ignores it."""
RESERVATION_NAME = "quiet-reservation.json"
RUNNING_LOCK_NAME = "running.lock"
GUARD_LOCK_NAME = "quiet.lock"


class QuietReserved(RuntimeError):
    """A collection session holds the quiet reservation, so the experiment did not start."""

    def __init__(self, session: str):
        super().__init__(
            f"collection session {session!r} holds the quiet reservation, so no experiment "
            f"starts here until it releases it "
            f"(speaker-correction experiment release-quiet --session {session})"
        )
        self.session = session


class QuietRefused(RuntimeError):
    """The quiet reservation could not be taken or released."""


def holder(root: Path) -> str | None:
    """The session holding the quiet reservation in the checkout at `root`, if any."""
    path = _folder(root) / RESERVATION_NAME
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    try:
        session = json.loads(text)["session"]
    except (json.JSONDecodeError, KeyError, TypeError) as error:
        # Unreadable is not free: nothing starts until someone looks at it.
        raise QuietRefused(
            f"the quiet reservation {path} cannot be read ({error}); "
            "remove it by hand once no session is recording"
        ) from error
    return str(session)


def reserve(root: Path, session: str) -> None:
    """Take the quiet reservation for `session`. Taking it again for the same
    session is allowed. Raises `QuietRefused` while an experiment is running or
    another session holds it."""
    session = _check_session(session)
    folder = _folder(root)
    with _guard(folder):
        held = holder(root)
        if held == session:
            return
        if held is not None:
            raise QuietRefused(f"collection session {held!r} already holds the quiet reservation")
        with open(folder / RUNNING_LOCK_NAME, "a") as running:
            try:
                fcntl.flock(running, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise QuietRefused(
                    "an experiment is running in this checkout; stop it "
                    "(Ctrl-C in its terminal) before reserving quiet"
                ) from None
            partial = folder / (RESERVATION_NAME + ".partial")
            partial.write_text(
                json.dumps({"session": session, "reserved_at": datetime.now(UTC).isoformat()})
                + "\n",
                encoding="utf-8",
            )
            os.replace(partial, folder / RESERVATION_NAME)


def release(root: Path, session: str) -> bool:
    """Release the quiet reservation `session` holds. Returns False when none
    was held, so releasing twice is safe. Raises `QuietRefused` when another
    session holds it."""
    session = _check_session(session)
    folder = _folder(root)
    with _guard(folder):
        held = holder(root)
        if held is None:
            return False
        if held != session:
            raise QuietRefused(
                f"collection session {held!r} holds the quiet reservation, not {session!r}"
            )
        (folder / RESERVATION_NAME).unlink()
        return True


@contextmanager
def experiment_running(root: Path) -> Iterator[int]:
    """Mark an experiment running in the checkout at `root` for the `with` block.

    Raises `QuietReserved` naming the holding session instead when the quiet
    reservation is held. Yields the descriptor of the running lock: passed to the
    experiment's script, it keeps the experiment marked running while the script
    lives.
    """
    folder = _folder(root)
    with _guard(folder):
        held = holder(root)
        if held is not None:
            raise QuietReserved(held)
        running = open(folder / RUNNING_LOCK_NAME, "a")
        fcntl.flock(running, fcntl.LOCK_SH)
    with running:
        yield running.fileno()


def _folder(root: Path) -> Path:
    folder = Path(root).resolve() / QUIET_FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    return folder


@contextmanager
def _guard(folder: Path) -> Iterator[None]:
    with open(folder / GUARD_LOCK_NAME, "a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        yield


def _check_session(session: str) -> str:
    session = session.strip()
    if not session:
        raise QuietRefused("a collection session needs a non-empty id")
    return session
