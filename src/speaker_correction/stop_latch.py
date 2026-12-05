"""The stop holds until William or the agent clears it (D-29, P-35, rig/stop-rule.md
§ The hold and who clears it).

When the level guard (`level_guard`) or the capture guard (`capture_faults`) stops a
take, `measurement.record_take` latches the stop, and so do
`stimulus_files.play_passage` and `play_comparison` when they stop a passage: it is
written to a plain file, `stop.json` in the data folder beside the takes, where the
next start reads it. While it is there every take, passage and comparison asked for is
refused before anything opens, so no signal plays. Nothing that
happens on its own lifts it: not a mic whose capture comes back, not a level back in
range, not a new take, not a new session or a restart of the measurement program, not
time. The file never expires.

Only a clear lifts it: `StopLatch.clear(by=, reason=)`, or `speaker-correction stop
clear --by William|agent --reason "..."`. `by` is William or the collection agent
(`CLEARERS`) and the reason is required. A clear only clears the fault: it opens no
device and plays nothing. Playing again is a separate request, a take of its own,
whose drive goes through the pre-check (P-27, `playback.play_checked`) like every
other and is armed afresh, so no sample from before the stop is scored in its windows.

The stop and its clear go into the log beside the file (`stop-log.jsonl`, one JSON
object per line), and the clear goes into the capture table of the next take that
completes (`Clearance.manifest_entries`), after which the file is removed.

An unreadable stop file refuses takes too: a stop the program cannot read is not
taken to be no stop. It is cleared the same way.

Not here: rig/stop-rule.md's proposal that the agent clears a stop above the ceiling
or for clipped UMIK-1 capture only after William has answered. It is pending
William's approval, so either may clear any stop.
"""

import json
import os
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

STOP_FILE = "stop.json"
"""The latched stop, in the data folder beside the takes."""
LOG_FILE = "stop-log.jsonl"
CLEARERS = ("William", "agent")
"""Who may clear a stop (D-29): William, or the collection agent."""


class StopLatched(RuntimeError):
    """A stop is latched, so no take starts. `stop` is the latched stop, or `None`
    when the stop file cannot be read."""

    def __init__(self, message: str, stop: "Stop | None" = None):
        super().__init__(message)
        self.stop = stop


class ClearRefused(RuntimeError):
    """A clear was refused: no stop to clear, or no one allowed or no reason given."""


@dataclass(frozen=True)
class Stop:
    """A latched stop: the take it stopped, the `stage` it failed at (`missing`,
    `clipped` or `stopped`), the `cause` (the capture fault's cause or the level
    check), the `input` role, what was seen (`detail`) and when, in UTC."""

    take_id: str
    stage: str
    cause: str
    input: str
    detail: str
    stopped_at: str

    def __str__(self) -> str:
        return (
            f"take {self.take_id!r} was stopped at {self.stopped_at} ({self.stage}, "
            f"{self.cause} on the {self.input} input): {self.detail}"
        )


@dataclass(frozen=True)
class Clearance:
    """A stop cleared: by whom, why and when."""

    stop: Stop
    by: str
    reason: str
    cleared_at: str

    def manifest_entries(self) -> dict[str, str]:
        """The clear, for the capture table of the next take that completes."""
        return {
            "stop_cleared_take": self.stop.take_id,
            "stop_cleared_cause": self.stop.cause,
            "stop_cleared_by": self.by,
            "stop_cleared_reason": self.reason,
            "stop_cleared_at": self.cleared_at,
        }


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class StopLatch:
    """The latched stop kept in the file at `path` (`STOP_FILE` in the data folder),
    and its log beside it. `now` gives the time written, as text."""

    def __init__(self, path: Path, now: Callable[[], str] = _now):
        self.path = Path(path)
        self.log_path = self.path.with_name(LOG_FILE)
        self._now = now

    def _read(self) -> dict[str, Any] | None:
        try:
            text = self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return None
        try:
            state = json.loads(text)
            if "stop" in state:
                Stop(**state["stop"])
            if "cleared" in state:
                Clearance(**{**state["cleared"], "stop": Stop(**state["cleared"]["stop"])})
            if not ("stop" in state) ^ ("cleared" in state):
                raise ValueError("neither one stop nor one clear")
        except (ValueError, TypeError, AttributeError) as error:
            raise StopLatched(
                f"the stop file {self.path} cannot be read ({error}), so it is taken as a "
                f"stop: clear it with `speaker-correction stop clear`"
            ) from error
        return state

    def _write(self, state: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(self.path.name + ".tmp")
        with open(temporary, "w", encoding="utf-8") as file:
            json.dump(state, file, indent=2)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, self.path)

    def _log(self, event: str, **fields: str) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log_path, "a", encoding="utf-8") as file:
            file.write(json.dumps({"event": event, "at": self._now(), **fields}) + "\n")

    def stop(self) -> Stop | None:
        """The latched stop, or `None`. Raises `StopLatched` if the file cannot be read."""
        state = self._read()
        return Stop(**state["stop"]) if state is not None and "stop" in state else None

    @property
    def latched(self) -> bool:
        try:
            return self.stop() is not None
        except StopLatched:
            return True

    def refuse_start(self, take_id: str) -> None:
        """Raise `StopLatched` if a stop is latched (or the file cannot be read):
        take `take_id` must not start."""
        stop = self.stop()
        if stop is not None:
            raise StopLatched(
                f"take {take_id!r} not started: the stop is latched until William or the "
                f"agent clears it (speaker-correction stop clear): {stop}",
                stop,
            )

    def latch(self, take_id: str, stage: str, fault: object) -> Stop:
        """Latch the stop of take `take_id` at `stage` for `fault` (a
        `capture_faults.CaptureFault` or a `level_guard.LevelFault`). A stop already
        latched is kept, and this one refused with `StopLatched`."""
        self.refuse_start(take_id)
        if hasattr(fault, "identity"):  # CaptureFault
            cause, role = fault.cause, fault.identity.role
        elif hasattr(fault, "check"):  # LevelFault
            cause, role = fault.check, fault.role
        else:
            cause, role = stage, ""
        stop = Stop(
            take_id=take_id,
            stage=stage,
            cause=cause,
            input=role,
            detail=str(fault),
            stopped_at=self._now(),
        )
        self._write({"stop": asdict(stop)})
        self._log("stopped", **asdict(stop))
        return stop

    def clear(self, *, by: str, reason: str) -> Clearance:
        """Clear the latched stop, as William or the agent (`CLEARERS`), for `reason`.
        Only the fault is cleared: nothing opens or plays. Raises `ClearRefused` with
        no stop latched, someone else clearing or no reason, and leaves the stop."""
        if by not in CLEARERS:
            raise ClearRefused(f"a stop is cleared by William or the agent {CLEARERS}, not {by!r}")
        reason = reason.strip() if isinstance(reason, str) else ""
        if not reason:
            raise ClearRefused("a stop is cleared with a reason, for the log and the manifest")
        try:
            stop = self.stop()
        except StopLatched:  # an unreadable file: clear it as it stands
            stop = Stop("", "unreadable", "unreadable", "", self.path.read_text("utf-8"), "")
        if stop is None:
            raise ClearRefused(f"there is no stop to clear in {self.path}")
        clearance = Clearance(stop=stop, by=by, reason=reason, cleared_at=self._now())
        self._write({"cleared": asdict(clearance)})
        self._log("cleared", take_id=stop.take_id, cause=stop.cause, by=by, reason=reason)
        return clearance

    def clearance(self) -> Clearance | None:
        """The last clear, until a completed take has recorded it."""
        state = self._read()
        if state is None or "cleared" not in state:
            return None
        cleared = state["cleared"]
        return Clearance(**{**cleared, "stop": Stop(**cleared["stop"])})

    def recorded(self, take_id: str) -> None:
        """Take `take_id` completed with the clear in its manifest entry: forget it."""
        if self.clearance() is not None:
            self.path.unlink()
            self._log("recorded", take_id=take_id)
