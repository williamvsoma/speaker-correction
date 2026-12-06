"""The collection program: run a take plan in sequence (P-25, P-27, D-29, ADR 0004).

A take plan is a TOML file the collection agent is given. It names the plan and
the capture setup, and lists the takes in the order they are recorded, each with
its ID, stimulus, level, mic position, day and portion: what the take manifest
will hold for it (05-plan/experiment-design/recording-plan.md § Sessions):

    name = "day1-T0"
    setup = "two-mic"            # or "umik-only"; two-mic by default

    [[take]]
    id = "s0001"
    stimulus = "log-sweep start_hz=20 stop_hz=20000 duration_s=10 level_dbfs=-24 ..."
    level = "sweep-24"
    position = "T0"
    day = "2026-12-05"
    portion = "training"

(the stimulus written out in full: also fade_s, speakers, lead_s, tail_s and
sample_rate). A stimulus is a sweep reference (`sweep_stimulus.sweep_from_reference`), the one
kind of stimulus a line of text makes again sample for sample. `read_plan` reads
and checks the whole plan before anything plays, and puts each reference in the
form the manifest keeps it in.

`collect` runs the plan's unfinished takes, in order, at the mic position the
caller says the mics are at now (P-25). Each take goes through the one-take path,
`measurement.record_take`: its drive is made from its reference and checked from
the session's playback history, then checked once more by the session before any
frame plays (P-27), guarded by the level guard the caller's guard factory arms for
it (D-29, P-35; `unattended_guard`), captured, and saved and listed in the
manifest. The guard factory is required, so no run plays unguarded by accident.

Before each take its wake step plays (`wake`): the wake signal on both speakers,
the wait, and an awake check on each speaker, all in front of the take's drive, so
capture and both guards run from the wake's first sample. The caller's wake factory
gives the settings (`unattended_wake` reads the four `wake.*` keys from
`rig/measured.toml`); it too is required. The wake section is checked from the
session's history first, and the take's drive from the history the wake leaves.
A missing wake setting fails the take at stage `wake` before anything opens; a wake
signal the pre-check refuses at stage `refused`; a speaker that did not wake at
stage `asleep`, before the take's drive plays, naming the speaker.

The run ends:

- `complete`: every planned take is recorded;
- `move`: the next unfinished take is at another position (P-25, Q-23). The
  device is told to stop, then the plan is kept waiting for the move
  (`waiting_move`), then the report says so; its `question` is the explicit
  question the agent asks William through Remote Control. Nothing is scheduled
  while it waits (no take and no wake signal), and nothing but William's
  confirmation ends the wait: time passing, an unrelated reply or a resume
  without the confirmation is refused before anything opens (`admit_run`). The
  resume action is `collect(..., resume=True, moved=MoveConfirmation(...))` at the
  awaited position, once William has said the mics are moved and he is out of
  the room. It goes on at the next planned take, through the pre-check and the
  level guard like every take. The confirmation does not clear a latched stop;
  that has its own clear (`stop_latch`);
- `stopped`: a take failed. A refused pre-check, a refused level guard (stage
  `guard`, nothing opened), missing wake settings (stage `wake`, nothing opened), a
  speaker asleep (`asleep`), a failed save, a latched stop
  (`stop_latch`) or any other `TakeFailed` ends the run at that take, and the
  report names the take and the stage it failed at. A stop the level or capture
  guard made is latched by `record_take` and refuses every take until William or
  the agent clears it.

Each completed take is reported by its manifest ID as it completes. The last
status of every planned take (`recorded`, `failed` with its stage and message,
`interrupted`, or `planned`) is kept in `collections/<plan name>.json` in the data
folder, written after every take, so the collection agent can read where a run
got to, also after a crash or Ctrl-C (`plan_status`, `collect --status`).

Recorded takes are never recorded again or changed: the manifest and
`takes.write_take` refuse a take ID twice. A plan that has been started (a take
listed, or a status kept) is run again only with `resume=True`, and then from its
first unfinished take; without it `collect` refuses before anything opens. A
recorded take whose plan entry no longer matches its manifest entry refuses the
resume as well.

No take plays for a session that is not admitted (`admission.admit`, ADR 0004):
`collect` requires the session's `Admission` and refuses, before anything opens,
unless it holds the MacBook's quiet reservation and both desktop workers are
confirmed paused, over SSH or by William's explicit verification. A supervised
one-take session is a plan of one take, admitted the same way.

Nothing here opens a device: the session (and its device) comes from the caller.
The command (`speaker-correction collect`) gets its guard factory from
`command_guard`, its wake factory from `command_wake` and its session from
`open_session`. It has no verified UMIK-1
calibration or device latency to arm the guard with yet, and no device until the
macOS adapter is built, so on any machine today it refuses before a session opens
and plays nothing.
"""

import json
import os
import tomllib
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from speaker_correction.admission import Admission, NotAdmitted, check_admitted
from speaker_correction.fixed_level import SignalRefused
from speaker_correction.level_guard import POLICY_PATH, GuardRefused, LevelGuard, arm_unattended
from speaker_correction.measurement import (
    CaptureSetup,
    TakeFailed,
    record_take,
    two_mic_setup,
    umik_only_setup,
)
from speaker_correction.playback import PlaybackSession
from speaker_correction.portions import Portion
from speaker_correction.rig import MEASURED_PATH
from speaker_correction.session_end import SessionBusy, collecting
from speaker_correction.stop_latch import StopLatch
from speaker_correction.sweep_stimulus import (
    SWEEP,
    sweep_from_reference,
    sweep_reference,
    sweep_stimulus,
)
from speaker_correction.takes import (
    DATA_FOLDER,
    MANIFEST_PATH,
    TakeError,
    _check_name,
    manifest_entry,
    take_listed,
)
from speaker_correction.umik_calibration import UmikCalibration
from speaker_correction.wake import WakeRefused, WakeSettings, read_wake, wake_section

SETUPS: dict[str, Callable[[], CaptureSetup]] = {
    "two-mic": two_mic_setup,
    "umik-only": umik_only_setup,
}
"""The capture setups a plan may name, by `CaptureSetup.name`."""

FIELDS = ("stimulus", "level", "position", "day", "portion")
"""What a plan gives each take besides its ID, as the manifest keeps it."""

COLLECTIONS_DIR = "collections"
"""Each plan's status is `collections/<plan name>.json` in the data folder."""

RECORDED = "recorded"
FAILED = "failed"
INTERRUPTED = "interrupted"
PLANNED = "planned"
State = Literal["recorded", "failed", "interrupted", "planned"]

COMPLETE = "complete"
MOVE = "move"
STOPPED = "stopped"
Outcome = Literal["complete", "move", "stopped"]


class PlanError(ValueError):
    """The plan cannot be run as written; nothing was played."""


class CollectionRefused(RuntimeError):
    """The run was refused before anything opened: the plan has been started and
    resuming was not asked for, or a recorded take no longer matches the plan."""


class NoAudioDevice(RuntimeError):
    """This machine has no audio device adapter to collect with."""


class NoLevelGuard(RuntimeError):
    """The command cannot arm the level guard for an unattended take (D-29), so it
    refuses the run before a session opens."""


GuardFactory = Callable[["PlannedTake"], LevelGuard | None]
"""Arms the level guard for one planned take; raises `GuardRefused` when it cannot."""

WakeFactory = Callable[["PlannedTake"], WakeSettings | None]
"""The wake settings for one planned take (`None`: no wake step); raises
`WakeRefused` when they are missing."""


@dataclass(frozen=True)
class PlannedTake:
    """One take of a plan, as the manifest will list it."""

    take_id: str
    stimulus: str
    level: str
    position: str
    day: str
    portion: str


@dataclass(frozen=True)
class TakePlan:
    """A plan's takes, in the order they are recorded."""

    name: str
    setup: str
    takes: tuple[PlannedTake, ...]


@dataclass(frozen=True)
class TakeStatus:
    """The last status of one planned take. `stage` and `message` say why a take
    failed (`TakeFailed.stage`, or `refused` / `drive` for a drive that could not be
    made) or how it was interrupted."""

    take_id: str
    position: str
    state: State
    stage: str = ""
    message: str = ""
    at: str = ""


@dataclass(frozen=True)
class MoveWait:
    """A plan waiting for William to move the mics (P-25): the position the next
    take needs, that take, and when playback stopped for it."""

    position: str
    take_id: str
    since: str


@dataclass(frozen=True)
class MoveConfirmation:
    """William's reply to the mic-move question (Q-23), as the collection agent read
    it: the position he says the mics are at now, whether he says they are moved
    and that he is out of the room, and his reply in his own words. Only William
    moves the mics, so only his confirmation resumes a waiting plan."""

    position: str
    mics_moved: bool
    out_of_room: bool
    reply: str
    by: str = "William"


MOVER = "William"
"""Who moves the mics and confirms the move (P-25)."""


@dataclass(frozen=True)
class CollectionReport:
    """What one run did: the takes it recorded (by manifest ID, in order), how it
    ended, the take it stopped at, the position the next take needs, and every
    planned take's status after it."""

    plan: str
    position: str
    recorded: tuple[str, ...]
    outcome: Outcome
    statuses: tuple[TakeStatus, ...]
    stopped: TakeStatus | None = None
    next_position: str | None = None

    @property
    def question(self) -> str:
        """The explicit question the agent asks William through Remote Control when
        the mics need moving (Q-23), after it has reported that playback stopped;
        empty for any other outcome."""
        if self.outcome != MOVE:
            return ""
        return (
            f"William, the mics need moving to {self.next_position}. Playback has stopped "
            f"and nothing plays until you reply. Please move the mics to "
            f"{self.next_position}, leave the room, and reply once they are at "
            f"{self.next_position} and you are out of the room. Are they?"
        )

    def summary(self) -> str:
        done = sum(status.state == RECORDED for status in self.statuses)
        recorded = ", ".join(self.recorded) or "none"
        head = (
            f"plan {self.plan} at {self.position}: recorded this run: {recorded}; "
            f"{done} of {len(self.statuses)} planned takes recorded"
        )
        if self.outcome == STOPPED and self.stopped is not None:
            return (
                f"{head}. Stopped at {self.stopped.take_id} ({self.stopped.stage}): "
                f"{self.stopped.message}"
            )
        if self.outcome == MOVE:
            return (
                f"{head}. Playback has stopped: move the mics to {self.next_position}. "
                f"Waiting for William's confirmation; nothing plays until then.\n"
                f"{self.question}"
            )
        return f"{head}. The plan is complete"


def read_plan(path: Path) -> TakePlan:
    """Read and check the take plan at `path`. Raises `PlanError` for a plan that
    cannot be run as written: no name, an unknown setup, no take, a take ID twice
    or not a plain name, a field missing or empty, a portion not spelled as the
    manifest spells it, or a stimulus that is not a sweep reference."""
    path = Path(path)
    try:
        plan = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as error:
        raise PlanError(f"plan {path} cannot be read: {error}") from error
    name = plan.get("name")
    try:
        _check_name("plan name", name)
    except TakeError as error:
        raise PlanError(f"plan {path}: {error}") from error
    setup = plan.get("setup", "two-mic")
    if setup not in SETUPS:
        raise PlanError(f"plan {name}: setup {setup!r} is not one of {', '.join(SETUPS)}")
    unknown = set(plan) - {"name", "setup", "take"}
    if unknown:
        raise PlanError(f"plan {name}: unknown keys {', '.join(sorted(unknown))}")
    entries = plan.get("take", [])
    if not entries:
        raise PlanError(f"plan {name} has no take")
    takes = []
    for number, entry in enumerate(entries, 1):
        takes.append(_planned(name, number, entry))
    ids = [take.take_id for take in takes]
    for take_id in ids:
        if ids.count(take_id) > 1:
            raise PlanError(f"plan {name} names take {take_id!r} twice")
    return TakePlan(name=name, setup=setup, takes=tuple(takes))


def _planned(plan: str, number: int, entry: Any) -> PlannedTake:
    where = f"plan {plan}, take {number}"
    if not isinstance(entry, dict):
        raise PlanError(f"{where} is not a table")
    take_id = entry.get("id")
    try:
        _check_name("take ID", take_id)
    except TakeError as error:
        raise PlanError(f"{where}: {error}") from error
    where = f"plan {plan}, take {take_id}"
    unknown = set(entry) - {"id", *FIELDS}
    if unknown:
        raise PlanError(f"{where}: unknown keys {', '.join(sorted(unknown))}")
    for field in FIELDS:
        value = entry.get(field)
        if not isinstance(value, str) or not value.strip():
            raise PlanError(f"{where} needs a {field} (text)")
    try:
        portion = Portion(entry["portion"])
    except ValueError as error:
        raise PlanError(
            f"{where}: portion {entry['portion']!r} is not one of "
            f"{', '.join(p.value for p in Portion)}"
        ) from error
    try:
        sweep, options = sweep_from_reference(entry["stimulus"])
        stimulus = sweep_reference(sweep, **options)
    except ValueError as error:
        raise PlanError(f"{where}: the stimulus is not a sweep reference: {error}") from error
    return PlannedTake(
        take_id=take_id,
        stimulus=stimulus,
        level=entry["level"],
        position=entry["position"],
        day=entry["day"],
        portion=portion.value,
    )


def status_path(plan: TakePlan, data_folder: Path = DATA_FOLDER) -> Path:
    """Where the status of `plan`'s takes is kept."""
    return Path(data_folder) / COLLECTIONS_DIR / f"{plan.name}.json"


def plan_status(
    plan: TakePlan, *, manifest: Path = MANIFEST_PATH, data_folder: Path = DATA_FOLDER
) -> tuple[TakeStatus, ...]:
    """Each planned take's last status, in plan order: `recorded` if the manifest
    lists it, else what the plan's status file last said of it, else `planned`."""
    kept = _read_kept(plan, data_folder).takes
    statuses = []
    for take in plan.takes:
        if take_listed(take.take_id, manifest=manifest):
            statuses.append(TakeStatus(take.take_id, take.position, RECORDED))
        elif take.take_id in kept and kept[take.take_id].state != RECORDED:
            statuses.append(kept[take.take_id])
        else:
            statuses.append(TakeStatus(take.take_id, take.position, PLANNED))
    return tuple(statuses)


def waiting_move(plan: TakePlan, *, data_folder: Path = DATA_FOLDER) -> MoveWait | None:
    """The mic move `plan` is waiting for, or `None` when it waits for none. A plan
    waits from the moment playback stopped for a move until William's confirmation
    is accepted (`collect(..., moved=)`); nothing else ends the wait, however long."""
    return _read_kept(plan, data_folder).waiting


@dataclass(frozen=True)
class _Kept:
    takes: dict[str, TakeStatus]
    waiting: MoveWait | None
    moves: list[dict[str, str]]


def _read_kept(plan: TakePlan, data_folder: Path) -> _Kept:
    path = status_path(plan, data_folder)
    try:
        kept = json.loads(path.read_text(encoding="utf-8"))
        takes = {
            item["id"]: TakeStatus(
                take_id=item["id"],
                position=item["position"],
                state=item["state"],
                stage=item.get("stage", ""),
                message=item.get("message", ""),
                at=item.get("at", ""),
            )
            for item in kept["takes"]
        }
        wait = kept.get("waiting")
        waiting = (
            None
            if wait is None
            else MoveWait(position=wait["position"], take_id=wait["take"], since=wait["since"])
        )
        moves = [dict(move) for move in kept.get("moves", [])]
        return _Kept(takes, waiting, moves)
    except FileNotFoundError:
        return _Kept({}, None, [])
    except (ValueError, KeyError, TypeError) as error:
        raise CollectionRefused(
            f"the status of plan {plan.name} in {path} cannot be read ({error}); nothing "
            f"played. Look at it before running the plan"
        ) from error


def _write_status(
    plan: TakePlan,
    statuses: Sequence[TakeStatus],
    data_folder: Path,
    stopped_at: str | None,
    next_position: str | None,
    waiting: MoveWait | None = None,
    moves: Sequence[dict[str, str]] = (),
) -> None:
    path = status_path(plan, data_folder)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "plan": plan.name,
        "takes": [
            {
                "id": status.take_id,
                "position": status.position,
                "state": status.state,
                **({"stage": status.stage} if status.stage else {}),
                **({"message": status.message} if status.message else {}),
                **({"at": status.at} if status.at else {}),
            }
            for status in statuses
        ],
        "stopped_at": stopped_at,
        "next_position": next_position,
        "waiting": (
            None
            if waiting is None
            else {"position": waiting.position, "take": waiting.take_id, "since": waiting.since}
        ),
        "moves": list(moves),
    }
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "w", encoding="utf-8") as file:
        json.dump(state, file, indent=2)
        file.write("\n")
        file.flush()
        os.fsync(file.fileno())
    os.replace(temporary, path)


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def admit_run(
    plan: TakePlan,
    *,
    position: str,
    resume: bool = False,
    moved: MoveConfirmation | None = None,
    manifest: Path = MANIFEST_PATH,
    data_folder: Path = DATA_FOLDER,
) -> None:
    """Raise `CollectionRefused` if `collect` would refuse this run before anything
    opens; it writes nothing and opens nothing, so the command asks it before it
    opens a session. Refused: a started plan without `resume`; a recorded take the
    plan now describes otherwise; a plan waiting for a mic move (`waiting_move`)
    without William's explicit confirmation of it at the awaited position
    (`MoveConfirmation`: the mics moved, he is out of the room, his reply); and a
    confirmation when no move is awaited."""
    statuses = plan_status(plan, manifest=manifest, data_folder=data_folder)
    waiting = waiting_move(plan, data_folder=data_folder)
    started = [status for status in statuses if status.state != PLANNED]
    if started and not resume:
        unfinished = next((s.take_id for s in statuses if s.state != RECORDED), None)
        raise CollectionRefused(
            f"plan {plan.name} has been started ({_count(statuses)}); nothing played. "
            + (
                f"It is waiting for William to move the mics to {waiting.position}"
                if waiting
                else f"Ask to resume to go on from {unfinished}"
                if unfinished
                else "Every planned take is recorded"
            )
        )
    for take, status in zip(plan.takes, statuses, strict=True):
        if status.state == RECORDED:
            _check_recorded(take, manifest)
    if waiting is not None:
        _check_confirmation(plan, waiting, moved, position)
    elif moved is not None:
        raise CollectionRefused(
            f"plan {plan.name} is waiting for no mic move, so a move confirmation does not "
            f"apply; nothing played. Resume without one"
        )


def collect(
    plan: TakePlan,
    *,
    position: str,
    session: PlaybackSession,
    guard: GuardFactory,
    admission: Admission,
    wake: WakeFactory,
    resume: bool = False,
    moved: MoveConfirmation | None = None,
    stop_latch: StopLatch | None = None,
    block_frames: int | None = None,
    manifest: Path = MANIFEST_PATH,
    data_folder: Path = DATA_FOLDER,
    progress: Callable[[str], None] | None = None,
    now: Callable[[], str] = _now,
) -> CollectionReport:
    """Run `plan`'s unfinished takes in order while they are at `position`, the
    mic position the mics are at now, on the session's device.

    Each take is recorded by `measurement.record_take` with the level guard
    `guard(take)` and `stop_latch`. The guard factory is required: an unattended
    run without the D-29 stop rule cannot happen by leaving it out
    (`unattended_guard`). A factory that raises `GuardRefused` fails that take at
    stage `guard`, before anything opens. The wake factory is required as well: each
    take is preceded by the wake step `wake(take)` gives (`unattended_wake`), and one
    that raises `WakeRefused` fails that take at stage `wake`, before anything
    opens. `progress` is told of each take as it
    starts, completes or fails. Returns the `CollectionReport`; a failed take ends
    the run as `stopped` rather than raising. Raises `CollectionRefused`, with
    nothing opened, for a plan already started without `resume`, a recorded take
    whose manifest entry no longer matches the plan, or a plan waiting for a mic
    move without `moved`, William's confirmation of it (`admit_run`), and for a
    session `admission` does not admit (`admission.admit`: the MacBook's quiet
    reservation held and both desktop pauses confirmed, ADR 0004), that no
    longer holds its reservation, or of which another run is running. While it
    runs it holds the session's lock, so the session is not ended under a take
    (`session_end`). Ctrl-C (`KeyboardInterrupt`) marks the take it
    interrupted `interrupted` and is raised again; playback is stopped and the
    inputs released by `record_take` first.
    """
    # The session is not ended under a take: its end waits for this run. An
    # end that ran before the lock was taken has released the reservation,
    # which the check under the lock finds.
    with ExitStack() as running:
        try:
            running.enter_context(collecting(admission.session, data_folder))
        except SessionBusy as error:
            raise CollectionRefused(
                f"another collect run of session {admission.session} is running; nothing played"
            ) from error
        try:
            check_admitted(admission)
        except NotAdmitted as error:
            raise CollectionRefused(str(error)) from error
        return _collect(
            plan,
            position=position,
            session=session,
            guard=guard,
            wake=wake,
            resume=resume,
            moved=moved,
            stop_latch=stop_latch,
            block_frames=block_frames,
            manifest=manifest,
            data_folder=data_folder,
            progress=progress,
            now=now,
        )


def _collect(
    plan: TakePlan,
    *,
    position: str,
    session: PlaybackSession,
    guard: GuardFactory,
    wake: WakeFactory,
    resume: bool,
    moved: MoveConfirmation | None,
    stop_latch: StopLatch | None,
    block_frames: int | None,
    manifest: Path,
    data_folder: Path,
    progress: Callable[[str], None] | None,
    now: Callable[[], str],
) -> CollectionReport:
    tell = progress or (lambda line: None)
    admit_run(
        plan,
        position=position,
        resume=resume,
        moved=moved,
        manifest=manifest,
        data_folder=data_folder,
    )
    statuses = list(plan_status(plan, manifest=manifest, data_folder=data_folder))
    kept = _read_kept(plan, data_folder)
    moves = kept.moves
    if kept.waiting is not None and moved is not None:
        moves = [
            *moves,
            {
                "position": moved.position,
                "take": kept.waiting.take_id,
                "by": moved.by,
                "reply": moved.reply,
                "stopped_at": kept.waiting.since,
                "confirmed_at": now(),
            },
        ]
        # The move is confirmed before anything opens, so a take that fails after
        # it (a latched stop, a refused pre-check) does not ask for the move again.
        _write_status(plan, statuses, data_folder, None, None, None, moves)
        tell(
            f"{moved.by} confirmed the mics are at {moved.position} and the room is empty "
            f"({moved.reply!r}); resuming at {kept.waiting.take_id}"
        )

    setup = SETUPS[plan.setup]()
    options = {} if block_frames is None else {"block_frames": block_frames}
    recorded: list[str] = []
    waiting: MoveWait | None = None
    total = len(plan.takes)
    outcome: Outcome = COMPLETE
    stopped: TakeStatus | None = None
    next_position: str | None = None
    for index, take in enumerate(plan.takes):
        if statuses[index].state == RECORDED:
            continue
        if take.position != position:
            outcome, next_position = MOVE, take.position
            # Output stops before anything says where the mics go next (P-25): the
            # last take has stopped it already; this makes sure of it.
            session.device.stop()
            waiting = MoveWait(take.position, take.take_id, now())
            _write_status(plan, statuses, data_folder, None, next_position, waiting, moves)
            tell(
                f"playback has stopped. {take.take_id} is at {take.position}: waiting for "
                f"William to move the mics to {take.position}"
            )
            break
        tell(f"starting {take.take_id} ({index + 1} of {total})")
        failure: TakeStatus | None = None
        try:
            failure = _record(
                take, session, setup, guard, wake, stop_latch, manifest, data_folder, options, now
            )
        except KeyboardInterrupt:
            statuses[index] = TakeStatus(
                take.take_id,
                take.position,
                INTERRUPTED,
                "interrupted",
                f"take {take.take_id!r} was interrupted (Ctrl-C) and not saved",
                now(),
            )
            _write_status(plan, statuses, data_folder, take.take_id, None, None, moves)
            raise
        if failure is not None:
            statuses[index] = failure
            outcome, stopped = STOPPED, failure
            tell(f"stopped at {take.take_id} ({failure.stage}): {failure.message}")
            break
        statuses[index] = TakeStatus(take.take_id, take.position, RECORDED, at=now())
        recorded.append(take.take_id)
        tell(f"recorded {take.take_id} ({index + 1} of {total})")
        _write_status(plan, statuses, data_folder, None, None, None, moves)
    _write_status(
        plan,
        statuses,
        data_folder,
        stopped.take_id if stopped else None,
        next_position,
        waiting,
        moves,
    )
    return CollectionReport(
        plan=plan.name,
        position=position,
        recorded=tuple(recorded),
        outcome=outcome,
        statuses=tuple(statuses),
        stopped=stopped,
        next_position=next_position,
    )


def _record(
    take: PlannedTake,
    session: PlaybackSession,
    setup: CaptureSetup,
    guard: GuardFactory,
    wake: WakeFactory,
    stop_latch: StopLatch | None,
    manifest: Path,
    data_folder: Path,
    options: dict[str, int],
    now: Callable[[], str],
) -> TakeStatus | None:
    """Record `take`; `None` when it is saved, else its failed status."""

    def failed(stage: str, message: str) -> TakeStatus:
        return TakeStatus(take.take_id, take.position, FAILED, stage, message, now())

    sweep, settings = sweep_from_reference(take.stimulus)
    rate = settings.pop("sample_rate")
    if rate != session.device.sample_rate:
        return failed(
            "drive",
            f"take {take.take_id!r}: the stimulus is at {rate} Hz and the device plays at "
            f"{session.device.sample_rate} Hz; nothing played",
        )
    try:
        woken = wake(take)
    except WakeRefused as error:
        return failed("wake", f"take {take.take_id!r}: nothing played: {error}")
    history = session.history
    section = None
    if woken is not None:
        try:
            section = wake_section(woken, rate, limits=session.limits, history=history)
        except SignalRefused as error:
            return failed(
                "refused", f"take {take.take_id!r}: nothing played, the wake signal was {error}"
            )
        except WakeRefused as error:
            return failed("wake", f"take {take.take_id!r}: nothing played: {error}")
        history = section.verdict.projected
    try:
        made = sweep_stimulus(sweep, rate, limits=session.limits, history=history, **settings)
    except SignalRefused as error:
        return failed("refused", f"take {take.take_id!r}: nothing played, the drive was {error}")
    except ValueError as error:
        return failed("drive", f"take {take.take_id!r}: nothing played: {error}")
    try:
        armed = guard(take)
    except (GuardRefused, TakeFailed) as error:
        return failed(
            "guard", f"take {take.take_id!r}: nothing played, the level guard refused: {error}"
        )
    try:
        record_take(
            made.drive,
            take_id=take.take_id,
            session=session,
            setup=setup,
            position=take.position,
            level=take.level,
            day=take.day,
            stimulus=made.reference,
            portion=take.portion,
            guard=armed,
            stimulus_frames={SWEEP: made.sweep_frames},
            stop_latch=stop_latch,
            wake=section,
            manifest=manifest,
            data_folder=data_folder,
            **options,
        )
    except TakeFailed as error:
        return failed(error.stage, str(error))
    return None


def _check_confirmation(
    plan: TakePlan, waiting: MoveWait, moved: MoveConfirmation | None, position: str
) -> None:
    """Refuse unless `moved` is William's explicit confirmation of the awaited move, at
    the awaited position (`CollectionRefused`: the plan keeps waiting)."""
    head = (
        f"plan {plan.name} is waiting for William to move the mics to {waiting.position} "
        f"for {waiting.take_id} (playback stopped at {waiting.since}); nothing played"
    )
    if moved is None:
        problem = "no confirmation from William was given"
    elif moved.by != MOVER:
        problem = f"the confirmation is from {moved.by!r}; only {MOVER} confirms a mic move"
    elif not moved.reply.strip():
        problem = "the confirmation holds no reply from William"
    elif not moved.mics_moved:
        problem = f"William has not said the mics are moved ({moved.reply!r})"
    elif not moved.out_of_room:
        problem = f"William has not said he is out of the room ({moved.reply!r})"
    elif moved.position != waiting.position:
        problem = f"William confirmed {moved.position}, not {waiting.position}"
    elif position != waiting.position:
        problem = f"the run is asked for at {position}, not {waiting.position}"
    else:
        return
    raise CollectionRefused(
        f"{head}: {problem}. Resume with William's reply that the mics are at "
        f"{waiting.position} and he is out of the room"
    )


def _check_recorded(take: PlannedTake, manifest: Path) -> None:
    entry = manifest_entry(take.take_id, manifest=manifest)
    for field in FIELDS:
        if entry.get(field) != getattr(take, field):
            raise CollectionRefused(
                f"take {take.take_id} is recorded with {field} {entry.get(field)!r}, and the "
                f"plan now gives {getattr(take, field)!r}; nothing played. A recorded take "
                f"is not recorded again: give the planned take a new ID"
            )


def _count(statuses: Sequence[TakeStatus]) -> str:
    counts = {
        state: sum(s.state == state for s in statuses)
        for state in (RECORDED, FAILED, INTERRUPTED, PLANNED)
    }
    return ", ".join(f"{n} {state}" for state, n in counts.items() if n)


def unattended_guard(
    *,
    calibration: UmikCalibration,
    latency_frames: int,
    measured: Path = MEASURED_PATH,
    policy: Path = POLICY_PATH,
) -> GuardFactory:
    """The guard factory for an unattended run: `level_guard.arm_unattended` for each
    take's stimulus kind (a sweep), its reference's speakers and its position, with
    the wake's bounds for both, left and right (every unattended take has its wake
    step). It refuses every take while `rig/stop-rule.md` is pending or a committed
    key is missing (`GuardRefused`)."""

    def arm(take: PlannedTake) -> LevelGuard:
        _, settings = sweep_from_reference(take.stimulus)
        speakers = settings["speakers"]
        return arm_unattended(
            stimulus=SWEEP,
            speakers=speakers[0] if len(speakers) == 1 else "both",
            position=take.position,
            calibration=calibration,
            latency_frames=latency_frames,
            wake=True,
            measured=measured,
            policy=policy,
        )

    return arm


def unattended_wake(*, measured: Path = MEASURED_PATH) -> WakeFactory:
    """The wake factory for an unattended run: the four `wake.*` settings from
    `measured` (`wake.read_wake`), read for each take. While any is missing it
    raises `WakeRefused`, naming them, and the take fails at stage `wake` with
    nothing opened."""

    def settings(take: PlannedTake) -> WakeSettings:
        return read_wake(measured)

    return settings


def command_wake() -> WakeFactory:
    """The wake factory for the command: `unattended_wake` on `rig/measured.toml`."""
    return unattended_wake()


def command_guard() -> GuardFactory:
    """The guard factory for the command. `unattended_guard` needs the verified UMIK-1
    calibration and the device's latency, and the command has no way to get either
    yet, so this refuses: the run stops before a session opens."""
    raise NoLevelGuard(
        "the level guard cannot be armed: the command has no verified UMIK-1 calibration "
        "or device latency to arm it with, and no unattended take plays without the D-29 "
        "stop rule (rig/stop-rule.md); nothing played"
    )


def open_session() -> PlaybackSession:
    """The playback session on this machine's audio interface, for the command.
    No adapter is built yet (the macOS adapter, with exclusive access, is a later
    issue), so this refuses: nothing plays."""
    raise NoAudioDevice(
        "no audio device adapter on this machine (the macOS adapter is not built yet); "
        "nothing played"
    )
