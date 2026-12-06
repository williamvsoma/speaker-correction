"""The measurement program: plays a signal and captures the mic inputs.

The device always comes from the caller (`audio_device.AudioDevice`); nothing
here opens one. In the Linux check it is `FakeAudioDevice`. A take plays through
the caller's `playback.PlaybackSession` on that device: the signal goes through
the pre-check before it plays (P-27, `playback.play_checked`), a refused one
raises `PlaybackRefused` with nothing played, and the session's playback history
carries the take on to the next and adds the frames played when one is cut short.

A take captures the inputs its `CaptureSetup` names, each under its role:

- `two_mic_setup`, the agreed starting setup (D-19): the UMIK-1 as the
  measurement mic on its own clock, and the M7 through the AudioBox as the
  timing mic on the playback clock.
- `umik_only_setup`: the UMIK-1 alone, for the P-11 checks of whether sweep
  markers alone keep it aligned.
- `loopback_setup` and `xlr_setup`: one AudioBox input alone, for the
  electrical loopback or the shared-clock XLR fallback (D-19).
- `xlr_with_level_guard_setup`: the XLR fallback with the UMIK-1 kept as the
  live level guard (D-24, D-29).

Before anything plays, `open_capture` opens every input of the setup at 48 kHz
(D-23) with the operating system's drift correction and software monitoring off
(P-11, measurement.md § Hardware on hand), and checks what the device reads
back. A missing input, or a setting the device does not confirm, fails setup:
the two-mic setup never falls back to one mic.

Each recording keeps its input's identity, native samples and capture status.
An input on the playback clock also says where in its samples playback began;
one on another clock leaves that to the alignment step (P-34).

Playback stops as soon as an input's capture is missing or clipped (P-35, D-29):
every block of every input is checked as it arrives (`capture_faults`, by the
limits in rig/stop-rule.md), so an interruption, lost frames, a block overdue, a
frozen input or a sample on a rail on either mic stops the take, whatever the
other mic still delivers. Playback also stops whatever else ends the take, an
error included.

`record_take` is one whole take: it puts the drive on the 24-bit grid, plays it
through the pre-check while every input of the setup is captured, and saves the
inputs and the exact drive through the take writer (`takes.write_take`, ADR 0004).
It returns the take ID only for a take that played, was captured with nothing
missing or clipped and was saved. Anything else raises `TakeFailed`, naming the stage it
failed at, and lists nothing in the manifest. Playback is stopped and the inputs'
streams released either way.
"""

import math
import operator
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from speaker_correction.audio_device import (
    AUDIOBOX,
    LEVEL_GUARD,
    LOOPBACK,
    MEASUREMENT,
    ROLES,
    SAMPLE_RATE,
    TIMING,
    UMIK_1,
    AudioDevice,
    CaptureStatus,
    CaptureTimeout,
    DeviceError,
    InputIdentity,
    InputRequest,
    InputSettings,
    PlaybackStart,
)
from speaker_correction.capture_faults import STOP_RULE, CaptureFault, CaptureGuard, StopRule
from speaker_correction.fixed_level import rms_level_dbfs
from speaker_correction.level_guard import GuardRefused, LevelFault, LevelGuard
from speaker_correction.playback import PlaybackRefused, PlaybackSession
from speaker_correction.portions import Portion
from speaker_correction.stop_latch import STOP_FILE, StopLatch, StopLatched
from speaker_correction.takes import (
    DATA_FOLDER,
    DRIVE_FULL_SCALE,
    MANIFEST_PATH,
    Drive,
    MicInput,
    Scalar,
    TakeError,
    take_listed,
    write_take,
)
from speaker_correction.true_peak import true_peak
from speaker_correction.wake import (
    ANALYSIS,
    CHECK_GAP_S,
    AwakeWatch,
    SpeakerAsleep,
    WakeSection,
)

UMIK_1_MIC = "UMIK-1"
M7 = "PreSonus M7"
XLR_MIC = "XLR measurement mic"
LOOPBACK_CABLE = "electrical loopback"


class CaptureSetupError(DeviceError):
    """The inputs a take needs could not be opened, or not as asked."""


@dataclass(frozen=True)
class CaptureSetup:
    """The inputs a take captures together, each under its own role."""

    name: str
    inputs: tuple[InputRequest, ...]

    def __post_init__(self):
        if not self.inputs:
            raise ValueError(f"capture setup {self.name!r} has no input")
        roles = [request.role for request in self.inputs]
        for role in roles:
            if role not in ROLES:
                raise ValueError(f"unknown role {role!r}: choose one of {', '.join(ROLES)}")
            if roles.count(role) > 1:
                raise ValueError(f"capture setup {self.name!r} names the {role} role twice")
        places = [(request.device, request.channel) for request in self.inputs]
        for place in places:
            if places.count(place) > 1:
                raise ValueError(
                    f"capture setup {self.name!r} names input {place[1]} on {place[0]} twice"
                )

    @property
    def roles(self) -> tuple[str, ...]:
        return tuple(request.role for request in self.inputs)


def two_mic_setup(*, timing_channel: int = 0) -> CaptureSetup:
    """The UMIK-1 measures; the M7 on AudioBox input `timing_channel` (0 is the
    first) supplies timing on the playback clock (D-19)."""
    return CaptureSetup(
        "two-mic",
        (
            InputRequest(MEASUREMENT, UMIK_1, 0, UMIK_1_MIC),
            InputRequest(TIMING, AUDIOBOX, timing_channel, M7),
        ),
    )


def umik_only_setup() -> CaptureSetup:
    """The UMIK-1 alone, for the P-11 checks."""
    return CaptureSetup("UMIK-1 only", (InputRequest(MEASUREMENT, UMIK_1, 0, UMIK_1_MIC),))


def loopback_setup(*, channel: int) -> CaptureSetup:
    """The AudioBox's output wired back to its input `channel`, alone."""
    return CaptureSetup("loopback", (InputRequest(LOOPBACK, AUDIOBOX, channel, LOOPBACK_CABLE),))


def xlr_setup(*, channel: int = 0) -> CaptureSetup:
    """The shared-clock fallback: an XLR measurement mic on AudioBox input
    `channel`, alone (D-19)."""
    return CaptureSetup("XLR", (InputRequest(MEASUREMENT, AUDIOBOX, channel, XLR_MIC),))


def xlr_with_level_guard_setup(*, channel: int = 0) -> CaptureSetup:
    """The shared-clock fallback with the UMIK-1 kept as the live level guard: an
    XLR measurement mic on AudioBox input `channel` and the UMIK-1, captured
    together (D-19, D-24, D-29)."""
    return CaptureSetup(
        "XLR with level guard",
        (
            InputRequest(MEASUREMENT, AUDIOBOX, channel, XLR_MIC),
            InputRequest(LEVEL_GUARD, UMIK_1, 0, UMIK_1_MIC),
        ),
    )


def open_capture(device: AudioDevice, setup: CaptureSetup) -> tuple[InputSettings, ...]:
    """Open every input of `setup` on `device`, at 48 kHz with drift correction and
    software monitoring off, and check what the device reads back.

    Raises `CaptureSetupError` naming the setup and the role when the device
    plays at another rate, cannot open an input, opens one other than asked, or
    reads back a rate other than 48 kHz, drift correction or software monitoring
    on, or a setting it cannot confirm. Returns the settings in the setup's order.
    """

    def fail(reason: str) -> CaptureSetupError:
        return CaptureSetupError(f"capture setup {setup.name!r} failed: {reason}")

    if device.sample_rate != SAMPLE_RATE:
        raise fail(f"the device plays at {device.sample_rate} Hz, not {SAMPLE_RATE}")
    try:
        settings = device.open_inputs(
            setup.inputs,
            sample_rate=SAMPLE_RATE,
            drift_correction=False,
            software_monitoring=False,
        )
    except CaptureSetupError:
        raise
    except DeviceError as error:
        raise fail(str(error)) from error

    by_role: dict[str, InputSettings] = {}
    for item in settings:
        if item.identity.role in by_role:
            raise fail(f"the device opened the {item.identity.role} input twice")
        by_role[item.identity.role] = item
    for role in by_role:
        if role not in setup.roles:
            raise fail(f"the device opened a {role} input the setup does not name")

    for request in setup.inputs:
        item = by_role.get(request.role)
        if item is None:
            raise fail(f"the {request.role} input was not opened")
        identity = item.identity
        if (identity.device, identity.channel, identity.mic) != (
            request.device,
            request.channel,
            request.mic,
        ):
            raise fail(
                f"the {request.role} input was opened as {identity.mic!r} on input "
                f"{identity.channel} of {identity.device!r}, not {request.mic!r} on input "
                f"{request.channel} of {request.device!r}"
            )
        _check(fail, request.role, item)
    return tuple(by_role[role] for role in setup.roles)


def _check(fail, role: str, item: InputSettings) -> None:
    if item.sample_rate is None:
        raise fail(f"the {role} input's sample rate could not be verified")
    if item.sample_rate != SAMPLE_RATE:
        raise fail(f"the {role} input runs at {item.sample_rate} Hz, not {SAMPLE_RATE}")
    for setting, value in (
        ("drift correction", item.drift_correction),
        ("software monitoring", item.software_monitoring),
    ):
        if value is None:
            raise fail(f"the {role} input's {setting} could not be verified")
        if value:
            raise fail(f"the {role} input's {setting} is on")


@dataclass(frozen=True, eq=False)
class Recording:
    """One input's capture over a take: its native samples from `start_frame`
    on its own clock, and its last capture status.

    `playback_starts_at` is the index into `samples` at which playback's first
    frame went out, for an input on the playback clock: positive when capture
    began first, negative when it began after. It is `None` for an input on
    another clock (the UMIK-1), which the alignment step places from the sweeps
    (P-34)."""

    identity: InputIdentity
    start_frame: int
    samples: np.ndarray
    status: CaptureStatus
    playback_starts_at: int | None = None


@dataclass(frozen=True, eq=False)
class Capture:
    """What a take captured with `setup`, one recording per input role.

    `settings` are the inputs' settings as the device read them back and
    `open_capture` checked them; `playback` is where playback's first frame went
    out. `fault` is the missing or clipped capture that stopped the take, if one
    did (`capture_faults`)."""

    setup: CaptureSetup
    recordings: tuple[Recording, ...]
    settings: tuple[InputSettings, ...] = ()
    playback: PlaybackStart | None = None
    fault: CaptureFault | None = None

    @property
    def interrupted(self) -> bool:
        return any(item.status.interrupted for item in self.recordings)

    def recording(self, role: str) -> Recording:
        for item in self.recordings:
            if item.identity.role == role:
                return item
        raise KeyError(f"the capture has no input with role {role!r}")


def play_and_capture(
    signal: np.ndarray,
    *,
    session: PlaybackSession,
    setup: CaptureSetup,
    block_frames: int = STOP_RULE.block_frames,
    capture_frames: int | None = None,
    guard: LevelGuard | None = None,
    rule: StopRule = STOP_RULE,
    span: tuple[int, int] | None = None,
    awake: AwakeWatch | None = None,
    wake_parts: Sequence[tuple[str, tuple[int, int]]] = (),
) -> Capture:
    """Open the inputs of `setup` on the session's device, then play `signal`,
    (frames, channels), through the pre-check (`PlaybackSession.play_checked`),
    and capture every input.

    Setup is checked before anything plays (`open_capture`). A signal the
    pre-check refuses raises `PlaybackRefused`, and no frame of it plays. Each
    input is read in turn, `block_frames` at a time (50 ms by default, the stop
    rule's block), until `capture_frames` (normally the signal's length) are
    captured or an input's capture is missing or clipped.

    Every block is checked as it arrives (`capture_faults.CaptureGuard`, by
    `rule`), and each read waits only until its block is overdue. The first
    missing or clipped block stops playback before another block is read, and
    the capture keeps it as `fault`, naming the input and the cause.
    Playback is then stopped, and the session adds the frames captured (or more,
    if its clock says more went out) to its playback history.

    With a `guard` (`level_guard`), each block of the setup's UMIK-1 input is
    checked as it arrives, before any further block is read. A level outside a
    bound stops playback and raises `LevelFault` with the reading and the bound.
    A setup without the UMIK-1, or a drive the guard does not admit, raises
    `GuardRefused` before anything opens. `span` is the take's own drive within
    `signal` when a wake step plays before it, and `wake_parts` the wake step's parts
    by speakers (`wake.WakeSection.guard_parts`, `LevelGuard.watch`).

    With an `awake` watch (`wake.AwakeWatch`) and a guard, each block of the UMIK-1
    is also handed to it; a speaker that did not wake stops playback and raises
    `SpeakerAsleep`.
    """
    if block_frames <= 0:
        raise ValueError(f"block_frames must be positive, not {block_frames}")
    total = len(signal) if capture_frames is None else capture_frames
    device = session.device
    watch = None
    if guard is not None:
        guarded = [request.role for request in setup.inputs if request.device == UMIK_1]
        if not guarded:
            raise GuardRefused(
                f"capture setup {setup.name!r} has no UMIK-1 input for the level guard"
            )
        watch = guard.watch(
            signal, device.sample_rate, role=guarded[0], span=span, wake_parts=wake_parts
        )
    settings = open_capture(device, setup)
    roles = setup.roles
    identities = {item.identity.role: item.identity for item in settings}
    blocks: dict[str, list[np.ndarray]] = {role: [] for role in roles}
    starts: dict[str, int | None] = dict.fromkeys(roles)
    statuses = dict.fromkeys(roles, CaptureStatus())
    capture_guard = CaptureGuard(clock=session.clock, rule=rule, sample_rate=device.sample_rate)

    playback = session.play_checked(signal)
    capture_guard.start(roles)
    done = 0
    fault: CaptureFault | None = None
    try:
        while done < total and fault is None:
            frames = min(block_frames, total - done)
            for role in roles:
                try:
                    block = device.read_block(
                        role, frames, timeout=capture_guard.timeout(role, frames)
                    )
                except CaptureTimeout:
                    fault = capture_guard.overdue(identities[role], frames)
                    break
                if starts[role] is None:
                    starts[role] = block.start_frame
                blocks[role].append(block.samples)
                statuses[role] = block.status
                fault = capture_guard.check(block, frames)
                if fault is not None:
                    break
                if watch is not None and role == watch.role:
                    try:
                        watch.check(block)
                        if awake is not None:
                            awake.check(block)
                    except (LevelFault, SpeakerAsleep):
                        done += frames  # the faulty block played; count it
                        raise
            done += frames
    finally:
        session.stop(frames_played=done)

    recordings = []
    for role in roles:
        identity = identities[role]
        start = starts[role] or 0
        recordings.append(
            Recording(
                identity=identity,
                start_frame=start,
                samples=np.concatenate(blocks[role]) if blocks[role] else np.zeros(0),
                status=statuses[role],
                playback_starts_at=(
                    playback.frame - start if identity.clock == playback.clock else None
                ),
            )
        )
    return Capture(
        setup=setup,
        recordings=tuple(recordings),
        settings=settings,
        playback=playback,
        fault=fault,
    )


SPEAKERS = ("left", "right")
"""Output channel 0 feeds the left speaker and 1 the right, as the pre-check
counts them."""

Stage = Literal[
    "latched",
    "drive",
    "wake",
    "refused",
    "guard",
    "setup",
    "capture",
    "missing",
    "clipped",
    "stopped",
    "asleep",
    "save",
]


class TakeFailed(RuntimeError):
    """A take did not complete, and the manifest lists nothing for it.

    `stage` says where it failed: `latched` (a stop is latched and not cleared,
    `stop_latch`; nothing was looked at or opened), `drive` (the drive is not shaped for the device,
    the block size is not positive, a capture length is given and is not positive,
    or the drive does not fit the 24-bit grid; nothing was opened), `wake` (the wake
    step is not made for this device; nothing was opened), `refused` (the
    pre-check refused it; nothing played), `guard` (the level guard does not admit
    the drive or the setup; nothing played), `setup` (the inputs could not be opened
    as asked), `capture` (the device failed while capturing), `missing` or `clipped`
    (an input's capture was missing or clipped, and playback stopped: `fault` names
    the input and the cause, `capture_faults.CaptureFault`), `stopped` (the level
    guard stopped playback; `fault` holds the `LevelFault`, with the reading and the
    violated bound), `asleep` (a speaker's awake check read below the awake threshold
    during the wake step, and playback stopped before the take's drive; `fault` is the
    `wake.SpeakerAsleep`, naming the speaker) or `save` (the take writer failed, or the
    take ID is already listed). The cause is chained."""

    def __init__(
        self,
        stage: Stage,
        message: str,
        *,
        fault: CaptureFault | LevelFault | SpeakerAsleep | None = None,
    ):
        super().__init__(message)
        self.stage = stage
        self.fault = fault


def quantize_drive(samples: np.ndarray) -> np.ndarray:
    """The drive on the 24-bit grid: each sample times 2**23, rounded to the nearest
    integer, as int32. The 24-bit interface would round it anyway; rounding it
    first makes what is checked, played and saved the same samples. Raises
    `ValueError` for a sample that is not finite or lands outside 24 bits (full
    scale itself, 1.0, is one step past the largest)."""
    signal = np.asarray(samples)
    if not np.issubdtype(signal.dtype, np.floating):
        raise ValueError(f"a drive is floating point, full scale at 1.0, not {signal.dtype}")
    if not np.all(np.isfinite(signal)):
        raise ValueError("a drive sample is not a finite number")
    grid = np.rint(signal.astype(np.float64) * DRIVE_FULL_SCALE)
    if grid.size and (grid.min() < -DRIVE_FULL_SCALE or grid.max() > DRIVE_FULL_SCALE - 1):
        raise ValueError(
            "a drive sample lies outside the 24-bit grid (-1.0 to 1 - 2**-23 of full scale)"
        )
    return grid.astype(np.int32)


def record_take(
    drive: np.ndarray,
    *,
    take_id: str,
    session: PlaybackSession,
    setup: CaptureSetup,
    position: str,
    level: str,
    day: str,
    stimulus: str,
    portion: str,
    block_frames: int = STOP_RULE.block_frames,
    capture_frames: int | None = None,
    guard: LevelGuard | None = None,
    sum_test: Mapping[str, Scalar] | None = None,
    stimulus_frames: Mapping[str, tuple[int, int]] | None = None,
    markers: Mapping[str, Scalar] | None = None,
    stop_latch: StopLatch | None = None,
    wake: WakeSection | None = None,
    drive_level: Mapping[str, Scalar] | None = None,
    level_check: Mapping[str, Scalar] | None = None,
    warm_up: str | None = None,
    manifest: Path = MANIFEST_PATH,
    data_folder: Path = DATA_FOLDER,
) -> str:
    """Play `drive` through the pre-check on the session's device while capturing
    every input of `setup`, save the take and return its ID.

    `drive` is (frames, channels) floats, full scale at 1.0, one channel per
    speaker (`SPEAKERS`). It is first put on the 24-bit grid (`quantize_drive`); the
    pre-check checks those samples, the device plays them, and the take writer
    saves them as the take's drive. Each input is saved under its role with its
    native samples, its identity and read-back settings, and where it started on
    its clock; an input on the playback clock also says where in its samples
    playback began. The drive keeps its routing, where it played on the playback
    clock and the level it was checked at. `position`, `level`, `day`, `stimulus`
    and `portion` go to the manifest as `write_take` takes them, and so does
    `sum_test` for a take of a sum test set (`sum_test.record_sum_test_take`), and
    `level_check` for a step of the level check (its series and step,
    `level_check_noise.record_level_check_take`). `warm_up` describes what played
    before the take to warm the speakers up; the capture table keeps it as
    `warm_up`, which `sum_test_floor.estimate_sum_test_floor` matches across the
    repeats of a sum test set.

    `stimulus_frames` names parts of the drive, each `(start, end)` frames into it
    (the sweep of a sweep take, `sweep_stimulus`); the drive's playback table holds
    each as `<name>_start_frame` and `<name>_end_frame` on the playback clock.
    `markers` goes to the manifest as the take's `[take.markers]` table (the sweep
    markers of a long take, `long_take`). `drive_level` adds entries to the drive's
    level table beside the levels it is checked at (the steady window's RMS of a
    pink-noise take, `noise_stimulus`); an entry that would replace one of those is
    refused as `TakeFailed('drive', ...)` before anything opens.

    A take ID already listed, a portion not spelled as the manifest spells it, a
    drive that is not (frames, channels) with at least one frame and exactly the
    device's output channels (no more than `SPEAKERS`), a block size that is not
    positive, a `capture_frames` given and below 1, a stimulus part not within the
    drive, or a drive off the 24-bit grid is refused before anything opens; the
    drive, block size, capture length and parts are refused as
    `TakeFailed('drive', ...)`. Every other failure raises `TakeFailed`
    after playback is stopped and the inputs released.

    With a `guard` (`level_guard.arm_unattended` or `arm_pilot`), the UMIK-1 is
    checked block by block while the drive plays (`play_and_capture`). A level
    outside a bound stops playback and raises `TakeFailed('stopped', ...)` carrying
    the fault. A guard armed for another `position`, or for other speakers than the
    drive's channels carrying signal (`LevelGuard.admit`), refuses the take with
    `TakeFailed('guard', ...)` before anything opens. A completed take's capture
    table records the guard (`LevelGuard.manifest_entries`): its mode, ceiling,
    calibration constant, the stimulus kind, speakers and position it was armed for
    with the applied range's bounds and takes, and, for a pilot take, the quiet
    bound and who approved it.

    A stop holds until it is cleared (`stop_latch`, rig/stop-rule.md § The hold).
    A take stopped as `missing`, `clipped` or `stopped` latches its stop in
    `stop_latch` (by default `stop.json` in `data_folder`) before `TakeFailed` is
    raised, and while a stop is latched every take is refused as
    `TakeFailed('latched', ...)` before anything else is looked at or opened. A
    clear (`StopLatch.clear`) plays nothing; the next take that completes records it
    in its capture table (`Clearance.manifest_entries`).

    With a `wake` step (`wake.wake_section`, made from the session's history, with
    `drive` made from the history it leaves), the wake section and the drive play as
    one drive, the wake first, so capture runs and the level and capture guards are
    armed from the wake's first sample, and the session pre-checks them together. The
    take needs a `guard`: the awake check reads the UMIK-1 with its calibration and
    latency (`wake.AwakeWatch`), and the guard holds the wake step to the wake's high
    bound and the drive to the take's range, and admits the take by the drive alone.
    A speaker below the awake threshold stops playback before the drive plays and
    raises `TakeFailed('asleep', ...)`, latched like a level stop. The saved drive is
    the whole of it; its playback table marks the wake step's parts (`wake`,
    `settle`, `awake_left`, `awake_right`) and the take's own drive as `analysis`.
    `stimulus_frames` and `capture_frames` count from the start of `drive`. The
    capture table holds the wake settings and each speaker's awake reading
    (`wake_left_db_spl`, `wake_right_db_spl`).
    """
    latch = StopLatch(data_folder / STOP_FILE) if stop_latch is None else stop_latch
    try:
        latch.refuse_start(take_id)
    except StopLatched as error:
        raise TakeFailed("latched", str(error)) from error
    portion = Portion(portion)
    if take_listed(take_id, manifest=manifest):
        raise TakeFailed("save", f"{manifest} already lists take {take_id!r}")
    device = session.device
    _check_drive_shape(drive, device.output_channels, block_frames, capture_frames, take_id)
    parts = _check_stimulus_frames(stimulus_frames, len(drive), take_id)
    try:
        grid = quantize_drive(drive)
    except ValueError as error:
        raise TakeFailed("drive", f"take {take_id!r}: {error}") from error
    played = grid / DRIVE_FULL_SCALE
    if wake is not None:
        _check_wake(wake, device, guard, block_frames, take_id)
    drive_levels = dict(_checked_level(played, session))
    taken = sorted(set(drive_levels) & set(drive_level or {}))
    if taken:
        raise TakeFailed(
            "drive",
            f"take {take_id!r}: the drive level entries {taken} would replace the levels "
            "the drive is checked at",
        )
    drive_levels.update(drive_level or {})
    if guard is not None:
        try:
            guard.admit(played, position)
        except GuardRefused as error:
            raise TakeFailed("guard", f"take {take_id!r}: nothing played: {error}") from error
    span = None
    awake = None
    if wake is not None and guard is not None:
        offset = wake.frames
        span = (offset, offset + len(played))
        parts = {
            **wake.parts,
            ANALYSIS: span,
            **{name: (start + offset, end + offset) for name, (start, end) in parts.items()},
        }
        grid = np.concatenate([quantize_drive(np.asarray(wake.drive)), grid])
        played = grid / DRIVE_FULL_SCALE
        drive_levels = {**_checked_level(played, session), **(drive_level or {})}
        if capture_frames is not None:
            capture_frames += offset
        awake = AwakeWatch(
            wake,
            k_pa_per_fs=guard.sensitivity.k_pa_per_fs,
            latency_frames=guard.latency_frames,
            role=next((r.role for r in setup.inputs if r.device == UMIK_1), MEASUREMENT),
        )

    try:
        try:
            capture = play_and_capture(
                played,
                session=session,
                setup=setup,
                block_frames=block_frames,
                capture_frames=capture_frames,
                guard=guard,
                span=span,
                awake=awake,
                wake_parts=wake.guard_parts if awake is not None else (),
            )
        except PlaybackRefused as error:
            raise TakeFailed(
                "refused", f"take {take_id!r}: nothing played, the drive was {error}"
            ) from error
        except GuardRefused as error:
            raise TakeFailed("guard", f"take {take_id!r}: nothing played: {error}") from error
        except LevelFault as fault:
            raise _latched(
                latch, take_id, "stopped", f"take {take_id!r}: playback stopped, {fault}", fault
            ) from fault
        except SpeakerAsleep as fault:
            raise _latched(
                latch,
                take_id,
                "asleep",
                f"take {take_id!r} held before its drive played: {fault}",
                fault,
            ) from fault
        except CaptureSetupError as error:
            raise TakeFailed("setup", f"take {take_id!r}: {error}") from error
        except DeviceError as error:
            raise TakeFailed("capture", f"take {take_id!r}: capture failed: {error}") from error
        if capture.fault is not None:
            raise _latched(
                latch,
                take_id,
                capture.fault.kind,
                f"take {take_id!r} stopped, not saved: {capture.fault}",
                capture.fault,
            )
        if awake is not None and not awake.done:
            raise TakeFailed(
                "asleep",
                f"take {take_id!r} not saved: the capture ended before both awake checks were read",
            )
        clearance = latch.clearance()
        frames = len(played) if capture_frames is None else capture_frames
        try:
            write_take(
                take_id,
                position=position,
                level=level,
                day=day,
                stimulus=stimulus,
                portion=portion,
                capture={
                    "setup": setup.name,
                    "sample_rate": SAMPLE_RATE,
                    "block_frames": block_frames,
                    "frames": frames,
                    **({"warm_up": warm_up} if warm_up is not None else {}),
                    **(guard.manifest_entries() if guard is not None else {}),
                    **(wake.settings.manifest_entries() if wake is not None else {}),
                    **(awake.manifest_entries() if awake is not None else {}),
                    **(clearance.manifest_entries() if clearance is not None else {}),
                },
                inputs=_mic_inputs(capture),
                drive=_played_drive(grid, played, capture, session, frames, parts, drive_levels),
                markers=markers,
                sum_test=sum_test,
                level_check=level_check,
                manifest=manifest,
                data_folder=data_folder,
            )
        except (TakeError, OSError) as error:
            raise TakeFailed("save", f"take {take_id!r} was not saved: {error}") from error
        if clearance is not None:
            latch.recorded(take_id)
    finally:
        try:
            if session.playing:
                session.stop()
        finally:
            device.close_inputs()
    return take_id


def _check_wake(
    wake: WakeSection,
    device: AudioDevice,
    guard: LevelGuard | None,
    block_frames: int,
    take_id: str,
) -> None:
    """Refuse a wake step the device cannot play on both speakers at its rate
    (`TakeFailed('wake', ...)`), one with no level guard to read the awake check
    (`TakeFailed('guard', ...)`), or one whose asleep verdict could land after the
    take's drive began: the device latency and one block longer than the
    `CHECK_GAP_S` gap after the right speaker's check (`TakeFailed('wake', ...)`).
    All before anything opens."""
    if wake.sample_rate != device.sample_rate or wake.drive.shape[1:] != (device.output_channels,):
        raise TakeFailed(
            "wake",
            f"take {take_id!r}: the wake step is {wake.drive.shape[1]} channels at "
            f"{wake.sample_rate} Hz and the device plays {device.output_channels} at "
            f"{device.sample_rate} Hz; nothing played",
        )
    if guard is None:
        raise TakeFailed(
            "guard",
            f"take {take_id!r}: a wake step needs the level guard armed: the awake check "
            "reads the UMIK-1 with its calibration and latency; nothing played",
        )
    gap = round(CHECK_GAP_S * wake.sample_rate)
    if guard.latency_frames + block_frames > gap:
        raise TakeFailed(
            "wake",
            f"take {take_id!r}: the device latency ({guard.latency_frames} frames) and "
            f"one block ({block_frames} frames) outlast the {gap} frames of silence "
            "after the right speaker's awake check, so a speaker in standby would be "
            "found only after the take's drive began; nothing played",
        )


def _latched(
    latch: StopLatch,
    take_id: str,
    stage: Stage,
    message: str,
    fault: CaptureFault | LevelFault | SpeakerAsleep,
) -> TakeFailed:
    """Latch the stop of take `take_id`, and give the `TakeFailed` to raise. A stop
    that cannot be written is said so in the message: it would not hold."""
    try:
        latch.latch(take_id, stage, fault)
    except (OSError, StopLatched) as error:
        message = f"{message}; the stop could not be latched in {latch.path}: {error}"
    return TakeFailed(stage, message, fault=fault)


def _check_drive_shape(
    drive: np.ndarray,
    output_channels: int,
    block_frames: int,
    capture_frames: int | None,
    take_id: str,
) -> None:
    """Refuse, as `TakeFailed('drive', ...)`, a drive the device cannot play as one
    channel per speaker, a block size that is not positive, or a capture length
    given and not positive."""
    shape = np.shape(drive)
    channels = output_channels
    if channels > len(SPEAKERS):
        raise TakeFailed(
            "drive",
            f"take {take_id!r}: the device plays {output_channels} channels, more than "
            f"the {len(SPEAKERS)} speakers {SPEAKERS}",
        )
    if len(shape) != 2 or shape[1] != channels or shape[0] < 1:
        raise TakeFailed(
            "drive",
            f"take {take_id!r}: the drive must be (frames, {channels}) samples with at "
            f"least one frame, one channel per speaker, not shape {shape}",
        )
    if block_frames < 1:
        raise TakeFailed(
            "drive", f"take {take_id!r}: block_frames must be positive, not {block_frames}"
        )
    if capture_frames is not None and capture_frames < 1:
        raise TakeFailed(
            "drive",
            f"take {take_id!r}: capture_frames must be positive, not {capture_frames}",
        )


def _check_stimulus_frames(
    stimulus_frames: Mapping[str, tuple[int, int]] | None, frames: int, take_id: str
) -> dict[str, tuple[int, int]]:
    """Refuse, as `TakeFailed('drive', ...)`, a named part of the drive that is not
    `(start, end)` whole frames with 0 <= start < end <= the drive's frames, or whose
    name is not a plain word."""
    parts: dict[str, tuple[int, int]] = {}
    for name, span in (stimulus_frames or {}).items():
        try:
            start, end = (operator.index(value) for value in span)
        except (TypeError, ValueError):
            start = end = None
        if (
            not (isinstance(name, str) and name.isidentifier())
            or start is None
            or not 0 <= start < end <= frames
        ):
            raise TakeFailed(
                "drive",
                f"take {take_id!r}: stimulus part {name!r} must be (start, end) frames "
                f"within the drive's {frames}, not {span!r}",
            )
        parts[name] = (start, end)
    return parts


def _mic_inputs(capture: Capture) -> list[MicInput]:
    settings = {item.identity.role: item for item in capture.settings}
    inputs = []
    for recording in capture.recordings:
        identity = recording.identity
        read_back = settings[identity.role]
        timing: dict[str, Scalar] = {
            "start_frame": recording.start_frame,
            "end_frame": recording.start_frame + len(recording.samples),
        }
        if recording.playback_starts_at is not None:
            timing["playback_starts_at"] = recording.playback_starts_at
        inputs.append(
            MicInput(
                role=identity.role,
                mic=identity.mic,
                samples=recording.samples,
                sample_rate=SAMPLE_RATE,
                timing=timing,
                settings={
                    "device": identity.device,
                    "channel": identity.channel,
                    "clock": identity.clock,
                    "sample_rate": read_back.sample_rate,
                    "drift_correction": read_back.drift_correction,
                    "software_monitoring": read_back.software_monitoring,
                },
            )
        )
    return inputs


def _played_drive(
    grid: np.ndarray,
    played: np.ndarray,
    capture: Capture,
    session: PlaybackSession,
    frames: int,
    parts: Mapping[str, tuple[int, int]],
    level: Mapping[str, Scalar],
) -> Drive:
    start = capture.playback
    frames_played = min(len(played), frames)
    playback: dict[str, Scalar] = {
        "clock": start.clock,
        "start_frame": start.frame,
        "end_frame": start.frame + frames_played,
        "frames": len(played),
        "frames_played": frames_played,
    }
    for name, (first, end) in parts.items():
        playback[f"{name}_start_frame"] = start.frame + first
        playback[f"{name}_end_frame"] = start.frame + end
    return Drive(
        samples=grid,
        sample_rate=session.device.sample_rate,
        routing={SPEAKERS[channel]: channel for channel in range(played.shape[1])},
        playback=playback,
        level=level,
    )


def _checked_level(played: np.ndarray, session: PlaybackSession) -> Mapping[str, Scalar]:
    """The level the drive was checked at: each speaker's RMS level, sample peak and
    true peak in dBFS (left out for a silent speaker), and the four sustained
    limits it passed."""
    level: dict[str, Scalar] = {"precheck": "plays"}
    for channel in range(played.shape[1]):
        name = SPEAKERS[channel]
        signal = played[:, channel]
        peak = float(np.max(np.abs(signal)))
        if peak == 0:
            level[f"{name}_silent"] = True
            continue
        level[f"{name}_rms_dbfs"] = rms_level_dbfs(signal)
        level[f"{name}_peak_dbfs"] = 20 * math.log10(peak)
        level[f"{name}_true_peak_dbfs"] = 20 * math.log10(true_peak(signal))
    limits = session.limits
    for limit in ("woofer_fast", "woofer_slow", "tweeter_fast", "tweeter_slow"):
        level[f"{limit}_limit_dbfs"] = float(getattr(limits, limit))
    return level
