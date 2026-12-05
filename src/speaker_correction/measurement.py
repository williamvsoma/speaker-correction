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

Playback stops as soon as an input reports an interrupted capture, since a
missing recording is a reason to stop (P-35, D-29), and it stops whatever else ends
the take, an error included.

`record_take` is one whole take: it puts the drive on the 24-bit grid, plays it
through the pre-check while every input of the setup is captured, and saves the
inputs and the exact drive through the take writer (`takes.write_take`, ADR 0004).
It returns the take ID only for a take that played, was captured without
interruption and was saved. Anything else raises `TakeFailed`, naming the stage it
failed at, and lists nothing in the manifest. Playback is stopped and the inputs'
streams released either way.
"""

import math
from collections.abc import Mapping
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
    DeviceError,
    InputIdentity,
    InputRequest,
    InputSettings,
    PlaybackStart,
)
from speaker_correction.fixed_level import rms_level_dbfs
from speaker_correction.level_guard import GuardRefused, LevelFault, LevelGuard
from speaker_correction.playback import PlaybackRefused, PlaybackSession
from speaker_correction.portions import Portion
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
    out."""

    setup: CaptureSetup
    recordings: tuple[Recording, ...]
    settings: tuple[InputSettings, ...] = ()
    playback: PlaybackStart | None = None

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
    block_frames: int = 4800,
    capture_frames: int | None = None,
    guard: LevelGuard | None = None,
) -> Capture:
    """Open the inputs of `setup` on the session's device, then play `signal`,
    (frames, channels), through the pre-check (`PlaybackSession.play_checked`),
    and capture every input.

    Setup is checked before anything plays (`open_capture`). A signal the
    pre-check refuses raises `PlaybackRefused`, and no frame of it plays. Each
    input is read in turn, `block_frames` at a time, until `capture_frames`
    (normally the signal's length) are captured or an input reports an
    interruption.
    Playback is then stopped, and the session adds the frames captured (or more,
    if its clock says more went out) to its playback history.

    With a `guard` (`level_guard`), each block of the setup's UMIK-1 input is
    checked as it arrives, before any further block is read. A level outside a
    bound stops playback and raises `LevelFault` with the reading and the bound.
    A setup without the UMIK-1, or a drive the guard does not admit, raises
    `GuardRefused` before anything opens.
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
        watch = guard.watch(signal, device.sample_rate, role=guarded[0])
    settings = open_capture(device, setup)
    roles = setup.roles
    identities = {item.identity.role: item.identity for item in settings}
    blocks: dict[str, list[np.ndarray]] = {role: [] for role in roles}
    starts: dict[str, int | None] = dict.fromkeys(roles)
    statuses = dict.fromkeys(roles, CaptureStatus())

    playback = session.play_checked(signal)
    done = 0
    try:
        while done < total and not any(s.interrupted for s in statuses.values()):
            frames = min(block_frames, total - done)
            for role in roles:
                block = device.read_block(role, frames)
                if starts[role] is None:
                    starts[role] = block.start_frame
                blocks[role].append(block.samples)
                statuses[role] = block.status
                if watch is not None and role == watch.role:
                    try:
                        watch.check(block)
                    except LevelFault:
                        done += frames  # the faulty block played; count it
                        raise
                if block.status.interrupted:
                    break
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
        setup=setup, recordings=tuple(recordings), settings=settings, playback=playback
    )


SPEAKERS = ("left", "right")
"""Output channel 0 feeds the left speaker and 1 the right, as the pre-check
counts them."""

Stage = Literal["drive", "refused", "guard", "setup", "capture", "interrupted", "stopped", "save"]


class TakeFailed(RuntimeError):
    """A take did not complete, and the manifest lists nothing for it.

    `stage` says where it failed: `drive` (the drive is not shaped for the device,
    the block size is not positive, a capture length is given and is not positive,
    or the drive does not fit the 24-bit grid; nothing was opened), `refused` (the
    pre-check refused it; nothing played), `guard` (the level guard does not admit
    the drive or the setup; nothing played), `setup` (the inputs could not be opened
    as asked), `capture` (the device failed while capturing), `interrupted` (an input
    reported an interrupted capture), `stopped` (the level guard stopped playback;
    `fault` holds the `LevelFault`, with the reading and the violated bound) or `save`
    (the take writer failed, or the take ID is already listed). The cause is
    chained."""

    def __init__(self, stage: Stage, message: str, *, fault: LevelFault | None = None):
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
    block_frames: int = 4800,
    capture_frames: int | None = None,
    guard: LevelGuard | None = None,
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
    and `portion` go to the manifest as `write_take` takes them.

    A take ID already listed, a portion not spelled as the manifest spells it, a
    drive that is not (frames, channels) with at least one frame and exactly the
    device's output channels (no more than `SPEAKERS`), a block size that is not
    positive, a `capture_frames` given and below 1, or a drive off the 24-bit grid
    is refused before anything opens; the drive, block size and capture length are
    refused as `TakeFailed('drive', ...)`. Every other failure raises `TakeFailed`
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
    """
    portion = Portion(portion)
    if take_listed(take_id, manifest=manifest):
        raise TakeFailed("save", f"{manifest} already lists take {take_id!r}")
    device = session.device
    _check_drive_shape(drive, device.output_channels, block_frames, capture_frames, take_id)
    try:
        grid = quantize_drive(drive)
    except ValueError as error:
        raise TakeFailed("drive", f"take {take_id!r}: {error}") from error
    played = grid / DRIVE_FULL_SCALE
    if guard is not None:
        try:
            guard.admit(played, position)
        except GuardRefused as error:
            raise TakeFailed("guard", f"take {take_id!r}: nothing played: {error}") from error

    try:
        try:
            capture = play_and_capture(
                played,
                session=session,
                setup=setup,
                block_frames=block_frames,
                capture_frames=capture_frames,
                guard=guard,
            )
        except PlaybackRefused as error:
            raise TakeFailed(
                "refused", f"take {take_id!r}: nothing played, the drive was {error}"
            ) from error
        except GuardRefused as error:
            raise TakeFailed("guard", f"take {take_id!r}: nothing played: {error}") from error
        except LevelFault as fault:
            raise TakeFailed(
                "stopped", f"take {take_id!r}: playback stopped, {fault}", fault=fault
            ) from fault
        except CaptureSetupError as error:
            raise TakeFailed("setup", f"take {take_id!r}: {error}") from error
        except DeviceError as error:
            raise TakeFailed("capture", f"take {take_id!r}: capture failed: {error}") from error
        for recording in capture.recordings:
            if recording.status.interrupted:
                raise TakeFailed(
                    "interrupted",
                    f"take {take_id!r}: capture of the {recording.identity.role} input was "
                    f"interrupted: {recording.status.reason}",
                )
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
                    **(guard.manifest_entries() if guard is not None else {}),
                },
                inputs=_mic_inputs(capture),
                drive=_played_drive(grid, played, capture, session, frames),
                manifest=manifest,
                data_folder=data_folder,
            )
        except (TakeError, OSError) as error:
            raise TakeFailed("save", f"take {take_id!r} was not saved: {error}") from error
    finally:
        try:
            if session.playing:
                session.stop()
        finally:
            device.close_inputs()
    return take_id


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
) -> Drive:
    start = capture.playback
    frames_played = min(len(played), frames)
    return Drive(
        samples=grid,
        sample_rate=session.device.sample_rate,
        routing={SPEAKERS[channel]: channel for channel in range(played.shape[1])},
        playback={
            "clock": start.clock,
            "start_frame": start.frame,
            "end_frame": start.frame + frames_played,
            "frames": len(played),
            "frames_played": frames_played,
        },
        level=_checked_level(played, session),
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
