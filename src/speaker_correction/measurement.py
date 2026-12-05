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
"""

from dataclasses import dataclass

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
)
from speaker_correction.playback import PlaybackSession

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
    """What a take captured with `setup`, one recording per input role."""

    setup: CaptureSetup
    recordings: tuple[Recording, ...]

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
    """
    if block_frames <= 0:
        raise ValueError(f"block_frames must be positive, not {block_frames}")
    total = len(signal) if capture_frames is None else capture_frames
    device = session.device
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
    return Capture(setup=setup, recordings=tuple(recordings))
