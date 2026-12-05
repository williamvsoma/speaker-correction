"""The measurement program: plays a signal and captures the mic inputs.

The device always comes from the caller (`audio_device.AudioDevice`); nothing
here opens one. In the Linux check it is `FakeAudioDevice`. Checking the signal
before it plays (P-27) is the playback function's, a later issue: here the
samples go to the device as given.

Playback stops as soon as an input reports an interrupted capture, since a
missing recording is a reason to stop (P-35, D-29), and it stops whatever else ends
the take, an error included.
"""

from dataclasses import dataclass

import numpy as np

from speaker_correction.audio_device import AudioDevice, CaptureStatus, InputIdentity


@dataclass(frozen=True, eq=False)
class Recording:
    """One input's capture over a take: its native samples from `start_frame`
    on its own clock, and its last capture status."""

    identity: InputIdentity
    start_frame: int
    samples: np.ndarray
    status: CaptureStatus


@dataclass(frozen=True, eq=False)
class Capture:
    """What a take captured, one recording per input role."""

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
    device: AudioDevice,
    block_frames: int = 4800,
    capture_frames: int | None = None,
) -> Capture:
    """Play `signal`, (frames, channels), on `device` and capture every input.

    Each input is read in turn, `block_frames` at a time, until `capture_frames`
    (normally the signal's length) are captured or an input reports an
    interruption. Playback is then stopped.
    """
    if block_frames <= 0:
        raise ValueError(f"block_frames must be positive, not {block_frames}")
    total = len(signal) if capture_frames is None else capture_frames
    roles = [identity.role for identity in device.inputs]
    identities = {identity.role: identity for identity in device.inputs}
    blocks: dict[str, list[np.ndarray]] = {role: [] for role in roles}
    starts: dict[str, int | None] = dict.fromkeys(roles)
    statuses = dict.fromkeys(roles, CaptureStatus())

    device.play(signal)
    try:
        done = 0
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
        device.stop()

    return Capture(
        tuple(
            Recording(
                identity=identities[role],
                start_frame=starts[role] or 0,
                samples=np.concatenate(blocks[role]) if blocks[role] else np.zeros(0),
                status=statuses[role],
            )
            for role in roles
        )
    )
