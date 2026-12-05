"""The measurement program's audio device interface, and an in-memory fake.

The measurement program reaches the audio device only through `AudioDevice`, and
every function that plays or records takes the device from its caller. The
macOS adapter (Core Audio, exclusive access to the interface) is a later issue
and runs only on the MacBook. The Linux check and Sandcastle's sandboxes have no
audio device and use `FakeAudioDevice`, which plays nothing and records nothing:
it keeps what it is sent and gives back what its inputs were scripted with
(ADR 0001, ADR 0003).

An `AudioDevice` has three calls:

- `play(samples)` starts playing the speaker channels, (frames, channels) floats.
  The device gets the samples as they are: checking them before they play is the
  caller's (P-27).
- `stop()` stops playback. It is harmless when nothing plays.
- `read_block(role, frames)` captures the next block of one input. Each input is
  named by its role in the take (`measurement` for the UMIK-1, `timing` for the
  condenser, D-19) and runs on its own clock, so each block says where on that
  clock it starts. Samples are the input's native ones: integers from the mic,
  untouched, for the later alignment step (P-11, P-34). The block's capture
  status says whether capture was interrupted, and why. An interrupted block
  holds the frames captured before the interruption; the input gives nothing
  after it.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np

SAMPLE_RATE = 48000
"""Every take is captured and played at 48 kHz (D-23)."""


class DeviceError(RuntimeError):
    """The device cannot do what it was asked."""


@dataclass(frozen=True)
class InputIdentity:
    """Which input a block comes from.

    `role` is the input's role in the take, unique on a device. `device` is the
    audio device that delivers it (the UMIK-1 is its own USB device; the
    condenser comes through the AudioBox iTwo) and `channel` its channel there.
    `mic` names the mic. `clock` names the clock its samples are counted on:
    inputs on different clocks drift apart (P-11).
    """

    role: str
    device: str
    channel: int
    mic: str
    clock: str


@dataclass(frozen=True)
class CaptureStatus:
    """Whether capture of a block was interrupted, and the device's reason."""

    interrupted: bool = False
    reason: str = ""


@dataclass(frozen=True, eq=False)
class CaptureBlock:
    """One block of one input: its native samples, starting at `start_frame` on
    the input's own clock, and the capture status."""

    identity: InputIdentity
    start_frame: int
    samples: np.ndarray
    status: CaptureStatus


@runtime_checkable
class AudioDevice(Protocol):
    """What the measurement program needs from an audio device."""

    @property
    def sample_rate(self) -> int: ...

    @property
    def output_channels(self) -> int: ...

    @property
    def inputs(self) -> tuple[InputIdentity, ...]: ...

    def play(self, samples: np.ndarray) -> None: ...

    def stop(self) -> None: ...

    def read_block(self, role: str, frames: int) -> CaptureBlock: ...


@dataclass(frozen=True, eq=False)
class ScriptedInput:
    """What one input of the fake gives back: these native samples, then an
    interruption at frame `interrupt_at` with `reason`, if one is given."""

    identity: InputIdentity
    samples: np.ndarray
    interrupt_at: int | None = None
    reason: str = "capture was interrupted"


@dataclass(frozen=True)
class Played:
    """The fake was sent a signal to play."""

    frames: int
    channels: int


@dataclass(frozen=True)
class Captured:
    """The fake gave back a block."""

    role: str
    frames: int
    status: CaptureStatus


@dataclass(frozen=True)
class Stopped:
    """Playback was stopped; `was_playing` says whether anything was playing."""

    was_playing: bool


class FakeAudioDevice:
    """An in-memory `AudioDevice` for tests and the Linux check.

    It keeps a copy of each signal it is sent in `played`, and logs every call in
    order in `log` (`Played`, `Captured`, `Stopped`), so a test sees when playback
    was stopped relative to the blocks captured. Its inputs give back their
    scripted samples whatever was played, each on its own clock. Reading past a
    script that has no interruption left raises `DeviceError`: a test scripts as
    much as it reads.
    """

    def __init__(
        self,
        inputs: Iterable[ScriptedInput],
        *,
        output_channels: int,
        sample_rate: int = SAMPLE_RATE,
    ):
        self._scripts: dict[str, ScriptedInput] = {}
        for item in inputs:
            role = item.identity.role
            if role in self._scripts:
                raise DeviceError(f"the fake has two inputs with role {role!r}")
            if np.ndim(item.samples) != 1:
                raise DeviceError(f"scripted input {role!r} must be one channel")
            if item.interrupt_at is not None and not 0 <= item.interrupt_at <= len(item.samples):
                raise DeviceError(f"scripted input {role!r} is interrupted outside its samples")
            self._scripts[role] = item
        self._positions = dict.fromkeys(self._scripts, 0)
        self._output_channels = output_channels
        self._sample_rate = sample_rate
        self._playing = False
        self._played: list[np.ndarray] = []
        self.log: list[Played | Captured | Stopped] = []

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    @property
    def output_channels(self) -> int:
        return self._output_channels

    @property
    def inputs(self) -> tuple[InputIdentity, ...]:
        return tuple(item.identity for item in self._scripts.values())

    @property
    def played(self) -> tuple[np.ndarray, ...]:
        """Each signal the fake was sent, as it was sent."""
        return tuple(self._played)

    @property
    def playing(self) -> bool:
        return self._playing

    def script(self, role: str) -> ScriptedInput:
        """The script of the input with this role."""
        return self._scripts[self._known(role)]

    def play(self, samples: np.ndarray) -> None:
        samples = np.asarray(samples)
        if samples.ndim != 2:
            raise DeviceError(f"play takes (frames, channels) samples, not shape {samples.shape}")
        if samples.shape[1] != self._output_channels:
            raise DeviceError(
                f"the device plays {self._output_channels} channels, not {samples.shape[1]}"
            )
        if self._playing:
            raise DeviceError("the device is already playing; stop it first")
        self._played.append(samples.copy())
        self._playing = True
        self.log.append(Played(frames=samples.shape[0], channels=samples.shape[1]))

    def stop(self) -> None:
        self.log.append(Stopped(was_playing=self._playing))
        self._playing = False

    def read_block(self, role: str, frames: int) -> CaptureBlock:
        script = self._scripts[self._known(role)]
        if frames < 0:
            raise DeviceError(f"cannot read {frames} frames")
        start = self._positions[role]
        end = start + frames
        status = CaptureStatus()
        if script.interrupt_at is not None and end > script.interrupt_at:
            end = max(start, script.interrupt_at)
            status = CaptureStatus(interrupted=True, reason=script.reason)
        elif end > len(script.samples):
            raise DeviceError(
                f"input {role!r} has no more scripted samples: {len(script.samples)} "
                f"scripted, {end} asked for"
            )
        self._positions[role] = end
        self.log.append(Captured(role=role, frames=end - start, status=status))
        return CaptureBlock(
            identity=script.identity,
            start_frame=start,
            samples=script.samples[start:end].copy(),
            status=status,
        )

    def _known(self, role: str) -> str:
        if role not in self._scripts:
            raise DeviceError(f"the device has no input with role {role!r}")
        return role
