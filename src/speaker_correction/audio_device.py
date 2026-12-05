"""The measurement program's audio device interface, and an in-memory fake.

The measurement program reaches the audio device only through `AudioDevice`, and
every function that plays or records takes the device from its caller. The
macOS adapter (Core Audio, exclusive access to the interface) is a later issue
and runs only on the MacBook. The Linux check and Sandcastle's sandboxes have no
audio device and use `FakeAudioDevice`, which plays nothing and records nothing:
it keeps what it is sent and gives back what its inputs were scripted with
(ADR 0001, ADR 0003).

An `AudioDevice` has five calls:

- `open_inputs(requests, sample_rate=, drift_correction=, software_monitoring=)`
  opens the requested inputs for the next take, each under its role, and sets
  them as asked. It gives back each input's settings as read back from the
  device, `None` where the device cannot confirm one: checking them is the
  caller's (`measurement.open_capture`). A request for an input the device does
  not have raises `DeviceError`.
- `play(samples)` starts playing the speaker channels, (frames, channels) floats,
  and says on which clock, and at which frame of it, the first frame went out.
  The device gets the samples as they are: the measurement program reaches it
  only through `playback.play_checked`, which checks them first (P-27).
- `stop()` stops playback. It is harmless when nothing plays.
- `read_block(role, frames, timeout=None)` captures the next block of one opened
  input. Each input is named by its role in the take (`ROLES`: `measurement` for
  the UMIK-1 and `timing` for the condenser in the two-mic setup, D-19) and runs
  on its own clock, so each block says where on that clock it starts. Samples are
  the input's native ones: integers from the mic, untouched, for the later
  alignment step (P-11, P-34). The block's capture status says whether capture
  was interrupted, and why. An interrupted block holds the frames captured before
  the interruption; the input gives nothing after it. With a `timeout` in
  seconds, the device waits no longer than that for the block and raises
  `CaptureTimeout` when it has not come, so an input that stops delivering
  without saying so cannot hold a take up (rig/stop-rule.md, missing capture).
- `close_inputs()` releases the opened inputs' streams. It is harmless when none
  is open. The measurement program calls it when a take ends, whether the take
  completed or failed.
"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Literal, Protocol, runtime_checkable

import numpy as np

SAMPLE_RATE = 48000
"""Every take is captured and played at 48 kHz (D-23)."""

UMIK_1 = "UMIK-1"
"""The UMIK-1: its own USB device, counting samples on its own clock (D-19)."""

AUDIOBOX = "AudioBox iTwo"
"""The interface. It plays the speakers, and its inputs count samples on the
playback clock (D-19)."""

MEASUREMENT = "measurement"
TIMING = "timing"
LEVEL_GUARD = "level_guard"
LOOPBACK = "loopback"
ROLES = (MEASUREMENT, TIMING, LEVEL_GUARD, LOOPBACK)
"""An input's role in a take. The measurement mic records the room. The timing mic
records on the playback clock, for the later alignment (D-19, P-34). The level
guard is a mic that watches the level while the take plays (D-24, D-29). The
loopback is the interface's output wired back to one of its inputs."""


class DeviceError(RuntimeError):
    """The device cannot do what it was asked."""


class CaptureTimeout(DeviceError):
    """An input delivered no block within the time `read_block` was given."""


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
class InputRequest:
    """An input asked for under `role`: channel `channel` of `device`, with `mic`
    plugged into it."""

    role: str
    device: str
    channel: int
    mic: str


@dataclass(frozen=True)
class InputSettings:
    """What an opened input runs with, as read back from the device. `None` means
    the device could not confirm that setting."""

    identity: InputIdentity
    sample_rate: int | None
    drift_correction: bool | None
    software_monitoring: bool | None


@dataclass(frozen=True)
class PlaybackStart:
    """Playback's first frame went out at `frame` on `clock`. An input counting on
    the same clock can place its samples against it; one on another clock
    cannot, and is aligned later from the sweeps (P-11, P-34)."""

    clock: str
    frame: int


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

    def open_inputs(
        self,
        requests: Sequence[InputRequest],
        *,
        sample_rate: int,
        drift_correction: bool,
        software_monitoring: bool,
    ) -> tuple[InputSettings, ...]: ...

    def play(self, samples: np.ndarray) -> PlaybackStart: ...

    def stop(self) -> None: ...

    def read_block(self, role: str, frames: int, timeout: float | None = None) -> CaptureBlock: ...

    def close_inputs(self) -> None: ...


AS_REQUESTED: Literal["as requested"] = "as requested"
"""A fake input's setting that reads back as it was asked for."""

Scripted = bool | None | Literal["as requested"]


@dataclass(frozen=True, eq=False)
class ScriptedInput:
    """What one input of the fake gives back: these native samples, then an
    interruption at frame `interrupt_at` with `reason`, if one is given.

    Faults no status reports: from frame `stall_at` on, the input delivers
    nothing, and a read reaching past it waits out its timeout; from the first
    block starting at or after frame `gap_at`, the input's clock runs
    `gap_frames` ahead of its samples, as if those frames were lost; the block
    starting at frame `n` arrives `late[n]` seconds after it was due (on a fake
    with a clock).

    The input is found by its `identity`'s device and channel. Once opened it
    takes the requested role and mic, and keeps its device, channel and clock.
    It reads back `sample_rate` whatever was asked for, and `drift_correction`
    and `software_monitoring` as they were asked for unless scripted otherwise.
    `None` is a setting the device cannot confirm.
    """

    identity: InputIdentity
    samples: np.ndarray
    interrupt_at: int | None = None
    reason: str = "capture was interrupted"
    stall_at: int | None = None
    gap_at: int | None = None
    gap_frames: int = 0
    late: Mapping[int, float] = field(default_factory=dict)
    sample_rate: int | None = SAMPLE_RATE
    drift_correction: Scripted = AS_REQUESTED
    software_monitoring: Scripted = AS_REQUESTED


@dataclass(frozen=True)
class Opened:
    """The fake was asked to open these inputs, together, with these settings."""

    requests: tuple[InputRequest, ...]
    sample_rate: int
    drift_correction: bool
    software_monitoring: bool


@dataclass(frozen=True)
class Played:
    """The fake was sent a signal to play."""

    frames: int
    channels: int


@dataclass(frozen=True)
class Captured:
    """The fake gave back a block, at `at` on its clock (`None` without one)."""

    role: str
    frames: int
    status: CaptureStatus
    at: float | None = field(default=None, compare=False)


@dataclass(frozen=True)
class Stopped:
    """Playback was stopped; `was_playing` says whether anything was playing. `at`
    is the time on the fake's clock (`None` without one)."""

    was_playing: bool
    at: float | None = field(default=None, compare=False)


class FakeClock:
    """A computer clock for the fake, in seconds. It moves only when moved: by
    `advance`, or by a `FakeAudioDevice` waiting for its blocks."""

    def __init__(self, now: float = 0.0):
        self.now = float(now)

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        if seconds < 0:
            raise ValueError(f"a clock does not go back {-seconds} s")
        self.now += seconds


@dataclass(frozen=True)
class Closed:
    """The opened inputs were released; `roles` names those that were open."""

    roles: tuple[str, ...]


class FakeAudioDevice:
    """An in-memory `AudioDevice` for tests and the Linux check.

    It keeps a copy of each signal it is sent in `played`, and logs every call in
    order in `log` (`Opened`, `Played`, `Captured`, `Stopped`, `Closed`), so a test sees
    what was asked for, and when playback was stopped relative to the blocks
    captured. Its inputs give back their scripted samples whatever was played,
    each on its own clock, once opened. Playback goes out on `output_clock` at
    its frame `playback_frame`. Reading past a script that has no interruption
    left raises `DeviceError`: a test scripts as much as it reads.

    With a `clock` (a `FakeClock`, shared with the playback session), the fake
    keeps time as a device would: once playback starts, each block arrives when
    its last frame has been captured, `frames / sample_rate` after the start for
    the frames read since then (later by the script's `late`), and the clock is
    moved on to that moment. A read the script stalls moves it on by the timeout
    and raises `CaptureTimeout`. `Captured` and `Stopped` then carry the time.
    """

    def __init__(
        self,
        inputs: Iterable[ScriptedInput],
        *,
        output_channels: int,
        sample_rate: int = SAMPLE_RATE,
        output_clock: str = AUDIOBOX,
        playback_frame: int = 0,
        clock: FakeClock | None = None,
    ):
        self._scripts: dict[str, ScriptedInput] = {}
        for item in inputs:
            role = item.identity.role
            if role in self._scripts:
                raise DeviceError(f"the fake has two inputs with role {role!r}")
            if any(_place(other) == _place(item) for other in self._scripts.values()):
                raise DeviceError(f"the fake has two inputs at {_place(item)}")
            if np.ndim(item.samples) != 1:
                raise DeviceError(f"scripted input {role!r} must be one channel")
            if item.interrupt_at is not None and not 0 <= item.interrupt_at <= len(item.samples):
                raise DeviceError(f"scripted input {role!r} is interrupted outside its samples")
            self._scripts[role] = item
        self._positions = dict.fromkeys(self._scripts, 0)
        self._opened: dict[str, tuple[str, InputIdentity]] = {}
        self._output_channels = output_channels
        self._sample_rate = sample_rate
        self._output_clock = output_clock
        self._playback_frame = playback_frame
        self._playing = False
        self._played: list[np.ndarray] = []
        self._clock = clock
        self._started_at: float | None = None
        self._since_start: dict[str, int] = {}
        self.log: list[Opened | Played | Captured | Stopped | Closed] = []

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    @property
    def output_channels(self) -> int:
        return self._output_channels

    @property
    def inputs(self) -> tuple[InputIdentity, ...]:
        """Every input the device has, opened or not, under its scripted role."""
        return tuple(item.identity for item in self._scripts.values())

    @property
    def played(self) -> tuple[np.ndarray, ...]:
        """Each signal the fake was sent, as it was sent."""
        return tuple(self._played)

    @property
    def playing(self) -> bool:
        return self._playing

    @property
    def opened(self) -> tuple[str, ...]:
        """The roles of the inputs open now."""
        return tuple(self._opened)

    def script(self, role: str) -> ScriptedInput:
        """The script of the input opened under `role`, or else scripted with it."""
        if role in self._opened:
            return self._scripts[self._opened[role][0]]
        if role not in self._scripts:
            raise DeviceError(f"the device has no input with role {role!r}")
        return self._scripts[role]

    def open_inputs(
        self,
        requests: Sequence[InputRequest],
        *,
        sample_rate: int,
        drift_correction: bool,
        software_monitoring: bool,
    ) -> tuple[InputSettings, ...]:
        requests = tuple(requests)
        self.log.append(
            Opened(
                requests=requests,
                sample_rate=sample_rate,
                drift_correction=drift_correction,
                software_monitoring=software_monitoring,
            )
        )
        if self._playing:
            raise DeviceError("the device is playing; stop it before opening inputs")
        opened: dict[str, tuple[str, InputIdentity]] = {}
        settings = []
        for request in requests:
            key = next(
                (
                    key
                    for key, script in self._scripts.items()
                    if _place(script) == (request.device, request.channel)
                ),
                None,
            )
            if key is None:
                raise DeviceError(
                    f"the device has no input {request.channel} on {request.device!r} "
                    f"for the {request.role} role"
                )
            script = self._scripts[key]
            identity = replace(script.identity, role=request.role, mic=request.mic)
            opened[request.role] = (key, identity)
            settings.append(
                InputSettings(
                    identity=identity,
                    sample_rate=script.sample_rate,
                    drift_correction=_read_back(script.drift_correction, drift_correction),
                    software_monitoring=_read_back(script.software_monitoring, software_monitoring),
                )
            )
        self._opened = opened
        return tuple(settings)

    def play(self, samples: np.ndarray) -> PlaybackStart:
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
        self._started_at = self._now()
        self._since_start = dict.fromkeys(self._scripts, 0)
        self.log.append(Played(frames=samples.shape[0], channels=samples.shape[1]))
        return PlaybackStart(clock=self._output_clock, frame=self._playback_frame)

    def stop(self) -> None:
        self.log.append(Stopped(was_playing=self._playing, at=self._now()))
        self._playing = False

    def close_inputs(self) -> None:
        self.log.append(Closed(roles=tuple(self._opened)))
        self._opened = {}

    def read_block(self, role: str, frames: int, timeout: float | None = None) -> CaptureBlock:
        if role not in self._opened:
            raise DeviceError(f"the device has no opened input with role {role!r}")
        key, identity = self._opened[role]
        script = self._scripts[key]
        if frames < 0:
            raise DeviceError(f"cannot read {frames} frames")
        start = self._positions[key]
        end = start + frames
        status = CaptureStatus()
        interrupted = script.interrupt_at is not None and end > script.interrupt_at
        if interrupted:
            end = max(start, script.interrupt_at)
            status = CaptureStatus(interrupted=True, reason=script.reason)
        if script.stall_at is not None and end > script.stall_at:
            if timeout is None:
                raise DeviceError(
                    f"input {role!r} delivers nothing from frame {script.stall_at}, and "
                    "the read has no timeout"
                )
            if self._clock is not None:
                self._clock.advance(timeout)
            raise CaptureTimeout(f"input {role!r} delivered no block within {timeout:.3f} s")
        if not interrupted and end > len(script.samples):
            raise DeviceError(
                f"input {role!r} has no more scripted samples: {len(script.samples)} "
                f"scripted, {end} asked for"
            )
        self._wait_for(key, end - start, script.late.get(start, 0.0))
        self._positions[key] = end
        self.log.append(Captured(role=role, frames=end - start, status=status, at=self._now()))
        clock_start = start
        if script.gap_at is not None and start >= script.gap_at:
            clock_start += script.gap_frames
        return CaptureBlock(
            identity=identity,
            start_frame=clock_start,
            samples=script.samples[start:end].copy(),
            status=status,
        )

    def _now(self) -> float | None:
        return self._clock() if self._clock is not None else None

    def _wait_for(self, key: str, frames: int, late: float) -> None:
        """Move the clock on to when `frames` more frames of input `key` have been
        captured since playback started, and `late` seconds past that."""
        if self._clock is None or self._started_at is None or not self._playing:
            return
        self._since_start[key] += frames
        arrives = self._started_at + self._since_start[key] / self._sample_rate + late
        if arrives > self._clock():
            self._clock.advance(arrives - self._clock())


def _place(script: ScriptedInput) -> tuple[str, int]:
    return (script.identity.device, script.identity.channel)


def _read_back(scripted: Scripted, requested: bool) -> bool | None:
    return requested if scripted == AS_REQUESTED else scripted
