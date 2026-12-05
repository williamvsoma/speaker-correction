"""Missing or clipped capture during a take (D-29, P-35).

The stop rule stops a take "also on a missing or clipped recording". What counts
as either is in rig/stop-rule.md § Missing and clipped capture; the numbers here
are that file's, while it is Claude's pending proposal (`STOP_RULE`). Checking
for these faults only ever stops a take, so it runs on every take, approved
policy or not: no take plays longer, or louder, for it.

A recording is **missing** when an input:

- reports an interrupted capture (`interrupted`);
- delivers a block whose start frame is not where its previous block ended,
  so frames were lost (`frames lost`);
- delivers no block for `overdue_s` past the moment the block was due on the
  computer's clock (`overdue`). A block is due when its last frame has been
  captured: playback's start plus the input's frames read since then, at
  48 kHz. The read is given the time left until then as its timeout, and a
  block that comes later than that anyway is overdue too;
- holds one sample value for `frozen_frames` frames or more (`frozen`). A mic's
  own noise never does; a disconnected or frozen converter does. The loopback
  is no mic and may hold a silent drive's zero, so it is not checked for this.

A recording is **clipped** when any sample of an input reaches its largest or
smallest code (`rails`): -2**23 or 2**23 - 1 for 24-bit samples (int32), the
type's limits for other integers, -1.0 or 1.0 for floating point. One sample is
enough. A sample one code short of a rail is not clipped, however quiet or loud
the rest.

`CaptureGuard` checks each block of each input as it arrives. The measurement
program (`measurement.play_and_capture`) stops playback on the first fault,
before it reads another block, which keeps silence within the reaction budget
(`reaction_s`, from the first frame showing the fault to silence at the
speakers), and keeps the fault (`CaptureFault`): the input, the cause, the frame
on the input's clock and the time on the computer's clock it was detected.
"""

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from speaker_correction.audio_device import (
    LOOPBACK,
    SAMPLE_RATE,
    CaptureBlock,
    InputIdentity,
)

MISSING = "missing"
CLIPPED = "clipped"

Kind = Literal["missing", "clipped"]
Cause = Literal["interrupted", "frames lost", "overdue", "frozen", "clipped"]


@dataclass(frozen=True)
class StopRule:
    """The stop rule's limits for missing and clipped capture, and its reaction
    budget, from rig/stop-rule.md. `block_frames` is the capture block the
    budget is made for (50 ms)."""

    overdue_s: float = 0.1
    frozen_frames: int = 480
    reaction_s: float = 0.25
    block_frames: int = field(default=2400, compare=False)

    def __post_init__(self):
        if not self.overdue_s > 0:
            raise ValueError(f"overdue_s must be above 0, not {self.overdue_s}")
        if self.frozen_frames < 2:
            raise ValueError(f"frozen_frames must be at least 2, not {self.frozen_frames}")
        if not self.reaction_s > 0:
            raise ValueError(f"reaction_s must be above 0, not {self.reaction_s}")
        if self.block_frames < 1:
            raise ValueError(f"block_frames must be positive, not {self.block_frames}")


STOP_RULE = StopRule()
"""The proposal in rig/stop-rule.md (pending William's approval): 0.1 s overdue,
10 ms (480 frames) of one value, 0.25 s from a detectable fault to silence,
50 ms blocks."""


@dataclass(frozen=True)
class CaptureFault:
    """A missing or clipped recording: on which input, of which `kind`, for which
    `cause`, from which `frame` on the input's own clock, detected at
    `detected_at` on the computer's clock. `detail` says what was seen."""

    identity: InputIdentity
    kind: Kind
    cause: Cause
    frame: int
    detected_at: float
    detail: str

    def __str__(self) -> str:
        identity = self.identity
        return (
            f"{self.kind} capture on the {identity.role} input ({identity.mic!r} on input "
            f"{identity.channel} of {identity.device!r}): {self.cause} at frame "
            f"{self.frame}: {self.detail}"
        )


def rails(samples: np.ndarray) -> tuple[float, float]:
    """The smallest and largest codes the samples' type can hold: 24 bits in int32
    (the native mic samples, P-11), the type's own limits for other integers,
    and -1.0 and 1.0 for floating point."""
    dtype = np.asarray(samples).dtype
    if dtype == np.int32:
        return (-(2**23), 2**23 - 1)
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        return (int(info.min), int(info.max))
    if np.issubdtype(dtype, np.floating):
        return (-1.0, 1.0)
    raise TypeError(f"capture samples are integers or floating point, not {dtype}")


@dataclass
class _InputState:
    next_frame: int | None = None
    frames: int = 0
    value: object = None
    run: int = 0


class CaptureGuard:
    """Checks every block of a take's inputs for missing or clipped capture.

    `start(roles)` begins a take, at the moment playback starts on `clock` (the
    playback session's). `timeout(role, frames)` is how long a read of the next
    block of `frames` may wait before the block is overdue. `check(block)` checks
    a block that has just arrived and gives back the first fault it shows, or
    `None`; `overdue(identity, frames)` is the fault for a read that timed out.
    """

    def __init__(
        self,
        *,
        clock: Callable[[], float],
        rule: StopRule = STOP_RULE,
        sample_rate: int = SAMPLE_RATE,
    ):
        self.clock = clock
        self.rule = rule
        self.sample_rate = sample_rate
        self._started_at = 0.0
        self._inputs: dict[str, _InputState] = {}

    def start(self, roles: Iterable[str]) -> None:
        self._started_at = self.clock()
        self._inputs = {role: _InputState() for role in roles}

    def deadline(self, role: str, frames: int) -> float:
        """When the next block of `frames` from `role` is overdue on the clock."""
        due = self._started_at + (self._inputs[role].frames + frames) / self.sample_rate
        return due + self.rule.overdue_s

    def timeout(self, role: str, frames: int) -> float:
        return max(0.0, self.deadline(role, frames) - self.clock())

    def overdue(self, identity: InputIdentity, frames: int) -> CaptureFault:
        state = self._inputs[identity.role]
        late = self.clock() - (self.deadline(identity.role, frames) - self.rule.overdue_s)
        return CaptureFault(
            identity=identity,
            kind=MISSING,
            cause="overdue",
            frame=state.next_frame if state.next_frame is not None else 0,
            detected_at=self.clock(),
            detail=f"no block of {frames} frames {late:.3f} s after it was due "
            f"(the limit is {self.rule.overdue_s} s)",
        )

    def check(self, block: CaptureBlock, frames: int | None = None) -> CaptureFault | None:
        """The earliest fault `block` shows, or `None`. `frames` is how many were
        asked for (the block's own length by default), for its deadline."""
        identity = block.identity
        state = self._inputs[identity.role]
        samples = np.asarray(block.samples)
        asked = len(samples) if frames is None else frames
        arrived = self.clock()
        deadline = self.deadline(identity.role, asked)
        faults: list[tuple[int, int, Cause, Kind, str]] = []

        if state.next_frame is not None and block.start_frame != state.next_frame:
            lost = block.start_frame - state.next_frame
            faults.append(
                (
                    block.start_frame,
                    0,
                    "frames lost",
                    MISSING,
                    f"the block starts {lost} frames from where the last one ended "
                    f"(frame {state.next_frame})",
                )
            )
        clipped = _first_clipped(samples)
        if clipped is not None:
            faults.append(
                (
                    block.start_frame + clipped,
                    1,
                    "clipped",
                    CLIPPED,
                    f"sample {samples[clipped]} is on a rail {rails(samples)}",
                )
            )
        if identity.role != LOOPBACK:
            frozen = _frozen(samples, state, self.rule.frozen_frames)
            if frozen is not None:
                faults.append(
                    (
                        block.start_frame + frozen,
                        2,
                        "frozen",
                        MISSING,
                        f"one value, {samples[frozen]}, held for {self.rule.frozen_frames} frames",
                    )
                )
        if block.status.interrupted:
            faults.append(
                (
                    block.start_frame + len(samples),
                    3,
                    "interrupted",
                    MISSING,
                    f"the device reports: {block.status.reason or 'capture was interrupted'}",
                )
            )
        if arrived > deadline + 1e-9:
            late = arrived - (deadline - self.rule.overdue_s)
            faults.append(
                (
                    block.start_frame,
                    4,
                    "overdue",
                    MISSING,
                    f"the block came {late:.3f} s after it was due "
                    f"(the limit is {self.rule.overdue_s} s)",
                )
            )

        state.next_frame = block.start_frame + len(samples)
        state.frames += len(samples)
        if not faults:
            return None
        frame, _, cause, kind, detail = min(faults)
        return CaptureFault(
            identity=identity,
            kind=kind,
            cause=cause,
            frame=frame,
            detected_at=arrived,
            detail=detail,
        )


def _first_clipped(samples: np.ndarray) -> int | None:
    if not len(samples):
        return None
    low, high = rails(samples)
    hits = np.flatnonzero((samples <= low) | (samples >= high))
    return int(hits[0]) if len(hits) else None


def _frozen(samples: np.ndarray, state: _InputState, limit: int) -> int | None:
    """The index in `samples` at which one value has been held for `limit`
    frames, counting the run carried over from earlier blocks, or `None`.
    Updates the carried run."""
    if not len(samples):
        return None
    starts = np.concatenate([[0], np.flatnonzero(np.diff(samples) != 0) + 1])
    ends = np.concatenate([starts[1:], [len(samples)]])
    begins = starts.astype(np.int64)
    if state.run and samples[0] == state.value:
        begins[0] -= state.run
    lengths = ends - begins
    found = np.flatnonzero(lengths >= limit)
    state.value = samples[-1]
    state.run = int(lengths[-1])
    if not len(found):
        return None
    return int(begins[found[0]] + limit - 1)
