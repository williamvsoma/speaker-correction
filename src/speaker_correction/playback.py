"""The playback function: only signals that pass the pre-check reach the device (P-27).

`play_checked` checks the final speaker channels, exactly as they are to go to the
device, with the pre-check (`precheck.precheck`: on each speaker's channel alone,
the sample peak and the true peak against full scale and the four sustained
averages against their limits). A signal that passes goes to the device as it was
checked: one read-only copy is taken, checked and handed over, so nothing can
change between the check and the device. A signal that fails is never handed to
the device, not even in part: `PlaybackRefused` carries the verdict, with each
failed limit, its channel and its excess in dB (level-limits.md, The check).

The limits are chosen as the pre-check chooses them, by `load_sustained_limits`:
the agreed starting values (P-28) until William commits the four measured on his
music to `rig/measured.toml` (Q-24, ADR 0003), then those.

The averages carry on from one sound to the next and fall during silence, as a coil
cools. `PlaybackSession` keeps the playback history of a session of playback on one
device and adds to it only what actually played:

- before each sound, the silence since the last one stopped, by the session's clock
  (`advance_silence`), so a rest counts and nothing else does;
- a sound that played, when it is stopped: the frames that played (`played`). The
  caller says how many it knows went out (the measurement program counts the frames
  it captured); the time on the clock since playback started counts too, and the
  larger of the two is taken, up to the whole sound, so an interrupted sound adds
  at least the part that played;
- a refused sound adds nothing.

Nothing here opens a device: it comes from the caller (`audio_device`), the fake in
the check and the sandboxes.
"""

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from os import PathLike

import numpy

from speaker_correction.audio_device import AudioDevice, PlaybackStart
from speaker_correction.precheck import (
    PlaybackHistory,
    SustainedLimits,
    Verdict,
    advance_silence,
    cold_state,
    load_sustained_limits,
    played,
    precheck,
)
from speaker_correction.sustained import SustainedState


class PlaybackRefused(RuntimeError):
    """A signal failed the pre-check and was not played: no frame of it reached the
    device. `verdict` holds every failed limit, with its channel and excess."""

    def __init__(self, verdict: Verdict):
        super().__init__(str(verdict))
        self.verdict = verdict

    @property
    def failures(self):
        return self.verdict.failures


@dataclass(frozen=True, eq=False)
class CheckedPlay:
    """A signal that passed the pre-check and was handed to the device.

    `samples` is what the device was given, read-only. `start` is where its first
    frame went out. `history` is the playback history it was checked from, and
    `verdict` the pre-check's verdict on it."""

    samples: numpy.ndarray
    start: PlaybackStart
    history: PlaybackHistory
    verdict: Verdict

    @property
    def frames(self) -> int:
        return self.samples.shape[0]

    def history_after(self, frames: int) -> PlaybackHistory:
        """The playback history after the first `frames` of the signal played (all
        of it at most): the projection the check made if it all played."""
        frames = min(max(frames, 0), self.frames)
        if frames == self.frames and self.verdict.projected is not None:
            return self.verdict.projected
        rate = self.history[0].sample_rate
        return played(self.history, self.samples[:frames], rate)


def play_checked(
    samples: numpy.ndarray,
    *,
    device: AudioDevice,
    history: Sequence[SustainedState] | None = None,
    limits: SustainedLimits | None = None,
) -> CheckedPlay:
    """Check `samples`, (frames, channels) floats with full scale at 1.0, one channel
    per speaker of `device`, with the pre-check from `history` (cold when omitted),
    and play them only if they pass.

    `limits` default to `load_sustained_limits()`. A signal that fails raises
    `PlaybackRefused` and the device gets nothing. A signal that passes goes to the
    device as checked. A signal that is not floating point, or not one channel per
    output of the device, is a ValueError and nothing plays. The caller stops the
    device and carries the history forward (`CheckedPlay.history_after`), or leaves
    both to a `PlaybackSession`.
    """
    checked = _final_channels(samples, device)
    rate = device.sample_rate
    if history is None:
        history = cold_state(rate, device.output_channels)
    history = tuple(history)
    if limits is None:
        limits = load_sustained_limits()
    verdict = precheck(checked, rate, limits, history)
    if not verdict.plays:
        raise PlaybackRefused(verdict)
    start = device.play(checked)
    return CheckedPlay(samples=checked, start=start, history=history, verdict=verdict)


def _final_channels(samples: numpy.ndarray, device: AudioDevice) -> numpy.ndarray:
    checked = numpy.array(samples, copy=True)
    if not numpy.issubdtype(checked.dtype, numpy.floating):
        raise ValueError(
            f"playback takes floating-point samples with full scale at 1.0, not {checked.dtype}"
        )
    if checked.ndim != 2 or checked.shape[1] != device.output_channels:
        raise ValueError(
            f"playback takes (frames, {device.output_channels}) samples, one channel per "
            f"speaker of the device, not shape {checked.shape}"
        )
    checked.flags.writeable = False
    return checked


@dataclass(eq=False)
class PlaybackSession:
    """Playback on `device` through `play_checked`, keeping the playback history.

    `limits` default to `load_sustained_limits()`, read once when the session
    starts. `history` starts cold. `clock` gives seconds (`time.monotonic`): it
    measures the silence between sounds and how long a sound played before it was
    stopped. One sound plays at a time; `stop` ends it.
    """

    device: AudioDevice
    limits: SustainedLimits | None = None
    history: PlaybackHistory | None = None
    clock: Callable[[], float] = time.monotonic
    measured: str | PathLike[str] | None = None
    _playing: CheckedPlay | None = field(default=None, init=False, repr=False)
    _started_at: float = field(default=0.0, init=False, repr=False)
    _quiet_since: float | None = field(default=None, init=False, repr=False)

    def __post_init__(self):
        if self.limits is None:
            self.limits = load_sustained_limits(self.measured)
        if self.history is None:
            self.history = cold_state(self.device.sample_rate, self.device.output_channels)
        self.history = tuple(self.history)
        self._quiet_since = self.clock()

    @property
    def playing(self) -> bool:
        return self._playing is not None

    def play_checked(self, samples: numpy.ndarray) -> PlaybackStart:
        """Let the history fall over the silence since the last sound, then check
        `samples` from it and play them if they pass (`play_checked`). A refused
        signal raises `PlaybackRefused`, adds nothing to the history and plays
        nothing."""
        if self._playing is not None:
            raise RuntimeError("a sound is playing; stop it before playing the next")
        now = self.clock()
        if self._quiet_since is not None:
            self.history = advance_silence(self.history, max(0.0, now - self._quiet_since))
        self._quiet_since = now
        play = play_checked(samples, device=self.device, history=self.history, limits=self.limits)
        self._playing = play
        self._started_at = self.clock()
        return play.start

    def stop(self, frames_played: int | None = None) -> None:
        """Stop the device, and add to the history what played of the sound that was
        playing: at least `frames_played` and at least the frames the clock says
        went out since it started, at most the whole sound."""
        play, self._playing = self._playing, None
        try:
            self.device.stop()
        finally:
            now = self.clock()
            if play is not None:
                elapsed = max(0.0, now - self._started_at)
                frames = math.ceil(elapsed * self.device.sample_rate)
                if frames_played is not None:
                    frames = max(frames, frames_played)
                self.history = play.history_after(frames)
            self._quiet_since = now
