"""The wake step before each take: both speakers are woken and checked awake (P-25, D-29).

The Rokit mutes itself after 30 minutes without signal and takes one to two seconds
to wake (measurement.md § Hardware on hand), so a take that starts on a speaker in
standby loses its start. Before every take the measurement program therefore plays a
short, quiet wake signal on both speakers, waits for them to settle, and checks that
each one is awake before the take's own drive begins.

The four settings come from commissioning, in `rig/measured.toml` (`read_wake`;
`rig/policy-wake.md`, #185, proposes them):

- `wake.stimulus`: the wake signal's shape, one line of text. The one kind so far is
  a logarithmic sweep, `log-sweep start_hz=<Hz> stop_hz=<Hz> duration_s=<s>
  fade_s=<s>`, made by the stage 0 generator (`log_sweep`).
- `wake.level_dbfs_rms`: its fixed RMS level on each speaker, in dBFS.
- `wake.wait_s`: the time to settle after it, in seconds of silence.
- `wake.awake_threshold_db_spl`: the UMIK-1's level, in dB SPL, that each speaker's
  awake check must reach.

`wake_section` lays the step out as the drive that plays in front of the take, all
of it on both speaker channels of one continuous drive, so capture is running and
the level and capture guards are armed before its first sample:

1. `wake`: the wake signal on both speakers at once.
2. `settle`: `wake.wait_s` of silence.
3. `awake_left`: the wake signal on the left speaker alone, then `CHECK_GAP_S` of
   silence for the room to decay.
4. `awake_right`: the wake signal on the right speaker alone, then `CHECK_GAP_S` of
   silence.

The take's own drive (its analysis span) starts after it. The whole section passes
the pre-check (P-27) from the playback history before the take's drive is made, and
the take's drive is made from the history the section leaves (`WakeSection.verdict`),
so the pre-check's state carries through the wake, the wait and the take.

While it plays, `AwakeWatch` reads the UMIK-1 over each awake check (shifted by the
device latency): its RMS level in dB SPL, one reading per speaker. When both are in,
a speaker below `wake.awake_threshold_db_spl` raises `SpeakerAsleep`, naming it,
before the take's drive reaches the speakers: the gap after the right check is
longer than a block and the latency, and `record_take` refuses a take, before anything
opens, where it is not. Both readings go into the take's manifest entry
as the evidence that both speakers were awake when it began.

Nothing here plays or opens a device.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from speaker_correction.audio_device import CaptureBlock
from speaker_correction.fixed_level import SignalRefused
from speaker_correction.log_sweep import LogSweep, generate_log_sweep
from speaker_correction.precheck import SustainedLimits, Verdict, precheck
from speaker_correction.rig import MEASURED_PATH, MissingMeasurement, read_measured
from speaker_correction.sustained import SustainedState
from speaker_correction.takes import DRIVE_FULL_SCALE

STIMULUS_KEY = "wake.stimulus"
LEVEL_KEY = "wake.level_dbfs_rms"
WAIT_KEY = "wake.wait_s"
THRESHOLD_KEY = "wake.awake_threshold_db_spl"
KEYS = (STIMULUS_KEY, LEVEL_KEY, WAIT_KEY, THRESHOLD_KEY)
"""The four commissioned settings, in `rig/measured.toml`."""

STIMULUS_KIND = "log-sweep"
_STIMULUS_FIELDS = ("start_hz", "stop_hz", "duration_s", "fade_s")

CHECK_GAP_S = 0.5
"""Silence after each awake check: the room's decay of one speaker's check stays out
of the next reading, and the verdict is in before the take's drive plays."""

WAKE = "wake"
SETTLE = "settle"
AWAKE_LEFT = "awake_left"
AWAKE_RIGHT = "awake_right"
ANALYSIS = "analysis"
"""The names of the parts of a take with a wake step, as its drive's playback table
marks them (`<name>_start_frame`, `<name>_end_frame` on the playback clock).
`analysis` is the take's own drive, after the wake step."""

CHECKS = {"left": AWAKE_LEFT, "right": AWAKE_RIGHT}
"""Each speaker's awake check, by speaker."""

REFERENCE_PA = 20e-6


class WakeRefused(RuntimeError):
    """The wake step cannot be set up: a setting is missing or malformed, or the
    device cannot play it on both speakers. Nothing played."""


class SpeakerAsleep(RuntimeError):
    """A speaker's awake check read below the awake threshold: it did not wake.

    `asleep` names the speakers below it, `readings` gives each speaker's reading in
    dB SPL, `threshold_db_spl` the threshold; `role` is the input read and `frame` the
    capture frame at which the verdict was reached."""

    check = "below the awake threshold"

    def __init__(
        self,
        asleep: Sequence[str],
        *,
        readings: dict[str, float],
        threshold_db_spl: float,
        role: str,
        frame: int,
    ):
        self.asleep = tuple(asleep)
        self.readings = dict(readings)
        self.threshold_db_spl = threshold_db_spl
        self.role = role
        self.frame = frame
        which = " and ".join(f"the {speaker} speaker" for speaker in self.asleep)
        read = ", ".join(f"{speaker} {db:.2f} dB SPL" for speaker, db in self.readings.items())
        super().__init__(
            f"{which} did not wake: the {role} input read {read} against the awake "
            f"threshold {threshold_db_spl:.2f} dB SPL"
        )


@dataclass(frozen=True)
class WakeSettings:
    """The commissioned wake settings (`read_wake`)."""

    stimulus: str
    level_dbfs_rms: float
    wait_s: float
    awake_threshold_db_spl: float

    def __post_init__(self):
        wake_sweep(self.stimulus, self.level_dbfs_rms)
        for name, value in (
            ("level_dbfs_rms", self.level_dbfs_rms),
            ("wait_s", self.wait_s),
            ("awake_threshold_db_spl", self.awake_threshold_db_spl),
        ):
            if not _finite(value):
                raise WakeRefused(f"the wake's {name} must be a number, not {value!r}")
        if self.wait_s < 0:
            raise WakeRefused(f"the wake's wait_s cannot be negative, not {self.wait_s!r}")

    def manifest_entries(self) -> dict[str, str | float]:
        """The settings as a take's capture table records them."""
        return {
            "wake_stimulus": self.stimulus,
            "wake_level_dbfs_rms": float(self.level_dbfs_rms),
            "wake_wait_s": float(self.wait_s),
            "wake_awake_threshold_db_spl": float(self.awake_threshold_db_spl),
        }


def read_wake(measured: Path = MEASURED_PATH) -> WakeSettings:
    """The four wake settings from `measured`. Raises `WakeRefused`, naming every
    missing key, while any is missing, and for a malformed one: an unattended take
    does not play without its wake step."""
    values: dict[str, Any] = {}
    missing = []
    for key in KEYS:
        try:
            values[key] = read_measured(key, measured)
        except MissingMeasurement:
            missing.append(key)
    if missing:
        raise WakeRefused(
            f"{measured} has no {', '.join(missing)}: no unattended take plays until "
            "commissioning commits the wake settings (rig/policy-wake.md, ADR 0003)"
        )
    if not isinstance(values[STIMULUS_KEY], str):
        raise WakeRefused(f"{STIMULUS_KEY} in {measured} must be text")
    return WakeSettings(
        stimulus=values[STIMULUS_KEY],
        level_dbfs_rms=values[LEVEL_KEY],
        wait_s=values[WAIT_KEY],
        awake_threshold_db_spl=values[THRESHOLD_KEY],
    )


def wake_sweep(stimulus: str, level_dbfs_rms: float) -> LogSweep:
    """The wake signal `stimulus` names (`log-sweep start_hz=.. stop_hz=.. duration_s=..
    fade_s=..`) at `level_dbfs_rms`. Raises `WakeRefused` for any other text."""
    if not isinstance(stimulus, str):
        raise WakeRefused(f"the wake stimulus must be text, not {stimulus!r}")
    if not stimulus.split():
        raise WakeRefused("the wake stimulus is empty")
    kind, *fields = stimulus.split()
    if kind != STIMULUS_KIND:
        raise WakeRefused(
            f"the wake stimulus starts with {STIMULUS_KIND!r} (the one kind so far), not "
            f"{stimulus!r}"
        )
    values: dict[str, float] = {}
    for item in fields:
        name, sep, value = item.partition("=")
        if not sep or name in values or name not in _STIMULUS_FIELDS:
            raise WakeRefused(
                f"wake stimulus {stimulus!r}: {item!r} is not one of "
                f"{', '.join(_STIMULUS_FIELDS)} given once"
            )
        try:
            values[name] = float(value)
        except ValueError as error:
            raise WakeRefused(f"wake stimulus {stimulus!r}: {error}") from error
    if set(values) != set(_STIMULUS_FIELDS):
        missing = ", ".join(name for name in _STIMULUS_FIELDS if name not in values)
        raise WakeRefused(f"wake stimulus {stimulus!r} lacks {missing}")
    return LogSweep(level_dbfs=level_dbfs_rms, **values)


@dataclass(frozen=True, eq=False)
class WakeSection:
    """The wake step as the drive that plays in front of a take.

    `drive` is (frames, 2) floats on the 24-bit grid, read-only. `parts` gives each
    part's `(start, end)` frames in it: `wake`, `settle`, `awake_left`, `awake_right`
    (each check without the gap after it). `verdict` is the pre-check's verdict on
    the whole section; its `projected` history is the one the take's drive is made
    from."""

    settings: WakeSettings
    sample_rate: int
    drive: np.ndarray
    parts: dict[str, tuple[int, int]]
    verdict: Verdict

    @property
    def frames(self) -> int:
        return len(self.drive)

    @property
    def guard_parts(self) -> tuple[tuple[str, tuple[int, int]], ...]:
        """The parts the level guard holds to the `wake` entries, by speakers
        (rig/stop-rule.md § Expected ranges): the wake signal and the wait on
        `both`, the left check and the gap after it on `left`, the right check and
        its gap on `right`."""
        left = self.parts[AWAKE_LEFT][0]
        right = self.parts[AWAKE_RIGHT][0]
        return (("both", (0, left)), ("left", (left, right)), ("right", (right, self.frames)))


def wake_section(
    settings: WakeSettings,
    sample_rate: int,
    *,
    limits: SustainedLimits,
    history: Sequence[SustainedState],
) -> WakeSection:
    """The wake step's drive at `sample_rate`, checked by the pre-check from `history`.

    The wake signal is checked alone on both speakers as it is generated, then the
    whole section. Raises `SignalRefused` when the pre-check refuses either, and
    `WakeRefused` when `history` is not two speakers or the settings cannot make a
    wake signal at this rate."""
    history = tuple(history)
    if len(history) != 2:
        raise WakeRefused(
            f"the wake step plays on both speakers; the playback history has {len(history)}"
        )
    sweep = wake_sweep(settings.stimulus, settings.level_dbfs_rms)
    try:
        checked = generate_log_sweep(sweep, sample_rate, limits=limits, history=history)
    except ValueError as error:
        raise WakeRefused(f"the wake signal cannot be made: {error}") from error
    signal = np.asarray(checked.samples, dtype=np.float64).reshape(-1, 2)
    length = len(signal)
    wait = round(settings.wait_s * sample_rate)
    gap = round(CHECK_GAP_S * sample_rate)
    parts = {WAKE: (0, length), SETTLE: (length, length + wait)}
    left_start = length + wait
    parts[AWAKE_LEFT] = (left_start, left_start + length)
    right_start = left_start + length + gap
    parts[AWAKE_RIGHT] = (right_start, right_start + length)
    section = np.zeros((right_start + length + gap, 2))
    section[:length] = signal
    section[left_start : left_start + length, 0] = signal[:, 0]
    section[right_start : right_start + length, 1] = signal[:, 1]
    grid = np.rint(section * DRIVE_FULL_SCALE)
    if grid.min() < -DRIVE_FULL_SCALE or grid.max() > DRIVE_FULL_SCALE - 1:
        raise WakeRefused("the wake signal does not fit the 24-bit grid")
    drive = grid / DRIVE_FULL_SCALE
    drive.flags.writeable = False
    verdict = precheck(drive, sample_rate, limits, history)
    if not verdict.plays:
        raise SignalRefused(drive, settings.level_dbfs_rms, verdict)
    return WakeSection(
        settings=settings,
        sample_rate=int(sample_rate),
        drive=drive,
        parts=parts,
        verdict=verdict,
    )


@dataclass(eq=False)
class AwakeWatch:
    """The awake check over one take: `check` each block of the UMIK-1 in order.

    Each speaker's reading is the RMS level, in dB SPL, of the UMIK-1 over its awake
    check's frames moved on by `latency_frames` (capture frame 0 is playback frame
    0, as the level guard counts them). `k_pa_per_fs` is the calibration constant the
    level guard was armed with."""

    section: WakeSection
    k_pa_per_fs: float
    latency_frames: int
    role: str
    readings: dict[str, float] = field(default_factory=dict)
    frames: int = 0
    _samples: list[np.ndarray] = field(default_factory=list)

    @property
    def done(self) -> bool:
        return len(self.readings) == len(CHECKS)

    def check(self, block: CaptureBlock) -> None:
        """Take in one block. Once both readings are in, raise `SpeakerAsleep` for a
        speaker below the threshold."""
        if self.done:
            return
        samples = _fraction(block.samples)
        self._samples.append(samples)
        self.frames += samples.size
        for speaker, part in CHECKS.items():
            start, end = self.section.parts[part]
            start, end = start + self.latency_frames, end + self.latency_frames
            if speaker in self.readings or self.frames < end:
                continue
            captured = np.concatenate(self._samples)[start:end]
            pa = captured * self.k_pa_per_fs
            power = float(np.mean(pa**2)) if pa.size else 0.0
            self.readings[speaker] = (
                10 * math.log10(power / REFERENCE_PA**2) if power > 0 else -math.inf
            )
        if not self.done:
            return
        self._samples = []
        threshold = self.section.settings.awake_threshold_db_spl
        asleep = [speaker for speaker in CHECKS if self.readings[speaker] < threshold]
        if asleep:
            raise SpeakerAsleep(
                asleep,
                readings={speaker: self.readings[speaker] for speaker in CHECKS},
                threshold_db_spl=threshold,
                role=self.role,
                frame=self.frames - 1,
            )

    def manifest_entries(self) -> dict[str, float]:
        """Each speaker's reading, for the take's capture table."""
        return {f"wake_{speaker}_db_spl": self.readings[speaker] for speaker in CHECKS}


def _fraction(samples: np.ndarray) -> np.ndarray:
    samples = np.asarray(samples)
    if np.issubdtype(samples.dtype, np.integer):
        return samples.astype(np.float64).ravel() / 2**23
    return samples.astype(np.float64).ravel()


def _finite(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)
