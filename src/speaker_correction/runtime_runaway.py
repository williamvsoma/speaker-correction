"""The runaway metric of the output check, Python reference (P-22).

The output check's second branch (runtime.md, Guarding against an accidental
full-scale signal): when a speaker's corrected output is far louder than the
input for more than a moment, the corrector switches to the uncorrected signal
and resets the network's memory, as for a nonfinite block
(`runtime_output_check`). P-22 settles the rule. Its numbers, the ratio, the
duration and what happens on quiet input, are William's to approve (#360);
`results/runtime-output-check/policy.toml` holds them, read by
`read_runaway_policy`. This module is the metric those numbers parameterise,
the reference the Rust check (#361) is to match.

The metric, for each speaker and each drive frame n:

- out[n]: the running average (GLOSSARY.md, Running average) of the square of
  the speaker's corrected sample, the drive before the check acts on it, with
  the time constant `window_s`, from rest.
- in[n]: the input's level as the corrector holds it. The running average,
  with the same time constant, of the square of the newest input, the input
  frame that arrives with drive frame n (both channels' squares added: a
  speaker's drive takes both inputs, its direct path and the other's cross
  path, D-14), held at its largest over the last `hold` frames:
  in[n] = max(a[n - hold], ..., a[n]). `hold` is the lookahead plus the larger
  speaker alignment, in frames: a drive frame comes from input up to `hold`
  frames old and up to the newest. The linear filters ring before a sound
  reaches the uncorrected (bypass) samples, by up to the lookahead
  (GLOSSARY.md, Pre-ringing); the newest input already holds it then. After
  the sound, the hold keeps its level until the bypass has played it, so
  in[n] is never under the bypass's own running average.
- the ratio: out[n] / reference[n], reported as 10 log10 (dB of RMS level).
  The quiet-input rule sets the reference:
  - "floor": reference = max(in[n], floor), floor the power of an RMS level of
    `floor_dbfs`. On quiet input and in silence the output is judged against
    the floor, so a runaway in silence is caught once it is `ratio_db` above
    the floor.
  - "skip": reference = in[n], and a frame whose in[n] is under the floor is
    not judged (it ends a run). A runaway in silence is never caught.
- over: the ratio above `ratio_db`. Each speaker counts its consecutive frames
  over; when a count reaches `duration_s` (rounded to frames, at least one),
  the check fires at that frame.

When it fires, the whole block that holds the frame plays uncorrected on both
speakers and both residuals reset (as for a nonfinite block). The metric's
output averages and both counts go back to rest at that block's end too: the
samples after it come from a residual that starts again from rest. The input
average is not reset: it follows the input, which the switch does not touch.
`RunawayMeter` is the block-by-block form the Rust core runs; the frame at
which it first fires does not depend on how the stream is cut into blocks.
`runaway_firings` runs it over a whole signal.

Levels are relative to full scale 1.0: `floor_dbfs` is 20 log10 of an RMS
level (a full-scale sine is -3 dBFS). Nothing here plays.
"""

import math
import tomllib
from dataclasses import dataclass
from pathlib import Path

import numpy
import scipy.ndimage
import scipy.signal

from speaker_correction.simulation import SAMPLE_RATE

POLICY = Path(__file__).resolve().parents[2] / "results" / "runtime-output-check" / "policy.toml"
"""The committed policy file of this checkout."""

POLICY_FORMAT = "speaker-correction runaway policy"
POLICY_VERSION = 1
STATUSES = ("pending", "approved")
QUIET_RULES = ("floor", "skip")
SPEAKERS = 2


@dataclass(frozen=True)
class QuietInput:
    """What the check does on quiet input: `rule` "floor" judges against at
    least the power of `floor_dbfs`; "skip" does not judge frames whose input
    is under it."""

    rule: str
    floor_dbfs: float

    def __post_init__(self):
        if self.rule not in QUIET_RULES:
            raise ValueError(f"the quiet-input rule is one of {QUIET_RULES}, not {self.rule!r}")
        if not _number(self.floor_dbfs) or not self.floor_dbfs < 0:
            raise ValueError(
                f"the quiet-input floor is a finite level under 0 dBFS, not {self.floor_dbfs!r}"
            )

    @property
    def floor_power(self) -> float:
        return 10 ** (self.floor_dbfs / 10)


@dataclass(frozen=True)
class RunawayPolicy:
    """The metric's parameters: the ratio in dB of RMS level, the duration in
    seconds, the quiet-input rule and the level window's time constant."""

    ratio_db: float
    duration_s: float
    quiet: QuietInput
    window_s: float

    def __post_init__(self):
        if not _number(self.ratio_db) or not self.ratio_db > 0:
            raise ValueError(f"the ratio is a finite number of dB above 0, not {self.ratio_db!r}")
        if not _number(self.duration_s) or not self.duration_s >= 0:
            raise ValueError(
                f"the duration is a finite number of seconds from 0, not {self.duration_s!r}"
            )
        if not _number(self.window_s) or not self.window_s > 0:
            raise ValueError(
                f"the window is a finite number of seconds above 0, not {self.window_s!r}"
            )
        if not isinstance(self.quiet, QuietInput):
            raise ValueError("give the quiet-input rule as a QuietInput")

    @property
    def ratio_power(self) -> float:
        return 10 ** (self.ratio_db / 10)

    def duration_frames(self, sample_rate: int = SAMPLE_RATE) -> int:
        """The count of consecutive frames over the ratio that fires: the
        duration in frames, at least one."""
        return max(1, round(self.duration_s * sample_rate))

    def describe(self) -> dict:
        return {
            "ratio_db": self.ratio_db,
            "duration_s": self.duration_s,
            "window_s": self.window_s,
            "quiet_input": {"rule": self.quiet.rule, "floor_dbfs": self.quiet.floor_dbfs},
        }


def _number(value) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def _fraction(window_s: float, sample_rate: int) -> float:
    """The fraction of the way the running average moves at each sample, as
    `sustained.running_average`'s."""
    return -math.expm1(-1 / (window_s * sample_rate))


def _average(squares: numpy.ndarray, fraction: float, start: numpy.ndarray):
    """The running average of `squares` (rows, frames) from `start` (rows,),
    and its last value per row."""
    keep = 1 - fraction
    average, _ = scipy.signal.lfilter(
        [fraction], [1.0, -keep], squares, axis=-1, zi=(keep * start)[:, None]
    )
    return average, average[:, -1].copy() if squares.shape[-1] else start.copy()


def _checked_pair(corrected, newest) -> tuple[numpy.ndarray, numpy.ndarray]:
    corrected = numpy.asarray(corrected, dtype=numpy.float64)
    newest = numpy.asarray(newest, dtype=numpy.float64)
    if corrected.ndim != 2 or corrected.shape[0] != SPEAKERS:
        raise ValueError(f"the corrected block is (2, frames), not shape {corrected.shape}")
    if newest.shape != corrected.shape:
        raise ValueError(
            f"the input block must match the corrected one, {corrected.shape}, not {newest.shape}"
        )
    return corrected, newest


def _checked_hold(hold) -> int:
    if not (isinstance(hold, int) and not isinstance(hold, bool) and hold >= 0):
        raise ValueError(f"the hold is a whole number of frames from 0, not {hold!r}")
    return hold


def _held(history: numpy.ndarray, average: numpy.ndarray, hold: int) -> numpy.ndarray:
    """The largest of `average` over each frame's last `hold` + 1 frames, the
    `hold` frames of `history` before the first."""
    full = numpy.concatenate([history, average])
    width = hold + 1
    return scipy.ndimage.maximum_filter1d(full, size=width, origin=(width - 1) // 2)[hold:]


def _judged(out: numpy.ndarray, inp: numpy.ndarray, policy: RunawayPolicy):
    """The ratio in dB (speakers, frames) and whether each frame is over."""
    quiet = policy.quiet
    if quiet.rule == "floor":
        reference = numpy.maximum(inp, quiet.floor_power)
        judged = numpy.ones_like(inp, dtype=bool)
    else:
        reference = inp
        judged = inp >= quiet.floor_power
    with numpy.errstate(divide="ignore", invalid="ignore"):
        ratio_db = 10 * numpy.log10(out / reference[None, :])
    over = judged[None, :] & (out > policy.ratio_power * reference[None, :])
    if quiet.rule == "skip":
        ratio_db[:, ~judged] = numpy.nan
    return ratio_db, over


def runaway_ratio_db(
    corrected, newest, policy: RunawayPolicy, hold: int, sample_rate: int = SAMPLE_RATE
) -> numpy.ndarray:
    """Each speaker's ratio, in dB, at each frame (2, frames), from rest and
    with no reset: out[n] over the quiet-input rule's reference. `newest` is
    the input as it arrives (2, frames), frame n with drive frame n. Under the
    "skip" rule a frame whose input is under the floor is NaN (not judged)."""
    corrected, newest = _checked_pair(corrected, newest)
    hold = _checked_hold(hold)
    fraction = _fraction(policy.window_s, sample_rate)
    out, _ = _average(corrected**2, fraction, numpy.zeros(SPEAKERS))
    average, _ = _average((newest**2).sum(axis=0, keepdims=True), fraction, numpy.zeros(1))
    inp = _held(numpy.zeros(hold), average[0], hold)
    ratio_db, _ = _judged(out, inp, policy)
    return ratio_db


def _counts(over: numpy.ndarray, start: int) -> numpy.ndarray:
    """The run length of consecutive True frames of `over` at each frame,
    carrying a run of `start` frames from before."""
    frames = numpy.arange(over.size)
    last_false = numpy.maximum.accumulate(numpy.where(over, -1, frames))
    return numpy.where(last_false < 0, frames + 1 + start, frames - last_false)


@dataclass(frozen=True)
class Firing:
    """One firing of the check: the drive frame at which a speaker's count first
    reached the duration (`frame`), the block it lies in (start and end
    frames), each speaker's firing frame within that block (None for a speaker
    that did not reach it) and each speaker's ratio in dB at `frame`."""

    frame: int
    block_start: int
    block_end: int
    speakers: tuple[int | None, int | None]
    ratio_db: tuple[float, float]

    def describe(self) -> dict:
        return {
            "frame": self.frame,
            "block_start": self.block_start,
            "block_end": self.block_end,
            "speakers": list(self.speakers),
            "ratio_db": [round(r, 3) for r in self.ratio_db],
        }


class RunawayMeter:
    """The check's runaway branch block by block, from rest. `block` takes each
    block's corrected samples and the input that arrived with them (each
    (2, frames), input frame n with drive frame n) in stream order, and returns
    the `Firing` when a speaker's count reaches the duration in it, else None.
    `hold` is the lookahead plus the larger speaker alignment, in frames. After
    a firing, the output averages and both counts restart from rest at the
    block's end; the input average and its hold carry on."""

    def __init__(self, policy: RunawayPolicy, hold: int, sample_rate: int = SAMPLE_RATE):
        if not isinstance(policy, RunawayPolicy):
            raise ValueError("give the meter a RunawayPolicy")
        self.policy = policy
        self.hold = _checked_hold(hold)
        self.sample_rate = sample_rate
        self.fraction = _fraction(policy.window_s, sample_rate)
        self.duration = policy.duration_frames(sample_rate)
        self.position = 0
        self.output_power = numpy.zeros(SPEAKERS)
        self.input_power = numpy.zeros(1)
        self.history = numpy.zeros(self.hold)
        self.counts = [0, 0]

    def block(self, corrected, newest) -> Firing | None:
        corrected, newest = _checked_pair(corrected, newest)
        frames = corrected.shape[1]
        if frames == 0:
            return None
        start = self.position
        out, out_end = _average(corrected**2, self.fraction, self.output_power)
        average, in_end = _average(
            (newest**2).sum(axis=0, keepdims=True), self.fraction, self.input_power
        )
        inp = _held(self.history, average[0], self.hold)
        ratio_db, over = _judged(out, inp, self.policy)
        fired: list[int | None] = []
        counts = []
        for speaker in range(SPEAKERS):
            run = _counts(over[speaker], self.counts[speaker])
            reached = numpy.flatnonzero(run >= self.duration)
            fired.append(start + int(reached[0]) if reached.size else None)
            counts.append(int(run[-1]))
        self.position += frames
        self.input_power = in_end
        if self.hold:
            self.history = numpy.concatenate([self.history, average[0]])[-self.hold :]
        if all(frame is None for frame in fired):
            self.output_power = out_end
            self.counts = counts
            return None
        self.output_power = numpy.zeros(SPEAKERS)
        self.counts = [0, 0]
        frame = min(f for f in fired if f is not None)
        return Firing(
            frame=frame,
            block_start=start,
            block_end=start + frames,
            speakers=(fired[0], fired[1]),
            ratio_db=(float(ratio_db[0, frame - start]), float(ratio_db[1, frame - start])),
        )


def runaway_firings(
    corrected,
    newest,
    policy: RunawayPolicy,
    hold: int,
    block: int,
    sample_rate: int = SAMPLE_RATE,
    limit: int | None = None,
) -> list[Firing]:
    """Every firing of the runaway branch over a whole stream cut into blocks of
    `block` frames (the last may be shorter), at most `limit` of them."""
    if not (isinstance(block, int) and block >= 1):
        raise ValueError(f"a block is at least one frame, not {block!r}")
    corrected, newest = _checked_pair(corrected, newest)
    meter = RunawayMeter(policy, hold, sample_rate)
    firings = []
    for start in range(0, corrected.shape[1], block):
        firing = meter.block(corrected[:, start : start + block], newest[:, start : start + block])
        if firing is not None:
            firings.append(firing)
            if limit is not None and len(firings) >= limit:
                break
    return firings


def policy_from_table(table: dict) -> RunawayPolicy:
    """The policy in a parsed policy file's [metric] table."""
    quiet = table.get("quiet_input")
    if not isinstance(quiet, dict):
        raise ValueError("the policy's [metric.quiet_input] table is missing")
    try:
        return RunawayPolicy(
            ratio_db=table["ratio_db"],
            duration_s=table["duration_s"],
            window_s=table["window_s"],
            quiet=QuietInput(rule=quiet["rule"], floor_dbfs=quiet["floor_dbfs"]),
        )
    except KeyError as missing:
        raise ValueError(f"the policy's metric has no {missing.args[0]!r}") from None


@dataclass(frozen=True)
class PolicyFile:
    """A read policy file: its status, who approved it (None while pending)
    and the policy."""

    status: str
    approved_by: str | None
    policy: RunawayPolicy


def read_runaway_policy(path: Path = POLICY, *, require_approved: bool = True) -> PolicyFile:
    """Read a runaway policy file (results/runtime-output-check/proposal.md,
    The policy file). A missing or malformed file is a ValueError (a missing
    one FileNotFoundError), and so is one whose status is not "approved" when
    `require_approved`, the default: the check runs only William's policy."""
    with open(path, "rb") as file:
        try:
            document = tomllib.load(file)
        except tomllib.TOMLDecodeError as problem:
            raise ValueError(f"{path} is not TOML: {problem}") from None
    if document.get("format") != POLICY_FORMAT or document.get("version") != POLICY_VERSION:
        raise ValueError(
            f"{path} is not a {POLICY_FORMAT!r} version {POLICY_VERSION}: "
            f"format {document.get('format')!r}, version {document.get('version')!r}"
        )
    status = document.get("status")
    if status not in STATUSES:
        raise ValueError(f"{path}: status is one of {STATUSES}, not {status!r}")
    approved_by = document.get("approved_by")
    if status == "approved" and not (isinstance(approved_by, str) and approved_by):
        raise ValueError(f"{path} is approved but does not say by whom (approved_by)")
    if status == "pending" and approved_by is not None:
        raise ValueError(f"{path} is pending but names approved_by {approved_by!r}")
    if require_approved and status != "approved":
        raise ValueError(f"{path} is {status}: the runaway policy is not approved (#360)")
    metric = document.get("metric")
    if not isinstance(metric, dict):
        raise ValueError(f"{path} has no [metric] table")
    if metric.get("sample_rate") != SAMPLE_RATE:
        raise ValueError(
            f"{path}: the metric's sample_rate is {metric.get('sample_rate')!r}, not {SAMPLE_RATE}"
        )
    return PolicyFile(status=status, approved_by=approved_by, policy=policy_from_table(metric))
