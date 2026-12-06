"""The sustained pre-check reference for the listening-time corrector in Rust
(ADR 0002; level-limits.md, The check).

Before a span of samples is eligible for playback, each speaker's signal
passes the sustained part of the pre-check: its woofer and tweeter bands (a
second-order Butterworth split at 2.6 kHz), squared, through a fast (0.8 s)
and a slow (20 s) running average, the highest value of each against its
limit (P-27, P-28). The averages carry on from the playback history and fall
during a rest; only what plays is added to the history, so a refused span
leaves it as it was (GLOSSARY.md, Playback history).

This reference shows the Rust core judges spans as the Python playback check
does (`precheck.precheck`, `sustained.measure_sustained`, `sustained.rest`).
It fixes a sequence of `STEPS`: candidate spans whose left and right signals
differ, and rests between them, short and long. With the fixture limits
(`LIMITS`, not the starting values, and never read from `rig/measured.toml`)
each of the four limits refuses some candidate, on either speaker, and a
candidate after a refused one plays only because the refused one did not
advance the history.

`steps.tsv` holds, for each step, the Python verdict, the failures, the four
maxima of each speaker (an RMS level in dBFS; minus infinity for a speaker
that has heard only silence) and each speaker's four averages after it, as
mean squares. `input.f32` holds the candidates' samples one after another,
in the linear reference's representation (little-endian float32, full scale
1.0, interleaved frames left then right); the Python check reads those
float32 samples. Nothing here plays.
"""

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy
from scipy import signal as scipy_signal

from speaker_correction.precheck import (
    PlaybackHistory,
    SustainedLimits,
    Verdict,
    cold_state,
    precheck,
)
from speaker_correction.runtime_reference import CHANNELS, INPUT, METADATA, REGENERATE
from speaker_correction.sustained import (
    CROSSOVER_HZ,
    FAST_TIME_CONSTANT_S,
    RINGING_S,
    SLOW_TIME_CONSTANT_S,
    SustainedLevels,
    measure_sustained,
    rest,
)

COMMITTED = Path(__file__).resolve().parents[2] / "runtime" / "reference" / "precheck" / "sustained"
"""Where the committed sustained pre-check reference lives in this checkout."""

SAMPLE_RATE = 48000

LIMITS = SustainedLimits(
    woofer_fast=-13.0, woofer_slow=-25.5, tweeter_fast=-24.5, tweeter_slow=-37.0
)
"""The fixture limits, in dBFS. They differ from the starting values (P-28) so
that a check comparing with built-in values shows, and are chosen so that
each refuses a candidate of `STEPS`."""

LEVEL_TOLERANCE_DB = 1e-6
"""Largest difference allowed between a Rust maximum and the Python one, in dB."""

AVERAGE_TOLERANCE = 1e-9
"""Largest difference allowed between a Rust average and the Python one,
relative to the Python one (mean squares, full scale 1.0)."""

MARGIN_DB = 0.1
"""Every finite maximum stands at least this far from its limit, so a
difference within the tolerance never changes a verdict."""

LEVELS = ("woofer_fast", "woofer_slow", "tweeter_fast", "tweeter_slow")
"""The four sustained levels, in the order of each speaker's columns."""


@dataclass(frozen=True)
class Tone:
    """A sine of `frequency` Hz and peak `amplitude`, from phase 0."""

    frequency: float
    amplitude: float


@dataclass(frozen=True)
class Noise:
    """Seeded white noise of RMS `rms`."""

    seed: int
    rms: float


@dataclass(frozen=True)
class Candidate:
    """A span offered for playback: `frames` long, each speaker's signal the
    sum of its parts (none: silence)."""

    name: str
    frames: int
    left: tuple[Tone | Noise, ...]
    right: tuple[Tone | Noise, ...]


@dataclass(frozen=True)
class Rest:
    """`frames` of silence on both speakers between spans."""

    name: str
    frames: int


STEPS = (
    Candidate("left alone", 2400, (Noise(3500, 0.05),), ()),
    Candidate("warm", 9600, (Tone(300, 0.5),), (Tone(8000, 0.08), Noise(3501, 0.01))),
    Rest("short rest", 2400),
    Candidate("woofer fast refused", 4800, (), (Tone(250, 0.95),)),
    Candidate("after the refusal", 4800, (Tone(300, 0.5),), (Tone(250, 0.6),)),
    Rest("long rest", 30 * SAMPLE_RATE),
    Candidate("tweeter fast refused", 2400, (Tone(9000, 0.37),), (Tone(400, 0.3),)),
    Candidate("silence", 2400, (), ()),
    Candidate("slow first", 9600, (Tone(200, 0.6),), (Tone(6000, 0.17),)),
    Rest("two-second rest", 2 * SAMPLE_RATE),
    Candidate("slow refused", 9600, (Tone(200, 0.6),), (Tone(6000, 0.17),)),
)
"""The sequence the reference judges, in order."""

STEPS_FILE = "steps.tsv"
FILES = (INPUT, STEPS_FILE, METADATA)


def _part(part: Tone | Noise, frames: int) -> numpy.ndarray:
    if isinstance(part, Tone):
        return part.amplitude * numpy.sin(
            2 * math.pi * part.frequency * numpy.arange(frames) / SAMPLE_RATE
        )
    return numpy.random.default_rng(part.seed).normal(scale=part.rms, size=frames)


def candidate_samples(candidate: Candidate) -> numpy.ndarray:
    """A candidate's samples (2, frames) as float32."""
    signal = numpy.zeros((2, candidate.frames))
    for channel, parts in enumerate((candidate.left, candidate.right)):
        for part in parts:
            signal[channel] += _part(part, candidate.frames)
    return signal.astype(numpy.float32)


def generate_input() -> numpy.ndarray:
    """Every candidate's samples, one after another: (2, frames) float32."""
    return numpy.concatenate(
        [candidate_samples(step) for step in STEPS if isinstance(step, Candidate)], axis=1
    )


@dataclass(frozen=True)
class Judged:
    """One step as the Python playback check judges it. For a candidate:
    where its samples start in the input, the verdict, each speaker's four
    maxima. For both kinds: the history after it (a refused candidate's is
    the history it was judged from)."""

    step: Candidate | Rest
    start: int | None
    verdict: Verdict | None
    levels: tuple[SustainedLevels, ...] | None
    history: PlaybackHistory


def judge(steps=STEPS, limits: SustainedLimits = LIMITS, history=None) -> list[Judged]:
    """Run the Python playback check over `steps` from a cold history (or
    `history`): each candidate checked by `precheck` from the history, carried
    forward only when it plays; each rest by `sustained.rest`."""
    history = cold_state(SAMPLE_RATE) if history is None else history
    judged: list[Judged] = []
    start = 0
    for step in steps:
        if isinstance(step, Rest):
            history = tuple(rest(speaker, step.frames) for speaker in history)
            judged.append(Judged(step, None, None, None, history))
            continue
        samples = candidate_samples(step).astype(numpy.float64)
        verdict = precheck(samples.T, SAMPLE_RATE, limits, history)
        levels = tuple(
            measure_sustained(samples[k], SAMPLE_RATE, history[k]).levels for k in range(2)
        )
        if verdict.plays:
            assert verdict.projected is not None
            history = verdict.projected
        judged.append(Judged(step, start, verdict, levels, history))
        start += step.frames
    return judged


def _failures(verdict: Verdict) -> str:
    if verdict.plays:
        return "none"
    return ";".join(
        f"{CHANNELS[failure.speaker]}:{failure.band}:{failure.average}"
        for failure in verdict.failures
    )


def _number(value: float) -> str:
    return repr(float(value))


def _columns() -> list[str]:
    maxima = [f"{channel}_{level}_dbfs" for channel in CHANNELS for level in LEVELS]
    averages = [f"{channel}_{level}_after" for channel in CHANNELS for level in LEVELS]
    return ["name", "kind", "start", "frames", "plays", "failures", *maxima, *averages]


def steps_table(judged: list[Judged]) -> str:
    """`steps.tsv`: a header line, then one tab-separated line per step."""
    lines = ["\t".join(_columns())]
    for row in judged:
        averages = [_number(getattr(speaker, level)) for speaker in row.history for level in LEVELS]
        if isinstance(row.step, Rest):
            head = [row.step.name, "rest", "-", str(row.step.frames), "-", "-"]
            maxima = ["-"] * (2 * len(LEVELS))
        else:
            assert row.verdict is not None and row.levels is not None
            head = [
                row.step.name,
                "candidate",
                str(row.start),
                str(row.step.frames),
                "yes" if row.verdict.plays else "no",
                _failures(row.verdict),
            ]
            maxima = [_number(getattr(levels, level)) for levels in row.levels for level in LEVELS]
        lines.append("\t".join([*head, *maxima, *averages]))
    return "\n".join(lines) + "\n"


def _check(judged: list[Judged]) -> None:
    """The reference must be decisive: only sustained limits fail, and every
    finite maximum stands `MARGIN_DB` from its limit."""
    for row in judged:
        if row.verdict is None or row.levels is None:
            continue
        for failure in row.verdict.failures:
            if failure.band is None:
                raise ValueError(f"{row.step.name}: fails a peak limit: {failure}")
        for speaker, levels in enumerate(row.levels):
            for level in LEVELS:
                value = getattr(levels, level)
                if math.isfinite(value) and abs(value - getattr(LIMITS, level)) < MARGIN_DB:
                    raise ValueError(
                        f"{row.step.name}: {CHANNELS[speaker]} {level} {value:.3f} dBFS is "
                        f"within {MARGIN_DB} dB of its limit"
                    )


def crossover_section(kind: str) -> list[float]:
    """The crossover's one second-order section as the Python check builds
    it: b0, b1, b2, a1, a2 (a0 is 1)."""
    (section,) = scipy_signal.butter(2, CROSSOVER_HZ, btype=kind, fs=SAMPLE_RATE, output="sos")
    return [float(section[k]) for k in (0, 1, 2, 4, 5)]


def fraction(time_constant_s: float) -> float:
    """The fraction of the way a running average moves at each sample."""
    return -math.expm1(-1 / (time_constant_s * SAMPLE_RATE))


def _describe(part: Tone | Noise) -> dict:
    if isinstance(part, Tone):
        return {"tone_hz": part.frequency, "peak": part.amplitude}
    return {"noise_seed": part.seed, "rms": part.rms}


def _metadata(judged: list[Judged], frames: int) -> dict:
    steps = []
    for row in judged:
        if isinstance(row.step, Rest):
            steps.append({"name": row.step.name, "rest_frames": row.step.frames})
        else:
            steps.append(
                {
                    "name": row.step.name,
                    "start": row.start,
                    "frames": row.step.frames,
                    "left": [_describe(part) for part in row.step.left],
                    "right": [_describe(part) for part in row.step.right],
                }
            )
    return {
        "about": "Sustained pre-check reference for the Rust corrector (ADR 0002, "
        "level-limits.md The check): candidate spans and rests, with the Python playback "
        "check's verdict, maxima and playback history after each, to be matched by the "
        "Rust core. Not for playback.",
        "regenerate": REGENERATE,
        "generator": "speaker_correction.runtime_sustained",
        "sample_format": "float32 little-endian",
        "full_scale": 1.0,
        "layout": "interleaved frames",
        "channels": list(CHANNELS),
        "sample_rate": SAMPLE_RATE,
        "frames": frames,
        "input": INPUT,
        "steps_file": STEPS_FILE,
        "steps": steps,
        "crossover_hz": CROSSOVER_HZ,
        "crossover": "second-order Butterworth low-pass (woofer) and high-pass (tweeter)",
        "woofer_section": crossover_section("lowpass"),
        "tweeter_section": crossover_section("highpass"),
        "section_note": "b0, b1, b2, a1, a2 of scipy's butter(2, crossover_hz, fs=sample_rate, "
        "output='sos'), run as sosfilt runs it (transposed direct form II)",
        "fast_fraction": fraction(FAST_TIME_CONSTANT_S),
        "slow_fraction": fraction(SLOW_TIME_CONSTANT_S),
        "fast_time_constant_s": FAST_TIME_CONSTANT_S,
        "slow_time_constant_s": SLOW_TIME_CONSTANT_S,
        "rest_ringing_s": RINGING_S,
        "limits": {f"{level}_dbfs": getattr(LIMITS, level) for level in LEVELS},
        "limits_note": "fixture values, not the starting values and not rig/measured.toml",
        "level_tolerance_db": LEVEL_TOLERANCE_DB,
        "average_tolerance": AVERAGE_TOLERANCE,
        "tolerance_note": "a Rust maximum matches within level_tolerance_db of the Python "
        "one (both minus infinity for silence); a Rust average after a step within "
        "average_tolerance of the Python one, relative",
        "margin_db": MARGIN_DB,
    }


def write_sustained_reference(folder: Path) -> list[Path]:
    """Generate the sustained pre-check reference and write its files into
    `folder`. A step that fails a peak limit, or a maximum too near its limit
    to be decisive, writes nothing."""
    judged = judge()
    _check(judged)
    signal = generate_input()
    contents = {
        INPUT: numpy.ascontiguousarray(signal.T).astype("<f4").tobytes(),
        STEPS_FILE: steps_table(judged).encode(),
        METADATA: (json.dumps(_metadata(judged, signal.shape[1]), indent=2) + "\n").encode(),
    }
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    written = []
    for file in FILES:
        path = folder / file
        path.write_bytes(contents[file])
        written.append(path)
    return written
