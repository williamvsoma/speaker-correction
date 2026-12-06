"""The recent-power reference for the listening-time corrector in Rust (ADR 0002).

Beside each speaker's gain-scaled drive, the shared residual sees that
speaker's power history: the running average of the gain-scaled drive's
square, the stand-in for voice-coil temperature (corrector.md, Inputs;
GLOSSARY.md, Running average). Each speaker has its own, from silence at the
start of the input (`joint_training.running_power`):

    drive = v + residual(g·v, power(g·v)) / g, each speaker on its own

This reference shows the Rust core keeps the same two histories, block after
block. It fixes the speaker gains (`GAINS`, the speaker gain reference's),
the power time constant (`TIME_CONSTANT_S`, 4 ms: short, so the histories
rise and fall many times within the input) and a generated stereo input whose
two channels differ: each plays loud, quiet and silent stretches at other
times (`SEGMENTS`), so one history shared by both speakers, or one taken of
the drive before the gain (power in the wrong units), gives other numbers.

`power.f32` holds the Python feature sequences: the power history the Python
corrector passes to the residual for each speaker at every drive frame,
caught at the residual's call. `expected.f32` is that corrector's output with
a stand-in residual that uses the feature (`PowerStandIn`, correction
`COEFFICIENT·u·p` of a gain-scaled drive u and its power p), so a feature
that is wrong, or not passed, changes the drive.

The linear part is the streaming reference's (`runtime_streaming`): four
active paths of unequal length and the fit's unequal alignment, so each
speaker's drive, and its power, holds cross-feed. Both files hold every drive
frame a stream from rest emits for the input and then `latency` frames of
silence (the tail).

Files as the linear reference's: little-endian float32, full scale 1.0,
interleaved frames left then right, computed in float64 and rounded once.
`write_recent_power_reference` writes them into
runtime/reference/recent-power/. Nothing here plays. The input and the
expected output are still pre-checked (P-27) before anything is written, and
one refusal writes nothing.
"""

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy

from speaker_correction.precheck import precheck
from speaker_correction.runtime_reference import (
    CHANNELS,
    EXPECTED,
    INPUT,
    METADATA,
    REGENERATE,
    TOLERANCE,
    _interleaved,
    _read_interleaved,
)
from speaker_correction.runtime_speaker_gain import GAINS, padded
from speaker_correction.runtime_streaming import (
    CASE,
    LOOKAHEAD,
    PARTITION,
    delays,
    generate_filters,
    linear_filters,
)
from speaker_correction.runtime_timing import fitted_alignment
from speaker_correction.simulation import PATHS, SAMPLE_RATE

COMMITTED = Path(__file__).resolve().parents[2] / "runtime" / "reference" / "recent-power"
"""Where the committed recent-power reference lives in this checkout."""

TIME_CONSTANT_S = 0.004
"""The power history's time constant in this reference, in seconds: 192
samples at 48 kHz, so the histories follow each stretch of the input. The
corrector's starting value (0.8 s) would barely move in 0.1 s."""

COEFFICIENT = 2.0
"""The stand-in residual's coefficient c: its correction of a gain-scaled
drive u with power history p is c·u·p."""

POWER_TOLERANCE = 1e-5
"""Rust's power is taken of its own float32-rounded linear drive, Python's of
the unrounded one; the difference is within this, relative."""


FRAMES = 4800
"""The input's length: 0.1 s at 48 kHz."""

SEGMENTS = (
    ((0, 1600, 0.2), (3200, 4800, 0.05)),
    ((800, 2400, 0.08), (2400, 4000, 0.25)),
)
"""Each channel's (left, right) stretches of seeded noise, (start, end, RMS);
silence elsewhere. The left plays loud and stops, then plays quietly; the right
starts later, quietly, then loud, and stops before the end."""

INPUT_SEEDS = (3400, 3401)

POWER = "power.f32"
FILES = (INPUT, *(f"{name}.f32" for name in PATHS), POWER, EXPECTED, METADATA)


def generate_input() -> numpy.ndarray:
    """The stereo input (2, frames) as float32: `SEGMENTS` of seeded noise."""
    signal = numpy.zeros((2, FRAMES))
    for channel, (segments, seed) in enumerate(zip(SEGMENTS, INPUT_SEEDS, strict=True)):
        rng = numpy.random.default_rng(seed)
        for start, end, rms in segments:
            signal[channel, start:end] = rng.normal(scale=rms, size=end - start)
    return signal.astype(numpy.float32)


def power_fraction(time_constant_s: float = TIME_CONSTANT_S) -> float:
    """The fraction of the way the power history moves at each sample."""
    return -math.expm1(-1 / (time_constant_s * SAMPLE_RATE))


def stand_in(coefficient: float = COEFFICIENT):
    """The stand-in residual: a `joint_training.Residual` whose correction of
    gain-scaled drives u with their power histories p is `coefficient·u·p`,
    each speaker on its own. torch is imported only here, so the command line
    does not load it until the reference is written."""
    import torch

    from speaker_correction.joint_training import Residual

    class PowerStandIn(Residual):
        """Correction c·u·p: it uses the power history, and gives none for
        silence. Zeroing c gives no correction."""

        architecture = "power stand-in"
        context = 0

        def __init__(self):
            super().__init__()
            self.coefficient = torch.nn.Parameter(torch.zeros((), dtype=torch.float64))

        def forward(self, drives, power):
            return self.coefficient * drives * power

        def zero_correction_(self):
            with torch.no_grad():
                self.coefficient.zero_()

    residual = PowerStandIn()
    with torch.no_grad():
        residual.coefficient.fill_(coefficient)
    return residual


def corrector(filters, alignment, gains=None, time_constant_s=None, coefficient=None):
    """The Python corrector of this reference: `initialize_corrector` of the
    four paths with their lookahead and alignment, the speaker gains (`GAINS`
    unless given), the power time constant (`TIME_CONSTANT_S` unless given)
    and the stand-in, whose coefficient (`COEFFICIENT` unless given) is set
    after the zero start is proved (P-05)."""
    import torch

    from speaker_correction.joint_training import initialize_corrector

    built = initialize_corrector(
        linear_filters(filters, alignment),
        residual=stand_in(),
        speaker_gains=GAINS if gains is None else gains,
        power_time_constant_s=TIME_CONSTANT_S if time_constant_s is None else time_constant_s,
    )
    with torch.no_grad():
        built.residual.coefficient.fill_(COEFFICIENT if coefficient is None else coefficient)
    return built


def compute_outputs(signal, filters, alignment, tail, **settings):
    """The power histories the Python corrector passes to its residual, and its
    drives, for the input and its tail: each (2, frames + tail), rounded to
    float32 once. `settings` go to `corrector`."""
    from speaker_correction.joint_training import apply_corrector

    built = corrector(filters, alignment, **settings)
    seen = []
    hook = built.residual.register_forward_hook(
        lambda _module, inputs, _output: seen.append(inputs[1].detach().numpy().copy())
    )
    try:
        expected = apply_corrector(padded(signal, tail), built)
    finally:
        hook.remove()
    (power,) = seen
    return power.astype(numpy.float32), expected.astype(numpy.float32)


def _metadata(filters, arrivals, alignment, frames: int) -> dict:
    speaker_delays = delays(alignment)
    tail = max(speaker_delays)
    return {
        "about": "Recent-power reference for the Rust corrector (ADR 0002, corrector.md "
        "Inputs): each speaker's power history as the Python corrector passes it to the "
        "residual, and the output with a stand-in residual that uses it, to be matched by "
        "the Rust core. Not for playback.",
        "regenerate": REGENERATE,
        "generator": "speaker_correction.runtime_recent_power",
        "sample_format": "float32 little-endian",
        "full_scale": 1.0,
        "layout": "interleaved frames",
        "channels": list(CHANNELS),
        "sample_rate": SAMPLE_RATE,
        "frames": frames,
        "input": INPUT,
        "input_segments": {
            channel: [{"start": s, "end": e, "rms": rms} for s, e, rms in segments]
            for channel, segments in zip(CHANNELS, SEGMENTS, strict=True)
        },
        "input_seeds": list(INPUT_SEEDS),
        "power": POWER,
        "expected": EXPECTED,
        "speaker_gains": list(GAINS),
        "power_time_constant_s": TIME_CONSTANT_S,
        "power_fraction": power_fraction(),
        "power_note": "each speaker's own first-order running average of the square of "
        "its gain-scaled drive u = g v, this frame included, from 0 at rest: "
        "p[n] = p[n-1] + power_fraction (u[n]^2 - p[n-1]), "
        "power_fraction = 1 - exp(-1 / (power_time_constant_s sample_rate))",
        "residual": {
            "kind": "power stand-in",
            "coefficient": COEFFICIENT,
            "note": "its correction of a gain-scaled drive u with power history p is "
            "coefficient u p; drive = v + coefficient (g v) p / g",
        },
        "lookahead": LOOKAHEAD,
        "paths": {
            path: {"file": f"{path}.f32", "taps": int(filters[path].size)} for path in PATHS
        },
        "arrival_times": list(arrivals),
        "alignment": list(alignment),
        "delays": speaker_delays,
        "latency": tail,
        "tail": tail,
        "emitted": frames + tail,
        "emitted_note": "power.f32 and expected.f32 hold every drive frame a stream from "
        "rest emits for the input and then tail frames of silence",
        "partition": list(PARTITION),
        "rust_output_origin": 0,
        "tolerance": TOLERANCE,
        "tolerance_note": "largest absolute difference allowed between a Rust output "
        "sample and the expected one",
        "power_tolerance": POWER_TOLERANCE,
        "power_tolerance_note": "largest difference allowed between a Rust power and the "
        "Python one, relative to the larger of that power and 1e-6",
    }


def write_recent_power_reference(folder: Path) -> list[Path]:
    """Generate the recent-power reference and write its files into `folder`.
    The input and the expected output must pass the pre-check (P-27), or
    nothing is written."""
    signal = generate_input()
    filters = generate_filters()
    arrivals, alignment = fitted_alignment(CASE)
    tail = max(delays(alignment))
    power, expected = compute_outputs(signal, filters, alignment, tail)
    for what, samples in (("input", signal), ("expected output", expected)):
        verdict = precheck(samples.T, SAMPLE_RATE)
        if not verdict.plays:
            raise ValueError(f"the recent-power {what} fails the pre-check: {verdict}")
    contents = {
        INPUT: _interleaved(signal),
        **{f"{path}.f32": filters[path].astype("<f4").tobytes() for path in PATHS},
        POWER: _interleaved(power),
        EXPECTED: _interleaved(expected),
        METADATA: (
            json.dumps(_metadata(filters, arrivals, alignment, signal.shape[1]), indent=2) + "\n"
        ).encode(),
    }

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    written = []
    for file in FILES:
        path = folder / file
        path.write_bytes(contents[file])
        written.append(path)
    return written


@dataclass(frozen=True)
class RecentPowerReference:
    """The recent-power reference read back: input (2, frames), power and
    expected (2, frames + tail) float32, the four paths' taps, the metadata."""

    input: numpy.ndarray
    filters: dict[str, numpy.ndarray]
    power: numpy.ndarray
    expected: numpy.ndarray
    metadata: dict

    @property
    def alignment(self) -> tuple[int, int]:
        left, right = self.metadata["alignment"]
        return (left, right)


def read_recent_power_reference(folder: Path) -> RecentPowerReference:
    """Read the recent-power reference's files back from `folder`."""
    folder = Path(folder)
    return RecentPowerReference(
        input=_read_interleaved(folder / INPUT),
        filters={
            path: numpy.fromfile(folder / f"{path}.f32", dtype="<f4").astype(numpy.float32)
            for path in PATHS
        },
        power=_read_interleaved(folder / POWER),
        expected=_read_interleaved(folder / EXPECTED),
        metadata=json.loads((folder / METADATA).read_text()),
    )
