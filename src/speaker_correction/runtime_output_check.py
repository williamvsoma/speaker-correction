"""The nonfinite output check for the listening-time corrector in Rust (P-22,
ADR 0002).

The output check runs once per block of output (runtime.md, Guarding against
an accidental full-scale signal). This is its first branch: when any sample
of a corrected block, either speaker, is not finite ([NaN or
infinity](GLOSSARY.md)), the whole block, both speakers, plays the
uncorrected signal for its drive frames instead (bypass: each channel delayed
by the lookahead), and both speakers' residual memory and power history go
back to rest. The next block is corrected again, from that reset state; the
linear filters, which hold only the finite input, run on untouched. A block
whose samples are all finite leaves the check as it came.

`check_block` and `checked_stream` are the Python reference of that branch.
`write_output_check_reference` writes runtime/reference/output-check/nonfinite/:

- a generated input: seeded noise on both channels at `NOISE_RMS` with single
  spikes (`SPIKES`) on the left, on the right and on both;
- the stand-in residual (`FaultStandIn`): a network with memory, a leaky
  average of its gain-scaled drive, and with the power history (correction
  c·u·p + k·m). Wherever the gain-scaled drive reaches `TRIGGER` in size, its
  memory turns to the scenario's fault value, NaN, +inf or -inf, and stays
  so (NaN and infinity carry through the average) until it is reset. Only a
  spike reaches the trigger, on its own speaker only;
- `uncorrected.f32`: the bypass, bit for bit;
- `normal.f32`: the corrector with the stand-in that never faults
  (`apply_corrector`); the check leaves it untouched;
- `expected-<scenario>.f32` for NaN, +inf and -inf: the stream in blocks of
  `BLOCK`, each faulted block the uncorrected samples, and every block after a
  fault the Python corrector rerun from its reset state
  (`Corrector.correction` of the linear drive from the reset frame on).

Files as the linear reference's: little-endian float32, full scale 1.0,
interleaved frames left then right, computed in float64 and rounded once.
Nothing here plays. Every file of samples is still pre-checked (P-27) before
anything is written, and one refusal writes nothing.
"""

import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy

from speaker_correction.precheck import precheck
from speaker_correction.runtime_bypass import delayed_input
from speaker_correction.runtime_recent_power import COEFFICIENT, TIME_CONSTANT_S
from speaker_correction.runtime_reference import (
    CHANNELS,
    INPUT,
    METADATA,
    REGENERATE,
    TOLERANCE,
    _interleaved,
    _read_interleaved,
)
from speaker_correction.runtime_speaker_gain import padded
from speaker_correction.runtime_streaming import (
    CASE,
    LOOKAHEAD,
    delays,
    generate_filters,
    linear_filters,
)
from speaker_correction.runtime_timing import fitted_alignment
from speaker_correction.simulation import PATHS, SAMPLE_RATE, apply_linear

COMMITTED = (
    Path(__file__).resolve().parents[2] / "runtime" / "reference" / "output-check" / "nonfinite"
)
"""Where the committed nonfinite output-check reference lives in this checkout."""

GAINS = (1.0, 1.25)
"""The speaker gains of this reference. The streaming paths send a quarter of
the left input to the right speaker; with these gains a spike on either input
reaches the trigger on its own speaker only."""

MEMORY_FRACTION = 0.01
"""The fraction b of the way the stand-in's memory moves towards the present
gain-scaled drive at each sample: m[n] = (1 - b) m[n-1] + b u[n]."""

MEMORY_WEIGHT = 0.5
"""The weight k of the memory in the stand-in's correction c·u·p + k·m."""

TRIGGER = 0.4
"""The gain-scaled drive's size at which the stand-in's memory turns to the
fault value."""

TRIGGER_MARGIN = 0.05
"""Every gain-scaled drive sample is at least this far from `TRIGGER`, so the
Rust core's float32 drive triggers at the same frames as Python's."""

FRAMES = 4800
NOISE_RMS = 0.02
INPUT_SEEDS = (3480, 3481)
SPIKES = ((0, 1100, 0.8), (1, 2540, 0.8), (0, 3900, 0.8), (1, 3930, 0.8))
"""(channel, input frame, amplitude) of each single-sample spike: left, then
right, then both within one block."""

BLOCK = 240
"""The block length of the reference's stream, 5 ms at 48 kHz. The check
acts on whole blocks, so the expected output holds for this length."""

SCENARIOS = {"nan": math.nan, "inf": math.inf, "neg-inf": -math.inf}
"""Each scenario's fault value, by the name in its file."""

UNCORRECTED = "uncorrected.f32"
NORMAL = "normal.f32"


def expected_file(scenario: str) -> str:
    return f"expected-{scenario}.f32"


FILES = (
    INPUT,
    *(f"{name}.f32" for name in PATHS),
    UNCORRECTED,
    NORMAL,
    *(expected_file(name) for name in SCENARIOS),
    METADATA,
)


def generate_input() -> numpy.ndarray:
    """The stereo input (2, frames) as float32: seeded noise and `SPIKES`."""
    signal = numpy.stack(
        [
            numpy.random.default_rng(seed).normal(scale=NOISE_RMS, size=FRAMES)
            for seed in INPUT_SEEDS
        ]
    )
    for channel, frame, amplitude in SPIKES:
        signal[channel, frame] = amplitude
    return signal.astype(numpy.float32)


def stand_in_correction(
    scaled: numpy.ndarray, power: numpy.ndarray, fault: float | None
) -> numpy.ndarray:
    """The stand-in's correction of gain-scaled drives `scaled` (speakers,
    frames) with their power histories, each speaker from rest: c·u·p + k·m,
    m the leaky memory of u, turned to `fault` wherever |u| reaches `TRIGGER`
    (never, for None)."""
    correction = numpy.empty_like(scaled)
    for speaker in range(scaled.shape[0]):
        memory = 0.0
        for frame, u in enumerate(scaled[speaker]):
            memory = (1 - MEMORY_FRACTION) * memory + MEMORY_FRACTION * u
            if fault is not None and abs(u) >= TRIGGER:
                memory = fault
            correction[speaker, frame] = (
                COEFFICIENT * u * power[speaker, frame] + MEMORY_WEIGHT * memory
            )
    return correction


def stand_in(fault: float | None = None):
    """The stand-in residual as a `joint_training.Residual`. torch is imported
    only here, so the command line does not load it until the reference is
    written."""
    import torch

    from speaker_correction.joint_training import Residual

    class FaultStandIn(Residual):
        """Correction c·u·p + k·m, with memory m; NaN or infinity in its memory
        once the drive reaches the trigger, when a fault is given."""

        architecture = "fault stand-in"
        context = None

        def __init__(self):
            super().__init__()
            self.fault = fault

        def forward(self, drives, power):
            with torch.no_grad():
                return torch.from_numpy(
                    stand_in_correction(drives.numpy(), power.numpy(), self.fault)
                )

    return FaultStandIn()


def corrector(filters, alignment, fault: float | None = None):
    """The Python corrector of this reference: the four paths with their
    lookahead and alignment, `GAINS`, the recent-power reference's time
    constant and the stand-in with this fault value."""
    from speaker_correction.joint_training import Corrector

    return Corrector(
        linear_filters(filters, alignment),
        residual=stand_in(fault),
        speaker_gains=GAINS,
        power_time_constant_s=TIME_CONSTANT_S,
    )


@dataclass(frozen=True)
class Fault:
    """A block the check found not finite: its index, first drive frame and
    end, and how many samples of each speaker were not finite."""

    block: int
    start: int
    end: int
    nonfinite: tuple[int, int]

    def describe(self) -> dict:
        return {
            "block": self.block,
            "start": self.start,
            "end": self.end,
            "nonfinite": list(self.nonfinite),
            "speakers": [CHANNELS[s] for s, count in enumerate(self.nonfinite) if count],
        }


def check_block(
    corrected: numpy.ndarray, uncorrected: numpy.ndarray
) -> tuple[numpy.ndarray, tuple[int, int] | None]:
    """The nonfinite check of one block (P-22): the float32 corrected block
    (2, frames) back as it is when every sample is finite, else the
    uncorrected block, with each speaker's count of samples that are not."""
    finite = numpy.isfinite(corrected)
    if finite.all():
        return corrected, None
    counts = (~finite).sum(axis=1)
    return uncorrected.copy(), (int(counts[0]), int(counts[1]))


def checked_stream(
    linear: numpy.ndarray,
    uncorrected: numpy.ndarray,
    correction_from_rest: Callable[[numpy.ndarray], numpy.ndarray],
    block: int = BLOCK,
) -> tuple[numpy.ndarray, list[Fault]]:
    """The stream in blocks of `block` frames through the check: each
    speaker's drive `linear + correction` rounded to float32, the correction
    `correction_from_rest` of the linear drive from the last reset on (the
    stream's start, or the end of the last faulted block). A faulted block is
    `uncorrected`, and the correction starts from rest after it. Returns the
    output (2, frames) float32 and the faults."""
    if block < 1:
        raise ValueError(f"a block is at least one frame, not {block}")
    frames = linear.shape[1]
    output = numpy.empty((2, frames), dtype=numpy.float32)
    faults = []
    reset = 0
    correction = correction_from_rest(linear)
    for index, start in enumerate(range(0, frames, block)):
        end = min(start + block, frames)
        corrected = (linear[:, start:end] + correction[:, start - reset : end - reset]).astype(
            numpy.float32
        )
        output[:, start:end], nonfinite = check_block(corrected, uncorrected[:, start:end])
        if nonfinite is not None:
            faults.append(Fault(index, start, end, nonfinite))
            reset = end
            correction = correction_from_rest(linear[:, end:])
    return output, faults


@dataclass(frozen=True)
class Outputs:
    linear: numpy.ndarray
    uncorrected: numpy.ndarray
    normal: numpy.ndarray
    expected: dict[str, numpy.ndarray]
    faults: dict[str, list[Fault]]


def compute_outputs(signal, filters, alignment, tail, block: int = BLOCK) -> Outputs:
    """Every output of the reference for the input and its tail of silence."""
    import torch

    from speaker_correction.joint_training import apply_corrector

    padded_input = padded(signal, tail)
    linear = apply_linear(padded_input, linear_filters(filters, alignment))
    uncorrected = delayed_input(signal, tail)
    normal = apply_corrector(padded_input, corrector(filters, alignment)).astype(numpy.float32)
    expected, faults = {}, {}
    for name, value in SCENARIOS.items():
        built = corrector(filters, alignment, value)

        def from_rest(drives, built=built):
            with torch.no_grad():
                return built.correction(torch.from_numpy(numpy.ascontiguousarray(drives))).numpy()

        expected[name], faults[name] = checked_stream(linear, uncorrected, from_rest, block)
    return Outputs(linear, uncorrected, normal, expected, faults)


def trigger_distance(linear: numpy.ndarray) -> float:
    """How close any gain-scaled drive sample comes to `TRIGGER` in size."""
    scaled = numpy.asarray(GAINS)[:, None] * linear
    return float(numpy.abs(numpy.abs(scaled) - TRIGGER).min())


def _metadata(filters, arrivals, alignment, tail: int, outputs: Outputs) -> dict:
    return {
        "about": "Nonfinite output-check reference for the Rust corrector (P-22, ADR 0002): "
        "a stand-in residual that turns NaN, +inf or -inf on either speaker, and the "
        "Python system's checked stream, each faulted block uncorrected and the corrector "
        "rerun from its reset state after it, to be matched by the Rust core. Not for "
        "playback.",
        "regenerate": REGENERATE,
        "generator": "speaker_correction.runtime_output_check",
        "sample_format": "float32 little-endian",
        "full_scale": 1.0,
        "layout": "interleaved frames",
        "channels": list(CHANNELS),
        "sample_rate": SAMPLE_RATE,
        "frames": FRAMES,
        "input": INPUT,
        "noise_rms": NOISE_RMS,
        "input_seeds": list(INPUT_SEEDS),
        "spikes": [{"channel": CHANNELS[c], "frame": f, "amplitude": a} for c, f, a in SPIKES],
        "paths": {path: f"{path}.f32" for path in PATHS},
        "paths_note": "the streaming reference's four paths",
        "lookahead": LOOKAHEAD,
        "arrival_times": list(arrivals),
        "alignment": list(alignment),
        "delays": delays(alignment),
        "latency": tail,
        "tail": tail,
        "emitted": FRAMES + tail,
        "speaker_gains": list(GAINS),
        "power_time_constant_s": TIME_CONSTANT_S,
        "residual": {
            "kind": "fault stand-in",
            "coefficient": COEFFICIENT,
            "memory_fraction": MEMORY_FRACTION,
            "memory_weight": MEMORY_WEIGHT,
            "trigger": TRIGGER,
            "note": "each speaker from rest: m[n] = (1 - memory_fraction) m[n-1] + "
            "memory_fraction u[n], then m[n] = the fault value where |u[n]| >= trigger; "
            "correction coefficient u p + memory_weight m, of the gain-scaled drive u "
            "with its power history p; a reset returns m and p to 0",
        },
        "trigger_margin": TRIGGER_MARGIN,
        "trigger_distance": round(trigger_distance(outputs.linear), 6),
        "uncorrected": UNCORRECTED,
        "uncorrected_note": "the bypass: speaker s's drive frame n is input frame "
        "n - lookahead of its own channel, bit for bit, silence before",
        "normal": NORMAL,
        "normal_note": "apply_corrector with the stand-in that never faults: every block "
        "finite, so the check leaves every sample as it is",
        "block": BLOCK,
        "scenarios": {
            name: {
                "file": expected_file(name),
                "fault_value": str(value),
                "faults": [fault.describe() for fault in outputs.faults[name]],
            }
            for name, value in SCENARIOS.items()
        },
        "expected_note": "the stream in blocks of `block` frames from rest: a block with any "
        "sample not finite, either speaker, is the uncorrected samples on both speakers, "
        "and the residual memory and power history of both speakers reset to 0 at its end; "
        "the linear filters run on. Other blocks are the corrector rerun from its last "
        "reset, Corrector.correction of the linear drive from the reset frame on",
        "tolerance": TOLERANCE,
        "tolerance_note": "largest absolute difference allowed between a Rust corrected "
        "sample and the expected one; uncorrected blocks match bit for bit",
    }


def write_output_check_reference(folder: Path) -> list[Path]:
    """Generate the nonfinite output-check reference and write it into
    `folder`. Every file of samples must pass the pre-check (P-27), and every
    gain-scaled drive sample must keep `TRIGGER_MARGIN` from the trigger, or
    nothing is written."""
    signal = generate_input()
    filters = generate_filters()
    arrivals, alignment = fitted_alignment(CASE)
    tail = max(delays(alignment))
    outputs = compute_outputs(signal, filters, alignment, tail)
    distance = trigger_distance(outputs.linear)
    if distance < TRIGGER_MARGIN:
        raise ValueError(
            f"a gain-scaled drive comes within {distance} of the trigger, under the margin "
            f"{TRIGGER_MARGIN}"
        )
    for what, samples in (
        ("input", signal),
        ("uncorrected output", outputs.uncorrected),
        ("normal output", outputs.normal),
        *((f"{name} expected output", outputs.expected[name]) for name in SCENARIOS),
    ):
        verdict = precheck(samples.T, SAMPLE_RATE)
        if not verdict.plays:
            raise ValueError(f"the output-check {what} fails the pre-check: {verdict}")
    contents = {
        INPUT: _interleaved(signal),
        **{f"{path}.f32": filters[path].astype("<f4").tobytes() for path in PATHS},
        UNCORRECTED: _interleaved(outputs.uncorrected),
        NORMAL: _interleaved(outputs.normal),
        **{expected_file(name): _interleaved(outputs.expected[name]) for name in SCENARIOS},
        METADATA: (
            json.dumps(_metadata(filters, arrivals, alignment, tail, outputs), indent=2) + "\n"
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
class OutputCheckReference:
    """The reference read back: input (2, frames), uncorrected, normal and
    each scenario's expected (2, frames + tail) float32, the paths, metadata."""

    input: numpy.ndarray
    filters: dict[str, numpy.ndarray]
    uncorrected: numpy.ndarray
    normal: numpy.ndarray
    expected: dict[str, numpy.ndarray]
    metadata: dict

    @property
    def alignment(self) -> tuple[int, int]:
        left, right = self.metadata["alignment"]
        return (left, right)


def read_output_check_reference(folder: Path) -> OutputCheckReference:
    """Read the reference's files back from `folder`."""
    folder = Path(folder)
    return OutputCheckReference(
        input=_read_interleaved(folder / INPUT),
        filters={
            path: numpy.fromfile(folder / f"{path}.f32", dtype="<f4").astype(numpy.float32)
            for path in PATHS
        },
        uncorrected=_read_interleaved(folder / UNCORRECTED),
        normal=_read_interleaved(folder / NORMAL),
        expected={name: _read_interleaved(folder / expected_file(name)) for name in SCENARIOS},
        metadata=json.loads((folder / METADATA).read_text()),
    )
