"""The speaker gain reference for the listening-time corrector in Rust (ADR 0002).

The corrector multiplies each speaker's full linear drive by that speaker's
gain on the way into the shared residual and divides the residual's correction
by the same gain on the way out, then adds it to the linear drive (P-30, D-30,
D-14; GLOSSARY.md, Speaker gain):

    drive = v + residual(g·v) / g, each speaker on its own

This reference shows the Rust core does the same, before a network is chosen,
with a deterministic stand-in residual: the polynomial candidate of
`joint_training` (`PolynomialResidual`) with fixed, non-zero coefficients
(`COEFFICIENTS`). It has no memory and does not use the power history (the
Rust power history has its own reference, `runtime_recent_power`), and being
nonlinear it makes the gain's placement observable: its correction,
`a2·g·v² + a3·g²·v³`, changes when the gain is left out, applied on one side
only, inverted or taken from the other speaker. The two gains (`GAINS`) are
unequal and neither is 1.

The linear part is the streaming reference's (`runtime_streaming`): the same
input, four active paths of unequal length and the fit's unequal alignment, so
each speaker's drive holds cross-feed and the residual sees it. The expected
output is the Python system's `apply_corrector` of the input followed by
`latency` frames of silence (the tail), from a corrector built by
`initialize_corrector` with these gains and the stand-in. `linear.f32` holds
`apply_linear` of the same: what a zero residual must leave on both sides.

Files as the linear reference's: little-endian float32, full scale 1.0,
interleaved frames left then right, the outputs computed in float64 from the
float32 input and taps and rounded once. `write_speaker_gain_reference` writes
them into runtime/reference/speaker-gain/. Nothing here plays. The input, the
linear output and the expected output are still pre-checked (P-27) before
anything is written, and one refusal writes nothing.
"""

import json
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
from speaker_correction.runtime_streaming import (
    CASE,
    LOOKAHEAD,
    delays,
    generate_filters,
    generate_input,
    linear_filters,
)
from speaker_correction.runtime_timing import fitted_alignment
from speaker_correction.simulation import PATHS, SAMPLE_RATE, apply_linear

COMMITTED = Path(__file__).resolve().parents[2] / "runtime" / "reference" / "speaker-gain"
"""Where the committed speaker gain reference lives in this checkout."""

GAINS = (0.625, 1.75)
"""The left and the right speaker's gain: unequal, neither 1, neither the
other's inverse, and exact in binary."""

COEFFICIENTS = (0.5, -0.75)
"""The stand-in residual's coefficients, `a2` and `a3`: its correction of a
gain-scaled drive u is `a2·u² + a3·u³`. Exact in binary."""

LINEAR = "linear.f32"
FILES = (INPUT, *(f"{name}.f32" for name in PATHS), LINEAR, EXPECTED, METADATA)


def stand_in_correction(scaled: numpy.ndarray) -> numpy.ndarray:
    """The stand-in residual's correction of gain-scaled drives, in NumPy:
    what `PolynomialResidual` with `COEFFICIENTS` gives."""
    scaled = numpy.asarray(scaled, dtype=numpy.float64)
    return sum(
        coefficient * scaled**power for power, coefficient in enumerate(COEFFICIENTS, start=2)
    )


def corrector(filters: dict[str, numpy.ndarray], alignment, gains=None, coefficients=None):
    """The Python corrector of this reference: `initialize_corrector` of the
    four paths with their lookahead and alignment, the speaker gains (`GAINS`
    unless given), and the polynomial stand-in, whose coefficients
    (`COEFFICIENTS` unless given) are then set: it starts at zero correction
    (P-05). torch is imported only here, so the command line does not load it
    until the reference is written."""
    import torch

    from speaker_correction.joint_training import build_residual, initialize_corrector

    gains = GAINS if gains is None else gains
    coefficients = COEFFICIENTS if coefficients is None else coefficients

    built = initialize_corrector(
        linear_filters(filters, alignment),
        residual=build_residual("polynomial", order=len(coefficients) + 1),
        speaker_gains=gains,
    )
    with torch.no_grad():
        built.residual.coefficients.copy_(torch.tensor(coefficients, dtype=torch.float64))
    return built


def padded(signal: numpy.ndarray, tail: int) -> numpy.ndarray:
    """The input followed by `tail` frames of silence, in float64."""
    return numpy.concatenate([signal, numpy.zeros((2, tail), dtype=signal.dtype)], axis=1).astype(
        numpy.float64
    )


def compute_outputs(signal, filters, alignment, tail) -> tuple[numpy.ndarray, numpy.ndarray]:
    """The Python system's whole-file linear drives and corrected drives for the
    input and its tail, each rounded to float32 once."""
    from speaker_correction.joint_training import apply_corrector

    whole = padded(signal, tail)
    linear = apply_linear(whole, linear_filters(filters, alignment))
    expected = apply_corrector(whole, corrector(filters, alignment))
    return linear.astype(numpy.float32), expected.astype(numpy.float32)


def _metadata(filters: dict[str, numpy.ndarray], arrivals, alignment, frames: int) -> dict:
    speaker_delays = delays(alignment)
    tail = max(speaker_delays)
    return {
        "about": "Speaker gain reference for the Rust corrector (ADR 0002, P-30): the "
        "Python system's apply_corrector output with unequal speaker gains around a "
        "polynomial stand-in residual, to be matched by the Rust core. Not for playback.",
        "regenerate": REGENERATE,
        "generator": "speaker_correction.runtime_speaker_gain",
        "sample_format": "float32 little-endian",
        "full_scale": 1.0,
        "layout": "interleaved frames",
        "channels": list(CHANNELS),
        "sample_rate": SAMPLE_RATE,
        "frames": frames,
        "input": INPUT,
        "linear": LINEAR,
        "expected": EXPECTED,
        "speaker_gains": list(GAINS),
        "speaker_gains_note": "left then right: each speaker's full linear drive v is "
        "multiplied by its gain g on the way into the residual, and the residual's "
        "correction divided by g on the way out: drive = v + residual(g v) / g",
        "residual": {
            "kind": "polynomial",
            "coefficients": list(COEFFICIENTS),
            "first_power": 2,
            "note": "a stand-in with no memory that ignores the power history: its "
            "correction of a gain-scaled drive u is coefficients[0] u^2 + "
            "coefficients[1] u^3",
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
        "emitted_note": "linear.f32 and expected.f32 hold every drive frame a stream "
        "from rest emits for the input and then tail frames of silence",
        "linear_note": "apply_linear of the input and tail: what a zero residual leaves",
        "rust_output_origin": 0,
        "tolerance": TOLERANCE,
        "tolerance_note": "largest absolute difference allowed between a Rust output "
        "sample and the expected one",
    }


def write_speaker_gain_reference(folder: Path) -> list[Path]:
    """Generate the speaker gain reference and write its files into `folder`.
    The input, the linear output and the expected output must pass the
    pre-check (P-27), or nothing is written."""
    signal = generate_input()
    filters = generate_filters()
    arrivals, alignment = fitted_alignment(CASE)
    tail = max(delays(alignment))
    linear, expected = compute_outputs(signal, filters, alignment, tail)
    checked = (("input", signal), ("linear output", linear), ("expected output", expected))
    for what, samples in checked:
        verdict = precheck(samples.T, SAMPLE_RATE)
        if not verdict.plays:
            raise ValueError(f"the speaker gain {what} fails the pre-check: {verdict}")
    contents = {
        INPUT: _interleaved(signal),
        **{f"{path}.f32": filters[path].astype("<f4").tobytes() for path in PATHS},
        LINEAR: _interleaved(linear),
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
class SpeakerGainReference:
    """The speaker gain reference read back: input (2, frames), linear and
    expected (2, frames + tail) float32, the four paths' float32 taps, and the
    metadata."""

    input: numpy.ndarray
    filters: dict[str, numpy.ndarray]
    linear: numpy.ndarray
    expected: numpy.ndarray
    metadata: dict

    @property
    def alignment(self) -> tuple[int, int]:
        left, right = self.metadata["alignment"]
        return (left, right)

    @property
    def gains(self) -> tuple[float, float]:
        left, right = self.metadata["speaker_gains"]
        return (left, right)


def read_speaker_gain_reference(folder: Path) -> SpeakerGainReference:
    """Read the speaker gain reference's files back from `folder`."""
    folder = Path(folder)
    return SpeakerGainReference(
        input=_read_interleaved(folder / INPUT),
        filters={
            path: numpy.fromfile(folder / f"{path}.f32", dtype="<f4").astype(numpy.float32)
            for path in PATHS
        },
        linear=_read_interleaved(folder / LINEAR),
        expected=_read_interleaved(folder / EXPECTED),
        metadata=json.loads((folder / METADATA).read_text()),
    )
