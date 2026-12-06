"""The export reference for the listening-time corrector in Rust (ADR 0002).

The other references hand the Rust core its taps as float32 files written for
the test. This one hands it a real runtime export (runtime/export-format.md):
the four linear paths that the Stage 1 pipeline fits to two generated rooms,
the speakers aligned first (`runtime_export.fit_generated`, the fit
`speaker-correction export-runtime` exports), written by `export_linear`
into `export/`. The Rust loader reads that folder as the runtime would, every
check of the format included, and the filters it builds must give the Python
system's output.

Beside the export: a held-out generated stereo input (`input.f32`, its own
seed), and `expected.f32`, the Python system's whole-file output,
`apply_linear` of the input followed by `latency` frames of silence (the
tail), with the exported float64 taps. So it holds every drive frame a stream
from rest emits. The Rust core filters in float32: it rounds each tap once
on load, and its output is compared within `TOLERANCE`. `metadata.json`
records the export's rate, timing, delays, latency and identity, and how far
the float32 taps move the output.

Files as the linear reference's: little-endian float32, full scale 1.0,
interleaved frames left then right, the expected output computed in float64
from the float32 input and rounded once. `write_export_reference` writes them
into runtime/reference/export-linear/. Nothing here plays. The input and the
expected output are still pre-checked (P-27) before anything is written, and
one refusal writes nothing.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy

from speaker_correction.precheck import precheck
from speaker_correction.runtime_export import (
    MANIFEST,
    SUFFIX,
    export_linear,
    fit_generated,
    read_runtime_export,
)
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
from speaker_correction.simulation import PATHS, LinearFilters, apply_linear, generate_stereo_input

COMMITTED = Path(__file__).resolve().parents[2] / "runtime" / "reference" / "export-linear"
"""Where the committed export reference lives in this checkout."""

EXPORT = "export"
"""The export's own folder inside the reference: exactly what
`speaker-correction export-runtime` writes."""

EXPORT_FILES = (MANIFEST, *(f"{name}{SUFFIX}" for name in PATHS))
FILES = (INPUT, EXPECTED, METADATA)

SEED = 0
"""The generated fit's seed (`fit_generated`'s default): its rooms are seeds 0
and 1, its fitting input seed 2."""

INPUT_SEED = 342
"""The held-out input's seed: not one the fit saw."""

FRAMES = 4800
"""0.1 s at 48 kHz: long enough for the 481-tap paths to fill many times and
to end inside a block for each of `BLOCK_SIZES`."""

INPUT_RMS = 0.05
"""Low enough that white noise, with its energy high in the tweeter band, passes
the tweeter's fast sustained limit (P-28) on both speakers after the filters."""
BLOCK_SIZES = (64, 192, 480)
PARTITION = (1, 64, 333, 7, 480, 2, 128, 5)


def generate_input() -> numpy.ndarray:
    """The held-out stereo input (2, FRAMES), float32: independent seeded
    noise on each channel."""
    return generate_stereo_input(INPUT_SEED, frames=FRAMES, rms=INPUT_RMS).astype(numpy.float32)


def generated_filters() -> tuple[LinearFilters, dict]:
    """The Stage 1 fit exported here, and the configuration that makes it."""
    fit = fit_generated(seed=SEED)
    return fit.filters, fit.configuration


def padded(signal: numpy.ndarray, tail: int) -> numpy.ndarray:
    """The input followed by `tail` frames of silence, in float64."""
    silence = numpy.zeros((2, tail), dtype=signal.dtype)
    return numpy.concatenate([signal, silence], axis=1).astype(numpy.float64)


def latency(filters: LinearFilters) -> int:
    return filters.lookahead + max(filters.alignment)


def float32_taps(filters: LinearFilters) -> LinearFilters:
    """The same filters with each tap rounded once to float32, as the Rust core
    holds them."""
    return LinearFilters(
        **{
            name: getattr(filters, name).astype(numpy.float32).astype(numpy.float64)
            for name in PATHS
        },
        lookahead=filters.lookahead,
        sample_rate=filters.sample_rate,
        alignment=filters.alignment,
    )


def compute_expected(signal: numpy.ndarray, filters: LinearFilters) -> numpy.ndarray:
    """The Python system's whole-file drives for the input and its tail, from
    the exported float64 taps, rounded to float32 once."""
    return apply_linear(padded(signal, latency(filters)), filters).astype(numpy.float32)


def _metadata(filters: LinearFilters, configuration_id: str, rounding: float) -> dict:
    tail = latency(filters)
    return {
        "about": "Export reference for the Rust corrector (ADR 0002): a generated Stage 1 "
        "linear fit in the runtime export format (export/), a held-out input and the "
        "Python system's apply_linear output, to be matched by the Rust core loading the "
        "export. Not for playback.",
        "regenerate": REGENERATE,
        "generator": "speaker_correction.runtime_export_reference",
        "export": f"{EXPORT}/",
        "export_note": "written by runtime_export.export_linear from runtime_export."
        "fit_generated(seed=0), as `speaker-correction export-runtime` writes it; "
        "see runtime/export-format.md",
        "configuration_id": configuration_id,
        "sample_format": "float32 little-endian",
        "full_scale": 1.0,
        "layout": "interleaved frames",
        "channels": list(CHANNELS),
        "sample_rate": filters.sample_rate,
        "frames": FRAMES,
        "input": INPUT,
        "input_seed": INPUT_SEED,
        "input_rms": INPUT_RMS,
        "expected": EXPECTED,
        "lookahead": filters.lookahead,
        "lookback": filters.lookback,
        "alignment": list(filters.alignment),
        "taps": {name: int(getattr(filters, name).size) for name in PATHS},
        "delays": [filters.lookahead + a for a in filters.alignment],
        "latency": tail,
        "latency_ms": tail / filters.sample_rate * 1000,
        "tail": tail,
        "emitted": FRAMES + tail,
        "emitted_note": "expected.f32 holds every drive frame a stream from rest emits "
        "for the input and then tail frames of silence",
        "rust_output_origin": 0,
        "block_sizes": list(BLOCK_SIZES),
        "partition": list(PARTITION),
        "float32_taps_difference": rounding,
        "float32_taps_note": "largest absolute difference between apply_linear with the "
        "exported float64 taps and with each tap rounded once to float32, as the Rust "
        "core holds them",
        "tolerance": TOLERANCE,
        "tolerance_note": "largest absolute difference allowed between a Rust output "
        "sample and the expected one",
    }


def write_export_reference(folder: Path) -> list[Path]:
    """Fit, export and write the export reference into `folder`. The input and
    the expected output must pass the pre-check (P-27), and the float32 taps
    must stay within the tolerance, or nothing is written."""
    signal = generate_input()
    filters, configuration = generated_filters()
    expected = compute_expected(signal, filters)
    rounded = apply_linear(padded(signal, latency(filters)), float32_taps(filters))
    rounding = float(numpy.abs(rounded - expected.astype(numpy.float64)).max())
    if rounding > TOLERANCE / 2:
        raise ValueError(
            f"float32 taps move the output by {rounding:.3g}, more than half the tolerance"
        )
    for what, samples in (("input", signal), ("expected output", expected)):
        verdict = precheck(samples.T, filters.sample_rate)
        if not verdict.plays:
            raise ValueError(f"the export reference {what} fails the pre-check: {verdict}")

    folder = Path(folder)
    written = export_linear(filters, folder / EXPORT, configuration=configuration)
    exported = read_runtime_export(folder / EXPORT)
    contents = {
        INPUT: _interleaved(signal),
        EXPECTED: _interleaved(expected),
        METADATA: (
            json.dumps(_metadata(filters, exported.configuration_id, rounding), indent=2) + "\n"
        ).encode(),
    }
    for file in FILES:
        path = folder / file
        path.write_bytes(contents[file])
        written.append(path)
    return written


@dataclass(frozen=True)
class ExportReference:
    """The export reference read back: the export as `read_runtime_export`
    reads it, the input (2, frames) and expected (2, frames + tail) float32,
    and the metadata."""

    filters: LinearFilters
    configuration_id: str
    input: numpy.ndarray
    expected: numpy.ndarray
    metadata: dict


def read_export_reference(folder: Path) -> ExportReference:
    """Read the export reference back from `folder`."""
    folder = Path(folder)
    exported = read_runtime_export(folder / EXPORT)
    return ExportReference(
        filters=exported.filters,
        configuration_id=exported.configuration_id,
        input=_read_interleaved(folder / INPUT),
        expected=_read_interleaved(folder / EXPECTED),
        metadata=json.loads((folder / METADATA).read_text()),
    )
