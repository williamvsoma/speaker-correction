"""Reference files for the listening-time corrector in Rust (ADR 0002).

Each Rust part is tested against files of the Python system's output for the
same input, sample for sample, within a stated tolerance; the Python system
stays the reference. `write_reference` writes the first set, for the linear
filters, into runtime/reference/linear/:

- `input.f32`: a fixed generated stereo input. The left channel is an impulse
  of `IMPULSE_AMPLITUDE` at frame 0, silence to `SEEDED_START`, then seeded
  white noise; the right channel is seeded white noise throughout.
- `left_to_left.f32`, `right_to_right.f32`, `left_to_right.f32`,
  `right_to_left.f32`: the four-path filter fixture (D-14). Only left_to_left
  is active, with distinct seeded taps; the other three are zeros of the same
  length.
- `expected.f32`: `apply_linear` of the input through the four filters, the
  drives (left, right).
- `metadata.json`: what the files hold and how they compare.

Samples are 32-bit IEEE floats, little-endian, full scale at 1.0. The input
and the expected output are interleaved frames, left then right. The input and
the taps are rounded to float32 first, and the expected output is computed in
float64 from those exact values, then rounded to float32 once. Output frame n
answers to input frame n: no alignment (0, 0), and the lookahead is the
filter's own convention (`LinearFilters`), not a shift of the files. A Rust
output sample matches when it is within `TOLERANCE` of the expected one.

Nothing here plays: the files are for tests. They are still checked with the
pre-check (P-27) before they are written, so that no signal this code supplies
could fail it.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy

from speaker_correction.precheck import precheck
from speaker_correction.simulation import PATHS, SAMPLE_RATE, LinearFilters, apply_linear

COMMITTED = Path(__file__).resolve().parents[2] / "runtime" / "reference" / "linear"
"""Where the committed reference files live in this checkout."""

FOLDER = Path("runtime") / "reference" / "linear"
"""The same, relative to the top of a checkout."""

REGENERATE = "uv run speaker-correction runtime-reference"

TOLERANCE = 1e-6
"""The largest absolute difference, at full scale 1.0, between a Rust output
sample and the expected one: about -120 dBFS, under a 24-bit step at the
converter (1.2e-7 is 2^-23), allowing a float32 rounding either side and the
float32 arithmetic of the Rust filter."""

TAPS = 48
LOOKAHEAD = 8
FILTER_SEED = 333
INPUT_SEED = 334
IMPULSE_AMPLITUDE = 0.5
"""A power of two, so 0.5 times a float32 tap is exact and the impulse's output
is the taps themselves, halved."""

SEEDED_START = 64
"""Where the left channel's seeded noise starts: after the impulse has rung
through every tap."""

SEEDED_FRAMES = 2048
SEEDED_RMS = 0.1

INPUT = "input.f32"
EXPECTED = "expected.f32"
METADATA = "metadata.json"
FILES = (INPUT, *(f"{name}.f32" for name in PATHS), EXPECTED, METADATA)


@dataclass(frozen=True)
class Reference:
    """The reference files read back: input and expected (2, frames) float32,
    and the four paths' float32 taps by name."""

    input: numpy.ndarray
    filters: dict[str, numpy.ndarray]
    expected: numpy.ndarray
    sample_rate: int
    lookahead: int
    seeded_start: int

    @property
    def frames(self) -> int:
        return self.input.shape[1]


def generate_input() -> numpy.ndarray:
    """The fixed stereo input (2, frames) as float32."""
    rng = numpy.random.default_rng(INPUT_SEED)
    frames = SEEDED_START + SEEDED_FRAMES
    signal = numpy.zeros((2, frames))
    signal[0, 0] = IMPULSE_AMPLITUDE
    signal[0, SEEDED_START:] = rng.normal(scale=SEEDED_RMS, size=SEEDED_FRAMES)
    signal[1] = rng.normal(scale=SEEDED_RMS, size=frames)
    return signal.astype(numpy.float32)


def generate_filters() -> dict[str, numpy.ndarray]:
    """The four paths' float32 taps: left_to_left a seeded filter peaking at
    the lookahead and decaying either side, the other three zeros."""
    rng = numpy.random.default_rng(FILTER_SEED)
    offsets = numpy.arange(TAPS) - LOOKAHEAD
    taps = rng.normal(scale=0.25, size=TAPS) * numpy.exp(-numpy.abs(offsets) / 12)
    taps[LOOKAHEAD] = 0.8
    filters = {name: numpy.zeros(TAPS, dtype=numpy.float32) for name in PATHS}
    filters["left_to_left"] = taps.astype(numpy.float32)
    return filters


def compute_expected(signal: numpy.ndarray, filters: dict[str, numpy.ndarray]) -> numpy.ndarray:
    """The Python system's drives for the input, rounded to float32 once."""
    linear = LinearFilters(
        **{name: filters[name].astype(numpy.float64) for name in PATHS},
        lookahead=LOOKAHEAD,
        sample_rate=SAMPLE_RATE,
    )
    return apply_linear(signal.astype(numpy.float64), linear).astype(numpy.float32)


def _interleaved(signal: numpy.ndarray) -> bytes:
    return numpy.ascontiguousarray(signal.T).astype("<f4").tobytes()


def _metadata(frames: int) -> dict:
    return {
        "about": "Reference for the Rust linear filters (ADR 0002): the Python "
        "system's apply_linear output for this input. Not for playback.",
        "regenerate": REGENERATE,
        "generator": "speaker_correction.runtime_reference",
        "sample_format": "float32 little-endian",
        "full_scale": 1.0,
        "layout": "interleaved frames",
        "channels": ["left", "right"],
        "sample_rate": SAMPLE_RATE,
        "frames": frames,
        "input": INPUT,
        "expected": EXPECTED,
        "alignment": [0, 0],
        "alignment_note": "output frame n answers to input frame n; the lookahead "
        "is the filter's own and does not shift the files",
        "lookahead": LOOKAHEAD,
        "paths": {
            name: {
                "file": f"{name}.f32",
                "input": name.split("_to_")[0],
                "speaker": name.split("_to_")[1],
                "taps": TAPS,
                "active": name == "left_to_left",
            }
            for name in PATHS
        },
        "impulse": {"channel": "left", "frame": 0, "amplitude": IMPULSE_AMPLITUDE},
        "seeded": {
            "left": {"start": SEEDED_START, "frames": SEEDED_FRAMES},
            "right": {"start": 0, "frames": frames},
            "rms": SEEDED_RMS,
            "seed": INPUT_SEED,
        },
        "filter_seed": FILTER_SEED,
        "tolerance": TOLERANCE,
        "tolerance_note": "largest absolute difference allowed between a Rust "
        "output sample and the expected one",
    }


def write_reference(folder: Path) -> list[Path]:
    """Generate the reference and write its files into `folder`. The input and
    the expected output must pass the pre-check (P-27), or nothing is written."""
    signal = generate_input()
    filters = generate_filters()
    expected = compute_expected(signal, filters)
    for what, samples in (("input", signal), ("expected output", expected)):
        verdict = precheck(samples.T, SAMPLE_RATE)
        if not verdict.plays:
            raise ValueError(f"the reference {what} fails the pre-check: {verdict}")

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    contents = {
        INPUT: _interleaved(signal),
        **{f"{name}.f32": filters[name].astype("<f4").tobytes() for name in PATHS},
        EXPECTED: _interleaved(expected),
        METADATA: (json.dumps(_metadata(signal.shape[1]), indent=2) + "\n").encode(),
    }
    written = []
    for name in FILES:
        path = folder / name
        path.write_bytes(contents[name])
        written.append(path)
    return written


def _read_interleaved(path: Path) -> numpy.ndarray:
    return numpy.fromfile(path, dtype="<f4").reshape(-1, 2).T.astype(numpy.float32)


def read_reference(folder: Path) -> Reference:
    """Read the reference files in `folder` back."""
    folder = Path(folder)
    metadata = json.loads((folder / METADATA).read_text())
    return Reference(
        input=_read_interleaved(folder / INPUT),
        filters={
            name: numpy.fromfile(folder / f"{name}.f32", dtype="<f4").astype(numpy.float32)
            for name in PATHS
        },
        expected=_read_interleaved(folder / EXPECTED),
        sample_rate=metadata["sample_rate"],
        lookahead=metadata["lookahead"],
        seeded_start=metadata["seeded"]["left"]["start"],
    )

