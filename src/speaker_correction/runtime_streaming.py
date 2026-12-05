"""The streaming reference for the listening-time corrector in Rust (ADR 0002).

The timing cases (`runtime_timing`) show where the lookahead (D-07, D-33) and
the time alignment (D-05) put each sample. This reference shows the Rust core
gives the same samples when a device callback feeds it block by block: the FIR
history and the alignment's held samples carried across calls, from the
startup to the end of a finite input, with no gap and no sample twice.
`write_streaming_reference` writes it into runtime/reference/streaming/.

The four paths are all active and of unequal length: they share the lookahead,
so tap k of each sits at offset k - lookahead from the target's moment, but
each reaches its own lookback (`LOOKBACKS`). The alignment is found as the fit
finds it (`runtime_timing.fitted_alignment`) and delays the two speakers
unequally, so each speaker has its own delay, lookahead + alignment.

The input holds seeded noise on both channels from frame 0 (the startup), then
impulses on both sides of the block boundaries `BOUNDARIES` (frames that end a
block for each of `BLOCK_SIZES`): the left at the frame before the first and
the right at it, then the right before the second and the left at it. Seeded
noise then runs to the end, which ends inside a block for every block size.

The expected output is the Python system's whole-file output, `apply_linear`,
of the input followed by `latency` frames of silence (the tail), where the
latency is the larger delay. So it holds every drive frame a stream from rest
emits for the input and the tail: speaker s's drive frame n answers to the
target's moment n - delay[s], and its frames delay[s] to frames + delay[s]
answer to every moment of the input once.

Files as the linear reference's: little-endian float32, full scale 1.0,
interleaved frames left then right, the expected output computed in float64
from the float32 input and taps and rounded once. Nothing here plays. Every
input and expected output is still pre-checked (P-27) before anything is
written, and one refusal writes nothing.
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
from speaker_correction.runtime_timing import Case, fitted_alignment
from speaker_correction.simulation import PATHS, SAMPLE_RATE, LinearFilters, apply_linear

COMMITTED = Path(__file__).resolve().parents[2] / "runtime" / "reference" / "streaming"
"""Where the committed streaming reference lives in this checkout."""

LOOKAHEAD = 6
LOOKBACKS = {
    "left_to_left": 40,
    "right_to_right": 23,
    "left_to_right": 11,
    "right_to_left": 31,
}
"""Each path's lookback: its taps are lookahead + lookback + 1 long, so the four
paths end at unequal offsets from the target's moment."""

ARRIVALS = (120, 116)
"""The first arrivals of the left and the right speaker: the right is nearer,
so the fit delays its drive by 4 and the two speakers' delays differ."""

FILTER_SEEDS = {
    "left_to_left": 3380,
    "right_to_right": 3381,
    "left_to_right": 3382,
    "right_to_left": 3383,
}
PEAKS = {
    "left_to_left": (0, 0.7),
    "right_to_right": (0, -0.6),
    "left_to_right": (2, -0.25),
    "right_to_left": (5, 0.3),
}
"""Each path's largest tap, (offset from the target's moment, value)."""

BLOCK_SIZES = (64, 192, 480)
"""Device buffer sizes the stream is cut into: 64 to 256 samples (runtime.md,
Latency) and 10 ms at 48 kHz."""

PARTITION = (1, 64, 333, 7, 480, 2, 128, 5)
"""A changing partition, cycled: a block of each size in turn."""

BOUNDARIES = (960, 1920)
"""Frames that start a block for every one of `BLOCK_SIZES` (multiples of
their least common multiple, 960)."""

IMPULSE_AMPLITUDE = 0.5
IMPULSES = (
    ("left", BOUNDARIES[0] - 1),
    ("right", BOUNDARIES[0]),
    ("right", BOUNDARIES[1] - 1),
    ("left", BOUNDARIES[1]),
)
"""(channel, frame) of each input impulse: one either side of each boundary."""

NOISE = ((0, 448), (2048, 2900))
"""The spans of seeded noise on both channels: from the startup, and to the end."""

NOISE_RMS = 0.1
INPUT_SEEDS = (3384, 3385)
FRAMES = NOISE[1][1]

CASE = Case(
    lookahead=LOOKAHEAD,
    lookback=max(LOOKBACKS.values()),
    arrivals=ARRIVALS,
    about="the streaming reference",
)

FILES = (INPUT, *(f"{name}.f32" for name in PATHS), EXPECTED, METADATA)


def generate_input() -> numpy.ndarray:
    """The stereo input (2, frames) as float32."""
    signal = numpy.zeros((2, FRAMES))
    for channel, seed in enumerate(INPUT_SEEDS):
        rng = numpy.random.default_rng(seed)
        for start, end in NOISE:
            signal[channel, start:end] = rng.normal(scale=NOISE_RMS, size=end - start)
    for channel, frame in IMPULSES:
        signal[CHANNELS.index(channel), frame] = IMPULSE_AMPLITUDE
    return signal.astype(numpy.float32)


def generate_filters() -> dict[str, numpy.ndarray]:
    """The four paths as float32 taps, each lookahead + its lookback + 1 long,
    peaking at its `PEAKS` offset and decaying either side."""
    filters = {}
    for name in PATHS:
        offsets = numpy.arange(-LOOKAHEAD, LOOKBACKS[name] + 1)
        rng = numpy.random.default_rng(FILTER_SEEDS[name])
        peak_offset, peak = PEAKS[name]
        taps = rng.normal(scale=0.12, size=offsets.size) * numpy.exp(
            -numpy.abs(offsets - peak_offset) / 8
        )
        taps[LOOKAHEAD + peak_offset] = peak
        filters[name] = taps.astype(numpy.float32)
    return filters


def linear_filters(filters: dict[str, numpy.ndarray], alignment) -> LinearFilters:
    return LinearFilters(
        **{name: filters[name].astype(numpy.float64) for name in PATHS},
        lookahead=LOOKAHEAD,
        sample_rate=SAMPLE_RATE,
        alignment=alignment,
    )


def delays(alignment) -> list[int]:
    """Each speaker's delay: the lookahead plus its alignment."""
    return [LOOKAHEAD + delay for delay in alignment]


def compute_expected(signal: numpy.ndarray, filters: LinearFilters, tail: int) -> numpy.ndarray:
    """The Python system's whole-file drives for the input followed by `tail`
    frames of silence, rounded to float32 once."""
    padded = numpy.concatenate([signal, numpy.zeros((2, tail), dtype=signal.dtype)], axis=1)
    return apply_linear(padded.astype(numpy.float64), filters).astype(numpy.float32)


def _metadata(filters: dict[str, numpy.ndarray], arrivals, alignment) -> dict:
    speaker_delays = delays(alignment)
    tail = max(speaker_delays)
    return {
        "about": "Streaming reference for the Rust linear filters (ADR 0002): the Python "
        "system's whole-file apply_linear output, to be matched by the Rust core fed in "
        "blocks. Not for playback.",
        "regenerate": REGENERATE,
        "generator": "speaker_correction.runtime_streaming",
        "sample_format": "float32 little-endian",
        "full_scale": 1.0,
        "layout": "interleaved frames",
        "channels": list(CHANNELS),
        "sample_rate": SAMPLE_RATE,
        "frames": FRAMES,
        "input": INPUT,
        "expected": EXPECTED,
        "lookahead": LOOKAHEAD,
        "lookback": max(LOOKBACKS.values()),
        "paths": {
            path: {
                "file": f"{path}.f32",
                "taps": int(filters[path].size),
                "offsets": [-LOOKAHEAD, LOOKBACKS[path]],
                "seed": FILTER_SEEDS[path],
                "peak_offset": PEAKS[path][0],
                "peak": PEAKS[path][1],
            }
            for path in PATHS
        },
        "offsets_note": "tap k of each path sits at offset k - lookahead from the "
        "target's moment; the paths share the lookahead and end at unequal offsets",
        "arrival_times": list(arrivals),
        "alignment": list(alignment),
        "delays": speaker_delays,
        "delays_note": "lookahead + alignment: speaker s's drive frame n answers to "
        "the target's moment n - delays[s]",
        "latency": tail,
        "tail": tail,
        "emitted": FRAMES + tail,
        "emitted_note": "the drive frames a stream from rest emits for the input and "
        "then tail frames of silence: expected.f32 holds them all, apply_linear of the "
        "input followed by the tail",
        "rust_output_origin": 0,
        "rust_output_origin_note": "Rust output frame n, streamed from rest from input "
        "frame 0, is drive frame n",
        "startup": list(alignment),
        "startup_note": "speaker s's first startup[s] drive frames are silent whatever the input",
        "valid": [[delay, FRAMES + delay] for delay in speaker_delays],
        "valid_note": "speaker s's drive frames from delays[s] to frames + delays[s] "
        "answer to the target's moments 0 to frames, each once",
        "block_sizes": list(BLOCK_SIZES),
        "partition": list(PARTITION),
        "partition_note": "a changing partition: block sizes taken in turn, cycled",
        "boundaries": list(BOUNDARIES),
        "boundaries_note": "frames that start a block for every one of block_sizes",
        "impulses": [
            {"channel": channel, "frame": frame, "amplitude": IMPULSE_AMPLITUDE}
            for channel, frame in IMPULSES
        ],
        "seeded": {
            "spans": [list(span) for span in NOISE],
            "rms": NOISE_RMS,
            "seeds": list(INPUT_SEEDS),
        },
        "tolerance": TOLERANCE,
        "tolerance_note": "largest absolute difference allowed between a Rust output "
        "sample and the expected one",
    }


def write_streaming_reference(folder: Path) -> list[Path]:
    """Generate the streaming reference and write its files into `folder`. The
    input and the expected output must pass the pre-check (P-27), or nothing
    is written."""
    signal = generate_input()
    filters = generate_filters()
    arrivals, alignment = fitted_alignment(CASE)
    tail = max(delays(alignment))
    expected = compute_expected(signal, linear_filters(filters, alignment), tail)
    for what, samples in (("input", signal), ("expected output", expected)):
        verdict = precheck(samples.T, SAMPLE_RATE)
        if not verdict.plays:
            raise ValueError(f"the streaming {what} fails the pre-check: {verdict}")
    contents = {
        INPUT: _interleaved(signal),
        **{f"{path}.f32": filters[path].astype("<f4").tobytes() for path in PATHS},
        EXPECTED: _interleaved(expected),
        METADATA: (json.dumps(_metadata(filters, arrivals, alignment), indent=2) + "\n").encode(),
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
class StreamingReference:
    """The streaming reference read back: input (2, frames) and expected
    (2, frames + tail) float32, the four paths' float32 taps, and the metadata."""

    input: numpy.ndarray
    filters: dict[str, numpy.ndarray]
    expected: numpy.ndarray
    metadata: dict

    @property
    def alignment(self) -> tuple[int, int]:
        left, right = self.metadata["alignment"]
        return (left, right)


def read_streaming_reference(folder: Path) -> StreamingReference:
    """Read the streaming reference's files back from `folder`."""
    folder = Path(folder)
    return StreamingReference(
        input=_read_interleaved(folder / INPUT),
        filters={
            path: numpy.fromfile(folder / f"{path}.f32", dtype="<f4").astype(numpy.float32)
            for path in PATHS
        },
        expected=_read_interleaved(folder / EXPECTED),
        metadata=json.loads((folder / METADATA).read_text()),
    )
