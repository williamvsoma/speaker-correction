"""The bypass reference for the listening-time corrector in Rust (ADR 0002).

The menu-bar toggle switches the correction on and off while the stereo
stream stays open: off means bypass, not silence (ADR 0002, R-15). Bypass
plays the plain stereo input, the music after the digital volume (D-21), each
channel to its own speaker, delayed by the lookahead and nothing more: the
Python system's own bypass, `no_stereo_correction(lookahead)`, as the scoring
uses it. `write_bypass_reference` writes the reference into
runtime/reference/bypass/.

The generated case: a seeded noise source on both channels, through a digital
volume of `VOLUME_DB`, is the input the corrector reads. The four paths and the
fit's alignment are the streaming reference's (`runtime_streaming`), so the two
speakers' delays differ. Three outputs, each of the input followed by
`latency` frames of silence (the tail), frame n being drive frame n of a
stream from rest:

- expected.f32: corrected, `apply_linear` with the four paths;
- bypass.f32: uncorrected, speaker s's frame n being input frame
  n - lookahead of its own channel, bit for bit (`no_stereo_correction`);
- switched.f32: a stream switched off at drive frame `SWITCHES[0]` and on
  again at `SWITCHES[1]`: expected before the first and from the second,
  bypass between.

Files as the linear reference's: little-endian float32, full scale 1.0,
interleaved frames left then right. Nothing here plays. Every input and output
is still pre-checked (P-27) before anything is written, and one refusal
writes nothing.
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
    BLOCK_SIZES,
    CASE,
    LOOKAHEAD,
    PARTITION,
    delays,
    generate_filters,
    linear_filters,
)
from speaker_correction.runtime_timing import fitted_alignment
from speaker_correction.simulation import (
    PATHS,
    SAMPLE_RATE,
    LinearFilters,
    apply_linear,
    no_stereo_correction,
)

COMMITTED = Path(__file__).resolve().parents[2] / "runtime" / "reference" / "bypass"
"""Where the committed bypass reference lives in this checkout."""

BYPASS = "bypass.f32"
SWITCHED = "switched.f32"

FRAMES = 2900
SOURCE_RMS = 0.2
SOURCE_SEEDS = (3470, 3471)
VOLUME_DB = -6.0
"""The digital volume before the corrector (D-21): the input is the source at
this gain, rounded to float32."""

SWITCHES = (960, 1920)
"""Drive frames at which the stream is switched off, then on again: each
starts a block for block sizes 64, 192 and 480."""

FILES = (INPUT, *(f"{name}.f32" for name in PATHS), EXPECTED, BYPASS, SWITCHED, METADATA)


def generate_source() -> numpy.ndarray:
    """The music before the volume: seeded noise (2, frames), float64."""
    return numpy.stack(
        [
            numpy.random.default_rng(seed).normal(scale=SOURCE_RMS, size=FRAMES)
            for seed in SOURCE_SEEDS
        ]
    )


def volume_gain() -> float:
    return 10 ** (VOLUME_DB / 20)


def generate_input() -> numpy.ndarray:
    """The input the corrector reads: the source after the volume, float32."""
    return (generate_source() * volume_gain()).astype(numpy.float32)


def bypass_filters() -> LinearFilters:
    """The Python system's bypass: each channel to its own speaker, delayed by
    the lookahead, nothing across, no alignment."""
    return no_stereo_correction(LOOKAHEAD)


def _with_tail(signal: numpy.ndarray, tail: int) -> numpy.ndarray:
    padded = numpy.concatenate([signal, numpy.zeros((2, tail), dtype=signal.dtype)], axis=1)
    return padded.astype(numpy.float64)


def delayed_input(signal: numpy.ndarray, tail: int) -> numpy.ndarray:
    """The bypass of the input and the tail, exactly: each channel's input
    frame n at drive frame n + lookahead, silence before. `apply_linear` with
    `bypass_filters()` gives the same samples within FFT rounding (1e-16); this
    gives them bit for bit, as the Rust core passes them."""
    padded = _with_tail(signal, tail).astype(numpy.float32)
    delayed = numpy.zeros_like(padded)
    delayed[:, LOOKAHEAD:] = padded[:, : padded.shape[1] - LOOKAHEAD]
    return delayed


def compute_outputs(
    signal: numpy.ndarray, filters: LinearFilters, tail: int
) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
    """(expected, bypass, switched) float32, each of the input and the tail."""
    padded = _with_tail(signal, tail)
    expected = apply_linear(padded, filters).astype(numpy.float32)
    bypass = delayed_input(signal, tail)
    off, on = SWITCHES
    switched = expected.copy()
    switched[:, off:on] = bypass[:, off:on]
    return expected, bypass, switched


def _metadata(arrivals, alignment, tail: int) -> dict:
    speaker_delays = delays(alignment)
    off, on = SWITCHES
    return {
        "about": "Bypass reference for the Rust corrector (ADR 0002): the Python system's "
        "corrected and uncorrected output of one input, and a stream switched off and on "
        "again, to be matched by the Rust core. Not for playback.",
        "regenerate": REGENERATE,
        "generator": "speaker_correction.runtime_bypass",
        "sample_format": "float32 little-endian",
        "full_scale": 1.0,
        "layout": "interleaved frames",
        "channels": list(CHANNELS),
        "sample_rate": SAMPLE_RATE,
        "frames": FRAMES,
        "input": INPUT,
        "source": {"rms": SOURCE_RMS, "seeds": list(SOURCE_SEEDS)},
        "volume_db": VOLUME_DB,
        "input_note": "the plain volume-adjusted input: the seeded source at volume_db "
        "(D-21), rounded to float32, as the corrector reads it",
        "paths": {path: f"{path}.f32" for path in PATHS},
        "paths_note": "the streaming reference's four paths",
        "lookahead": LOOKAHEAD,
        "arrival_times": list(arrivals),
        "alignment": list(alignment),
        "delays": speaker_delays,
        "latency": tail,
        "tail": tail,
        "emitted": FRAMES + tail,
        "expected": EXPECTED,
        "expected_note": "corrected: apply_linear of the input and the tail; speaker s's "
        "drive frame n answers to the target's moment n - delays[s]",
        "bypass": BYPASS,
        "bypass_delay": LOOKAHEAD,
        "bypass_note": "uncorrected: speaker s's drive frame n is input frame "
        "n - bypass_delay of its own channel, bit for bit, silence before; the Python "
        "system's no_stereo_correction(lookahead), whose apply_linear gives the same "
        "samples within FFT rounding",
        "switched": SWITCHED,
        "block_sizes": list(BLOCK_SIZES),
        "partition": list(PARTITION),
        "partition_note": "a changing partition: block sizes taken in turn, cycled",
        "switches": [{"frame": off, "to": "off"}, {"frame": on, "to": "on"}],
        "switched_note": "a stream switched off at the first switch's drive frame and on "
        "at the second's: expected before the first and from the second, bypass between",
        "switch_timing": "a switch takes effect at the next block boundary: the whole "
        "block starting at its frame is bypass (off) or corrected (on); the filters run "
        "through bypass, so corrected frames after it are the whole-file ones",
        "skipped_at_off": [delay - LOOKAHEAD for delay in speaker_delays],
        "repeated_at_on": [delay - LOOKAHEAD for delay in speaker_delays],
        "moments_note": "at the off switch speaker s jumps from moment n - delays[s] to "
        "n - bypass_delay, so its alignment's moments are not played; at the on switch "
        "they are played twice",
        "tolerance": TOLERANCE,
    }


def write_bypass_reference(folder: Path) -> list[Path]:
    """Generate the bypass reference and write its files into `folder`. The
    input and every output must pass the pre-check (P-27), or nothing is
    written."""
    signal = generate_input()
    filters = generate_filters()
    arrivals, alignment = fitted_alignment(CASE)
    tail = max(delays(alignment))
    expected, bypass, switched = compute_outputs(signal, linear_filters(filters, alignment), tail)
    for what, samples in (
        ("input", signal),
        ("expected output", expected),
        ("bypass output", bypass),
        ("switched output", switched),
    ):
        verdict = precheck(samples.T, SAMPLE_RATE)
        if not verdict.plays:
            raise ValueError(f"the bypass reference's {what} fails the pre-check: {verdict}")
    contents = {
        INPUT: _interleaved(signal),
        **{f"{path}.f32": filters[path].astype("<f4").tobytes() for path in PATHS},
        EXPECTED: _interleaved(expected),
        BYPASS: _interleaved(bypass),
        SWITCHED: _interleaved(switched),
        METADATA: (json.dumps(_metadata(arrivals, alignment, tail), indent=2) + "\n").encode(),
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
class BypassReference:
    """The bypass reference read back: input (2, frames), expected, bypass and
    switched (2, frames + tail) float32, the four paths' taps, the metadata."""

    input: numpy.ndarray
    filters: dict[str, numpy.ndarray]
    expected: numpy.ndarray
    bypass: numpy.ndarray
    switched: numpy.ndarray
    metadata: dict

    @property
    def alignment(self) -> tuple[int, int]:
        left, right = self.metadata["alignment"]
        return (left, right)


def read_bypass_reference(folder: Path) -> BypassReference:
    """Read the bypass reference's files back from `folder`."""
    folder = Path(folder)
    return BypassReference(
        input=_read_interleaved(folder / INPUT),
        filters={
            path: numpy.fromfile(folder / f"{path}.f32", dtype="<f4").astype(numpy.float32)
            for path in PATHS
        },
        expected=_read_interleaved(folder / EXPECTED),
        bypass=_read_interleaved(folder / BYPASS),
        switched=_read_interleaved(folder / SWITCHED),
        metadata=json.loads((folder / METADATA).read_text()),
    )
