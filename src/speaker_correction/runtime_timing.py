"""Timing reference files for the listening-time corrector in Rust (ADR 0002).

The linear reference (`runtime_reference`) checks the four filters' arithmetic
with no time alignment. These cases check the timing: the lookahead (D-07,
D-33) and the time alignment (D-05) as the Python system applies them, so the
Rust path can be shown to keep every sample where the Python one puts it
before the listening lookahead is chosen (Q-28). `write_timing_reference`
writes them into runtime/reference/timing/, one folder per case (`CASES`).

Each case is a `LinearFilters` with all four paths active, its own lookahead
and lookback (set independently, D-07), and a time alignment found the way the
fit finds it: `alignment.estimate_arrival_times` on generated solo takes whose
first arrivals are the case's, each with a stronger reflection after it, then
`alignment.align_speakers`. As in `fit_linear`, no alignment delay is beyond
the lookahead, so the zero-lookahead case has none.

Tap k of every path sits at offset k - lookahead from the target's moment
(`LinearFilters.offsets`): negative offsets are the lookahead, positive the
lookback. `apply_linear` delays each speaker's drive by its alignment after the
filters, once, and cuts it to the input's length. So speaker s's drive sample
n answers to the target's moment n - lookahead - alignment[s]: that sum is the
speaker's delay. Its first alignment[s] samples are silent whatever the input
(the startup), and its samples from the delay on are the valid output span,
answering to target moments 0 to frames - delay.

The input is an impulse on the left at frame 0, an impulse on the right at
`RIGHT_IMPULSE`, each ringing out in silence, then seeded noise on both
channels from `SEEDED_START`. Each impulse shows its speaker's taps, halved,
from the frame its delay predicts, and which speaker each path feeds.

Each folder holds `input.f32`, the four paths' taps, `expected.f32` (the
drives, left and right) and `metadata.json`, in the linear reference's
representation: little-endian float32, full scale 1.0, interleaved frames left
then right, the expected output computed in float64 from the float32 input and
taps and rounded once. The Rust output's sample origin is the Python span's:
Rust output frame n, streamed from rest, is drive frame n.

Nothing here plays. Every input and expected output is still pre-checked
(P-27) before anything is written, and one refusal writes nothing.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy

from speaker_correction.alignment import align_speakers, estimate_arrival_times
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
from speaker_correction.simulation import PATHS, SAMPLE_RATE, LinearFilters, apply_linear

COMMITTED = Path(__file__).resolve().parents[2] / "runtime" / "reference" / "timing"
"""Where the committed timing cases live in this checkout."""


@dataclass(frozen=True)
class Case:
    """One timing case: its lookahead and lookback in samples, and the first
    arrival of the left and the right speaker at the reference position, in
    samples, from which its alignment is found."""

    lookahead: int
    lookback: int
    arrivals: tuple[int, int]
    about: str


CASES = {
    "zero_lookahead": Case(
        lookahead=0,
        lookback=31,
        arrivals=(120, 120),
        about="no lookahead, so the fit allows no alignment delay: both drives start "
        "at the target's moment",
    ),
    "left_delayed": Case(
        lookahead=9,
        lookback=31,
        arrivals=(113, 120),
        about="the left speaker is nearer and its drive is delayed by 7; the lookback "
        "is zero_lookahead's, so only the lookahead differs from it",
    ),
    "right_delayed": Case(
        lookahead=9,
        lookback=19,
        arrivals=(120, 115),
        about="the right speaker is nearer and its drive is delayed by 5; the "
        "lookahead is left_delayed's and only the lookback differs from it",
    ),
}
"""The committed cases: zero and positive lookahead, the lookahead and the
lookback each changed alone, and each speaker the one delayed."""

FILTER_SEEDS = {
    "left_to_left": 3370,
    "right_to_right": 3371,
    "left_to_right": 3372,
    "right_to_left": 3373,
}
PEAKS = {
    "left_to_left": (0, 0.8),
    "right_to_right": (0, -0.7),
    "left_to_right": (3, -0.3),
    "right_to_left": (6, 0.25),
}
"""Each path's largest tap, (offset from the target's moment, value). The direct
paths peak at the target's moment, of opposite polarity; the cross paths later
and smaller, so a misrouted path or a shifted drive shows."""

IMPULSE_AMPLITUDE = 0.5
RIGHT_IMPULSE = 128
"""The right input's impulse: after the left one has rung out at both speakers."""

SEEDED_START = 256
"""Both channels' seeded noise starts here, after the right impulse has rung out."""

SEEDED_FRAMES = 2048
SEEDED_RMS = 0.1
INPUT_SEEDS = (3374, 3375)
FRAMES = SEEDED_START + SEEDED_FRAMES

SOLO_FRAMES = 4096
SOLO_SEED = 3376
REFLECTION = (40, 0.8)
"""The solo takes' reflection: (frames after the first arrival, gain), stronger
than the direct sound (0.5), as estimate_arrival_times must see past."""

FILES = (INPUT, *(f"{name}.f32" for name in PATHS), EXPECTED, METADATA)


def fitted_alignment(case: Case) -> tuple[tuple[int, int], tuple[int, int]]:
    """The case's (arrival times, alignment), estimated from generated solo
    takes as the fit's alignment is (D-05)."""
    rng = numpy.random.default_rng(SOLO_SEED)
    played = [rng.normal(scale=0.1, size=SOLO_FRAMES) for _ in CHANNELS]
    after, gain = REFLECTION
    observed = []
    for signal, arrival in zip(played, case.arrivals, strict=True):
        mic = numpy.zeros(SOLO_FRAMES)
        mic[arrival:] += 0.5 * signal[: SOLO_FRAMES - arrival]
        mic[arrival + after :] += gain * signal[: SOLO_FRAMES - arrival - after]
        observed.append(mic)
    arrivals = estimate_arrival_times(played, observed)
    alignment = align_speakers({"reference": arrivals}, "reference")
    if max(alignment) > case.lookahead:
        raise ValueError(
            f"an alignment of {alignment} is beyond the lookahead ({case.lookahead}), "
            f"which the fit refuses"
        )
    return (arrivals[0], arrivals[1]), (alignment[0], alignment[1])


def generate_input() -> numpy.ndarray:
    """The cases' stereo input (2, frames) as float32."""
    signal = numpy.zeros((2, FRAMES))
    signal[0, 0] = IMPULSE_AMPLITUDE
    signal[1, RIGHT_IMPULSE] = IMPULSE_AMPLITUDE
    for channel, seed in enumerate(INPUT_SEEDS):
        rng = numpy.random.default_rng(seed)
        signal[channel, SEEDED_START:] = rng.normal(scale=SEEDED_RMS, size=SEEDED_FRAMES)
    return signal.astype(numpy.float32)


def generate_filters(case: Case) -> dict[str, numpy.ndarray]:
    """The case's four paths as float32 taps, each lookahead + lookback + 1 long,
    peaking at its `PEAKS` offset and decaying either side."""
    offsets = numpy.arange(-case.lookahead, case.lookback + 1)
    filters = {}
    for name in PATHS:
        rng = numpy.random.default_rng(FILTER_SEEDS[name])
        peak_offset, peak = PEAKS[name]
        taps = rng.normal(scale=0.15, size=offsets.size) * numpy.exp(
            -numpy.abs(offsets - peak_offset) / 8
        )
        taps[case.lookahead + peak_offset] = peak
        filters[name] = taps.astype(numpy.float32)
    return filters


def linear_filters(case: Case, filters: dict[str, numpy.ndarray], alignment) -> LinearFilters:
    return LinearFilters(
        **{name: filters[name].astype(numpy.float64) for name in PATHS},
        lookahead=case.lookahead,
        sample_rate=SAMPLE_RATE,
        alignment=alignment,
    )


def compute_expected(signal: numpy.ndarray, filters: LinearFilters) -> numpy.ndarray:
    """The Python system's drives, alignment applied, rounded to float32 once."""
    return apply_linear(signal.astype(numpy.float64), filters).astype(numpy.float32)


def _metadata(name: str, case: Case, arrivals, alignment) -> dict:
    delays = [case.lookahead + delay for delay in alignment]
    return {
        "about": "Timing reference for the Rust linear filters (ADR 0002): the Python "
        "system's apply_linear output, lookahead and alignment applied. Not for playback.",
        "case": name,
        "case_note": case.about,
        "regenerate": REGENERATE,
        "generator": "speaker_correction.runtime_timing",
        "sample_format": "float32 little-endian",
        "full_scale": 1.0,
        "layout": "interleaved frames",
        "channels": list(CHANNELS),
        "sample_rate": SAMPLE_RATE,
        "frames": FRAMES,
        "input": INPUT,
        "expected": EXPECTED,
        "taps": case.lookahead + case.lookback + 1,
        "lookahead": case.lookahead,
        "lookback": case.lookback,
        "offsets": [-case.lookahead, case.lookback],
        "offsets_note": "tap k sits at offset k - lookahead from the target's moment: "
        "negative offsets are the lookahead, positive the lookback",
        "arrival_times": list(arrivals),
        "alignment": list(alignment),
        "alignment_note": "the delay of the left then the right speaker's drive after "
        "the filters, applied once, from align_speakers of the arrival times",
        "delays": delays,
        "delays_note": "lookahead + alignment: speaker s's drive sample n answers to "
        "the target's moment n - delays[s]",
        "python_span": [0, FRAMES],
        "python_span_note": "apply_linear's drives cover drive frames 0 to frames, "
        "cut to the input's length",
        "rust_output_origin": 0,
        "rust_output_origin_note": "Rust output frame n, streamed from rest from input "
        "frame 0, is drive frame n",
        "startup": list(alignment),
        "startup_note": "speaker s's first startup[s] drive samples are silent whatever the input",
        "valid": [[delay, FRAMES] for delay in delays],
        "valid_note": "speaker s's drive frames from delays[s] to frames answer to the "
        "target's moments 0 to frames - delays[s]",
        "impulses": {
            "left": {"frame": 0, "amplitude": IMPULSE_AMPLITUDE},
            "right": {"frame": RIGHT_IMPULSE, "amplitude": IMPULSE_AMPLITUDE},
        },
        "seeded": {
            "start": SEEDED_START,
            "frames": SEEDED_FRAMES,
            "rms": SEEDED_RMS,
            "seeds": list(INPUT_SEEDS),
        },
        "paths": {
            path: {
                "file": f"{path}.f32",
                "input": path.split("_to_")[0],
                "speaker": path.split("_to_")[1],
                "seed": FILTER_SEEDS[path],
                "peak_offset": PEAKS[path][0],
                "peak": PEAKS[path][1],
            }
            for path in PATHS
        },
        "tolerance": TOLERANCE,
        "tolerance_note": "largest absolute difference allowed between a Rust output "
        "sample and the expected one",
    }


def write_timing_reference(folder: Path) -> list[Path]:
    """Generate every case and write its files into `folder`/<case>/. Every
    input and expected output must pass the pre-check (P-27), or nothing is
    written."""
    signal = generate_input()
    contents = {}
    for name, case in CASES.items():
        arrivals, alignment = fitted_alignment(case)
        filters = generate_filters(case)
        expected = compute_expected(signal, linear_filters(case, filters, alignment))
        for what, samples in (("input", signal), ("expected output", expected)):
            verdict = precheck(samples.T, SAMPLE_RATE)
            if not verdict.plays:
                raise ValueError(f"the {name} timing {what} fails the pre-check: {verdict}")
        contents[name] = {
            INPUT: _interleaved(signal),
            **{f"{path}.f32": filters[path].astype("<f4").tobytes() for path in PATHS},
            EXPECTED: _interleaved(expected),
            METADATA: (
                json.dumps(_metadata(name, case, arrivals, alignment), indent=2) + "\n"
            ).encode(),
        }

    written = []
    for name in CASES:
        case_folder = Path(folder) / name
        case_folder.mkdir(parents=True, exist_ok=True)
        for file in FILES:
            path = case_folder / file
            path.write_bytes(contents[name][file])
            written.append(path)
    return written


@dataclass(frozen=True)
class TimingReference:
    """One case's files read back: input and expected (2, frames) float32, the
    four paths' float32 taps, and the metadata as written."""

    case: str
    input: numpy.ndarray
    filters: dict[str, numpy.ndarray]
    expected: numpy.ndarray
    metadata: dict

    @property
    def lookahead(self) -> int:
        return self.metadata["lookahead"]

    @property
    def alignment(self) -> tuple[int, int]:
        left, right = self.metadata["alignment"]
        return (left, right)


def read_timing_reference(folder: Path, case: str) -> TimingReference:
    """Read one case's files back from `folder`/<case>/."""
    case_folder = Path(folder) / case
    return TimingReference(
        case=case,
        input=_read_interleaved(case_folder / INPUT),
        filters={
            path: numpy.fromfile(case_folder / f"{path}.f32", dtype="<f4").astype(numpy.float32)
            for path in PATHS
        },
        expected=_read_interleaved(case_folder / EXPECTED),
        metadata=json.loads((case_folder / METADATA).read_text()),
    )
