"""Reference files for the listening-time corrector in Rust (ADR 0002).

Each Rust part is tested against files of the Python system's output for the
same input, sample for sample, within a stated tolerance; the Python system
stays the reference. `write_reference` writes the sets for the linear filters
into runtime/reference/linear/, one folder per fixture (`FIXTURES`):

- `left_to_left`: only the left-to-left path active. The left input is an
  impulse of `IMPULSE_AMPLITUDE` at frame 0, silence to `SEEDED_START`, then
  seeded white noise; the right input is seeded white noise throughout, so a
  leak into the right output would show.
- `right_to_right`: only the right-to-right path active, with its own seeded
  taps of opposite polarity at the peak. The input is right-only: the right
  channel is an impulse, silence, then seeded noise, as the left one above; the
  left channel is silent. So the left output must stay silent, and the right
  output holds the taps, then the filtered noise.
- `left_to_right`: only the left-to-right cross path active, through a filter
  of its own that peaks later than the direct ones, inverted. The input is
  left-only: the left_to_left input's left channel, the right channel silent.
  So the left output must stay silent, and the right output holds the taps,
  then the filtered noise.
- `right_to_left`: only the right-to-left cross path active, through a filter
  of its own that peaks later still, upright. The input is right-only: the
  right_to_right input's right channel, the left channel silent. So the right
  output must stay silent, and the left output holds the taps, then the
  filtered noise.
- `combined`: every path active at once, left_to_left, right_to_right,
  left_to_right and right_to_left, with the taps above, on the left_to_left
  input's left channel and the right_to_right input's right one.

Each folder holds:

- `input.f32`: the fixed generated stereo input.
- `left_to_left.f32`, `right_to_right.f32`, `left_to_right.f32`,
  `right_to_left.f32`: the four-path filter fixture (D-14). The paths not
  active are zeros of the same length.
- `expected.f32`: `apply_linear` of the input through the four filters, the
  drives (left, right).
- `metadata.json`: what the files hold and how they compare.

Samples are 32-bit IEEE floats, little-endian, full scale at 1.0. The input and
the expected output are interleaved frames, left then right. The input and the
taps are rounded to float32 first, and the expected output is computed in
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
FILTER_SEEDS = {
    "left_to_left": 333,
    "right_to_right": 3340,
    "left_to_right": 335,
    "right_to_left": 336,
}
"""The seed of each active path's taps. Different seeds give the paths filters
with no tap in common."""

PEAKS = {
    "left_to_left": (LOOKAHEAD, 0.8),
    "right_to_right": (LOOKAHEAD, -0.6),
    "left_to_right": (14, -0.6),
    "right_to_left": (20, 0.6),
}
"""Each active path's largest tap, (tap, value). The right-to-right one is of
opposite polarity and another size at the lookahead; the left-to-right cross
path peaks later, inverted, and the right-to-left one later still, upright. So
a swapped, reversed or misrouted filter shows at a glance."""

INPUT_SEEDS = {"left_to_left": 334, "right_to_right": 3341}
IMPULSE_AMPLITUDE = 0.5
"""A power of two, so 0.5 times a float32 tap is exact and the impulse's output
is the taps themselves, halved."""

SEEDED_START = 64
"""Where the impulse channel's seeded noise starts: after the impulse has rung
through every tap."""

SEEDED_FRAMES = 2048
SEEDED_RMS = 0.1
FRAMES = SEEDED_START + SEEDED_FRAMES

CHANNELS = ("left", "right")
FIXTURES = ("left_to_left", "right_to_right", "left_to_right", "right_to_left", "combined")
ACTIVE = {
    "left_to_left": ("left_to_left",),
    "right_to_right": ("right_to_right",),
    "left_to_right": ("left_to_right",),
    "right_to_left": ("right_to_left",),
    "combined": ("left_to_left", "right_to_right", "left_to_right", "right_to_left"),
}
"""The paths each fixture makes active; every other path is zeros."""

INPUT = "input.f32"
EXPECTED = "expected.f32"
METADATA = "metadata.json"
FILES = (INPUT, *(f"{name}.f32" for name in PATHS), EXPECTED, METADATA)
"""The files in each fixture's folder."""


@dataclass(frozen=True)
class Reference:
    """One fixture's files read back: input and expected (2, frames) float32,
    the four paths' float32 taps by name, the active paths, and the channel
    (0 left, 1 right) holding the impulse, None for the combined fixture."""

    fixture: str
    input: numpy.ndarray
    filters: dict[str, numpy.ndarray]
    expected: numpy.ndarray
    active: tuple[str, ...]
    impulse_channel: int | None
    sample_rate: int
    lookahead: int
    seeded_start: int

    @property
    def frames(self) -> int:
        return self.input.shape[1]


def _impulse_then_noise(rng: numpy.random.Generator) -> numpy.ndarray:
    channel = numpy.zeros(FRAMES)
    channel[0] = IMPULSE_AMPLITUDE
    channel[SEEDED_START:] = rng.normal(scale=SEEDED_RMS, size=SEEDED_FRAMES)
    return channel


def generate_input(fixture: str = "left_to_left") -> numpy.ndarray:
    """A fixture's fixed stereo input (2, frames) as float32."""
    signal = numpy.zeros((2, FRAMES))
    if fixture == "left_to_left":
        rng = numpy.random.default_rng(INPUT_SEEDS["left_to_left"])
        signal[0] = _impulse_then_noise(rng)
        signal[1] = rng.normal(scale=SEEDED_RMS, size=FRAMES)
    elif fixture == "right_to_right":
        signal[1] = _impulse_then_noise(numpy.random.default_rng(INPUT_SEEDS["right_to_right"]))
    elif fixture == "left_to_right":
        signal[0] = generate_input("left_to_left")[0]
    elif fixture == "right_to_left":
        signal[1] = generate_input("right_to_right")[1]
    elif fixture == "combined":
        signal[0] = generate_input("left_to_left")[0]
        signal[1] = generate_input("right_to_right")[1]
    else:
        raise ValueError(f"no reference fixture {fixture!r}; the fixtures are {FIXTURES}")
    return signal.astype(numpy.float32)


def _path_taps(path: str) -> numpy.ndarray:
    """An active path's seeded taps, peaking at its `PEAKS` tap and decaying
    either side."""
    rng = numpy.random.default_rng(FILTER_SEEDS[path])
    peak_tap, peak = PEAKS[path]
    offsets = numpy.arange(TAPS) - peak_tap
    taps = rng.normal(scale=0.25, size=TAPS) * numpy.exp(-numpy.abs(offsets) / 12)
    taps[peak_tap] = peak
    return taps.astype(numpy.float32)


def generate_filters(fixture: str = "left_to_left") -> dict[str, numpy.ndarray]:
    """A fixture's four paths as float32 taps: its active paths seeded, the
    others zeros."""
    if fixture not in ACTIVE:
        raise ValueError(f"no reference fixture {fixture!r}; the fixtures are {FIXTURES}")
    return {
        name: _path_taps(name) if name in ACTIVE[fixture] else numpy.zeros(TAPS, numpy.float32)
        for name in PATHS
    }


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


def _input_description(fixture: str) -> dict:
    impulse_then_noise = {
        "impulse": {"frame": 0, "amplitude": IMPULSE_AMPLITUDE},
        "seeded": {"start": SEEDED_START, "frames": SEEDED_FRAMES},
    }
    whole_noise = {"impulse": None, "seeded": {"start": 0, "frames": FRAMES}}
    silent = {"impulse": None, "seeded": None}
    if fixture == "left_to_left":
        channels = {"left": impulse_then_noise, "right": whole_noise}
        seeds = {"left": INPUT_SEEDS["left_to_left"], "right": INPUT_SEEDS["left_to_left"]}
    elif fixture in ("right_to_right", "right_to_left"):
        channels = {"left": silent, "right": impulse_then_noise}
        seeds = {"left": None, "right": INPUT_SEEDS["right_to_right"]}
    elif fixture == "left_to_right":
        channels = {"left": impulse_then_noise, "right": silent}
        seeds = {"left": INPUT_SEEDS["left_to_left"], "right": None}
    else:
        channels = {"left": impulse_then_noise, "right": impulse_then_noise}
        seeds = {"left": INPUT_SEEDS["left_to_left"], "right": INPUT_SEEDS["right_to_right"]}
    return {
        name: {**channels[name], "seed": seeds[name], "rms": SEEDED_RMS if seeds[name] else None}
        for name in CHANNELS
    }


_ABOUT = {
    "left_to_left": "only left_to_left active; the right input is live noise, so a leak "
    "into the right output would show",
    "right_to_right": "only right_to_right active, on right-only input: the left output "
    "stays silent and the right output holds the taps, then the filtered noise",
    "left_to_right": "only left_to_right active, on left-only input: its response must "
    "reach the right output and nothing the left",
    "right_to_left": "only right_to_left active, on right-only input: its response must "
    "reach the left output and nothing the right",
    "combined": "every path active at once, left_to_left, right_to_right, left_to_right "
    "and right_to_left, on the left_to_left fixture's left input and the right_to_right "
    "fixture's right input",
}


def _metadata(fixture: str) -> dict:
    return {
        "about": "Reference for the Rust linear filters (ADR 0002): the Python "
        "system's apply_linear output for this input. Not for playback.",
        "fixture": fixture,
        "fixture_note": _ABOUT[fixture],
        "regenerate": REGENERATE,
        "generator": "speaker_correction.runtime_reference",
        "sample_format": "float32 little-endian",
        "full_scale": 1.0,
        "layout": "interleaved frames",
        "channels": list(CHANNELS),
        "sample_rate": SAMPLE_RATE,
        "frames": FRAMES,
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
                "active": name in ACTIVE[fixture],
                "seed": FILTER_SEEDS[name] if name in ACTIVE[fixture] else None,
                "peak_tap": PEAKS[name][0] if name in ACTIVE[fixture] else None,
                "peak": PEAKS[name][1] if name in ACTIVE[fixture] else None,
            }
            for name in PATHS
        },
        "input_channels": _input_description(fixture),
        "tolerance": TOLERANCE,
        "tolerance_note": "largest absolute difference allowed between a Rust "
        "output sample and the expected one",
    }


def write_reference(folder: Path) -> list[Path]:
    """Generate every fixture and write its files into `folder`/<fixture>/.
    Every input and expected output must pass the pre-check (P-27), or nothing
    is written."""
    contents = {}
    for fixture in FIXTURES:
        signal = generate_input(fixture)
        filters = generate_filters(fixture)
        expected = compute_expected(signal, filters)
        for what, samples in (("input", signal), ("expected output", expected)):
            verdict = precheck(samples.T, SAMPLE_RATE)
            if not verdict.plays:
                raise ValueError(f"the {fixture} reference {what} fails the pre-check: {verdict}")
        contents[fixture] = {
            INPUT: _interleaved(signal),
            **{f"{name}.f32": filters[name].astype("<f4").tobytes() for name in PATHS},
            EXPECTED: _interleaved(expected),
            METADATA: (json.dumps(_metadata(fixture), indent=2) + "\n").encode(),
        }

    written = []
    for fixture in FIXTURES:
        fixture_folder = Path(folder) / fixture
        fixture_folder.mkdir(parents=True, exist_ok=True)
        for name in FILES:
            path = fixture_folder / name
            path.write_bytes(contents[fixture][name])
            written.append(path)
    return written


def _read_interleaved(path: Path) -> numpy.ndarray:
    return numpy.fromfile(path, dtype="<f4").reshape(-1, 2).T.astype(numpy.float32)


def read_reference(folder: Path, fixture: str = "left_to_left") -> Reference:
    """Read one fixture's reference files back from `folder`/<fixture>/."""
    fixture_folder = Path(folder) / fixture
    metadata = json.loads((fixture_folder / METADATA).read_text())
    channels = metadata["input_channels"]
    with_impulse = [i for i, name in enumerate(CHANNELS) if channels[name]["impulse"]]
    seeded_starts = [
        channels[name]["seeded"]["start"] for name in CHANNELS if channels[name]["impulse"]
    ]
    return Reference(
        fixture=metadata["fixture"],
        input=_read_interleaved(fixture_folder / INPUT),
        filters={
            name: numpy.fromfile(fixture_folder / f"{name}.f32", dtype="<f4").astype(numpy.float32)
            for name in PATHS
        },
        expected=_read_interleaved(fixture_folder / EXPECTED),
        active=tuple(name for name in PATHS if metadata["paths"][name]["active"]),
        impulse_channel=with_impulse[0] if len(with_impulse) == 1 else None,
        sample_rate=metadata["sample_rate"],
        lookahead=metadata["lookahead"],
        seeded_start=seeded_starts[0] if seeded_starts else 0,
    )
