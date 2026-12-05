"""Reference files for the listening-time corrector in Rust (ADR 0002).

Each Rust part is tested against files of the Python system's output for the
same input, sample for sample, within a stated tolerance; the Python system
stays the reference. `write_reference` writes the sets for the linear filters
into runtime/reference/linear/, one folder per fixture (`FIXTURES`):

- `left_to_left` (the folder itself): the left channel is an impulse of
  `IMPULSE_AMPLITUDE` at frame 0, silence to `SEEDED_START`, then seeded white
  noise; the right channel is seeded white noise throughout, so a leak from a
  path that should be zero would show. Only left_to_left is active.
- `right_to_left/`: right-only input, the impulse, silence and noise on the
  right channel and the left silent. Only right_to_left is active, with its own
  distinct seeded taps, so its response must arrive on the left speaker alone.
- `combined/`: seeded white noise on both channels throughout, through every
  path supported so far at once (left_to_left and right_to_left, the same taps
  as in their own fixtures): the left drive is their sum.

Each folder holds:

- `input.f32`: the fixed generated stereo input.
- `left_to_left.f32`, `right_to_right.f32`, `left_to_right.f32`,
  `right_to_left.f32`: the four-path filter fixture (D-14). A path that is not
  active is zeros of the same length.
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
IMPULSE_AMPLITUDE = 0.5
"""A power of two, so 0.5 times a float32 tap is exact and the impulse's output
is the taps themselves, halved."""

SEEDED_START = 64
"""Where the impulse channel's seeded noise starts: after the impulse has rung
through every tap."""

SEEDED_RMS = 0.1
FRAMES = SEEDED_START + 2048

CHANNELS = ("left", "right")

FILTER_SEEDS = {"left_to_left": 333, "right_to_left": 336}
"""Each supported path's seed: the same taps in every fixture it is active in."""

FILTER_PEAKS = {"left_to_left": 0.8, "right_to_left": -0.6}
"""The tap at the lookahead, different in size and sign on each path so that a
swapped path shows at a glance."""

INPUT = "input.f32"
EXPECTED = "expected.f32"
METADATA = "metadata.json"
FILES = (INPUT, *(f"{name}.f32" for name in PATHS), EXPECTED, METADATA)


@dataclass(frozen=True)
class Fixture:
    """One set of reference files: its name, its folder under linear/ ("" for
    linear/ itself), the channel holding the impulse at frame 0 (or None), the
    frame where each noisy channel's seeded noise starts (a channel not named
    is silent), the input's seed and the active paths."""

    name: str
    folder: str
    impulse: str | None
    noise: dict[str, int]
    input_seed: int
    active: tuple[str, ...]
    about: str


FIXTURES = (
    Fixture(
        name="left_to_left",
        folder="",
        impulse="left",
        noise={"left": SEEDED_START, "right": 0},
        input_seed=334,
        active=("left_to_left",),
        about="left_to_left alone; the right input is noise, so a leak would show",
    ),
    Fixture(
        name="right_to_left",
        folder="right_to_left",
        impulse="right",
        noise={"right": SEEDED_START},
        input_seed=337,
        active=("right_to_left",),
        about="right_to_left alone on a right-only input: its response must "
        "arrive on the left speaker and nothing on the right",
    ),
    Fixture(
        name="combined",
        folder="combined",
        impulse=None,
        noise={"left": 0, "right": 0},
        input_seed=338,
        active=("left_to_left", "right_to_left"),
        about="every path supported so far at once, on noise in both channels: "
        "the left drive is their sum",
    ),
)


@dataclass(frozen=True)
class Reference:
    """The reference files read back: input and expected (2, frames) float32,
    the four paths' float32 taps by name, and where the impulse channel's
    seeded noise starts (None for a fixture with no impulse)."""

    input: numpy.ndarray
    filters: dict[str, numpy.ndarray]
    expected: numpy.ndarray
    sample_rate: int
    lookahead: int
    seeded_start: int | None

    @property
    def frames(self) -> int:
        return self.input.shape[1]


def fixture_folder(root: Path, name: str) -> Path:
    """The folder of the fixture called `name` under the reference's `root`."""
    (fixture,) = [fixture for fixture in FIXTURES if fixture.name == name]
    return Path(root) / fixture.folder


def generate_input(fixture: Fixture = FIXTURES[0]) -> numpy.ndarray:
    """The fixture's fixed stereo input (2, frames) as float32."""
    rng = numpy.random.default_rng(fixture.input_seed)
    signal = numpy.zeros((2, FRAMES))
    for channel, name in enumerate(CHANNELS):
        if name == fixture.impulse:
            signal[channel, 0] = IMPULSE_AMPLITUDE
        if name in fixture.noise:
            start = fixture.noise[name]
            signal[channel, start:] = rng.normal(scale=SEEDED_RMS, size=FRAMES - start)
    return signal.astype(numpy.float32)


def path_taps(name: str) -> numpy.ndarray:
    """A supported path's float32 taps: seeded, peaking at the lookahead and
    decaying either side."""
    rng = numpy.random.default_rng(FILTER_SEEDS[name])
    offsets = numpy.arange(TAPS) - LOOKAHEAD
    taps = rng.normal(scale=0.25, size=TAPS) * numpy.exp(-numpy.abs(offsets) / 12)
    taps[LOOKAHEAD] = FILTER_PEAKS[name]
    return taps.astype(numpy.float32)


def generate_filters(fixture: Fixture = FIXTURES[0]) -> dict[str, numpy.ndarray]:
    """The four paths' float32 taps: the fixture's active paths, the others zeros."""
    return {
        name: path_taps(name) if name in fixture.active else numpy.zeros(TAPS, numpy.float32)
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


def _metadata(fixture: Fixture) -> dict:
    return {
        "about": "Reference for the Rust linear filters (ADR 0002): the Python "
        "system's apply_linear output for this input. Not for playback.",
        "fixture": fixture.name,
        "fixture_about": fixture.about,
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
                "active": name in fixture.active,
                **({"seed": FILTER_SEEDS[name]} if name in fixture.active else {}),
            }
            for name in PATHS
        },
        "impulse": (
            {"channel": fixture.impulse, "frame": 0, "amplitude": IMPULSE_AMPLITUDE}
            if fixture.impulse
            else None
        ),
        "seeded": {
            **{
                name: {"start": start, "frames": FRAMES - start}
                for name, start in fixture.noise.items()
            },
            "rms": SEEDED_RMS,
            "seed": fixture.input_seed,
        },
        "tolerance": TOLERANCE,
        "tolerance_note": "largest absolute difference allowed between a Rust "
        "output sample and the expected one",
    }


def _contents(fixture: Fixture) -> dict[str, bytes]:
    """The fixture's files, after its input and expected output have passed
    the pre-check (P-27)."""
    signal = generate_input(fixture)
    filters = generate_filters(fixture)
    expected = compute_expected(signal, filters)
    for what, samples in (("input", signal), ("expected output", expected)):
        verdict = precheck(samples.T, SAMPLE_RATE)
        if not verdict.plays:
            raise ValueError(
                f"the {fixture.name} reference {what} fails the pre-check: {verdict}"
            )
    return {
        INPUT: _interleaved(signal),
        **{f"{name}.f32": filters[name].astype("<f4").tobytes() for name in PATHS},
        EXPECTED: _interleaved(expected),
        METADATA: (json.dumps(_metadata(fixture), indent=2) + "\n").encode(),
    }


def write_reference(folder: Path) -> list[Path]:
    """Generate every fixture and write its files under `folder`. Every input
    and expected output must pass the pre-check (P-27), or nothing is written."""
    contents = {fixture.folder: _contents(fixture) for fixture in FIXTURES}
    written = []
    for subfolder, files in contents.items():
        target = Path(folder) / subfolder
        target.mkdir(parents=True, exist_ok=True)
        for name in FILES:
            path = target / name
            path.write_bytes(files[name])
            written.append(path)
    return written


def _read_interleaved(path: Path) -> numpy.ndarray:
    return numpy.fromfile(path, dtype="<f4").reshape(-1, 2).T.astype(numpy.float32)


def read_reference(folder: Path) -> Reference:
    """Read the reference files of one fixture, in `folder`, back."""
    folder = Path(folder)
    metadata = json.loads((folder / METADATA).read_text())
    impulse = metadata["impulse"]
    return Reference(
        input=_read_interleaved(folder / INPUT),
        filters={
            name: numpy.fromfile(folder / f"{name}.f32", dtype="<f4").astype(numpy.float32)
            for name in PATHS
        },
        expected=_read_interleaved(folder / EXPECTED),
        sample_rate=metadata["sample_rate"],
        lookahead=metadata["lookahead"],
        seeded_start=metadata["seeded"][impulse["channel"]]["start"] if impulse else None,
    )
