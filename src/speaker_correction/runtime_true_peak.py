"""The true-peak pre-check on the listening-time corrector's block path (P-35,
P-27, ADR 0002).

Code that produces a signal for playback checks it against the level limits
(CODING_STANDARDS.md, Safety; level-limits.md, The check). Files processed
ahead of time are checked whole by `precheck`. The live stream comes in
blocks, and the waveform a converter reconstructs between two samples
depends on samples on both sides, up to `true_peak.HALF_LENGTH` of them: an
overshoot that straddles a block boundary is not in either block alone. The
check on the block path therefore holds the stream back by `DELAY` =
HALF_LENGTH frames. Once frame n + HALF_LENGTH has arrived, every point of
the waveform from frame n to frame n + 1 is final, whatever comes later, and
is read as `true_peak` reads it. Frame n is then verified; it passes if no
point of the waveform up to frame n + 1, on either channel, is above full
scale. A frame that has not passed is not available for playback.

`interval_peaks` gives, per frame, the highest point of the waveform from that
frame to the next (the stored sample included), so `first_refused_frame`
says where a refusal starts. `streamed_true_peak` is the Python model of the
check fed in blocks, for any partition, and gives the whole-signal answer.
The Rust core's `TruePeakCheck` is tested against the files
`write_true_peak_reference` writes into runtime/reference/precheck/true-peak/:

- `safe`: seeded noise on both channels and, on both, a band-limited pulse
  whose crest falls half-way between the frames either side of `BOUNDARY`,
  peaking near 0.9 of full scale between samples that stay below 0.6;
- `sample-overshoot`: the safe signal with one stored sample above full
  scale on the right;
- `intersample-overshoot`: the safe signal with the left pulse raised so its
  crest, between the frames either side of `BOUNDARY`, passes full scale while
  every stored sample stays below it.

Each scenario's channels are float32, full scale 1.0, interleaved frames left
then right. `metadata.json` holds, per channel, Python's true peak, sample
peak, verdict and the first frame refused, and the frames that pass. The two
overshoot scenarios fail the pre-check by design: the generator asserts that
`precheck` refuses exactly those channels on their full-scale limits, and
passes the safe one. Nothing here plays.
"""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import cycle
from pathlib import Path

import numpy
from numpy.lib.stride_tricks import sliding_window_view
from scipy import signal as scipy_signal

from speaker_correction.precheck import FULL_SCALE, precheck
from speaker_correction.runtime_reference import CHANNELS, METADATA, REGENERATE, _interleaved
from speaker_correction.simulation import SAMPLE_RATE
from speaker_correction.true_peak import (
    HALF_LENGTH,
    KAISER_BETA,
    OVERSAMPLING,
    _interpolator,
    true_peak,
)

COMMITTED = Path(__file__).resolve().parents[2] / "runtime" / "reference" / "precheck" / "true-peak"
"""Where the committed true-peak reference lives in this checkout."""

DELAY = HALF_LENGTH
"""Frames the check holds the stream back: the samples after a frame that the
waveform up to the next frame depends on."""

TAIL = 2 * HALF_LENGTH
"""Frames of silence after a scenario that carry a stream through the check
to its end: past the ringing after its last sample, and the hold."""

PEAK_TOLERANCE = 1e-9
"""Largest absolute difference allowed between a streamed peak estimate and
Python's whole-signal true peak, in full scale."""

VERDICT_MARGIN = 1e-3
"""Every scenario's true peak is at least this far from full scale, so a
peak within `PEAK_TOLERANCE` gives the same verdict."""

FRAMES = 2400
BOUNDARY = 1200
"""A block boundary of every partition the tests use that divides it: the
pulses' crests fall between frames BOUNDARY - 1 and BOUNDARY."""

NOISE_RMS = 0.01
NOISE_SEEDS = (3490, 3491)
PULSE_REACH = 32
"""Frames on each side of a pulse's crest that it reaches, under a cos² taper."""

SAFE_PULSE = 0.9
OVER_PULSE = 1.3
SAMPLE_OVERSHOOT = (1, 1700, 1.06)
"""(channel, frame, value) of the stored sample above full scale."""

SCENARIOS = ("safe", "sample-overshoot", "intersample-overshoot")


def input_file(scenario: str) -> str:
    return f"{scenario}.f32"


FILES = (*(input_file(name) for name in SCENARIOS), METADATA)


def pulse(amplitude: float, frames: int = FRAMES, crest: float = BOUNDARY - 0.5) -> numpy.ndarray:
    """A band-limited pulse, a sinc of `amplitude` at `crest` under a cos²
    taper of `PULSE_REACH` frames each side."""
    offsets = numpy.arange(frames) - crest
    taper = numpy.where(
        numpy.abs(offsets) < PULSE_REACH, numpy.cos(numpy.pi * offsets / (2 * PULSE_REACH)) ** 2, 0
    )
    return amplitude * numpy.sinc(offsets) * taper


def generate_scenario(name: str) -> numpy.ndarray:
    """The scenario's stereo signal (2, FRAMES) as float32."""
    if name not in SCENARIOS:
        raise ValueError(f"no true-peak scenario {name!r}; there are {SCENARIOS}")
    signal = numpy.stack(
        [
            numpy.random.default_rng(seed).normal(scale=NOISE_RMS, size=FRAMES)
            for seed in NOISE_SEEDS
        ]
    )
    left = OVER_PULSE if name == "intersample-overshoot" else SAFE_PULSE
    signal[0] += pulse(left)
    signal[1] += pulse(SAFE_PULSE)
    if name == "sample-overshoot":
        channel, frame, value = SAMPLE_OVERSHOOT
        signal[channel, frame] = value
    return signal.astype(numpy.float32)


def interval_peaks(samples: numpy.ndarray) -> numpy.ndarray:
    """The highest magnitude of the waveform `true_peak` reconstructs from one
    signal's samples, from each frame to the next, the frame's own sample
    included, at the points it reads. Index i is frame i - HALF_LENGTH, from
    the ringing before the first sample to that after the last."""
    signal = numpy.asarray(samples, dtype=numpy.float64)
    if signal.ndim != 1:
        raise ValueError(f"one signal at a time, shape (frames,), not {signal.shape}")
    peaks = numpy.zeros(signal.size + 2 * HALF_LENGTH)
    peaks[HALF_LENGTH : HALF_LENGTH + signal.size] = numpy.abs(signal)
    for fraction in range(1, OVERSAMPLING):
        # Output index i of the full convolution is the waveform at
        # i - HALF_LENGTH + fraction: frame i - HALF_LENGTH's interval.
        between = numpy.abs(scipy_signal.oaconvolve(signal, _interpolator(fraction / OVERSAMPLING)))
        peaks[: between.size] = numpy.maximum(peaks[: between.size], between)
    return peaks


def first_refused_frame(samples: numpy.ndarray) -> int | None:
    """The first frame from which the signal is refused: the first whose
    waveform up to the next frame passes full scale (0 when the ringing
    before the first sample does), or None when it never does."""
    over = numpy.flatnonzero(~(interval_peaks(samples) <= FULL_SCALE))
    if over.size == 0:
        return None
    return max(int(over[0]) - HALF_LENGTH, 0)


@dataclass(frozen=True)
class Streamed:
    """The check fed in blocks: each channel's peak estimate and first frame
    refused, the frames that passed, and (received, verified, passed) after
    every block."""

    peaks: tuple[float, float]
    refused: tuple[int | None, int | None]
    passed: int
    history: tuple[tuple[int, int, int], ...]


def streamed_true_peak(samples: numpy.ndarray, partition: Sequence[int]) -> Streamed:
    """The Python model of the block-path check: the stereo `samples` (2,
    frames) and `TAIL` frames of silence after them fed in blocks of the
    lengths `partition` gives, repeated. After each block of N frames from
    the stream's start, frames before N - DELAY are verified, every point of
    their waveform read from the samples received so far."""
    if not partition or any(length < 1 for length in partition):
        raise ValueError(f"blocks are at least one frame, not {list(partition)}")
    signal = numpy.asarray(samples, dtype=numpy.float64)
    stream = numpy.concatenate([signal, numpy.zeros((2, TAIL))], axis=1)
    # Taps reversed so that a window of samples oldest first meets them in order.
    taps = numpy.stack(
        [_interpolator(fraction / OVERSAMPLING)[::-1] for fraction in range(1, OVERSAMPLING)]
    )
    width = 2 * HALF_LENGTH
    peaks = [0.0, 0.0]
    refused: list[int | None] = [None, None]
    history = []
    received = 0
    lengths = cycle(partition)
    while received < stream.shape[1]:
        start, received = received, min(received + next(lengths), stream.shape[1])
        # Frames n with n + DELAY in [start, received): their waveform is now final.
        for channel in range(2):
            held = numpy.concatenate([numpy.zeros(width), stream[channel, :received]])
            first, end = start - DELAY, received - DELAY  # frames, from -DELAY
            # The window of frame n is samples n - HALF_LENGTH + 1 .. n + HALF_LENGTH,
            # which sit at held[n + HALF_LENGTH + 1 :][:width].
            windows = sliding_window_view(held, width)[
                first + HALF_LENGTH + 1 : end + HALF_LENGTH + 1
            ]
            between = numpy.abs(windows @ taps.T).max(axis=1, initial=0.0)
            own = numpy.abs(held[first + width : end + width])
            points = numpy.maximum(between, own)
            peaks[channel] = max(peaks[channel], float(points.max(initial=0.0)))
            over = numpy.flatnonzero(~(points <= FULL_SCALE))
            if refused[channel] is None and over.size:
                refused[channel] = max(first + int(over[0]), 0)
        verified = max(received - DELAY, 0)
        history.append((received, verified, _passed(verified, refused)))
    verified = max(received - DELAY, 0)
    return Streamed(
        (peaks[0], peaks[1]),
        (refused[0], refused[1]),
        _passed(verified, refused),
        tuple(history),
    )


def _passed(verified: int, refused: Sequence[int | None]) -> int:
    return min([verified, *(frame for frame in refused if frame is not None)])


def _channel_entry(samples: numpy.ndarray) -> dict:
    peak = true_peak(samples)
    return {
        "true_peak": peak,
        "sample_peak": float(numpy.abs(samples.astype(numpy.float64)).max()),
        "verdict": "refused" if peak > FULL_SCALE else "plays",
        "first_refused_frame": first_refused_frame(samples),
    }


def _metadata(entries: dict) -> dict:
    return {
        "about": "True-peak pre-check reference for the Rust corrector's block path (P-35, "
        "P-27, ADR 0002): Python's true peak and verdict for each channel of a safe signal, "
        "a stored sample above full scale and an overshoot between the two frames either "
        "side of a block boundary. The two overshoot scenarios fail the pre-check by "
        "design. Not for playback.",
        "regenerate": REGENERATE,
        "generator": "speaker_correction.runtime_true_peak",
        "sample_format": "float32 little-endian",
        "full_scale": FULL_SCALE,
        "layout": "interleaved frames",
        "channels": list(CHANNELS),
        "sample_rate": SAMPLE_RATE,
        "frames": FRAMES,
        "true_peak": {
            "oversampling": OVERSAMPLING,
            "half_length": HALF_LENGTH,
            "kaiser_beta": KAISER_BETA,
            "note": "speaker_correction.true_peak: the ideal reconstruction, silence before "
            "and after, read at the samples and at each sixteenth between them with a sinc "
            "truncated to half_length samples each side under a Kaiser window",
        },
        "delay": DELAY,
        "delay_note": "frames the check holds the stream back: frame n is verified once "
        "frame n + delay has arrived, as the waveform up to frame n + 1 depends on no later "
        "sample",
        "tail": TAIL,
        "tail_note": "frames of silence fed after a scenario to carry it through the check "
        "to its end; the waveform is that of the scenario alone",
        "boundary": BOUNDARY,
        "noise_rms": NOISE_RMS,
        "noise_seeds": list(NOISE_SEEDS),
        "pulses": {
            "crest": BOUNDARY - 0.5,
            "reach": PULSE_REACH,
            "safe": SAFE_PULSE,
            "over": OVER_PULSE,
            "note": "amplitude sinc(n - crest) cos²(pi (n - crest) / (2 reach)) within reach "
            "of the crest; the left pulse is over in intersample-overshoot, safe elsewhere",
        },
        "sample_overshoot": {
            "channel": CHANNELS[SAMPLE_OVERSHOOT[0]],
            "frame": SAMPLE_OVERSHOOT[1],
            "value": SAMPLE_OVERSHOOT[2],
        },
        "scenarios": entries,
        "peak_tolerance": PEAK_TOLERANCE,
        "peak_tolerance_note": "largest absolute difference allowed between a streamed peak "
        "estimate and true_peak; verdicts and first refused frames match exactly",
        "verdict_margin": VERDICT_MARGIN,
    }


def write_true_peak_reference(folder: Path) -> list[Path]:
    """Generate the true-peak reference and write it into `folder`. The safe
    scenario must pass the pre-check and each overshoot be refused on exactly
    its full-scale limits, every peak `VERDICT_MARGIN` from full scale, or
    nothing is written."""
    signals = {name: generate_scenario(name) for name in SCENARIOS}
    entries = {}
    for name, signal in signals.items():
        channels = [_channel_entry(signal[channel]) for channel in range(2)]
        expected = set()
        for channel, entry in enumerate(channels):
            if abs(entry["true_peak"] - FULL_SCALE) < VERDICT_MARGIN:
                raise ValueError(
                    f"{name}'s {CHANNELS[channel]} true peak {entry['true_peak']} is within "
                    f"{VERDICT_MARGIN} of full scale"
                )
            if entry["verdict"] == "refused":
                expected.add((channel, "true peak"))
                if entry["sample_peak"] > FULL_SCALE:
                    expected.add((channel, "sample peak"))
        verdict = precheck(signal.T, SAMPLE_RATE)
        if {(failure.speaker, failure.limit) for failure in verdict.failures} != expected:
            raise ValueError(f"the pre-check does not refuse {name} as intended: {verdict}")
        refused = [entry["first_refused_frame"] for entry in channels]
        entries[name] = {
            "file": input_file(name),
            "channels": channels,
            "passed": _passed(FRAMES + TAIL - DELAY, refused),
            "passed_note": "frames of the stream (the scenario, then its tail) that pass once "
            "it has all been fed: all of it but the last delay frames, still held, or up to the "
            "first frame refused on either channel",
        }
    contents = {
        **{input_file(name): _interleaved(signal) for name, signal in signals.items()},
        METADATA: (json.dumps(_metadata(entries), indent=2) + "\n").encode(),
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
class TruePeakReference:
    """The reference read back: each scenario's input (2, frames) float32 and
    the metadata."""

    inputs: dict[str, numpy.ndarray]
    metadata: dict


def read_true_peak_reference(folder: Path) -> TruePeakReference:
    """Read the reference's files back from `folder`."""
    folder = Path(folder)
    return TruePeakReference(
        inputs={
            name: numpy.fromfile(folder / input_file(name), dtype="<f4")
            .reshape(-1, 2)
            .T.astype(numpy.float32)
            for name in SCENARIOS
        },
        metadata=json.loads((folder / METADATA).read_text()),
    )
