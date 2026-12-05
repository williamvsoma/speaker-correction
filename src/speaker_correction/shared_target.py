"""The one stereo target every simulated method is scored against (P-33, P-12,
P-41, D-03; experiment design, target.md).

`stereo_target` builds it once from the original input, the corrector's input,
never from any method's output. At each mic position each speaker's channel is
delayed by that speaker's own first arrival there plus one common lookahead,
the two are summed, and the sum is scaled by one calibration gain:

    d[n] = k · (left[n - left arrival - lookahead] + right[n - right arrival - lookahead])

with each channel first passed through the speakers' shared bass roll-off, if
one is given. The arrivals are the original ones, before any time alignment
(D-05): mic sample n and input sample n are the same moment, as the aligned
system is scored (`simulation.held_out_error`). So the bypass, the linear
corrector and any other correction are scored on identical target samples
whatever alignment they carry.

The calibration gain stays one number across levels (P-12): `take_targets`
builds every generated take's target with it, so the relative levels of the
excerpts are kept, and a shortfall at high level stays visible.

The bass roll-off (P-41) is the speakers' own fade, the same for every method.
In simulation it is the simulated speakers' known roll-off
(`synthetic_bass_rolloff`, given to the rooms by `with_bass_rolloff`), so a
comparison is matched: an uncorrected speaker is not charged for bass it never
had. Above it the target is flat (D-03).

`score_predictions` scores each method's predicted mic signals against the one
target: the same samples, and so the same bandwidth and, for a band
weighting, the same active bands.

Nothing here plays or records.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy
import scipy.signal

from speaker_correction.loss import BandWeighting, Weighting, error_bank, waveform_error
from speaker_correction.simulation import Room, Volume, _positions, _two_rooms

ROLLOFF_ORDER = 4
"""The order of the synthetic bass roll-off: 24 dB an octave below its corner,
so the fade spans about an octave (P-41)."""

_ROLLOFF_TAIL = 1e-14
"""Where the synthetic roll-off's impulse response is cut: once what is left
of its energy is below this fraction of the whole."""


@dataclass(frozen=True)
class BassRolloff:
    """The speakers' shared bass roll-off (P-41): a causal impulse response
    with no delay of its own, flat above `corner_hz`, at `sample_rate`."""

    impulse_response: numpy.ndarray
    corner_hz: float
    sample_rate: int

    def __post_init__(self) -> None:
        taps = numpy.array(self.impulse_response, dtype=numpy.float64)
        if taps.ndim != 1 or taps.size == 0 or not numpy.all(numpy.isfinite(taps)):
            raise ValueError("a bass roll-off needs a non-empty, finite impulse response")
        if not (math.isfinite(self.corner_hz) and 0 < self.corner_hz < self.sample_rate / 2):
            raise ValueError(
                f"the roll-off's corner ({self.corner_hz} Hz) must lie between 0 and "
                f"half the sample rate"
            )
        taps.flags.writeable = False
        object.__setattr__(self, "impulse_response", taps)

    def apply(self, signal: numpy.ndarray) -> numpy.ndarray:
        """`signal` through the roll-off, from rest, cut to its length (time on
        the last axis)."""
        signal = numpy.asarray(signal, dtype=numpy.float64)
        shape = (1,) * (signal.ndim - 1) + (-1,)
        filtered = scipy.signal.fftconvolve(signal, self.impulse_response.reshape(shape), axes=-1)
        return filtered[..., : signal.shape[-1]]


def synthetic_bass_rolloff(
    corner_hz: float, sample_rate: int, order: int = ROLLOFF_ORDER
) -> BassRolloff:
    """A simulated speaker's bass roll-off: a Butterworth high-pass of `order`
    at `corner_hz`, minimum phase as a ported speaker's fade is (target.md,
    Roll-off as a filter), -3 dB at the corner and flat above. Its impulse
    response is kept until its tail holds a negligible part of its energy."""
    sos = scipy.signal.butter(order, corner_hz, "highpass", fs=sample_rate, output="sos")
    # Long enough for the slowest pole to fade: many periods of the corner.
    frames = max(64, math.ceil(40 * sample_rate / corner_hz))
    impulse = numpy.zeros(frames)
    impulse[0] = 1.0
    response = scipy.signal.sosfilt(sos, impulse)
    remaining = numpy.cumsum((response**2)[::-1])[::-1]
    keep = int(numpy.argmax(remaining < _ROLLOFF_TAIL * remaining[0])) or frames
    return BassRolloff(response[:keep], float(corner_hz), sample_rate)


def with_bass_rolloff(volume: Volume, rolloff: BassRolloff) -> "dict[str, Room | tuple[Room, ...]]":
    """The listening volume with every speaker's response passed through
    `rolloff`, the simulated speakers' own bass roll-off, the same at every
    position. The roll-off has no delay, so each first arrival stays."""
    placed = _positions(volume, None)
    if placed is None:
        raise ValueError("give the rooms by position: a mapping from position ID to its room(s)")

    def rolled(room: Room) -> Room:
        _check_rate(rolloff, room.sample_rate)
        response = scipy.signal.fftconvolve(room.impulse_response, rolloff.impulse_response)
        return Room(response, room.travel_delay, room.sample_rate)

    return {
        position: rolled(rooms) if isinstance(rooms, Room) else tuple(rolled(r) for r in rooms)
        for position, rooms in placed.items()
    }


def _check_rate(rolloff: BassRolloff, sample_rate: int) -> None:
    if rolloff.sample_rate != sample_rate:
        raise ValueError(
            f"the bass roll-off is at a sample rate of {rolloff.sample_rate} Hz "
            f"and the rooms at {sample_rate} Hz"
        )


@dataclass(frozen=True, eq=False)
class Target:
    """The stereo target built from one input (`stereo_target`).

    `samples` maps each mic position ID to its target (one array for the
    room(s) of one position, given without IDs), each as long as the input.
    `arrivals` gives each position's first arrival per speaker, in samples,
    the same way. `lookahead` is in samples at `sample_rate`. `input` is the
    original it was built from, (2, frames) or (frames,). Every array is a
    read-only copy.
    """

    samples: "numpy.ndarray | Mapping[str, numpy.ndarray]"
    arrivals: "tuple[int, ...] | Mapping[str, tuple[int, ...]]"
    input: numpy.ndarray
    lookahead: int
    calibration_gain: float
    bass_rolloff: BassRolloff | None
    sample_rate: int

    @property
    def bandwidth_hz(self) -> tuple[float, float]:
        """The band the target asks for: from the bass roll-off's corner (0
        without one) to half the sample rate, with no high cut (target.md,
        Bandwidth)."""
        low = 0.0 if self.bass_rolloff is None else self.bass_rolloff.corner_hz
        return (low, self.sample_rate / 2)

    def at(self, position: str | None) -> numpy.ndarray:
        """The target at `position` (None for a target without position IDs)."""
        if position is None:
            if isinstance(self.samples, Mapping):
                raise ValueError("this target is by position: give the rooms by position")
            return self.samples
        if not isinstance(self.samples, Mapping):
            raise ValueError(
                "this target has no position IDs: it is for the room(s) of one position"
            )
        if position not in self.samples:
            raise ValueError(
                f"the target holds no position {position!r}, only {list(self.samples)}"
            )
        return self.samples[position]

    def check_input(self, signal: numpy.ndarray) -> None:
        """Refuse a signal that is not the input this target was built from."""
        signal = numpy.asarray(signal, dtype=numpy.float64)
        if signal.shape != self.input.shape or not numpy.array_equal(signal, self.input):
            raise ValueError(
                "the target was built from another input: build it from this signal "
                "(the original, never a method's output)"
            )


def _read_only(array: numpy.ndarray) -> numpy.ndarray:
    array = numpy.array(array, dtype=numpy.float64)
    array.flags.writeable = False
    return array


def stereo_target(
    rooms: "Room | Sequence[Room] | Volume",
    x: numpy.ndarray,
    *,
    lookahead_ms: float,
    calibration_gain: float = 1.0,
    bass_rolloff: BassRolloff | None = None,
    positions: Sequence[str] | None = None,
    arrival_times: Mapping[str, Sequence[int]] | Sequence[int] | None = None,
) -> Target:
    """The stereo target (P-33) for the original input `x` at each mic position.

    `rooms` is a listening volume (position IDs mapped to each position's pair
    of rooms, or one room for one speaker), or the room(s) of one position.
    Each speaker's channel goes through `bass_rolloff` (none by default), is
    delayed by its own first arrival at the position plus the common
    lookahead, `lookahead_ms` rounded to whole samples at the rooms' sample
    rate, and the channels are summed and scaled by `calibration_gain`, the
    one calibration constant k (P-12). A channel that is silent, as in a solo
    passage, adds nothing.

    The first arrivals are the rooms' `travel_delay`, or `arrival_times`: one
    arrival per speaker for each requested position (by position ID, or for
    the one position), as `alignment.estimate_arrival_times` reads them from
    the solo sweeps. They are the original arrivals, before any time
    alignment, in the time of the input: mic sample n is scored against input
    sample n - arrival - lookahead (corrector.md, Time alignment).
    """
    calibration_gain = float(calibration_gain)
    if not (math.isfinite(calibration_gain) and calibration_gain > 0):
        raise ValueError(
            f"the calibration gain must be finite and above 0, not {calibration_gain}"
        )
    lookahead_ms = float(lookahead_ms)
    if not (math.isfinite(lookahead_ms) and lookahead_ms >= 0):
        raise ValueError(f"the lookahead must be finite and not negative, not {lookahead_ms} ms")
    volume = _positions(rooms, positions)
    placed = {None: rooms} if volume is None else volume
    by_position = {
        position: (own,) if isinstance(own, Room) else _two_rooms(own)
        for position, own in placed.items()
    }
    speakers = len(next(iter(by_position.values())))
    sample_rate = next(iter(by_position.values()))[0].sample_rate
    lookahead = round(lookahead_ms * sample_rate / 1000)
    channels = numpy.array(x, dtype=numpy.float64)
    if speakers == 2:
        if channels.ndim != 2 or channels.shape[0] != 2:
            raise ValueError(
                f"the input must hold two channels (2, frames), not shape {channels.shape}"
            )
        per_speaker = channels
    else:
        if channels.ndim != 1:
            raise ValueError(f"one speaker takes one channel, not shape {channels.shape}")
        per_speaker = channels[None, :]
    if bass_rolloff is not None:
        _check_rate(bass_rolloff, sample_rate)
        per_speaker = bass_rolloff.apply(per_speaker)
    frames = per_speaker.shape[-1]

    samples: dict[Any, numpy.ndarray] = {}
    arrivals: dict[Any, tuple[int, ...]] = {}
    for position, own in by_position.items():
        arrival = _arrivals(arrival_times, position, own, volume is not None)
        wanted = numpy.zeros(frames)
        for channel, delay in zip(per_speaker, arrival, strict=True):
            delay += lookahead
            if delay < frames:
                wanted[delay:] += channel[: frames - delay]
        samples[position] = _read_only(calibration_gain * wanted)
        arrivals[position] = arrival
    return Target(
        samples=samples if volume is not None else samples[None],
        arrivals=arrivals if volume is not None else arrivals[None],
        input=_read_only(channels),
        lookahead=lookahead,
        calibration_gain=calibration_gain,
        bass_rolloff=bass_rolloff,
        sample_rate=sample_rate,
    )


def _arrivals(arrival_times, position, rooms: tuple[Room, ...], by_id: bool) -> tuple[int, ...]:
    if arrival_times is None:
        return tuple(room.travel_delay for room in rooms)
    if by_id:
        if not isinstance(arrival_times, Mapping) or position not in arrival_times:
            raise ValueError(f"no arrival times are given for position {position!r}")
        given = arrival_times[position]
    else:
        given = arrival_times
    arrival = tuple(given)
    if len(arrival) != len(rooms) or not all(
        isinstance(a, int | numpy.integer) and not isinstance(a, bool) and a >= 0 for a in arrival
    ):
        raise ValueError(
            f"the arrival times at {position!r} must be one whole number of samples "
            f"from 0 on per speaker, not {given}"
        )
    return tuple(int(a) for a in arrival)


def take_targets(
    takes: Sequence[Any],
    volume: Volume,
    *,
    lookahead_ms: float,
    calibration_gain: float = 1.0,
    bass_rolloff: BassRolloff | None = None,
) -> dict[str, Target]:
    """Each take's target, by take ID, from its own source `x` at its own
    position, with one calibration gain for every take and level (P-12): the
    relative levels of the excerpts are kept."""
    return {
        take.take_id: stereo_target(
            volume,
            take.x,
            lookahead_ms=lookahead_ms,
            calibration_gain=calibration_gain,
            bass_rolloff=bass_rolloff,
            positions=[take.position],
        )
        for take in takes
    }


@dataclass(frozen=True)
class TargetSettings:
    """How every input's target is built, kept apart from any one input: the
    rooms' (or `arrival_times`') first arrivals at each position, the one
    `calibration_gain` (P-12) and the shared `bass_rolloff`. A method that
    tries several lookaheads or inputs (the linear-only baseline's search,
    P-32) builds each target from these, so every input and lookahead is
    scored against a target made the same way (P-33). `volume` is read for
    the first arrivals and the sample rate only."""

    volume: Volume
    calibration_gain: float = 1.0
    bass_rolloff: BassRolloff | None = None
    arrival_times: Mapping[str, Sequence[int]] | None = None

    def build(self, x: numpy.ndarray, *, lookahead_ms: float, positions: Sequence[str]) -> Target:
        """`stereo_target` for the input `x` at `positions` and `lookahead_ms`."""
        return stereo_target(
            self.volume,
            x,
            lookahead_ms=lookahead_ms,
            calibration_gain=self.calibration_gain,
            bass_rolloff=self.bass_rolloff,
            positions=positions,
            arrival_times=self.arrival_times,
        )


@dataclass(frozen=True)
class TargetScores:
    """Every method's error against one target (`score_predictions`).

    `errors` maps each method to its error by position (or one error, for a
    target without position IDs). `bandwidth_hz` is the target's, and
    `active_bands`, for a band weighting, the bands that count at each
    position: the same for every method, since they come from the target."""

    errors: dict[str, Any]
    target: Target
    bandwidth_hz: tuple[float, float]
    active_bands: Any


def score_predictions(
    predictions: Mapping[str, "numpy.ndarray | Mapping[str, numpy.ndarray]"],
    target: Target,
    weighting: Weighting = "none",
) -> TargetScores:
    """Score each method's predicted (or recorded) mic signals against the one
    `target`, with one `weighting`: `waveform_error` at each of the target's
    positions, against the target's own samples there. A method must give a
    signal at every position of the target, each as long as the target."""
    by_id = isinstance(target.samples, Mapping)
    errors: dict[str, Any] = {}
    for method, mics in predictions.items():
        if by_id:
            if not isinstance(mics, Mapping) or set(mics) != set(target.samples):
                given = sorted(mics) if isinstance(mics, Mapping) else "one signal"
                raise ValueError(
                    f"{method!r} must give a signal at the target's positions "
                    f"{list(target.samples)}, not {given}"
                )
            errors[method] = {
                position: waveform_error(_signal(mics[position], wanted), wanted, weighting)
                for position, wanted in target.samples.items()
            }
        else:
            wanted = target.at(None)
            errors[method] = waveform_error(_signal(mics, wanted), wanted, weighting)
    active = None
    if isinstance(weighting, BandWeighting):
        if by_id:
            active = {
                position: error_bank(weighting, wanted)[1] > 0
                for position, wanted in target.samples.items()
            }
        else:
            active = error_bank(weighting, target.at(None))[1] > 0
    return TargetScores(errors, target, target.bandwidth_hz, active)


def _signal(mic: Any, wanted: numpy.ndarray) -> numpy.ndarray:
    mic = numpy.asarray(mic, dtype=numpy.float64)
    if mic.shape != wanted.shape:
        raise ValueError(f"a prediction has shape {mic.shape} and the target {wanted.shape}")
    return mic
