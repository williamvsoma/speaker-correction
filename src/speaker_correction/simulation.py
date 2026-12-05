"""A simulated speaker and room, a linear corrector fitted to it, and the error
on held-out input: the thin end-to-end slice of ADR 0001 (P-09).

The room is purely linear (P-37): one impulse response from the signal sent to
the DAC to the mic. The speaker may add distortion with known parameters before
the room (H1); `simulate_room` gives the mic signal and `simulated_distortion`
its nonlinear contribution. The corrector is one causal FIR filter, fitted by regularised
least squares (P-05) so that the mic signal approaches the target: the input
delayed by the travel time plus the lookahead (P-33, with one speaker and the
calibration constant at 1). Nothing here plays or records.

In stereo (D-14, D-17) two independent simulated speakers, each with its own
drive, distortion and room impulse response, sum at the one mic. The linear
corrector is four FIR filters (`LinearFilters`): left to left, right to right,
left to right and right to left. `apply_linear` turns the two input channels
into the two speaker drives, and the target is each channel delayed by its own
travel time plus the common lookahead, summed (P-33). `simulate_room`,
`target`, `fit_linear` and `held_out_error` take a pair of rooms, left then
right, for two speakers and one room for one speaker.

The listening volume holds several mic positions (D-06). A room per position
is a mapping from position ID to that position's room, or pair of rooms: one
linear impulse response per speaker and position (training.md, What the model
does and does not learn). `simulate_room` and `target` then give one signal per
requested position, by ID. `fit_linear` fits one set of filters to the
requested positions, minimising the mean over positions of each position's
`waveform_error`, and `held_out_error_by_position` scores the same filters at
any position of the volume, fitted or not (Q-04). `generate_listening_volume`
generates such a volume, with each position delayed by its own first arrival
per speaker (P-33).
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy
import scipy.fft
import scipy.linalg
import scipy.signal
import scipy.sparse.linalg

from speaker_correction.cross_feed_constraint import (
    CROSS_FEED_TOLERANCE,
    capped_cross_paths,
    check_cross_feed_tolerance,
    constrain_cross_feed,
    cross_feed_excess,
)
from speaker_correction.loss import (
    BandWeighting,
    Weighting,
    check_effort_lambda,
    error_bank,
    error_filter,
    split_into_bands,
    waveform_error,
)

if TYPE_CHECKING:
    from speaker_correction.cross_feed_cap import CrossFeedCap
    from speaker_correction.shared_target import Target

SAMPLE_RATE = 48_000
"""The sample rate of the rig (D-23)."""

SPEED_OF_SOUND = 343.0
"""Metres per second in air at room temperature."""

LOOKBACK_MS = 500.0
"""The starting lookback: how long bass can ring in a domestic room (D-07),
24,000 taps at 48 kHz."""

LOOKAHEAD_MS = 250.0
"""The starting lookahead for files processed ahead of time (D-33)."""


@dataclass(frozen=True)
class Room:
    """A simulated linear path from the DAC to the mic.

    `travel_delay` is the delay the target allows for the travel time, in
    samples: the first arrival, where the direct sound sits in
    `impulse_response`. In a listening volume each position has its own room
    per speaker, so each position and speaker is delayed by its own travel
    time to that position (P-33).
    """

    impulse_response: numpy.ndarray
    travel_delay: int
    sample_rate: int

    def play(self, signal: numpy.ndarray) -> numpy.ndarray:
        """What the mic records when `signal` is sent, cut to the signal's length."""
        signal = numpy.asarray(signal, dtype=numpy.float64)
        return scipy.signal.fftconvolve(signal, self.impulse_response)[: signal.size]


def _owned_taps(taps, name: str) -> numpy.ndarray:
    """A read-only copy of `taps`: the filter's own state, which nothing else
    holds and no other method can change in place."""
    taps = numpy.array(taps, dtype=numpy.float64)
    if taps.ndim != 1 or taps.size == 0 or not numpy.all(numpy.isfinite(taps)):
        raise ValueError(f"{name} must be a non-empty list of finite taps")
    taps.flags.writeable = False
    return taps


def _check_sample_rate_field(sample_rate) -> None:
    if sample_rate is not None and not (
        isinstance(sample_rate, int | numpy.integer) and sample_rate > 0
    ):
        raise ValueError(
            f"the sample rate must be a positive whole number of Hz, not {sample_rate}"
        )


class _Reach:
    """The lookahead and lookback of a fitted filter, in samples and, when the
    sample rate it was fitted at is known, in milliseconds.

    The time convention (corrector.md, Linear part): the target is the input
    delayed by the travel time plus `lookahead`, so mic sample n is scored
    against input sample n - travel - lookahead, the target's moment. Tap k of
    a filter sits at offset k - lookahead from it: negative offsets are future
    samples, the lookahead; positive ones past samples, the lookback."""

    lookahead: int
    sample_rate: int | None

    @property
    def lookback(self) -> int:  # pragma: no cover - each class defines its own
        raise NotImplementedError

    @property
    def offsets(self) -> numpy.ndarray:
        """Each tap's offset from the target's moment, in samples: -lookahead
        (the farthest future sample) to lookback (the farthest past one)."""
        return numpy.arange(-self.lookahead, self.lookback + 1)

    def _ms(self, samples: int) -> float:
        if self.sample_rate is None:
            raise ValueError("this filter was not given the sample rate it was fitted at")
        return samples * 1000 / self.sample_rate

    @property
    def lookahead_ms(self) -> float:
        """The effective lookahead in milliseconds: whole samples at the sample rate."""
        return self._ms(self.lookahead)

    @property
    def lookback_ms(self) -> float:
        """The effective lookback in milliseconds: whole samples at the sample rate."""
        return self._ms(self.lookback)


@dataclass(frozen=True)
class LinearCorrector(_Reach):
    """A causal FIR filter. Its `lookahead`, in samples, is how far ahead of the
    target's moment it can see: the target is delayed by that much. The taps
    after the target's moment are its `lookback`. `sample_rate` is the rate it
    was fitted at, which counts its samples (None for a filter built by hand).

    The taps are a read-only copy, so a corrector's filter is its own: a method
    that starts from it (the joint system, P-05) changes a copy, never it."""

    taps: numpy.ndarray
    lookahead: int
    sample_rate: int | None = None

    def __post_init__(self) -> None:
        taps = _owned_taps(self.taps, "taps")
        if not 0 <= self.lookahead < taps.size:
            raise ValueError(
                f"the lookahead ({self.lookahead}) must be under the filter length ({taps.size})"
            )
        _check_sample_rate_field(self.sample_rate)
        object.__setattr__(self, "taps", taps)

    @property
    def lookback(self) -> int:
        """How many past samples, after the target's moment, the filter reaches."""
        return self.taps.size - 1 - self.lookahead

    def apply(self, signal: numpy.ndarray) -> numpy.ndarray:
        """Filter `signal`, cut to its length."""
        signal = numpy.asarray(signal, dtype=numpy.float64)
        return scipy.signal.fftconvolve(signal, self.taps)[: signal.size]


def no_correction(lookahead: int = 0) -> LinearCorrector:
    """The input passed through, delayed by the lookahead so that it is scored
    against the same target as a corrector with that lookahead."""
    taps = numpy.zeros(lookahead + 1)
    taps[lookahead] = 1.0
    return LinearCorrector(taps=taps, lookahead=lookahead)


@dataclass(frozen=True)
class LinearFilters(_Reach):
    """The stereo linear corrector: four causal FIR filters (D-14). The first
    channel named is the input's, the second the speaker's: `left_to_right`
    carries the left input to the right speaker's drive. They share one
    `lookahead`, in samples: the target is delayed by that much (P-33), and
    `sample_rate`, as in `LinearCorrector`. Each filter is a read-only copy, as
    in `LinearCorrector`.

    `alignment` is the time alignment (D-05): the delay, in samples, of the left
    and then the right speaker's drive after the filters, from
    `alignment.align_speakers`. The filters are fitted and scored with it in
    place."""

    left_to_left: numpy.ndarray
    right_to_right: numpy.ndarray
    left_to_right: numpy.ndarray
    right_to_left: numpy.ndarray
    lookahead: int
    sample_rate: int | None = None
    alignment: tuple[int, int] = (0, 0)

    def __post_init__(self) -> None:
        _check_sample_rate_field(self.sample_rate)
        for name in PATHS:
            object.__setattr__(self, name, _owned_taps(getattr(self, name), name))
        object.__setattr__(self, "alignment", _check_alignment(self.alignment))

    @property
    def lookback(self) -> int:
        """How many past samples the longest of the four filters reaches."""
        return max(getattr(self, name).size for name in PATHS) - 1 - self.lookahead


def _check_alignment(alignment) -> tuple[int, int]:
    delays = tuple(alignment)
    if len(delays) != 2 or not all(
        isinstance(d, (int, numpy.integer)) and not isinstance(d, bool) and d >= 0
        for d in delays
    ):
        raise ValueError(
            f"the alignment must be two delays in whole samples from 0 on, "
            f"the left speaker's then the right's: {alignment}"
        )
    return (int(delays[0]), int(delays[1]))


def _delayed(response: numpy.ndarray, delay: int) -> numpy.ndarray:
    return numpy.concatenate([numpy.zeros(delay), response])


PATHS = ("left_to_left", "right_to_right", "left_to_right", "right_to_left")
"""The four signal paths of `LinearFilters`, in the order the fit solves them."""


def apply_linear(x: numpy.ndarray, filters: "LinearCorrector | LinearFilters") -> numpy.ndarray:
    """The speaker drive(s) for the input `x`, cut to the input's length, under
    the fit's time convention (`LinearCorrector`'s offsets): drive sample n
    holds the filter's view of input samples n - lookahead - lookback to n,
    so it answers to the target's moment n - lookahead.

    For one `LinearCorrector`, `x` is one channel and the drive its filtered
    input. For the four `LinearFilters`, `x` is two channels (2, frames) and
    the drives (left, right) are

        left drive  = left_to_left * left input + right_to_left * right input
        right drive = right_to_right * right input + left_to_right * left input

    each then delayed by its speaker's `alignment`.
    """
    if isinstance(filters, LinearCorrector):
        return filters.apply(x)
    left, right = _two_channels(x, "the input")
    frames = left.size

    def path(signal: numpy.ndarray, taps: numpy.ndarray) -> numpy.ndarray:
        return scipy.signal.fftconvolve(signal, taps)[:frames]

    drives = numpy.stack(
        [
            path(left, filters.left_to_left) + path(right, filters.right_to_left),
            path(right, filters.right_to_right) + path(left, filters.left_to_right),
        ]
    )
    aligned = numpy.zeros_like(drives)
    for speaker, delay in enumerate(filters.alignment):
        aligned[speaker, delay:] = drives[speaker, : max(frames - delay, 0)]
    return aligned


def no_stereo_correction(lookahead: int = 0, alignment=(0, 0)) -> LinearFilters:
    """Each channel passed to its own speaker, delayed by the lookahead, and
    nothing across: scored against the same target as filters with that lookahead.
    With an `alignment`, each speaker's drive is also delayed by its own."""
    through = no_correction(lookahead).taps
    nothing = numpy.zeros(1)
    return LinearFilters(through, through, nothing, nothing, lookahead, alignment=alignment)


def _two_channels(x: numpy.ndarray, what: str) -> numpy.ndarray:
    x = numpy.asarray(x, dtype=numpy.float64)
    if x.ndim != 2 or x.shape[0] != 2:
        raise ValueError(f"{what} must hold two channels (2, frames), not shape {x.shape}")
    return x


def _two_rooms(rooms: Sequence[Room]) -> tuple[Room, Room]:
    rooms = tuple(rooms)
    if len(rooms) != 2 or not all(isinstance(room, Room) for room in rooms):
        raise ValueError("give two rooms, the left speaker's then the right's")
    if rooms[0].sample_rate != rooms[1].sample_rate:
        raise ValueError(
            f"the two rooms' sample rates differ: "
            f"{rooms[0].sample_rate} and {rooms[1].sample_rate} Hz"
        )
    return rooms[0], rooms[1]


Volume = Mapping[str, "Room | Sequence[Room]"]
"""A listening volume: each mic position's ID mapped to its room, for one
speaker, or its pair of rooms, the left speaker's then the right's."""


def _positions(
    volume: "Room | Sequence[Room] | Volume", positions: Sequence[str] | None
) -> "dict[str, Room | tuple[Room, Room]] | None":
    """The requested positions of `volume` and their rooms, in the order
    requested (every position, in the volume's order, by default). None when
    `volume` is the room(s) of one position, with no position IDs."""
    if not isinstance(volume, Mapping):
        if positions is not None:
            raise ValueError(
                "position IDs need the rooms by position: a mapping from position ID to its room(s)"
            )
        return None
    if not volume:
        raise ValueError("the listening volume holds no position")
    placed: dict[str, Room | tuple[Room, Room]] = {
        position: rooms if isinstance(rooms, Room) else _two_rooms(rooms)
        for position, rooms in volume.items()
    }
    if len({isinstance(rooms, Room) for rooms in placed.values()}) > 1:
        raise ValueError(
            "every position must hold the same speakers: one room each, or a pair each"
        )
    rates = {
        (rooms if isinstance(rooms, Room) else rooms[0]).sample_rate for rooms in placed.values()
    }
    if len(rates) > 1:
        raise ValueError(f"the positions' sample rates differ: {sorted(rates)} Hz")
    chosen = list(placed) if positions is None else list(positions)
    if not chosen:
        raise ValueError("no position is requested")
    if len(set(chosen)) != len(chosen):
        raise ValueError(f"a position is requested twice: {chosen}")
    for position in chosen:
        if position not in placed:
            raise ValueError(f"unknown position {position!r}: the volume holds {list(placed)}")
    return {position: placed[position] for position in chosen}


CUBE_POSITIONS: dict[str, tuple[float, float, float]] = {
    "centre": (0.0, 0.0, 0.0),
    **{
        f"corner{'+' if x > 0 else '-'}{'+' if y > 0 else '-'}{'+' if z > 0 else '-'}": (x, y, z)
        for x in (0.15, -0.15)
        for y in (0.15, -0.15)
        for z in (0.15, -0.15)
    },
}
"""The nine training positions of measurement.md: the centre and the eight
corners of a 30 cm cube around it, in metres. x points from the listener to
the speakers, y to the left and z up. A corner's ID gives the signs of its x,
y and z: `corner+-+` is in front, to the right and above."""


def generate_listening_volume(
    seed: int,
    positions: Mapping[str, Sequence[float]] = CUBE_POSITIONS,
    speakers: int = 1,
    sample_rate: int = SAMPLE_RATE,
    length_s: float = 0.1,
    reflections: int = 12,
) -> "dict[str, Room | tuple[Room, Room]]":
    """Generate a listening volume from a seed: one room per speaker and
    position, for `positions` given as (x, y, z) in metres from the centre of
    the volume (as `CUBE_POSITIONS`).

    The speakers stand 1.5 to 3 m in front of the centre: one straight ahead,
    or two 30° to the left and right. Each speaker has `reflections` image
    sources farther away in seeded directions, each of either sign, and one
    room mode between 40 and 120 Hz whose level varies across the volume as a
    plane standing wave. At each position the direct sound and every
    reflection arrive after their own distance (to the nearest sample) and
    fall with it, so the positions agree in the bass and differ where a
    centimetre matters. Each room's `travel_delay` is that position's own direct
    arrival from that speaker (P-33).
    """
    if speakers not in (1, 2):
        raise ValueError(f"a listening volume has one or two speakers, not {speakers}")
    rng = numpy.random.default_rng(seed)
    frames = round(length_s * sample_rate)
    distance = rng.uniform(1.5, 3.0)
    angles = (0.0,) if speakers == 1 else (math.radians(30.0), math.radians(-30.0))
    farthest = 0.8 * length_s * SPEED_OF_SOUND
    if farthest <= 1.2 * distance:
        raise ValueError(f"a response of {length_s} s is too short for the reflections")
    places = {
        position: numpy.asarray(place, dtype=numpy.float64) for position, place in positions.items()
    }
    for position, place in places.items():
        if place.shape != (3,) or not numpy.all(numpy.isfinite(place)):
            raise ValueError(f"position {position!r} must be three finite coordinates in metres")
        if numpy.linalg.norm(place) >= 0.5 * distance:
            raise ValueError(f"position {position!r} is too far from the centre of the volume")

    def delay(metres: numpy.ndarray) -> numpy.ndarray:
        return numpy.rint(metres / SPEED_OF_SOUND * sample_rate).astype(int)

    by_speaker = []
    for angle in angles:
        source = distance * numpy.array([math.cos(angle), math.sin(angle), 0.0])
        directions = rng.normal(size=(reflections, 3))
        directions /= numpy.linalg.norm(directions, axis=1, keepdims=True)
        images = rng.uniform(1.2 * distance, farthest, size=(reflections, 1)) * directions
        signs = rng.choice([-1.0, 1.0], size=reflections)
        reflectances = rng.uniform(0.3, 0.8, size=reflections)
        mode_hz = rng.uniform(40.0, 120.0)
        mode_direction = rng.normal(size=3)
        mode_direction /= numpy.linalg.norm(mode_direction)
        mode_phase = rng.uniform(0.0, 2.0 * numpy.pi)
        rooms = {}
        for position, place in places.items():
            response = numpy.zeros(frames)
            direct = numpy.linalg.norm(source - place)
            arrival = int(delay(numpy.array(direct)))
            response[arrival] = distance / direct
            spread = numpy.linalg.norm(images - place, axis=1)
            gains = signs * reflectances * distance / spread
            numpy.add.at(response, delay(spread), gains)
            after = numpy.arange(frames - arrival) / sample_rate
            shape = numpy.cos(
                2 * numpy.pi * mode_hz / SPEED_OF_SOUND * mode_direction @ place + mode_phase
            )
            decay_s = length_s / 4
            response[arrival:] += (
                0.02
                * shape
                * numpy.sin(2 * numpy.pi * mode_hz * after)
                * numpy.exp(-after / decay_s)
            )
            rooms[position] = Room(response, arrival, sample_rate)
        by_speaker.append(rooms)
    if speakers == 1:
        return dict(by_speaker[0])
    return {position: (by_speaker[0][position], by_speaker[1][position]) for position in places}


def generate_room(
    seed: int,
    sample_rate: int = SAMPLE_RATE,
    length_s: float = 0.1,
    reflections: int = 12,
) -> Room:
    """Generate a small linear room from a seed.

    The direct sound arrives with gain 1 after a travel time for 1.5 to 3 m. Sparse
    reflections of either sign decay after it, and one decaying room mode between
    40 and 120 Hz rings over the length of the response.
    """
    rng = numpy.random.default_rng(seed)
    frames = round(length_s * sample_rate)
    travel_delay = round(rng.uniform(1.5, 3.0) / SPEED_OF_SOUND * sample_rate)
    if travel_delay >= frames:
        raise ValueError(f"a response of {length_s} s is shorter than the travel time")

    response = numpy.zeros(frames)
    response[travel_delay] = 1.0
    decay_s = length_s / 4
    delays = rng.integers(travel_delay + 1, frames, size=reflections)
    times = (delays - travel_delay) / sample_rate
    gains = rng.choice([-1.0, 1.0], size=reflections) * rng.uniform(0.2, 0.6, size=reflections)
    numpy.add.at(response, delays, gains * numpy.exp(-times / decay_s))

    after = numpy.arange(frames - travel_delay) / sample_rate
    mode_hz = rng.uniform(40.0, 120.0)
    mode = 0.02 * numpy.sin(2 * numpy.pi * mode_hz * after) * numpy.exp(-after / decay_s)
    response[travel_delay:] += mode
    return Room(impulse_response=response, travel_delay=travel_delay, sample_rate=sample_rate)


@dataclass(frozen=True)
class SpeakerDistortion:
    """The simulated speaker's distortion: known parameters, kept as ground truth.

    The drive `u` sent to the DAC leaves the speaker as

        u + coefficients[0]·u² + coefficients[1]·u³ + ...

    a memoryless polynomial, so the distortion depends on level (H1): at twice
    the drive, the term in u^k is 2^k times as large. A tone at amplitude A gets
    harmonics (an a2 of `coefficients[0]` puts a2·A²/2 at twice its frequency),
    and two tones get intermodulation at their sum and difference. No
    coefficients is a linear speaker.
    """

    coefficients: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        coefficients = tuple(float(c) for c in self.coefficients)
        if not all(numpy.isfinite(coefficients)):
            raise ValueError(f"the distortion coefficients must be finite: {coefficients}")
        object.__setattr__(self, "coefficients", coefficients)

    def nonlinear(self, drive: numpy.ndarray) -> numpy.ndarray:
        """What the speaker adds to `drive`, before the room."""
        drive = numpy.asarray(drive, dtype=numpy.float64)
        added = numpy.zeros_like(drive)
        for power, coefficient in enumerate(self.coefficients, start=2):
            added += coefficient * drive**power
        return added


def simulate_room(
    u: numpy.ndarray,
    room: "Room | Sequence[Room] | Volume",
    speaker_distortion: SpeakerDistortion | Sequence[SpeakerDistortion | None] | None = None,
    positions: Sequence[str] | None = None,
) -> "numpy.ndarray | dict[str, numpy.ndarray]":
    """The simulated mic signal for the drive `u`: the speaker's distortion, then
    the linear room (P-03's order: driver model, then room impulse response).

    It is the linear contribution, `room.play(u)`, plus `simulated_distortion`.
    Without `speaker_distortion` the speaker is linear.

    For two speakers, `u` is the two drives (2, frames), `room` the left and
    right speakers' rooms and `speaker_distortion` one distortion (or None) per
    speaker. Each speaker is simulated on its own, and the mic signal is the sum
    of the two: the room is linear and the speakers are independent.

    For a listening volume, `room` maps each position ID to that position's
    room(s), one impulse response per speaker and position. It gives one mic
    signal per position in `positions` (every position by default), by ID in
    the order requested. Each speaker keeps its distortion at every position.
    """
    volume = _positions(room, positions)
    if volume is not None:
        return {
            position: simulate_room(u, rooms, speaker_distortion)
            for position, rooms in volume.items()
        }
    if isinstance(room, Room):
        u = numpy.asarray(u, dtype=numpy.float64)
        if speaker_distortion is None:
            return room.play(u)
        if not isinstance(speaker_distortion, SpeakerDistortion):
            raise ValueError("one speaker takes one distortion")
        return room.play(u + speaker_distortion.nonlinear(u))
    rooms = _two_rooms(room)
    drives = _two_channels(u, "the drive")
    if isinstance(speaker_distortion, SpeakerDistortion):
        raise ValueError("give two distortions (or None), one per speaker")
    distortions = (None, None) if speaker_distortion is None else tuple(speaker_distortion)
    if len(distortions) != 2:
        raise ValueError("give two distortions (or None), one per speaker")
    left, right = (
        simulate_room(drive, own_room, distortion)
        for drive, own_room, distortion in zip(drives, rooms, distortions, strict=True)
    )
    return left + right


def simulated_distortion(
    u: numpy.ndarray, room: Room, speaker_distortion: SpeakerDistortion
) -> numpy.ndarray:
    """The nonlinear contribution at the mic for the drive `u`: what the
    speaker's distortion adds, carried through the linear room. With the linear
    contribution, `room.play(u)`, it sums to `simulate_room(u, room,
    speaker_distortion)`. It is the ground truth a corrector's neural parts are
    compared against."""
    return room.play(speaker_distortion.nonlinear(u))


def generate_input(seed: int, frames: int, rms: float = 0.1) -> numpy.ndarray:
    """White noise from a seed, well within full scale. Fitting and scoring take
    inputs from different seeds."""
    return numpy.random.default_rng(seed).normal(scale=rms, size=frames)


def generate_stereo_input(seed: int, frames: int, rms: float = 0.1) -> numpy.ndarray:
    """Two independent channels of white noise (2, frames) from one seed. Left
    and right are uncorrelated, so a fit can tell the two inputs' paths apart (D-32)."""
    return numpy.random.default_rng(seed).normal(scale=rms, size=(2, frames))


def target(
    room: "Room | Sequence[Room] | Volume",
    signal: numpy.ndarray,
    lookahead: int,
    positions: Sequence[str] | None = None,
) -> "numpy.ndarray | dict[str, numpy.ndarray]":
    """The input delayed by the room's travel time plus the lookahead.

    For two rooms and two channels (2, frames): each channel delayed by its own
    speaker's travel time plus the common lookahead, then summed, since the one
    mic hears both speakers (P-33, with the calibration constant at 1).

    For a listening volume: the target at each position in `positions` (every
    position by default), by ID, from that position's rooms' travel delays."""
    volume = _positions(room, positions)
    if volume is not None:
        return {position: target(rooms, signal, lookahead) for position, rooms in volume.items()}
    if not isinstance(room, Room):
        rooms = _two_rooms(room)
        left, right = _two_channels(signal, "the input")
        return target(rooms[0], left, lookahead) + target(rooms[1], right, lookahead)
    signal = numpy.asarray(signal, dtype=numpy.float64)
    delay = room.travel_delay + lookahead
    delayed = numpy.zeros_like(signal)
    if delay < signal.size:
        delayed[delay:] = signal[: signal.size - delay]
    return delayed


_travel_target = target
"""`target`, under a name the functions that take a supplied `target` keep."""


def _check_target_reaches(room: Room, signal: numpy.ndarray, lookahead: int) -> None:
    delay = room.travel_delay + lookahead
    frames = signal.shape[-1]
    if frames <= delay:
        raise ValueError(
            f"a signal of {frames} samples is not longer than the target's delay "
            f"({room.travel_delay} travel + {lookahead} lookahead), so the target is all zeros"
        )


def smoothing_profile(lookahead: int, lookback: int) -> numpy.ndarray:
    """How much the smoothing charges each tap of a filter reaching `lookahead`
    samples ahead of the target's moment and `lookback` after it: 0 at the
    target's moment, rising with the square of the distance from it to 1 at
    each end of the filter."""
    offsets = numpy.arange(-lookahead, lookback + 1, dtype=numpy.float64)
    reach = numpy.where(offsets < 0, lookahead, lookback)
    return numpy.divide(offsets, reach, out=numpy.zeros_like(offsets), where=reach > 0) ** 2


def _check_setting(value: float, name: str) -> float:
    value = float(value)
    if not (numpy.isfinite(value) and value >= 0):
        raise ValueError(f"{name} must be finite and not negative, not {value}")
    return value


def fit_linear(
    room: "Room | Sequence[Room] | Volume",
    signal: numpy.ndarray,
    *,
    lookback_ms: float = LOOKBACK_MS,
    lookahead_ms: float | None = None,
    sample_rate_hz: int = SAMPLE_RATE,
    linear_smoothing: float = 0.0,
    linear_regularization: float = 1e-6,
    weighting: Weighting = "none",
    effort_lambda: float = 0.0,
    effort_filter: Weighting = "none",
    positions: Sequence[str] | None = None,
    alignment=None,
    target: "Target | None" = None,
    cross_feed_cap: "CrossFeedCap | None" = None,
    cross_feed_tolerance: float = CROSS_FEED_TOLERANCE,
) -> "LinearCorrector | LinearFilters":
    """Fit a FIR corrector by regularised least squares on one input (P-05).

    The filter reaches `lookahead_ms` ahead of the target's moment and
    `lookback_ms` after it, set independently (D-07): `lookahead + lookback + 1`
    taps, each length `round(ms * sample_rate_hz / 1000)` samples. Changing one
    leaves the other's taps where they were. `sample_rate_hz` must be the
    room's; it starts at 48 kHz (D-23). The starting lookback is 500 ms and the
    lookahead 250 ms (D-33). The fit reports the effective lengths in samples
    at that rate (`lookahead`, `lookback`, `sample_rate`, `offsets`). The time
    convention is `LinearCorrector`'s: the target is the input delayed by the
    travel time plus the lookahead, and every sample of the signal from rest
    is scored, as `held_out_error` scores it. Each call solves afresh and
    returns filters of its own, read-only, so a fit never starts from, nor
    shares, filters another method has changed.

    It minimises the same `waveform_error` that `held_out_error` scores, over the
    same samples, with the same `weighting`. The room, the corrector and the error
    filters are linear, causal and start from rest, so their order does not change
    the first `signal.size` samples: the corrector is fitted from the mic signal
    of the uncorrected input, through each error filter, to the target through the
    same filter. A band weighting normalises each band to the energy of this
    input's target in that band (`loss.error_bank`).

    `linear_regularization` is relative to the weighted mic signal's energy: its
    weighted error against silence. `linear_smoothing`, relative to the same
    energy, charges each tap's square by `smoothing_profile`: nothing at the
    target's moment, the full amount at either end of the filter. It is a soft
    window on the taps, so it shortens the filter where the error gains little
    from its length and smooths its frequency response, as a shorter window
    does. Both penalties are quadratic, so the fit stays regularised least
    squares; at 0 smoothing it is the plain regularised fit.

    `effort_lambda` adds the effort penalty (P-01): the fit minimises
    `waveform_error` plus `effort_penalty` of the drive, the corrector's output
    sent to the simulated speaker, through `effort_filter`. Both terms average
    over the same samples. At 0 (the default) nothing is charged for drive.

    Given two rooms (the left speaker's, then the right's) and two input channels
    (2, frames), it fits the four filters of `LinearFilters` together, `taps`
    each, against the stereo `target`. The mic signal is linear in the four
    filters: each path's input through its speaker's room, summed. The effort
    penalty averages over both drives, as `effort_penalty` does over speakers,
    and the regularisation is relative to the mean weighted mic energy of the
    four paths. One mic hears each input's two paths only as their sum, so the
    error alone leaves the split between them open; the regularisation, which
    must be above 0, picks the split that uses the least filter energy.

    Given a listening volume (position IDs mapped to each position's room or
    pair of rooms), it fits one set of filters to the positions in `positions`
    (every position by default): it minimises the mean over those positions of
    each position's `waveform_error` against its own target (a band weighting
    normalised to that position's target), plus the effort penalty of the one
    drive. Where the positions disagree the fit settles between them
    (training.md, Loss). The regularisation is relative to the mean over
    positions of the weighted mic energy.

    `alignment`, for two rooms only, delays the left and the right speaker's
    drive by its own number of samples before the filters are fitted (D-05,
    `alignment.align_speakers`), and the filters returned carry it, so
    `held_out_error` scores them with the same alignment. The target keeps each
    room's own first arrival (P-33): the alignment moves where each speaker's
    sound arrives, not where the target asks for it, and the filters make up the
    difference within the lookahead. A causal filter can bring a drive earlier
    only by up to its lookahead, so an alignment delay above the lookahead is
    refused rather than fitted to filters that barely correct.

    `target`, a `shared_target.Target` built from this `signal`, is what the
    fit minimises the error against, in place of the target from the rooms'
    travel delays at calibration gain 1: its own first arrivals, calibration
    gain and bass roll-off, so every method fits and is scored against the
    same samples (P-33). Its lookahead is the fit's; `lookahead_ms`, if also
    given, must round to it. It must hold every position fitted.

    `cross_feed_cap`, a `cross_feed_cap.CrossFeedCap`, for two rooms only,
    keeps both cross paths within the cap against their direct paths
    (`cross_feed_constraint`): the least squares solves each cross path in the
    capped representation, which has no trainable values above the upper limit
    (D-25); the shared projection `constrain_cross_feed` brings it within the
    cap, the direct paths are refitted around it, and the projection ends the
    fit. The fit then checks the filters it returns on the check grid and
    raises if they exceed the cap there. `cross_feed_tolerance` is the leakage
    floor, an absolute gain from the input to the opposite drive (the bound
    is `C(f) |Hdirect(f)| + cross_feed_tolerance`, −80 dB to start), and the
    representation's reconstruction tolerance, an amplitude ratio to the cross
    path's own largest gain that bounds its response at and above the upper
    limit. A joint training run keeps the
    constraint by calling `constrain_cross_feed` with the same cap and
    tolerance after each update. Without a cap the cross paths are free at
    every frequency, as before; the `none` preset also leaves them free.
    """
    if cross_feed_cap is not None:
        cross_feed_tolerance = check_cross_feed_tolerance(cross_feed_tolerance)
    effort_lambda = check_effort_lambda(effort_lambda)
    lookback_ms = _check_setting(lookback_ms, "lookback_ms")
    if lookahead_ms is None:
        lookahead_ms = LOOKAHEAD_MS if target is None else target.lookahead * 1000 / sample_rate_hz
    lookahead_ms = _check_setting(lookahead_ms, "lookahead_ms")
    linear_smoothing = _check_setting(linear_smoothing, "linear_smoothing")
    linear_regularization = _check_setting(linear_regularization, "linear_regularization")
    if not (isinstance(sample_rate_hz, int | numpy.integer) and sample_rate_hz > 0):
        raise ValueError(
            f"the sample rate must be a positive whole number of Hz, not {sample_rate_hz}"
        )
    lookahead = round(lookahead_ms * sample_rate_hz / 1000)
    lookback = round(lookback_ms * sample_rate_hz / 1000)
    taps = lookahead + lookback + 1
    if target is not None:
        _check_given_target(target, signal, lookahead, sample_rate_hz)
    volume = _positions(room, positions)
    placed = [room] if volume is None else list(volume.values())
    stereo = not isinstance(placed[0], Room)
    if not stereo and alignment is not None:
        raise ValueError("an alignment is for two speakers; one room takes none")
    if not stereo and cross_feed_cap is not None:
        raise ValueError("a cross-feed cap is for two speakers; one room has no cross path")
    delays = _check_alignment((0, 0) if alignment is None else alignment)
    if max(delays) > lookahead:
        raise ValueError(
            f"an alignment delay of {max(delays)} samples is beyond the lookahead "
            f"({lookahead}): the target keeps each speaker's first arrival, and a "
            f"causal filter can bring a delayed drive earlier only within the lookahead"
        )
    if stereo:
        by_position = [_two_rooms(rooms) for rooms in placed]
        signal = _two_channels(signal, "a stereo fitting signal")
        if not linear_regularization > 0:
            raise ValueError(
                "the four filters need a regularisation above 0: one mic leaves "
                "the split between each input's two paths open"
            )
    else:
        by_position = [(rooms,) for rooms in placed]
        signal = numpy.asarray(signal, dtype=numpy.float64)
    if sample_rate_hz != by_position[0][0].sample_rate:
        raise ValueError(
            f"the fit's sample rate is {sample_rate_hz} Hz "
            f"and the room's {by_position[0][0].sample_rate} Hz"
        )
    frames = signal.shape[-1]
    if frames < taps:
        raise ValueError(
            f"a fitting signal of {frames} samples is shorter than the filter ({taps} taps)"
        )
    if target is None:
        for rooms in by_position:
            for own_room in rooms:
                _check_target_reaches(own_room, signal, lookahead)
    _check_sample_rate(by_position[0][0], weighting)
    try:
        error_filter(effort_filter)
    except ValueError as problem:
        raise ValueError(f"effort filter: {problem}") from None
    if stereo:
        inputs = signal
        # In the order of PATHS: which input each filter takes, and the speaker
        # whose room carries it to the mic.
        feeds = numpy.array([0, 1, 0, 1])
        paths_to = [0, 1, 1, 0]
        # The left drive is fed by left to left and right to left, the right
        # drive by the other two.
        drives = numpy.array([[1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 1.0, 0.0]])
    else:
        inputs = signal[None, :]
        feeds = numpy.array([0])
        paths_to = [0]
        drives = numpy.ones((1, 1))
    # Each term's response from each filter's output to what it scores: at each
    # position the room then an error filter, or the effort filter into the
    # drives that filter feeds. Each position's terms carry 1 / positions of
    # its error's gains, so the error terms sum to the mean of position errors.
    scored = []
    gain_parts = []
    target_parts = []
    ids = [None] if volume is None else list(volume)
    for position, place, rooms in zip(ids, placed, by_position, strict=True):
        if target is None:
            wanted = _travel_target(place, signal, lookahead)
        else:
            wanted = target.at(position)
        filters, gains = error_bank(weighting, wanted)
        active = gains > 0
        # Each speaker's response starts later by its alignment delay.
        speakers = [
            _delayed(rooms[speaker].impulse_response, delays[speaker]) for speaker in paths_to
        ]
        scored += [
            [scipy.signal.fftconvolve(band, speaker) for speaker in speakers]
            for band in filters[active]
        ]
        gain_parts.append(gains[active] / len(placed))
        target_parts.append(split_into_bands(wanted, filters[active]))
    responses = _stack_padded(scored)
    response_gains = numpy.concatenate(gain_parts)
    targets = numpy.concatenate(target_parts)
    if effort_lambda > 0:
        effort_taps = error_filter(effort_filter)
        # Each drive is charged after its alignment delay, as its speaker gets it.
        charged = [
            [feeds_it * _delayed(effort_taps, delay) for feeds_it in row]
            for row, delay in zip(drives, delays, strict=False)
        ]
        responses = _stack_padded([*responses, *charged])
        response_gains = numpy.concatenate(
            [response_gains, numpy.full(len(drives), effort_lambda / (len(drives) * frames))]
        )
        targets = numpy.concatenate([targets, numpy.zeros((len(drives), frames))])
    penalty = linear_regularization + linear_smoothing * smoothing_profile(lookahead, lookback)
    problem = (responses, response_gains, inputs, feeds, targets, len(scored), penalty)
    if cross_feed_cap is None:
        coefficients = _solve_valid_least_squares(*problem)
        if stereo:
            return LinearFilters(
                *coefficients, lookahead=lookahead, sample_rate=sample_rate_hz, alignment=delays
            )
        return LinearCorrector(
            taps=coefficients[0], lookahead=lookahead, sample_rate=sample_rate_hz
        )
    return _fit_within_cross_feed_cap(
        problem,
        cross_feed_cap,
        cross_feed_tolerance,
        lookahead=lookahead,
        sample_rate=sample_rate_hz,
        alignment=delays,
    )


CROSS_FEED_ROUNDS = 2
"""How many times the capped fit projects its cross paths and refits the
direct paths around them before the last projection."""


def _fit_within_cross_feed_cap(
    problem: tuple,
    cap: "CrossFeedCap",
    tolerance: float,
    *,
    lookahead: int,
    sample_rate: int,
    alignment: tuple[int, int],
) -> LinearFilters:
    """The four filters fitted within the cross-feed cap: least squares with
    each cross path in the capped representation, then `CROSS_FEED_ROUNDS` of
    the shared projection (`constrain_cross_feed`) each followed by a refit of
    the direct paths with the cross paths held where it put them, then the
    projection once more, and a check of what is returned on the check grid."""
    taps = problem[-1].size
    representation = capped_cross_paths(cap, taps, sample_rate, tolerance)
    cross_paths = [PATHS.index("left_to_right"), PATHS.index("right_to_left")]
    bases = [None] * len(PATHS)
    for path in cross_paths:
        bases[path] = representation.basis

    def filters_of(coefficients: numpy.ndarray) -> LinearFilters:
        return LinearFilters(
            *coefficients, lookahead=lookahead, sample_rate=sample_rate, alignment=alignment
        )

    filters = filters_of(_solve_valid_least_squares(*problem, bases=bases))
    held = [None] * len(PATHS)
    for path in cross_paths:
        held[path] = numpy.zeros((taps, 0))
    for _ in range(CROSS_FEED_ROUNDS):
        constrained = constrain_cross_feed(filters, cap, tolerance)
        if all(
            numpy.array_equal(getattr(constrained, PATHS[p]), getattr(filters, PATHS[p]))
            for p in cross_paths
        ):
            break
        fixed = numpy.zeros((len(PATHS), taps))
        for path in cross_paths:
            fixed[path] = getattr(constrained, PATHS[path])
        filters = filters_of(_solve_valid_least_squares(*problem, bases=held, fixed=fixed))
    filters = constrain_cross_feed(filters, cap, tolerance)
    excess = cross_feed_excess(filters, cap, tolerance=tolerance)
    if excess > 0:
        raise RuntimeError(f"the capped fit's cross paths exceed the cap by {excess:.3g}")
    return filters


def _check_given_target(given: "Target", signal, lookahead: int, sample_rate_hz: int) -> None:
    """Refuse a supplied target that was not built for this fit: from this
    input, at this lookahead and sample rate."""
    given.check_input(signal)
    if given.sample_rate != sample_rate_hz:
        raise ValueError(
            f"the target is at a sample rate of {given.sample_rate} Hz, not {sample_rate_hz} Hz"
        )
    if given.lookahead != lookahead:
        raise ValueError(
            f"the target's lookahead is {given.lookahead} samples and the filter's {lookahead}: "
            "every method shares the target's one lookahead"
        )


def _check_sample_rate(room: Room, weighting: Weighting) -> None:
    if isinstance(weighting, BandWeighting) and weighting.sample_rate_hz != room.sample_rate:
        raise ValueError(
            f"the bands are for a sample rate of {weighting.sample_rate_hz:g} Hz "
            f"and the room's is {room.sample_rate} Hz"
        )


def _stack_padded(responses) -> numpy.ndarray:
    """Stack equal-shaped lists of impulse responses, zero-padded to the longest."""
    rows = [[numpy.asarray(r, dtype=numpy.float64) for r in row] for row in responses]
    length = max(r.size for row in rows for r in row)
    stacked = numpy.zeros((len(rows), len(rows[0]), length))
    for t, row in enumerate(rows):
        for p, response in enumerate(row):
            stacked[t, p, : response.size] = response
    return stacked


def _solve_valid_least_squares(
    responses: numpy.ndarray,
    gains: numpy.ndarray,
    inputs: numpy.ndarray,
    feeds: numpy.ndarray,
    targets: numpy.ndarray,
    scored: int,
    penalty: numpy.ndarray,
    bases: "Sequence[numpy.ndarray | None] | None" = None,
    fixed: numpy.ndarray | None = None,
) -> numpy.ndarray:
    """Solve for P filters w_p of `taps` = `penalty.size` taps each, all at once:

        (sum_t g_t X_t^T X_t + E * diag(penalty)) w = sum_t g_t X_t^T targets_t

    `penalty` charges each tap of every filter: the regularisation plus the
    smoothing's share.

    `bases`, one per filter, restricts the solution: None leaves filter p's
    taps free; an array B_p (taps, K) with orthonormal columns makes them
    w_p = B_p v_p and solves for the K values v_p (the cross-feed cap's capped
    representation); K = 0 solves nothing for it. `fixed` (P, taps), zero by
    default, is added to every filter: a filter with K = 0 stays there, and
    the others are solved with its part of the scored signals in place. The
    system is then its restriction to the values, P^T (A w_fixed + A P v) =
    P^T b, preconditioned by P^T M P with M the preconditioner below over the
    filters solved for.

    Filter p takes the input `inputs[feeds[p]]`. In term t its output reaches
    what is scored through `responses[t, p]`: a room then an error filter, or the
    effort filter into a drive (zero where p does not feed it). X_t = [X_t1 ...
    X_tP] holds side by side the convolution matrices of each filter's input
    through its response, cut to the signal's length: the samples the error and
    the effort penalty count. g_t is the term's gain and `targets[t]` its target
    (zero for a drive). The first `scored` terms are the error filters, at each
    mic position in turn; E = mean_p sum_(t < scored) g_t |X_tp|², the weighted
    mic energy (of the one path, for one filter, and averaged over positions by
    their gains). With the gains of `loss.error_bank` and the effort λ over the drive
    samples counted, this is the gradient of waveform error plus effort penalty.
    Gives the filters (P, taps).

    No X_t is formed: conjugate gradients apply them by FFT, with each transform
    computed once, so memory stays O(terms × P × (taps + signal length)). The
    preconditioner comes from the (block) Toeplitz normal equations of the full
    convolutions, which also count the corrector's taps - 1 tail rows past the
    signal's end: for one filter their exact inverse, for several the inverse of
    T. Chan's block circulant approximation. Both take the penalty's mean on
    their diagonal, so a smoothing penalty that varies along the filter is left
    to the conjugate gradients.

    With several filters and one mic the system is ill-conditioned: the error
    sees each input's filters only through their sum at the mic, and the small
    regularisation alone picks the split, so convergence takes thousands of
    iterations where one filter takes tens.
    """
    filters = feeds.size
    taps = penalty.size
    frames = inputs.shape[-1]
    regressors = scipy.signal.fftconvolve(inputs[feeds][None, :, :], responses, axes=-1)
    regressors = regressors[..., :frames]
    energy = numpy.sum(regressors[:scored] ** 2, axis=-1)
    damping_by_tap = penalty * float(numpy.mean(gains[:scored] @ energy))
    damping = float(numpy.mean(damping_by_tap))
    # Long enough that no product below wraps around: the frames plus the taps.
    size = scipy.fft.next_fast_len(frames + taps, real=True)
    spectra = scipy.fft.rfft(regressors, size, axis=-1)
    weighted_conjugates = gains[:, None, None] * numpy.conj(spectra)

    def correlate_back(term_spectra: numpy.ndarray) -> numpy.ndarray:
        """sum_t g_t X_tp^T v_t for each filter p, from the spectra of v_t: lags 0
        to taps - 1."""
        summed = numpy.einsum("tpf,tf->pf", weighted_conjugates, term_spectra)
        return scipy.fft.irfft(summed, size, axis=-1)[:, :taps]

    def normal(flat: numpy.ndarray) -> numpy.ndarray:
        coefficients = flat.reshape(filters, taps)
        coefficient_spectra = scipy.fft.rfft(coefficients, size, axis=-1)
        mic = scipy.fft.irfft(numpy.einsum("tpf,pf->tf", spectra, coefficient_spectra), size)
        back = correlate_back(scipy.fft.rfft(mic[:, :frames], size, axis=-1))
        return (back + damping_by_tap * coefficients).ravel()

    right_hand_side = correlate_back(scipy.fft.rfft(targets, size, axis=-1)).ravel()
    if bases is None:
        bases = [None] * filters
    offset = numpy.zeros((filters, taps)) if fixed is None else numpy.asarray(fixed, dtype=float)
    # Filters with no value to solve for stay at `fixed`: their part of the
    # scored signals moves to the right-hand side.
    active = [p for p, basis in enumerate(bases) if basis is None or basis.shape[1] > 0]
    if numpy.any(offset):
        right_hand_side = right_hand_side - normal(offset.ravel())
    # cross[p, q, k] = sum_t g_t sum_n X_tp[n] X_tq[n + k]: the normal equations
    # of the full convolutions at lag k (lag -k at size - k).
    cross = scipy.fft.irfft(
        numpy.einsum("tpf,tqf->pqf", weighted_conjugates, spectra), size, axis=-1
    )
    if len(active) == 1:
        column = cross[active[0], active[0], :taps].copy()
        column[0] += damping
        precondition_active = _toeplitz_inverse(column)
    else:
        precondition_active = _block_circulant_inverse(
            cross[numpy.ix_(active, active)], taps, damping
        )
    sizes = [taps if bases[p] is None else bases[p].shape[1] for p in active]
    splits = numpy.cumsum(sizes)[:-1]

    def expand(values: numpy.ndarray) -> numpy.ndarray:
        """The active filters' taps (active, taps) from their values."""
        parts = numpy.split(values, splits)
        return numpy.stack(
            [
                part if bases[p] is None else bases[p] @ part
                for p, part in zip(active, parts, strict=True)
            ]
        )

    def reduce(by_filter: numpy.ndarray) -> numpy.ndarray:
        """The transpose of `expand`: the active filters' taps to their values."""
        return numpy.concatenate(
            [
                row if bases[p] is None else bases[p].T @ row
                for p, row in zip(active, by_filter, strict=True)
            ]
        )

    def everywhere(values: numpy.ndarray) -> numpy.ndarray:
        coefficients = numpy.zeros((filters, taps))
        coefficients[active] = expand(values)
        return coefficients

    def reduced_normal(values: numpy.ndarray) -> numpy.ndarray:
        return reduce(normal(everywhere(values).ravel()).reshape(filters, taps)[active])

    def precondition(values: numpy.ndarray) -> numpy.ndarray:
        applied = precondition_active(expand(values).ravel())
        return reduce(applied.reshape(len(active), taps))

    reduced_right_hand_side = reduce(right_hand_side.reshape(filters, taps)[active])
    shape = (sum(sizes), sum(sizes))
    operator = scipy.sparse.linalg.LinearOperator(shape, matvec=reduced_normal, dtype=float)
    preconditioner = scipy.sparse.linalg.LinearOperator(shape, matvec=precondition, dtype=float)
    values, info = scipy.sparse.linalg.cg(
        operator,
        reduced_right_hand_side,
        x0=precondition(reduced_right_hand_side),
        rtol=1e-13,
        atol=0.0,
        maxiter=10 * sum(sizes),
        M=preconditioner,
    )
    if info != 0:
        raise RuntimeError(f"the least-squares fit did not converge ({info} iterations)")
    return everywhere(values) + offset


def _toeplitz_inverse(column: numpy.ndarray):
    """The inverse of the symmetric Toeplitz matrix with first `column`, applied
    by the Gohberg-Semencul formula: one Levinson solve for the first column of
    the inverse, then triangular Toeplitz products by FFT."""
    taps = column.size
    first = scipy.linalg.solve_toeplitz(column, numpy.eye(1, taps)[0])
    shifted = numpy.concatenate(([0.0], first[:0:-1]))

    def lower(column: numpy.ndarray, v: numpy.ndarray) -> numpy.ndarray:
        return scipy.signal.oaconvolve(column, v)[:taps]

    def upper(column: numpy.ndarray, v: numpy.ndarray) -> numpy.ndarray:
        return scipy.signal.oaconvolve(column[::-1], v)[taps - 1 : 2 * taps - 1]

    def apply(v: numpy.ndarray) -> numpy.ndarray:
        return (lower(first, upper(first, v)) - lower(shifted, upper(shifted, v))) / first[0]

    return apply


def _block_circulant_inverse(cross: numpy.ndarray, taps: int, damping: float):
    """The inverse of T. Chan's block circulant approximation to the block
    Toeplitz matrix whose block (p, q) holds `cross[p, q]` at lag i - j (lag -k
    at the end), with `damping` added on the diagonal. Each block's circulant
    has the first column ((taps - k) t_k + k t_(k - taps)) / taps: the blocks'
    spectra smoothed over 1 / taps. They make one Hermitian P × P matrix per
    frequency, positive definite with the damping, each inverted once."""
    filters, _, size = cross.shape
    lags = numpy.arange(taps)
    ahead = cross[:, :, lags]
    behind = cross[:, :, (size - (taps - lags)) % size]
    column = ((taps - lags) * ahead + lags * behind) / taps
    blocks = numpy.moveaxis(numpy.fft.fft(column, axis=-1), -1, 0)
    inverse = numpy.linalg.inv(blocks + damping * numpy.eye(filters))

    def apply(flat: numpy.ndarray) -> numpy.ndarray:
        spectra = numpy.fft.fft(flat.reshape(filters, taps), axis=-1)
        solved = numpy.einsum("fpq,qf->pf", inverse, spectra)
        return numpy.fft.ifft(solved, axis=-1).real.ravel()

    return apply


def held_out_error(
    room: "Room | Sequence[Room] | Volume",
    corrector: "LinearCorrector | LinearFilters",
    signal: numpy.ndarray,
    weighting: Weighting = "none",
    positions: Sequence[str] | None = None,
    *,
    target: "Target | None" = None,
) -> float:
    """The `waveform_error` of the corrected mic signal against the target, on an
    input that was not used to fit the corrector. With `weighting="none"` it is
    the mean squared sample error.

    For two rooms, `corrector` is the four `LinearFilters` and `signal` two
    channels (2, frames); the mic signal sums the two linear speakers.

    For a listening volume it is the mean over `positions` (every position by
    default) of the errors `held_out_error_by_position` gives: the objective
    `fit_linear` minimises, on another input.

    With `target`, a `shared_target.Target` built from this `signal` at the
    corrector's lookahead, the mic signal is scored against its samples
    instead (P-33)."""
    if isinstance(room, Mapping):
        errors = held_out_error_by_position(
            room, corrector, signal, weighting, positions, target=target
        )
        return float(numpy.mean(list(errors.values())))
    if positions is not None:
        _positions(room, positions)
    return _held_out_error(
        room, corrector, signal, weighting, None if target is None else target.at(None), target
    )


def _held_out_error(room, corrector, signal, weighting, wanted, given) -> float:
    """`held_out_error` at one position, against `wanted` from the supplied
    target `given`, or the travel-delay target when `given` is None."""
    if isinstance(room, Room):
        if not isinstance(corrector, LinearCorrector):
            raise ValueError("one room takes one LinearCorrector")
        rooms: tuple[Room, ...] = (room,)
        signal = numpy.asarray(signal, dtype=numpy.float64)
        drive = corrector.apply(signal)
    else:
        if not isinstance(corrector, LinearFilters):
            raise ValueError("two rooms take the four LinearFilters")
        rooms = _two_rooms(room)
        signal = _two_channels(signal, "a stereo held-out signal")
        drive = apply_linear(signal, corrector)
    if corrector.sample_rate is not None and corrector.sample_rate != rooms[0].sample_rate:
        raise ValueError(
            f"the corrector was fitted at a sample rate of {corrector.sample_rate} Hz "
            f"and the room's is {rooms[0].sample_rate} Hz"
        )
    if given is None:
        for own_room in rooms:
            _check_target_reaches(own_room, signal, corrector.lookahead)
        wanted = _travel_target(room, signal, corrector.lookahead)
    else:
        _check_given_target(given, signal, corrector.lookahead, rooms[0].sample_rate)
    _check_sample_rate(rooms[0], weighting)
    recorded = simulate_room(drive, room)
    return waveform_error(recorded, wanted, weighting)


def held_out_error_by_position(
    volume: Volume,
    corrector: "LinearCorrector | LinearFilters",
    signal: numpy.ndarray,
    weighting: Weighting = "none",
    positions: Sequence[str] | None = None,
    *,
    target: "Target | None" = None,
) -> dict[str, float]:
    """The `held_out_error` of one corrector at each position in `positions`
    (every position of the volume by default), by position ID: each position's
    corrected mic signal against its own target, as `waveform_error_by_position`
    scores them. A position kept out of the fit is scored as one fitted to, so
    the same filters can be checked between the fitted points and just outside
    the volume (Q-04). With `target`, each position is scored against the
    supplied target's samples there, as `held_out_error` does."""
    chosen = _positions(volume, positions)
    if chosen is None:
        raise ValueError("give the rooms by position: a mapping from position ID to its room(s)")
    return {
        position: _held_out_error(
            rooms,
            corrector,
            signal,
            weighting,
            None if target is None else target.at(position),
            target,
        )
        for position, rooms in chosen.items()
    }
