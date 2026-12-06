"""Generated takes that follow the agreed recording split (P-14), for testing in
simulation how many positions to train on (Q-04).

`generate_simulated_takes` plays generated stereo material through a simulated
listening volume (one room per speaker and position, `generate_listening_volume`)
and the speakers' known distortion, and gives one `SimulatedTake` per take:

- at one or two long positions, long music-like takes in every passage that
  tells the two speaker paths apart: ordinary stereo, the left channel alone,
  the right channel alone and both channels in opposite polarity (D-32);
- at every other position, training or held out, a short ordinary stereo music
  take;
- at every position, long ones included, a short sine sweep through each
  speaker alone (D-16);
- each of these at every level given (D-08).

Each take pairs its source samples `x` (left, right) with the simulated mic
samples `y` at its position, and is a `portions.Take`, so `split_takes` splits
the generated takes as it splits recorded ones. Music at training positions
plays the training source group, music at a held-out position the source group
of that position's portion, so no source track crosses a portion boundary
(D-31). `PositionGroups.reservations` gives the reservations that split them.
A between-position validation point and a point outside the volume are held out
like this and can be scored without fitting to either.

Nothing here plays or records.
"""

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy

from speaker_correction.portions import (
    TRAINING_POSITION,
    Portion,
    Reservations,
    Take,
)
from speaker_correction.simulation import (
    Room,
    SpeakerDistortion,
    Volume,
    _positions,
    simulate_room,
)

PASSAGES = ("stereo", "left", "right", "opposite")
"""The passages of a long music take (D-32): ordinary stereo, each channel
alone and both channels in opposite polarity."""

SWEEP_PASSAGES = ("left", "right")
"""A sweep plays through each speaker alone (D-16)."""

SWEEP = "sweep"
"""The kind of sound of a sweep take."""

LOWEST_HZ = 20.0
"""The bottom of the band of the generated music and sweeps."""

MUSIC_CREST = 3.5
"""The ratio of peak to RMS (about 11 dB) at which `music_like` soft-limits its
samples, as mastered music is limited."""

Stimulus = Callable[[numpy.random.Generator, int, int], numpy.ndarray]
"""Makes one channel of music material at unit RMS from (rng, frames, sample_rate)."""


@dataclass(frozen=True)
class PositionGroups:
    """Which positions get which takes in the recording plan.

    `long` are the one or two training positions with long music takes (P-14).
    `short` are the other training positions, with short takes and sweeps.
    `held_out` maps each held-out position (a point between the training points,
    a point outside the volume) to its portion, `validation` or `locked_test`
    (D-31); it gets short takes and sweeps too and is never training data.
    """

    long: tuple[str, ...]
    short: tuple[str, ...]
    held_out: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "long", tuple(self.long))
        object.__setattr__(self, "short", tuple(self.short))
        object.__setattr__(self, "held_out", dict(self.held_out))

    @property
    def every(self) -> tuple[str, ...]:
        """Every position of the plan: long, short, then held out."""
        return (*self.long, *self.short, *self.held_out)

    def reservations(self) -> Reservations:
        """The reservations that hold the held-out positions out of training."""
        return Reservations(positions=self.held_out)

    def portion_of(self, position: str) -> Portion:
        """The portion a position's takes land in, by position alone."""
        return Portion(self.held_out.get(position, Portion.TRAINING))

    def check(self) -> None:
        """Raise ValueError when the groups break the recording plan."""
        if not 1 <= len(self.long) <= 2:
            raise ValueError(
                f"the plan has long takes at one or two positions (P-14), not {list(self.long)}"
            )
        positions = self.every
        for position in positions:
            if positions.count(position) > 1:
                raise ValueError(f"position {position!r} is in more than one group")
        for position in (*self.long, *self.short):
            if not TRAINING_POSITION.fullmatch(position):
                raise ValueError(
                    f"position {position!r} has long or short training takes but is not a "
                    "training position (T0 to T8)"
                )
        self.reservations()  # refuses a training position held out, or a held-out training


@dataclass(frozen=True, eq=False, kw_only=True)
class SimulatedTake(Take):
    """A generated take: what `split_takes` reads of it, and its samples.

    `x` is the source sent to the two speakers, (2, frames), left then right;
    `y` the simulated mic samples at `position`, (frames,). `passage` is how the
    channels relate (`PASSAGES`); a sweep's passage names the speaker it plays
    through. `speaker_distortion` is the truth the simulator made `y` with: each
    speaker's known distortion (left, right), None for a linear speaker. It is
    what `simulated_scoring` scores a corrector's drives with. A take built
    without it (None) has no known truth and cannot be scored that way.
    """

    passage: str
    x: numpy.ndarray
    y: numpy.ndarray
    sample_rate: int
    speaker_distortion: tuple[SpeakerDistortion | None, ...] | None = None

    @property
    def frames(self) -> int:
        return self.x.shape[1]

    @property
    def purely_linear(self) -> bool:
        """True when both simulated speakers were linear (P-37)."""
        return self.speaker_distortion is not None and all(
            distortion is None for distortion in self.speaker_distortion
        )


def music_like(rng: numpy.random.Generator, frames: int, sample_rate: int) -> numpy.ndarray:
    """One channel of music-like material at unit RMS: noise with a pink spectrum
    (equal energy per octave) from 20 Hz to 20 kHz or 0.45 of the sample rate,
    whose level rises and falls over a few tenths of a second as music does.
    Unlike white noise it is quiet in the treble, so a fit on it alone is weak
    there (measurement.md, Stimuli).

    Its peaks are limited as mastered music's are, to about 10 dB above its RMS:
    the level envelope is bounded, and the samples are soft-limited at
    `MUSIC_CREST` times the RMS and put back in the band a few times. Unlimited,
    such noise peaks 15 to 20 dB above its RMS, so the top of the planned level
    range (level-limits.md), where the distortion the long takes capture is
    strongest (A-04, D-08), would reach full scale."""
    step = max(1, round(0.25 * sample_rate))
    points = numpy.exp(0.5 * numpy.clip(rng.normal(size=frames // step + 2), -2.0, 2.0))
    envelope = numpy.interp(numpy.arange(frames), numpy.arange(points.size) * step, points)
    spectrum = numpy.fft.rfft(envelope * rng.normal(size=frames))
    hz = numpy.fft.rfftfreq(frames, 1 / sample_rate)
    top = min(20_000.0, 0.45 * sample_rate)
    shape = numpy.zeros_like(hz)
    band = (hz >= LOWEST_HZ) & (hz <= top)
    shape[band] = 1 / numpy.sqrt(hz[band])
    signal = numpy.fft.irfft(spectrum * shape, n=frames)
    signal = signal / numpy.sqrt(numpy.mean(signal**2))
    for _ in range(4):
        signal = MUSIC_CREST * numpy.tanh(signal / MUSIC_CREST)
        signal = numpy.fft.irfft(numpy.fft.rfft(signal) * band, n=frames)
        signal = signal / numpy.sqrt(numpy.mean(signal**2))
    return signal


def sweep(frames: int, sample_rate: int) -> numpy.ndarray:
    """An exponential sine sweep of amplitude 1 from 20 Hz to 20 kHz or 0.45 of
    the sample rate, with a 10 ms half-Hann fade at each end so it starts and
    ends at zero."""
    top = min(20_000.0, 0.45 * sample_rate)
    seconds = frames / sample_rate
    t = numpy.arange(frames) / sample_rate
    rate = math.log(top / LOWEST_HZ)
    signal = numpy.sin(
        2 * numpy.pi * LOWEST_HZ * seconds / rate * (numpy.exp(t * rate / seconds) - 1)
    )
    fade = min(frames // 2, max(1, round(0.01 * sample_rate)))
    ramp = 0.5 - 0.5 * numpy.cos(numpy.pi * numpy.arange(fade) / fade)
    signal[:fade] *= ramp
    signal[frames - fade :] *= ramp[::-1]
    signal[-1] = 0.0
    return signal


def _passage(
    rng: numpy.random.Generator,
    passage: str,
    frames: int,
    sample_rate: int,
    stimulus: Stimulus = music_like,
):
    """The two source channels of a music passage, each playing channel at unit RMS,
    drawn from `stimulus`: the mid, and for ordinary stereo the side as well."""
    mid = stimulus(rng, frames, sample_rate)
    silent = numpy.zeros(frames)
    if passage == "left":
        return numpy.stack([mid, silent])
    if passage == "right":
        return numpy.stack([silent, mid])
    if passage == "opposite":
        return numpy.stack([mid, -mid])
    side = stimulus(rng, frames, sample_rate)
    left, right = mid + 0.5 * side, mid - 0.5 * side
    return numpy.stack(
        [left / numpy.sqrt(numpy.mean(left**2)), right / numpy.sqrt(numpy.mean(right**2))]
    )


def _sweep_passage(passage: str, frames: int, sample_rate: int) -> numpy.ndarray:
    """A sweep through one speaker, at unit RMS (amplitude about sqrt 2)."""
    signal = sweep(frames, sample_rate)
    x = numpy.zeros((2, frames))
    x[SWEEP_PASSAGES.index(passage)] = signal / numpy.sqrt(numpy.mean(signal**2))
    return x


def generate_simulated_takes(
    volume: Volume,
    speaker_distortion: Sequence[SpeakerDistortion | None] | None,
    *,
    sample_rate: int,
    seed: int,
    levels: Mapping[str, float],
    positions: PositionGroups,
    long_samples: int,
    short_samples: int,
    kind: str = "music",
    stimulus: Stimulus = music_like,
    day: str | None = None,
    purely_linear: bool = False,
) -> list[SimulatedTake]:
    """Generate a small version of the recording plan through a simulated volume.

    `volume` maps each position ID to its pair of rooms (left speaker, right
    speaker) and must hold every position in `positions`, at `sample_rate`.
    `speaker_distortion` is each speaker's known distortion (or None for linear
    speakers). `levels` maps each level name (as the take manifest names it) to
    the RMS of each playing channel; every take is generated at every level, and
    a level whose samples would reach full scale is refused. `long_samples` and
    `short_samples` are the lengths of the long music takes and of the short
    takes and sweeps. `kind` is the music's kind of sound; its source groups are
    `<kind>-training`, `<kind>-validation` and `<kind>-locked_test`, by the
    portion of the position it plays at. `stimulus` makes the music: given
    (rng, frames, sample_rate) it returns one channel at unit RMS, and every
    music passage draws its mid (and, for ordinary stereo, its side) from it. It
    defaults to `music_like`. The same `seed` gives the same takes.

    `purely_linear=True` is the control of P-37: the same takes (sources, rooms,
    positions, levels, IDs) with both speakers' nonlinear terms switched off,
    whatever `speaker_distortion` says. Each take's `y` is then the linear part
    of the distorted take's, and its `speaker_distortion` is (None, None), so
    scoring on the simulator adds no distortion either.

    Takes come position by position in the order of `positions.every`: music
    (long or short), then sweeps, each by passage and level.
    """
    positions.check()
    rooms = _positions(volume, positions.every)
    assert rooms is not None
    for position, pair in rooms.items():
        if isinstance(pair, Room):
            raise ValueError(
                f"position {position!r} holds one room: the takes need two speakers, "
                "a pair of rooms (left, right) at each position"
            )
    rate = next(iter(rooms.values()))[0].sample_rate
    if rate != sample_rate:
        raise ValueError(f"the volume's rooms are at {rate} Hz, not {sample_rate} Hz")
    if short_samples <= 0:
        raise ValueError(f"the short takes need samples, not {short_samples}")
    if long_samples <= short_samples:
        raise ValueError(
            f"the long takes ({long_samples} samples) must be longer than the short "
            f"ones ({short_samples})"
        )
    if not levels:
        raise ValueError("give at least one level")
    for name, rms in levels.items():
        if not math.isfinite(rms) or rms <= 0:
            raise ValueError(f"level {name!r} has RMS {rms}, not a positive finite number")

    if speaker_distortion is None or purely_linear:
        truth: tuple[SpeakerDistortion | None, ...] = (None, None)
    elif isinstance(speaker_distortion, SpeakerDistortion) or len(speaker_distortion) != 2:
        raise ValueError("give two distortions (or None), one per speaker")
    else:
        truth = tuple(speaker_distortion)

    rng = numpy.random.default_rng(seed)
    takes = []

    def add(position, passage, level, unit_x, take_kind, source, excerpt, size):
        x = levels[level] * unit_x
        if numpy.max(numpy.abs(x)) >= 1.0:
            raise ValueError(
                f"level {level!r} (RMS {levels[level]}) takes {excerpt} to full scale"
            )
        y = simulate_room(x, rooms[position], truth)
        takes.append(
            SimulatedTake(
                take_id=f"{position}-{size}-{take_kind}-{passage}-{level}",
                source=source,
                excerpt=excerpt,
                position=position,
                level=level,
                kind=take_kind,
                day=day,
                passage=passage,
                x=x,
                y=numpy.asarray(y),
                sample_rate=sample_rate,
                speaker_distortion=truth,
            )
        )

    for position in positions.every:
        source = f"{kind}-{positions.portion_of(position).value}"
        if position in positions.long:
            size, passages, frames = "long", PASSAGES, long_samples
        else:
            size, passages, frames = "short", ("stereo",), short_samples
        for passage in passages:
            unit_x = _passage(rng, passage, frames, sample_rate, stimulus)
            excerpt = f"{source}:{position}-{size}-{passage}"
            for level in levels:
                add(position, passage, level, unit_x, kind, source, excerpt, size)
        for passage in SWEEP_PASSAGES:
            unit_x = _sweep_passage(passage, short_samples, sample_rate)
            for level in levels:
                add(position, passage, level, unit_x, SWEEP, None, f"sweep-{passage}", "short")
    return takes
