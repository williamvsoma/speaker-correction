"""Boost by frequency (P-40, Q-09): where a fitted linear corrector spends drive,
beside the simulated room response at each mic position.

The large-boost run trains once with a very large allowed boost (a small
`effort_lambda`) and inspects its boost by frequency. Claude expects two places
to look: narrow dips that move between positions, and the lowest bass, where the
speakers produce little (training.md, Choosing the boost cap). A dip at one
position that the others do not share draws little boost from a fit to the whole
volume; a weak region every position shares draws as much as the penalty allows.
`boost_response` puts the two side by side on one frequency grid.

Gains are linear amplitude ratios, magnitudes only, at each frequency:

- The drive gain of a speaker is the amplitude of its drive over the amplitude
  of one input channel, with both input paths that feed it counted. For two
  speakers the left drive is `left_to_left` of the left input plus
  `right_to_left` of the right; with the two inputs uncorrelated and at the same
  level their powers add, so the gain is `sqrt(|left_to_left|² +
  |right_to_left|²)`. The input passed straight to its own speaker
  (`no_correction`, `no_stereo_correction`) is 1, 0 dB, at every frequency: the
  lookahead delays the drive but does not change its gain.
- The room gain of a speaker at a position is its impulse response's
  magnitude: the mic signal over the drive, with the target's own level (the
  calibration constant 1, P-33) at 1, 0 dB.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy
import scipy.signal

from speaker_correction.simulation import (
    PATHS,
    LinearCorrector,
    LinearFilters,
    Room,
    Volume,
    _positions,
    _two_rooms,
)

UNITS = "linear amplitude ratio (magnitude); the _db views are 20 log10 of it"
"""The units of every gain in a `BoostResponse`."""

REFERENCE = (
    "drive gain: each speaker's drive over one input channel, both input paths "
    "counted with the inputs uncorrelated at the same level; the input passed "
    "straight to its own speaker is 1 (0 dB). Room gain: the mic signal over the "
    "drive; the target's level (calibration constant 1) is 1 (0 dB)."
)
"""What a gain of 1 means in a `BoostResponse`."""

POINTS_PER_OCTAVE = 48
"""The default grid's density: fine enough to resolve a narrow dip (1/48 octave)."""

LOWEST_HZ = 20.0
"""The default grid starts at the bottom of hearing."""


@dataclass(frozen=True, eq=False)
class BoostResponse:
    """A fitted corrector's gain by frequency beside the rooms it was fitted to.

    `drive_gain` is (speakers, frequencies): each speaker's drive gain, both
    input paths counted. `path_gain` holds each filter's own gain by frequency,
    by path name (`PATHS` for two speakers, `"through"` for one). `room_gain` is
    (speakers, frequencies) for the room or pair of rooms of one position, or a
    mapping from position ID to that, for a listening volume. `units` and
    `reference` state what the numbers are."""

    frequencies_hz: numpy.ndarray
    drive_gain: numpy.ndarray
    path_gain: Mapping[str, numpy.ndarray]
    room_gain: "numpy.ndarray | Mapping[str, numpy.ndarray]"
    sample_rate_hz: int
    units: str = UNITS
    reference: str = REFERENCE

    @property
    def drive_gain_db(self) -> numpy.ndarray:
        """`drive_gain` in dB: the boost, positive where the drive is louder than the input."""
        return _db(self.drive_gain)

    @property
    def room_gain_db(self) -> "numpy.ndarray | dict[str, numpy.ndarray]":
        """`room_gain` in dB, as `room_gain` is laid out."""
        if isinstance(self.room_gain, Mapping):
            return {position: _db(gain) for position, gain in self.room_gain.items()}
        return _db(self.room_gain)

    def gain_over_db(self, other: "BoostResponse") -> numpy.ndarray:
        """How much more this fit drives each speaker than `other` does, in dB by
        frequency: a large-boost fit over a penalised one. Both must be on the
        same frequency grid, at the same sample rate, for the same speakers."""
        if (
            self.sample_rate_hz != other.sample_rate_hz
            or self.frequencies_hz.shape != other.frequencies_hz.shape
            or not numpy.array_equal(self.frequencies_hz, other.frequencies_hz)
        ):
            raise ValueError("the two boost responses are not on the same frequency grid")
        if self.drive_gain.shape != other.drive_gain.shape:
            raise ValueError("the two boost responses are for different speakers")
        return self.drive_gain_db - other.drive_gain_db


def _db(gain: numpy.ndarray) -> numpy.ndarray:
    with numpy.errstate(divide="ignore"):
        return 20.0 * numpy.log10(gain)


def default_grid(sample_rate_hz: int) -> numpy.ndarray:
    """From 20 Hz to half the sample rate, `POINTS_PER_OCTAVE` points per octave,
    in equal ratios ending exactly at the top."""
    top = sample_rate_hz / 2
    steps = int(numpy.ceil(numpy.log2(top / LOWEST_HZ) * POINTS_PER_OCTAVE))
    return numpy.geomspace(LOWEST_HZ, top, steps + 1)


def _check_grid(frequencies_hz, sample_rate_hz: int) -> numpy.ndarray:
    grid = numpy.array(frequencies_hz, dtype=numpy.float64)
    if grid.ndim != 1 or grid.size == 0:
        raise ValueError("give the frequencies as a non-empty list of Hz")
    if not numpy.all(numpy.isfinite(grid)) or grid.min() < 0 or grid.max() > sample_rate_hz / 2:
        raise ValueError(
            f"every frequency must be finite and from 0 to half the sample rate "
            f"({sample_rate_hz / 2:g} Hz)"
        )
    grid.flags.writeable = False
    return grid


def _gain(taps: numpy.ndarray, grid: numpy.ndarray, sample_rate_hz: int) -> numpy.ndarray:
    """The magnitude of the FIR filter `taps` at each frequency of `grid`."""
    _, response = scipy.signal.freqz(taps, worN=grid, fs=sample_rate_hz)
    return numpy.abs(response)


def boost_response(
    filters: "LinearCorrector | LinearFilters",
    room: "Room | Sequence[Room] | Volume",
    frequencies_hz: Sequence[float] | numpy.ndarray | None = None,
    positions: Sequence[str] | None = None,
) -> BoostResponse:
    """The linear gain of `filters` by frequency, from the input to each
    speaker's drive with both input paths counted, and the room response of
    each speaker at each position, on one grid (P-40).

    `room` is what the filters were fitted to: one room with a
    `LinearCorrector`, a pair of rooms (left, right) with the four
    `LinearFilters`, or a listening volume of either, of which `positions`
    (every position by default) are reported, by ID. `frequencies_hz` is the
    grid, from 0 to half the rooms' sample rate; by default 20 Hz to half the
    sample rate, 48 points per octave. Give two fits the same grid to compare
    them (`BoostResponse.gain_over_db`). See the module for the units and the
    reference.
    """
    volume = _positions(room, positions)
    placed = [room] if volume is None else list(volume.values())
    one_speaker = isinstance(placed[0], Room)
    by_position = [(rooms,) if one_speaker else _two_rooms(rooms) for rooms in placed]
    if one_speaker and not isinstance(filters, LinearCorrector):
        raise ValueError("one speaker's room takes one LinearCorrector")
    if not one_speaker and not isinstance(filters, LinearFilters):
        raise ValueError("two speakers' rooms take the four LinearFilters")
    sample_rate_hz = by_position[0][0].sample_rate
    grid = _check_grid(
        default_grid(sample_rate_hz) if frequencies_hz is None else frequencies_hz,
        sample_rate_hz,
    )

    if isinstance(filters, LinearCorrector):
        path_gain = {"through": _gain(filters.taps, grid, sample_rate_hz)}
        drive_gain = path_gain["through"][None, :]
    else:
        path_gain = {name: _gain(getattr(filters, name), grid, sample_rate_hz) for name in PATHS}
        drive_gain = numpy.stack(
            [
                numpy.hypot(path_gain["left_to_left"], path_gain["right_to_left"]),
                numpy.hypot(path_gain["right_to_right"], path_gain["left_to_right"]),
            ]
        )
    room_gains = [
        numpy.stack([_gain(own.impulse_response, grid, sample_rate_hz) for own in rooms])
        for rooms in by_position
    ]
    for gain in [drive_gain, *path_gain.values(), *room_gains]:
        gain.flags.writeable = False
    return BoostResponse(
        frequencies_hz=grid,
        drive_gain=drive_gain,
        path_gain=path_gain,
        room_gain=room_gains[0]
        if volume is None
        else dict(zip(volume, room_gains, strict=True)),
        sample_rate_hz=sample_rate_hz,
    )
