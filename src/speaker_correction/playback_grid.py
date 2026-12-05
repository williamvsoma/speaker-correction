"""A mic take's samples on the playback grid (D-19, D-23, P-11, P-34).

The playback grid counts samples of the playback clock from the moment playback
began (`playback_clock`). Everything downstream compares what a mic heard with
what was played, so it needs each mic's samples on that grid: sample `i` of the
result is what the mic heard at grid position `i - playback_origin`.

`prepare_playback_grid_take` loads one input of a take by the take's ID from the
manifest and the data folder, and gives it on the grid in one of two ways:

- **Own clock (the UMIK-1, D-19).** Given the take's `ClockFit` (#139), each grid
  position is read from the UMIK-1's samples where the map puts it
  (`ClockFit.to_measurement`), between samples by band-limited interpolation: a
  Kaiser-windowed sinc `2 * HALF_WIDTH` samples long. For a sound below 20 kHz it
  keeps the waveform to about -120 dB. The map sends each grid position to where
  the sound reached the UMIK-1, so its acoustic delay is kept. Only the fit span is
  available: the grid positions from the first fit marker's arrival to the last's,
  less any whose interpolation would reach past either end of the recording.
- **Shared clock (the XLR fallback).** An input recorded through the interface is
  on the playback clock already. Its samples are given as they are, at the capture
  origin its timing records (`playback_starts_at`) or the caller supplies, and the
  whole recording is available.

Amplitude and polarity are kept: samples stay in the input's own units (24-bit
counts for a 24-bit input, with `full_scale` saying where it clips), as float64,
and nothing is scaled, filtered or inverted. A grid position outside the valid
span has no sample: it is NaN in `samples`, and `segment` refuses it with
`UnavailableSamples`. The source FLAC is only read.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.special import i0

from speaker_correction.audio_device import MEASUREMENT, UMIK_1
from speaker_correction.playback_clock import ClockFit
from speaker_correction.takes import DATA_FOLDER, MANIFEST_PATH, MicInput, Take, load_take

SAMPLE_RATE = 48000
"""Every take is recorded at 48 kHz (D-23)."""

HALF_WIDTH = 32
"""The interpolation reads this many samples either side of a position."""

KAISER_BETA = 12.0
"""The window's shape: with HALF_WIDTH, tones up to 20 kHz are kept to -120 dB."""

PHASES = 4096
"""The kernel is tabulated at this many fractions of a sample and interpolated
straight between them."""

_CHUNK = 1 << 16
_FULL_SCALE = {np.dtype(np.int16): 2**15, np.dtype(np.int32): 2**23}


class UnavailableSamples(ValueError):
    """A grid position asked for lies outside the take's valid span."""


@dataclass(frozen=True, eq=False)
class PlaybackGridTake:
    """One mic input of a take on the playback grid.

    `samples` (read-only float64, in the input's own units) holds one sample per
    playback-grid position; `playback_origin` is the index of grid position 0,
    the moment playback began. `valid` is the half-open span `(start, stop)` of
    grid positions that have a sample; every other entry of `samples` is NaN.
    `clock` is the map the samples were resampled by, None for an input on the
    playback clock. `file` and `sha256` name the source FLAC."""

    take_id: str
    role: str
    mic: str
    sample_rate: int
    samples: np.ndarray
    playback_origin: int
    valid: tuple[int, int]
    full_scale: float | None
    clock: ClockFit | None
    file: str | None
    sha256: str | None

    @property
    def positions(self) -> np.ndarray:
        """The playback-grid position of each entry of `samples`."""
        return np.arange(len(self.samples)) - self.playback_origin

    def segment(self, start: int, stop: int) -> np.ndarray:
        """The samples at grid positions `start` to `stop` (half-open).
        UnavailableSamples when any of them is outside the valid span."""
        first, end = self.valid
        if not first <= start <= stop <= end:
            raise UnavailableSamples(
                f"take {self.take_id!r} {self.role}: grid positions {start} to {stop} are "
                f"outside the valid span {first} to {end}"
            )
        return self.samples[start + self.playback_origin : stop + self.playback_origin]


def prepare_playback_grid_take(
    take_id: str,
    *,
    clock: ClockFit | None = None,
    role: str = MEASUREMENT,
    playback_starts_at: int | None = None,
    manifest: Path = MANIFEST_PATH,
    data_folder: Path = DATA_FOLDER,
) -> PlaybackGridTake:
    """The input `role` of take `take_id` on the playback grid.

    An input on its own clock (no `playback_starts_at` in its timing) is resampled
    by `clock`, the take's fitted map. An input on the playback clock is given as
    it is, at its capture origin: `playback_starts_at`, from its timing or from the
    caller, the index of its sample where playback began. The caller's origin is
    taken only for an input on the playback clock: never the UMIK-1 (D-19), and for
    an input that names its `clock`, only the clock the take's drive played on or,
    without a drive, that of an input that records `playback_starts_at`.

    ValueError for an input not at 48 kHz or not one channel, a clock for another
    take or rate, a clock for an input on the playback clock, an input on its own
    clock without one, a supplied origin for an input on its own clock or one that
    disagrees with the capture's, and a map that leaves no sample available."""
    take = load_take(take_id, manifest=manifest, data_folder=data_folder)
    item = take.input(role)
    where = f"take {take_id!r} {role} input"
    if item.sample_rate != SAMPLE_RATE:
        raise ValueError(f"{where} is at {item.sample_rate} Hz, not {SAMPLE_RATE} (D-23)")
    samples = np.asarray(item.samples)
    if samples.ndim == 2 and samples.shape[1] == 1:
        samples = samples[:, 0]
    if samples.ndim != 1:
        raise ValueError(f"{where} is not one channel: shape {samples.shape}")
    captured = item.timing.get("playback_starts_at")
    captured = None if captured is None else int(captured)

    if captured is None and clock is not None:
        if playback_starts_at is not None:
            raise ValueError(
                f"{where} is on its own clock: it is placed by the clock map, not an origin"
            )
        if clock.take_id != take_id:
            raise ValueError(f"the clock map is for take {clock.take_id!r}, not {take_id!r}")
        if clock.sample_rate != item.sample_rate:
            raise ValueError(
                f"the clock map is at {clock.sample_rate} Hz and {where} at {item.sample_rate}"
            )
        values, origin, valid = _resample(samples, clock, where)
    else:
        if clock is not None:
            raise ValueError(f"{where} is on the playback clock: it needs no clock map")
        if captured is None and playback_starts_at is None:
            raise ValueError(
                f"{where} is on its own clock and has no capture origin: it needs the "
                "take's clock map"
            )
        if captured is None:
            _refuse_origin_off_playback_clock(take, item, where)
        if captured is not None and playback_starts_at is not None:
            if int(playback_starts_at) != captured:
                raise ValueError(
                    f"{where}: the supplied origin {playback_starts_at} is not the "
                    f"capture's, {captured}"
                )
        origin = captured if captured is not None else int(playback_starts_at)
        values = samples.astype(np.float64)
        valid = (-origin, len(values) - origin)
    values.flags.writeable = False
    return _grid_take(take_id, item, values, origin, valid, samples.dtype, clock)


def _refuse_origin_off_playback_clock(take: Take, item: MicInput, where: str) -> None:
    """ValueError when a caller's origin is for an input not on the playback clock.

    The UMIK-1 is always on its own clock (D-19). Otherwise a captured take names
    each input's clock in its settings, and the playback clock is the one its
    drive played on (`drive.playback["clock"]`) or, for a take without a drive,
    the clock of an input whose timing records where playback began. An input
    whose clock is named and is not that one is on its own clock."""
    own = item.settings.get("clock")
    off = item.mic == UMIK_1 or own == UMIK_1
    if not off and own is not None:
        driven = None if take.drive is None else take.drive.playback.get("clock")
        if driven is not None:
            playback = {driven}
        else:
            playback = {
                other.settings["clock"]
                for other in take.inputs
                if other.timing.get("playback_starts_at") is not None
                and other.settings.get("clock") is not None
            }
        off = bool(playback) and own not in playback
    if off:
        raise ValueError(
            f"{where} is on its own clock: it is placed by the clock map, not an origin"
        )


def _grid_take(take_id, item: MicInput, values, origin, valid, dtype, clock):
    return PlaybackGridTake(
        take_id=take_id,
        role=item.role,
        mic=item.mic,
        sample_rate=item.sample_rate,
        samples=values,
        playback_origin=int(origin),
        valid=(int(valid[0]), int(valid[1])),
        full_scale=_FULL_SCALE.get(np.dtype(dtype)),
        clock=clock,
        file=item.file,
        sha256=item.sha256,
    )


def _resample(samples: np.ndarray, clock: ClockFit, where: str):
    """The UMIK-1's samples at every grid position its recording reaches, NaN
    outside the fit span and wherever the interpolation would run off the
    recording. Returns them, the index of grid position 0 and the valid span."""
    n = len(samples)
    lo = int(np.ceil(clock.to_playback(0.0)))
    hi = int(np.floor(clock.to_playback(float(n - 1))))
    first = max(lo, int(np.ceil(clock.span[0])))
    last = min(hi, int(np.floor(clock.span[1])))
    grid = np.arange(first, last + 1)
    reads = clock.to_measurement(grid.astype(float))
    base = np.floor(reads)
    usable = (base - HALF_WIDTH + 1 >= 0) & (base + HALF_WIDTH <= n - 1)
    if not usable.any():
        raise ValueError(f"{where}: the clock map leaves no sample of it on the playback grid")
    keep = np.flatnonzero(usable)
    start, stop = int(grid[keep[0]]), int(grid[keep[-1]]) + 1

    values = np.full(hi - lo + 1, np.nan)
    values[start - lo : stop - lo] = _interpolate(
        samples.astype(np.float64), reads[keep[0] : keep[-1] + 1]
    )
    return values, -lo, (start, stop)


def _kernel_table() -> np.ndarray:
    """Row `p`: the kernel's taps at offsets -HALF_WIDTH + 1 ... HALF_WIDTH from
    the sample before a position `p / PHASES` of a sample past it."""
    fraction = np.arange(PHASES + 1) / PHASES
    x = np.arange(-HALF_WIDTH + 1, HALF_WIDTH + 1)[None, :] - fraction[:, None]
    window = i0(KAISER_BETA * np.sqrt(np.clip(1 - (x / HALF_WIDTH) ** 2, 0, None)))
    return np.sinc(x) * window / i0(KAISER_BETA)


def _interpolate(signal: np.ndarray, reads: np.ndarray) -> np.ndarray:
    """`signal` band-limited at the fractional indices `reads`, each with its full
    kernel inside `signal`."""
    table = _kernel_table()
    offsets = np.arange(-HALF_WIDTH + 1, HALF_WIDTH + 1)
    out = np.empty(len(reads))
    for at in range(0, len(reads), _CHUNK):
        t = reads[at : at + _CHUNK]
        base = np.floor(t)
        phase = (t - base) * PHASES
        row = np.minimum(np.floor(phase).astype(np.int64), PHASES - 1)
        step = (phase - row)[:, None]
        taps = table[row] * (1 - step) + table[row + 1] * step
        out[at : at + _CHUNK] = np.einsum(
            "ij,ij->i", signal[base.astype(np.int64)[:, None] + offsets], taps
        )
    return out
