"""Harmonic and intermodulation distortion of a multitone, read from the exact
speaker drive and an aligned mic signal (goal.md, H1; measurement.md, Stimuli).

`measure_multitone_distortion(drive, mic, sample_rate, frequencies_hz,
window_frames)` takes the drive that played and the mic signal on the same frame
index (frame n of the mic is frame n of the drive: playback-clock aligned, the
acoustic delay left in), the driven frequencies and the valid analysis window
(`window_frames`, first frame included, last excluded: the multitone's steady
part). It reads both under one Kaiser window (`KAISER_BETA`), each component as
the RMS of a cosine at its exact frequency, and separates what the drive already
holds (the driven lines) from what the speaker adds (the products):

- The driven lines: each driven tone's level and phase in the drive and in the
  mic, so a linear room response shows as a change of these lines alone (D-17).
  Their power sum in the mic is the measured driven signal every product is given
  relative to (`RELATIVE_UNITS`); their power sum in the drive is the drive level.
- The products: every driven tone's harmonics up to `max_harmonic`, and the second
  (f1 + f2, f1 - f2) and third (2 f1 +- f2, 2 f2 +- f1) order intermodulation of
  every pair of driven tones. Products of three different tones are not looked for.
  Each product carries its kinds, lowest order and sources (e.g. `H2(1000 Hz)`,
  `2 x 1000 Hz - 300 Hz`).

A product's status is one of:

- `resolved`: made by one source, clear of every other component, and read
  `DETECTION_MARGIN_DB` above both its octave band's analysis floor (the power
  mean of the mic's reading at frequencies away from every component) and the
  leakage the driven tones put there through the window. Its level, its phase and
  its timing are kept.
- `below_floor`: readable, but not clear of its band's floor.
- `ambiguous`, with the reason: it falls on or within `resolution_hz` of a driven
  tone or another product, of 0 Hz or of the Nyquist frequency, or outside every
  band (no level is read); several sources make it, or the drive itself holds it
  (its level is read, but it cannot be told whose it is); or the driven tones'
  leakage there is not far enough below it.

Timing and phase of a resolved product (and of each driven line) are referenced to
frame 0 of the aligned signals. The phase the drive gives it is the sum of its
sources' phases in the drive (2 phi1 for H2(f1), phi1 - phi2 for f1 - f2, ...):
what a memoryless nonlinearity at the speaker would give it, up to a sign. The mic
phase less that is the excess phase, and -excess / (2 pi f), taken into one period,
the phase delay. Compared between positions (`propagation_difference`) the sign
drops out and what is left is how much later the product arrives at one position
than at the other, modulo its period.

The analysis bandwidth is given as the window's resolution (its first null: how
far apart two components must be to be read apart) and its equivalent noise
bandwidth (what a floor reading integrates). An analysis window the mic or the
drive does not fully cover, or that holds samples that are not finite or at the
mic's full scale, is not analysed: the result keeps the reasons and no products.
Nothing here plays or records, nor loads the audio device.
"""

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.signal

from speaker_correction.repeat_difference import octave_bands

LEVEL_UNITS = "dBFS RMS of the mic signal"
"""A component's level in the mic: the RMS of a cosine at its frequency, re the
mic signal's full scale (1.0)."""

DRIVE_UNITS = "dBFS RMS of the drive"
"""The same reading in the drive that played, re the drive's full scale."""

RELATIVE_UNITS = "dB re the driven components"
"""Relative levels: re the power sum of every driven tone as the mic reads it."""

PHASE_UNITS = "rad, cosine phase at frame 0 of the aligned signals"
TIME_UNITS = "s"

KAISER_BETA = 20.0
"""The analysis window. Past its first null, at sqrt(1 + (beta / pi)**2) frames'
worth of frequency (6.4 bins), a component leaks less than -170 dB into a reading."""

DETECTION_MARGIN_DB = 10.0
"""A product is resolved when it reads this far above its band's floor and the
driven tones' leakage. Noise alone reads that high at a given frequency about once
in 20,000 (exp(-10))."""

FLOOR_CLEARANCE = 1.5
"""The floor is read only at frequencies this many `resolution_hz` from every
component, 0 Hz and the Nyquist frequency."""

LEAKAGE_SPAN = 8.0
"""Leakage from a driven tone is computed for products within this many
`resolution_hz` of it; further away the window keeps it below -170 dB re the tone."""

DRIVE_CLEAN_DB = -120.0
"""A product frequency where the drive reads above this, re the drive's driven
components, is held by the drive itself."""

DEFAULT_MAX_HARMONIC = 5
"""Harmonics looked for: the second up to this one."""

MIN_WINDOW_FRAMES = 64
"""The shortest analysis window read."""

RESOLVED = "resolved"
BELOW_FLOOR = "below_floor"
AMBIGUOUS = "ambiguous"


@dataclass(frozen=True)
class Source:
    """One way a product is made: its kind (`harmonic`, `intermodulation`), order,
    label, and the multiple of each driven tone (by index) whose sum is its
    frequency."""

    kind: str
    order: int
    label: str
    multiples: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class DrivenLine:
    """One driven tone, read in the drive and in the mic: levels (`DRIVE_UNITS`,
    `LEVEL_UNITS`), phases (`PHASE_UNITS`), the gain (mic less drive, dB) and the
    phase delay (mic phase behind drive phase, in one period, s)."""

    frequency_hz: float
    drive_dbfs: float
    mic_dbfs: float
    drive_phase_rad: float
    mic_phase_rad: float
    floor_dbfs: float | None

    @property
    def gain_db(self) -> float:
        return self.mic_dbfs - self.drive_dbfs

    @property
    def phase_delay_s(self) -> float:
        return _phase_delay(self.mic_phase_rad - self.drive_phase_rad, self.frequency_hz)

    @property
    def clear_of_floor(self) -> bool:
        return self.floor_dbfs is None or self.mic_dbfs >= self.floor_dbfs + DETECTION_MARGIN_DB

    def result(self) -> dict[str, Any]:
        return {
            "frequency_hz": self.frequency_hz,
            "drive_dbfs": _finite(self.drive_dbfs),
            "mic_dbfs": _finite(self.mic_dbfs),
            "gain_db": _finite(self.gain_db),
            "drive_phase_rad": self.drive_phase_rad,
            "mic_phase_rad": self.mic_phase_rad,
            "phase_delay_s": self.phase_delay_s,
            "clear_of_floor": self.clear_of_floor,
        }


@dataclass(frozen=True)
class Product:
    """A distortion product (see the module). Levels where it can be read; phase,
    excess phase and phase delay only when resolved."""

    frequency_hz: float
    kinds: tuple[str, ...]
    order: int
    sources: tuple[str, ...]
    status: str
    band_hz: tuple[float, float] | None = None
    reason: str | None = None
    level_dbfs: float | None = None
    relative_db: float | None = None
    drive_dbfs: float | None = None
    leakage_dbfs: float | None = None
    phase_rad: float | None = None
    excess_phase_rad: float | None = None

    @property
    def phase_delay_s(self) -> float | None:
        if self.excess_phase_rad is None:
            return None
        return _phase_delay(self.excess_phase_rad, self.frequency_hz)

    def result(self) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "frequency_hz": self.frequency_hz,
            "kinds": list(self.kinds),
            "order": self.order,
            "sources": list(self.sources),
            "status": self.status,
            "band_hz": None if self.band_hz is None else list(self.band_hz),
            "level_dbfs": _finite(self.level_dbfs),
            "relative_db": _finite(self.relative_db),
            "drive_dbfs": _finite(self.drive_dbfs),
            "leakage_dbfs": _finite(self.leakage_dbfs),
        }
        if self.reason is not None:
            entry["reason"] = self.reason
        if self.status == RESOLVED:
            entry["phase_rad"] = self.phase_rad
            entry["excess_phase_rad"] = self.excess_phase_rad
            entry["phase_delay_s"] = self.phase_delay_s
        return entry


@dataclass(frozen=True)
class BandFloor:
    """One octave band: its analysis floor (`LEVEL_UNITS` and `RELATIVE_UNITS`),
    the power sum of its resolved products (`RELATIVE_UNITS`, None when none), and
    how many products are resolved, below the floor or ambiguous."""

    low_hz: float
    high_hz: float
    floor_dbfs: float | None
    floor_db: float | None
    distortion_db: float | None
    resolved: int
    below_floor: int
    ambiguous: int

    def result(self) -> dict[str, Any]:
        return {
            "band_hz": [self.low_hz, self.high_hz],
            "floor_dbfs": _finite(self.floor_dbfs),
            "floor_db": _finite(self.floor_db),
            "distortion_db": _finite(self.distortion_db),
            "resolved": self.resolved,
            "below_floor": self.below_floor,
            "ambiguous": self.ambiguous,
        }


@dataclass(frozen=True, eq=False)
class MultitoneDistortion:
    """The distortion of one multitone recording (see the module). `problems` lists
    why the window could not be analysed; with none the result is `usable`."""

    sample_rate: int
    frequencies_hz: tuple[float, ...]
    window_frames: tuple[int, int]
    max_harmonic: int
    problems: tuple[str, ...]
    missing_frames: int = 0
    clipped_frames: int = 0
    resolution_hz: float | None = None
    noise_bandwidth_hz: float | None = None
    driven: tuple[DrivenLine, ...] = ()
    driven_dbfs: float | None = None
    drive_dbfs: float | None = None
    products: tuple[Product, ...] = ()
    bands: tuple[BandFloor, ...] = ()

    @property
    def usable(self) -> bool:
        return not self.problems

    def products_with(self, status: str) -> tuple[Product, ...]:
        return tuple(p for p in self.products if p.status == status)

    def product_at(self, frequency_hz: float) -> Product:
        for product in self.products:
            if _key(product.frequency_hz) == _key(frequency_hz):
                return product
        raise KeyError(f"no product at {frequency_hz} Hz")

    @property
    def total_distortion_db(self) -> float | None:
        """The power sum of every resolved product (`RELATIVE_UNITS`)."""
        return _power_sum_db(p.relative_db for p in self.products_with(RESOLVED))

    def result(self) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "units": {
                "level": LEVEL_UNITS,
                "drive": DRIVE_UNITS,
                "relative": RELATIVE_UNITS,
                "phase": PHASE_UNITS,
                "time": TIME_UNITS,
                "frequency": "Hz",
            },
            "analysis": {
                "window": f"kaiser, beta {KAISER_BETA}",
                "detection_margin_db": DETECTION_MARGIN_DB,
                "max_harmonic": self.max_harmonic,
                "intermodulation": "pairs of driven tones, second and third order",
                "resolution_hz": self.resolution_hz,
                "noise_bandwidth_hz": self.noise_bandwidth_hz,
            },
            "sample_rate": self.sample_rate,
            "driven_frequencies_hz": list(self.frequencies_hz),
            "window_frames": list(self.window_frames),
            "usable": self.usable,
            "problems": list(self.problems),
            "missing_frames": self.missing_frames,
            "clipped_frames": self.clipped_frames,
        }
        if self.usable:
            entry.update(
                {
                    "drive_dbfs": _finite(self.drive_dbfs),
                    "driven_dbfs": _finite(self.driven_dbfs),
                    "driven": [line.result() for line in self.driven],
                    "total_distortion_db": _finite(self.total_distortion_db),
                    "bands": [band.result() for band in self.bands],
                    "products": [p.result() for p in self.products],
                }
            )
        return entry


@dataclass(frozen=True)
class Propagation:
    """One product resolved at two positions: the level at `b` less that at `a`
    (dB), and how much later it reaches `b` than `a` (s, within half its period
    either way)."""

    frequency_hz: float
    sources: tuple[str, ...]
    level_difference_db: float
    delay_difference_s: float


def measure_multitone_distortion(
    drive: np.ndarray,
    mic: np.ndarray,
    sample_rate: int,
    frequencies_hz: Sequence[float],
    window_frames: tuple[int, int],
    *,
    max_harmonic: int = DEFAULT_MAX_HARMONIC,
    mic_full_scale: float | None = 1.0,
    bands: Sequence[tuple[float, float]] | None = None,
) -> MultitoneDistortion:
    """The harmonic and intermodulation products in `mic` of the multitone `drive`
    (see the module). `drive` and `mic` are one channel each on the same frame
    index; `window_frames` is (first, last) on it. `mic_full_scale` is the level a
    mic sample may not reach (None: no limit). Raises ValueError for settings that
    make no analysis; a window the signals do not cover comes back unusable."""
    rate = _rate(sample_rate)
    frequencies = _frequencies(frequencies_hz, rate)
    if isinstance(max_harmonic, bool) or int(max_harmonic) != max_harmonic or max_harmonic < 2:
        raise ValueError(f"max_harmonic is a whole number from 2, not {max_harmonic}")
    max_harmonic = int(max_harmonic)
    first, last = _window(window_frames)
    drive = _channel(drive, "drive")
    mic = _channel(mic, "mic")
    bands = tuple(octave_bands() if bands is None else bands)
    length = last - first

    def refused(*problems: str, **known: Any) -> MultitoneDistortion:
        return MultitoneDistortion(
            sample_rate=rate,
            frequencies_hz=frequencies,
            window_frames=(first, last),
            max_harmonic=max_harmonic,
            problems=problems,
            **known,
        )

    if length < MIN_WINDOW_FRAMES:
        return refused(f"the window is {length} frames; at least {MIN_WINDOW_FRAMES} are read")
    problems = []
    played, drive_missing = _cut(drive, first, last)
    heard, mic_missing = _cut(mic, first, last)
    if drive_missing:
        problems.append(
            f"the drive lacks {drive_missing} of the window's {length} frames "
            f"(it has {len(drive)}), or they are not finite: the window is incomplete"
        )
    if mic_missing:
        problems.append(
            f"the mic signal lacks {mic_missing} of the window's {length} frames "
            f"(it has {len(mic)}), or they are not finite: the window is incomplete"
        )
    clipped = 0
    if mic_full_scale is not None:
        clipped = int(np.count_nonzero(np.abs(heard) >= mic_full_scale))
        if clipped:
            problems.append(
                f"{clipped} of the window's {length} mic frames are at its full scale: clipped"
            )
    reader = Reader(length, rate)
    known: dict[str, Any] = {
        "missing_frames": mic_missing,
        "clipped_frames": clipped,
        "resolution_hz": reader.resolution_hz,
        "noise_bandwidth_hz": reader.noise_bandwidth_hz,
    }
    ordered = sorted(frequencies)
    close = [
        (a, b) for a, b in zip(ordered, ordered[1:], strict=False) if b - a < reader.resolution_hz
    ]
    if close:
        problems.append(
            f"the window of {length} frames resolves {reader.resolution_hz:.3g} Hz, so driven "
            f"tones {_hz(close[0][0])} and {_hz(close[0][1])} cannot be read apart"
        )
    if problems:
        return refused(*problems, **known)

    heard = heard - heard.mean()
    played = played - played.mean()
    found = product_sources(frequencies, max_harmonic)
    candidates = {f: _summary(sources) for f, sources in found.items()}
    floors = band_floors(reader, heard, [*frequencies, *candidates], bands)

    driven = []
    for f in frequencies:
        index = _band_index(f, bands)
        d, m = reader.phasor(played, f, first), reader.phasor(heard, f, first)
        driven.append(
            DrivenLine(
                frequency_hz=f,
                drive_dbfs=_db(abs(d)),
                mic_dbfs=_db(abs(m)),
                drive_phase_rad=float(np.angle(d)),
                mic_phase_rad=float(np.angle(m)),
                floor_dbfs=None if index is None else floors[index],
            )
        )
    driven_dbfs = _db(math.sqrt(math.fsum(10 ** (line.mic_dbfs / 10) for line in driven)))
    drive_dbfs = _db(math.sqrt(math.fsum(10 ** (line.drive_dbfs / 10) for line in driven)))
    amplitudes = [10 ** (line.mic_dbfs / 20) for line in driven]
    drive_phases = [line.drive_phase_rad for line in driven]

    products = []
    for frequency, sources in found.items():
        kinds, order, labels = candidates[frequency]
        index = _band_index(frequency, bands)
        band = None if index is None else bands[index]
        common: dict[str, Any] = {
            "frequency_hz": frequency,
            "kinds": kinds,
            "order": order,
            "sources": labels,
            "band_hz": band,
        }
        reason = unresolvable(frequency, frequencies, candidates, reader.resolution_hz, rate, band)
        if reason is not None:
            products.append(Product(status=AMBIGUOUS, reason=reason, **common))
            continue
        assert index is not None
        reading = reader.phasor(heard, frequency, first)
        level = _db(abs(reading))
        drive_level = _db(reader.read(played, frequency))
        leakage = _db(reader.leakage(frequency, frequencies, amplitudes))
        common.update(
            level_dbfs=level,
            relative_db=level - driven_dbfs,
            drive_dbfs=drive_level,
            leakage_dbfs=leakage,
        )
        floor = floors[index]
        if drive_level > drive_dbfs + DRIVE_CLEAN_DB:
            reason = (
                f"the drive itself holds {drive_level - drive_dbfs:.1f} dB re its driven "
                "components here"
            )
        elif len(sources) > 1:
            reason = f"{len(sources)} sources make it: {', '.join(labels)}"
        elif leakage > (-math.inf if floor is None else floor) and not (
            level >= leakage + DETECTION_MARGIN_DB
        ):
            reason = (
                f"leakage from the driven tones reads {leakage:.1f} dBFS here, above the "
                "floor and not clear below the product"
            )
        if reason is not None:
            products.append(Product(status=AMBIGUOUS, reason=reason, **common))
            continue
        if floor is None or not level >= floor + DETECTION_MARGIN_DB:
            products.append(Product(status=BELOW_FLOOR, **common))
            continue
        source = sources[0]
        reference = math.fsum(k * drive_phases[i] for i, k in source.multiples)
        phase = float(np.angle(reading))
        products.append(
            Product(
                status=RESOLVED,
                phase_rad=phase,
                excess_phase_rad=_wrap(phase - reference),
                **common,
            )
        )

    band_results = []
    for index, (low, high) in enumerate(bands):
        inside = [p for p in products if p.band_hz == (low, high)]
        floor = floors[index]
        band_results.append(
            BandFloor(
                low_hz=low,
                high_hz=high,
                floor_dbfs=floor,
                floor_db=None if floor is None else floor - driven_dbfs,
                distortion_db=_power_sum_db(p.relative_db for p in inside if p.status == RESOLVED),
                resolved=sum(p.status == RESOLVED for p in inside),
                below_floor=sum(p.status == BELOW_FLOOR for p in inside),
                ambiguous=sum(p.status == AMBIGUOUS for p in inside),
            )
        )
    return MultitoneDistortion(
        sample_rate=rate,
        frequencies_hz=frequencies,
        window_frames=(first, last),
        max_harmonic=max_harmonic,
        problems=(),
        driven=tuple(driven),
        driven_dbfs=driven_dbfs,
        drive_dbfs=drive_dbfs,
        products=tuple(products),
        bands=tuple(band_results),
        **known,
    )


def propagation_difference(
    a: MultitoneDistortion, b: MultitoneDistortion
) -> tuple[Propagation, ...]:
    """The products resolved in both `a` and `b` (the same drive recorded at two
    positions), with how their level and arrival differ from `a` to `b`. Raises
    ValueError when the two are not the same driven frequencies at one rate."""
    if a.frequencies_hz != b.frequencies_hz or a.sample_rate != b.sample_rate:
        raise ValueError("compare analyses of the same driven frequencies at one rate")
    there = {_key(p.frequency_hz): p for p in b.products_with(RESOLVED)}
    found = []
    for p in a.products_with(RESOLVED):
        q = there.get(_key(p.frequency_hz))
        if q is None:
            continue
        assert p.excess_phase_rad is not None and q.excess_phase_rad is not None
        assert p.level_dbfs is not None and q.level_dbfs is not None
        turn = _wrap(q.excess_phase_rad - p.excess_phase_rad)
        found.append(
            Propagation(
                frequency_hz=p.frequency_hz,
                sources=p.sources,
                level_difference_db=q.level_dbfs - p.level_dbfs,
                delay_difference_s=-turn / (2 * math.pi * p.frequency_hz),
            )
        )
    return tuple(found)


class Reader:
    """Reads a component from `frames` samples under the Kaiser window."""

    def __init__(self, frames: int, rate: int):
        self.frames = frames
        self.rate = rate
        self.window = scipy.signal.windows.kaiser(frames, KAISER_BETA, sym=False)
        self.gain = float(self.window.sum())
        self._n = np.arange(frames)

    @property
    def resolution_hz(self) -> float:
        """The window's first null: components this far apart are read apart."""
        return math.sqrt(1 + (KAISER_BETA / math.pi) ** 2) * self.rate / self.frames

    @property
    def noise_bandwidth_hz(self) -> float:
        """The window's equivalent noise bandwidth."""
        return self.rate * float(np.sum(self.window**2)) / self.gain**2

    def phasor(self, samples: np.ndarray, frequency: float, first: int = 0) -> complex:
        """A cosine at `frequency` in `samples`: RMS as magnitude, its phase at frame
        `first - first_of_samples`, i.e. at frame 0 when `samples` start at `first`."""
        turn = np.exp(-2j * np.pi * (frequency / self.rate) * self._n)
        value = 2 * np.dot(self.window * samples, turn) / self.gain / math.sqrt(2)
        return complex(value * np.exp(-2j * np.pi * frequency * first / self.rate))

    def read(self, samples: np.ndarray, frequency: float) -> float:
        """The RMS of a cosine at `frequency` in `samples`."""
        return abs(self.phasor(samples, frequency))

    def leakage(self, frequency: float, tones: Sequence[float], rms: Sequence[float]) -> float:
        """What cosines at `tones`, of RMS `rms`, read at `frequency` (power sum)."""
        span = LEAKAGE_SPAN * self.resolution_hz
        power = 0.0
        for tone, level in zip(tones, rms, strict=True):
            if abs(tone - frequency) > span:
                continue
            offset = np.exp(-2j * np.pi * ((frequency - tone) / self.rate) * self._n)
            power += (level * abs(np.dot(self.window, offset)) / self.gain) ** 2
        return math.sqrt(power)

    def spectrum(self, samples: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Each Fourier bin's frequency and its reading as a cosine's RMS."""
        values = np.abs(np.fft.rfft(self.window * samples)) * 2 / self.gain / math.sqrt(2)
        return np.fft.rfftfreq(self.frames, 1 / self.rate), values


def product_sources(frequencies: Sequence[float], max_harmonic: int) -> dict[float, list[Source]]:
    """Every product frequency above 0 Hz with the sources that make it, in order
    of frequency. Products that fall on the same frequency are one."""
    found: dict[float, list[Source]] = {}

    def add(kind: str, order: int, label: str, multiples: dict[int, int]) -> None:
        frequency = math.fsum(k * frequencies[i] for i, k in multiples.items())
        if frequency < 0:
            frequency = -frequency
            multiples = {i: -k for i, k in multiples.items()}
        if frequency <= 0:
            return
        found.setdefault(_key(frequency), []).append(
            Source(kind, order, label, tuple(sorted(multiples.items())))
        )

    for i, f in enumerate(frequencies):
        for n in range(2, max_harmonic + 1):
            add("harmonic", n, f"H{n}({_hz(f)})", {i: n})
    for i, a in enumerate(frequencies):
        for j in range(i + 1, len(frequencies)):
            b = frequencies[j]
            add("intermodulation", 2, f"{_hz(a)} + {_hz(b)}", {i: 1, j: 1})
            add("intermodulation", 2, f"{_hz(a)} - {_hz(b)}", {i: 1, j: -1})
            for (x, fx), (y, fy) in (((i, a), (j, b)), ((j, b), (i, a))):
                add("intermodulation", 3, f"2 x {_hz(fx)} + {_hz(fy)}", {x: 2, y: 1})
                add("intermodulation", 3, f"2 x {_hz(fx)} - {_hz(fy)}", {x: 2, y: -1})
    return dict(sorted(found.items()))


def candidate_products(
    frequencies: Sequence[float], max_harmonic: int
) -> dict[float, tuple[tuple[str, ...], int, tuple[str, ...]]]:
    """Every product frequency above 0 Hz: (kinds, lowest order, sources), in order
    of frequency. Products that fall on the same frequency are one."""
    return {f: _summary(s) for f, s in product_sources(frequencies, max_harmonic).items()}


def unresolvable(
    frequency: float,
    driven: Sequence[float],
    products: Mapping[float, Any],
    resolution: float,
    rate: int,
    band: tuple[float, float] | None,
) -> str | None:
    """Why a product cannot be read apart, or None."""
    for f in driven:
        if abs(frequency - f) < resolution:
            if _key(frequency) == _key(f):
                return f"it falls on driven tone {_hz(f)}"
            return f"it is within {resolution:.3g} Hz of driven tone {_hz(f)}"
    if frequency >= rate / 2 - resolution:
        return f"it is within {resolution:.3g} Hz of the Nyquist frequency or above it"
    if frequency < resolution:
        return f"it is within {resolution:.3g} Hz of 0 Hz"
    for f in products:
        if f != frequency and abs(frequency - f) < resolution:
            return f"it is within {resolution:.3g} Hz of the product at {_hz(f)}"
    if band is None:
        return "it falls in no octave band"
    return None


def band_floors(
    reader: Reader,
    samples: np.ndarray,
    components: Sequence[float],
    bands: Sequence[tuple[float, float]],
) -> list[float | None]:
    """Each band's floor in dBFS: the power mean of the reading at the bins far
    from every component, 0 Hz and the Nyquist frequency; None for a band with no
    such bin."""
    bins, values = reader.spectrum(samples)
    clear = FLOOR_CLEARANCE * reader.resolution_hz
    free = (bins >= clear) & (bins <= reader.rate / 2 - clear)
    marks = np.sort(np.asarray(components, dtype=float))
    if marks.size:
        nearest = np.searchsorted(marks, bins)
        below = np.abs(bins - marks[np.clip(nearest - 1, 0, marks.size - 1)])
        above = np.abs(marks[np.clip(nearest, 0, marks.size - 1)] - bins)
        free &= np.minimum(below, above) >= clear
    floors: list[float | None] = []
    for low, high in bands:
        inside = free & (bins >= low) & (bins < high)
        if not inside.any():
            floors.append(None)
            continue
        floors.append(_db(math.sqrt(float(np.mean(values[inside] ** 2)))))
    return floors


def _summary(sources: Sequence[Source]) -> tuple[tuple[str, ...], int, tuple[str, ...]]:
    return (
        tuple(sorted({s.kind for s in sources})),
        min(s.order for s in sources),
        tuple(s.label for s in sources),
    )


def _rate(sample_rate: Any) -> int:
    if isinstance(sample_rate, bool) or int(sample_rate) != sample_rate or sample_rate <= 0:
        raise ValueError(f"sample_rate is a positive whole number, not {sample_rate}")
    return int(sample_rate)


def _frequencies(frequencies_hz: Sequence[float], rate: int) -> tuple[float, ...]:
    frequencies = tuple(float(f) for f in frequencies_hz)
    if not frequencies:
        raise ValueError("give the driven frequencies")
    if any(not (math.isfinite(f) and 0 < f < rate / 2) for f in frequencies):
        raise ValueError(f"driven frequencies lie between 0 Hz and Nyquist, not {frequencies}")
    if len({_key(f) for f in frequencies}) != len(frequencies):
        raise ValueError(f"each driven frequency once, not {frequencies}")
    return frequencies


def _window(window_frames: tuple[int, int]) -> tuple[int, int]:
    first, last = window_frames
    if any(isinstance(v, bool) or int(v) != v for v in (first, last)) or not 0 <= first < last:
        raise ValueError(
            f"window_frames is (first, last) frames, 0 <= first < last, not {window_frames}"
        )
    return int(first), int(last)


def _channel(samples: np.ndarray, name: str) -> np.ndarray:
    samples = np.asarray(samples)
    if samples.ndim == 2 and samples.shape[1] == 1:
        samples = samples[:, 0]
    if samples.ndim != 1 or not np.issubdtype(samples.dtype, np.floating):
        raise ValueError(
            f"the {name} is one channel of float samples, not {samples.dtype} {samples.shape}"
        )
    return samples.astype(np.float64, copy=False)


def _cut(samples: np.ndarray, first: int, last: int) -> tuple[np.ndarray, int]:
    """Frames `first` to `last` (absent or non-finite ones as 0) and how many those are."""
    out = np.zeros(last - first)
    present = samples[first : min(last, len(samples))]
    finite = np.isfinite(present)
    out[: len(present)] = np.where(finite, present, 0.0)
    return out, (last - first) - int(np.count_nonzero(finite))


def _phase_delay(turn: float, frequency: float) -> float:
    """-turn / (2 pi f), taken into [0, one period)."""
    period = 1 / frequency
    return (-turn / (2 * math.pi * frequency)) % period


def _wrap(angle: float) -> float:
    return float((angle + math.pi) % (2 * math.pi) - math.pi)


def _band_index(frequency: float, bands: Sequence[tuple[float, float]]) -> int | None:
    for index, (low, high) in enumerate(bands):
        if low <= frequency < high:
            return index
    return None


def _power_sum_db(levels_db: Iterable[float | None]) -> float | None:
    found = [level for level in levels_db if level is not None]
    if not found:
        return None
    return 10 * math.log10(math.fsum(10 ** (level / 10) for level in found))


def _db(rms: float) -> float:
    return 20 * math.log10(rms) if rms > 0 else -math.inf


def _finite(value: float | None) -> float | None:
    return value if value is not None and math.isfinite(value) else None


def _key(frequency: float) -> float:
    return round(frequency, 6)


def _hz(frequency: float) -> str:
    return f"{frequency:g} Hz"
