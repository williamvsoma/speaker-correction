"""The converters' own distortion, read from electrical loopback takes
(measurement.md, The repeatability floor; build-checklist.md, Converter distortion).

The interface's output is wired back to one of its inputs (the `loopback` role,
`measurement.loopback_setup`), and a steady multitone take plays through it
(`multitone_stimulus.record_multitone_take`). What comes back is the drive through
the output and input converters alone: no speaker, room or mic. Whatever the
loopback holds at frequencies the drive does not play is the converters'
distortion and noise, the part of every acoustic measurement the interface
contributes.

`measure_converter_distortion(take_ids)` reads each take by its ID from the take
manifest and its data folder and compares its loopback with its exact stimulus:

- The take's stimulus must be a multitone reference
  (`multitone_stimulus.multitone_from_reference`), its saved drive what that
  reference makes (within one 24-bit step, silent before and after the tones) and
  its playback table the tones' and the steady window's frames the reference puts
  them at. Otherwise the take is invalid.
- The loopback must be on the playback clock (it says where playback began in it),
  cover the whole drive with finite samples and hold none at its full scale. A
  clipped loopback reads the clipping, not the converters, so it is unusable; so is
  one whose driven tones do not stand clear of its own floor (a cable not
  connected).

Over the steady window both the loopback and the drive that played are read under
one Kaiser window (`KAISER_BETA`, sidelobes below -170 dB past the first null),
each component as the RMS of a cosine at its exact frequency. The products looked
for are every driven tone's harmonics up to `max_harmonic` and the
intermodulation of every pair of driven tones of the second (f1 + f2, f1 - f2) and
third (2 f1 +- f2, 2 f2 +- f1) order. Products at the same frequency are read as one.

- The analysis floor of each octave band is the power mean of the loopback's
  reading at the frequencies of that band away from every component (the noise and
  the converters' own hum): what a component that is not there reads.
- A product is `resolved` when it reads `DETECTION_MARGIN_DB` above its band's
  floor, `below_floor` otherwise. It is `unresolvable` when the window cannot read
  it apart: it falls on or within `resolution_hz` of a driven tone or another
  product, of 0 Hz or of the Nyquist frequency, or outside every band.
- Each product's level is given in dBFS of the loopback input and in dB relative
  to the driven components, the power sum of every driven tone as the loopback
  reads it (`DISTORTION_UNITS`). The stimulus's own reading at the same frequency
  is kept beside it: the drive that played, so what the loopback adds is plain.

A band's distortion is the power sum of its resolved products relative to the
driven components; its floor is given in the same units. `ConverterDistortion.rows`
group the usable takes by drive level (the multitone's fixed level) and band: the
largest distortion and floor over the takes, with their IDs. An invalid or clipped
take keeps its take ID, its driven frequencies (where its reference reads) and its
reasons, and is left out of the rows.

`ConverterDistortion.result()` is the JSON of `results/rig-converter-distortion/
result.json` (`write_converter_distortion`). Nothing here plays or records.
"""

import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import scipy.signal

from speaker_correction.audio_device import LOOPBACK
from speaker_correction.measurement import SPEAKERS
from speaker_correction.multitone import Multitone, multitone_waveform
from speaker_correction.multitone_stimulus import TONES, WINDOW, multitone_from_reference
from speaker_correction.repeat_difference import octave_bands
from speaker_correction.sweep_response import _one_channel, _segment
from speaker_correction.takes import (
    DATA_FOLDER,
    DRIVE_FULL_SCALE,
    MANIFEST_PATH,
    Take,
    TakeError,
    load_take,
)

RESULT_FOLDER = Path(__file__).resolve().parents[2] / "results" / "rig-converter-distortion"
"""Where the estimate is written: `results/rig-converter-distortion/result.json`."""

LEVEL_UNITS = "dBFS RMS of the loopback input"
"""A component's level: the RMS of a cosine at its frequency, re the input's full
scale."""

STIMULUS_UNITS = "dBFS RMS of the drive"
"""The same reading on the drive that played, re the output's full scale."""

DISTORTION_UNITS = "dB re the driven components"
"""Relative levels: re the power sum of every driven tone as the loopback reads it."""

KAISER_BETA = 20.0
"""The analysis window. Past its first null, at sqrt(1 + (beta / pi)**2) frames'
worth of frequency (6.4 bins), a component leaks less than -170 dB into a reading."""

DETECTION_MARGIN_DB = 10.0
"""A product is resolved when it reads this far above its band's floor. Noise
alone reads that high at a given frequency about once in 20,000 (exp(-10))."""

FLOOR_CLEARANCE = 1.5
"""The floor is read only at frequencies this many `resolution_hz` from every
component, 0 Hz and the Nyquist frequency."""

DEFAULT_MAX_HARMONIC = 5
"""Harmonics looked for: the second up to this one."""

RESOLVED = "resolved"
BELOW_FLOOR = "below_floor"
UNRESOLVABLE = "unresolvable"


@dataclass(frozen=True)
class Driven:
    """One driven tone: its frequency, its level in the drive that played
    (`STIMULUS_UNITS`) and in the loopback (`LEVEL_UNITS`), and the loopback's gain
    (loopback level less drive level, dB)."""

    frequency_hz: float
    drive_dbfs: float
    loopback_dbfs: float

    @property
    def gain_db(self) -> float:
        return self.loopback_dbfs - self.drive_dbfs


@dataclass(frozen=True)
class Product:
    """A distortion product: its frequency, what makes it (`sources`, e.g.
    `H2(1000 Hz)`, `1000 Hz + 300 Hz`), its lowest order, its status (`RESOLVED`,
    `BELOW_FLOOR`, `UNRESOLVABLE`) and, where it can be read, its level in the
    loopback (`LEVEL_UNITS`), relative to the driven components
    (`DISTORTION_UNITS`) and in the drive (`STIMULUS_UNITS`). `reason` says why an
    unresolvable product cannot be read."""

    frequency_hz: float
    kinds: tuple[str, ...]
    order: int
    sources: tuple[str, ...]
    status: str
    level_dbfs: float | None = None
    relative_db: float | None = None
    stimulus_dbfs: float | None = None
    band_hz: tuple[float, float] | None = None
    reason: str | None = None

    def result(self) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "frequency_hz": self.frequency_hz,
            "kinds": list(self.kinds),
            "order": self.order,
            "sources": list(self.sources),
            "status": self.status,
            "band_hz": None if self.band_hz is None else list(self.band_hz),
        }
        if self.status == UNRESOLVABLE:
            entry["reason"] = self.reason
        else:
            entry["level_dbfs"] = _finite(self.level_dbfs)
            entry["relative_db"] = _finite(self.relative_db)
            entry["stimulus_dbfs"] = _finite(self.stimulus_dbfs)
        return entry


@dataclass(frozen=True)
class BandDistortion:
    """One octave band of a take: its analysis floor (`LEVEL_UNITS`, and relative
    to the driven components), the power sum of its resolved products relative to
    the driven components (None when none is resolved), and how many of its
    products are resolved, below the floor or unresolvable."""

    low_hz: float
    high_hz: float
    floor_dbfs: float | None
    floor_db: float | None
    distortion_db: float | None
    resolved: int
    below_floor: int
    unresolvable: int

    def result(self) -> dict[str, Any]:
        return {
            "band_hz": [self.low_hz, self.high_hz],
            "floor_dbfs": _finite(self.floor_dbfs),
            "floor_db": _finite(self.floor_db),
            "distortion_db": _finite(self.distortion_db),
            "resolved": self.resolved,
            "below_floor": self.below_floor,
            "unresolvable": self.unresolvable,
        }


@dataclass(frozen=True, eq=False)
class LoopbackDistortion:
    """One loopback take compared with its exact stimulus.

    `problems` lists what makes the take invalid or unusable (a clipped loopback
    among them); a take with none is `usable`. What can be read from the manifest
    is kept either way: the take ID, the manifest's level name, the drive level and
    the driven frequencies the reference names (empty when it does not read)."""

    take_id: str
    role: str
    level: str | None
    drive_level_dbfs: float | None
    frequencies_hz: tuple[float, ...]
    problems: tuple[str, ...]
    sample_rate: int | None = None
    speakers: tuple[str, ...] = ()
    window_frames: tuple[int, int] | None = None
    resolution_hz: float | None = None
    clipped_frames: int = 0
    missing_frames: int = 0
    driven: tuple[Driven, ...] = ()
    driven_dbfs: float | None = None
    products: tuple[Product, ...] = ()
    bands: tuple[BandDistortion, ...] = ()

    @property
    def usable(self) -> bool:
        return not self.problems

    @property
    def clipped(self) -> bool:
        return self.clipped_frames > 0

    def products_with(self, status: str) -> tuple[Product, ...]:
        return tuple(p for p in self.products if p.status == status)

    @property
    def total_distortion_db(self) -> float | None:
        """The power sum of every resolved product relative to the driven
        components; None when none is resolved or the take is not usable."""
        return _power_sum_db([p.relative_db for p in self.products_with(RESOLVED)])

    def result(self) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "take_id": self.take_id,
            "role": self.role,
            "usable": self.usable,
            "problems": list(self.problems),
            "level": self.level,
            "drive_level_dbfs": self.drive_level_dbfs,
            "driven_frequencies_hz": list(self.frequencies_hz),
            "clipped_frames": self.clipped_frames,
            "missing_frames": self.missing_frames,
        }
        if not self.usable:
            return entry
        assert self.window_frames is not None
        entry.update(
            {
                "sample_rate": self.sample_rate,
                "speakers": list(self.speakers),
                "window_frames": list(self.window_frames),
                "resolution_hz": self.resolution_hz,
                "driven_dbfs": self.driven_dbfs,
                "driven": [
                    {
                        "frequency_hz": d.frequency_hz,
                        "drive_dbfs": d.drive_dbfs,
                        "loopback_dbfs": d.loopback_dbfs,
                        "gain_db": d.gain_db,
                    }
                    for d in self.driven
                ],
                "total_distortion_db": _finite(self.total_distortion_db),
                "bands": [band.result() for band in self.bands],
                "products": [
                    p.result() for p in self.products if p.status in (RESOLVED, UNRESOLVABLE)
                ],
                "products_below_floor": len(self.products_with(BELOW_FLOOR)),
            }
        )
        return entry


@dataclass(frozen=True)
class DistortionRow:
    """The usable takes at one drive level in one band: the largest band
    distortion and floor over them (`DISTORTION_UNITS`), with the take IDs."""

    drive_level_dbfs: float
    low_hz: float
    high_hz: float
    take_ids: tuple[str, ...]
    distortion_db: float | None
    distortion_take_id: str | None
    floor_db: float | None
    resolved: int
    unresolvable: int

    def result(self) -> dict[str, Any]:
        return {
            "drive_level_dbfs": self.drive_level_dbfs,
            "band_hz": [self.low_hz, self.high_hz],
            "take_ids": list(self.take_ids),
            "distortion_db": _finite(self.distortion_db),
            "distortion_take_id": self.distortion_take_id,
            "floor_db": _finite(self.floor_db),
            "resolved": self.resolved,
            "unresolvable": self.unresolvable,
        }


@dataclass(frozen=True, eq=False)
class ConverterDistortion:
    """The converter distortion estimate over a set of loopback takes."""

    takes: tuple[LoopbackDistortion, ...]
    max_harmonic: int
    bands_hz: tuple[tuple[float, float], ...] = field(default_factory=octave_bands)

    @property
    def usable(self) -> tuple[LoopbackDistortion, ...]:
        return tuple(t for t in self.takes if t.usable)

    @property
    def unusable(self) -> tuple[LoopbackDistortion, ...]:
        return tuple(t for t in self.takes if not t.usable)

    @property
    def rows(self) -> tuple[DistortionRow, ...]:
        """By drive level, then band from the lowest."""
        levels = sorted({t.drive_level_dbfs for t in self.usable if t.drive_level_dbfs is not None})
        rows = []
        for level in levels:
            takes = [t for t in self.usable if t.drive_level_dbfs == level]
            for index, (low, high) in enumerate(self.bands_hz):
                bands = [(t.take_id, t.bands[index]) for t in takes]
                found = [(b.distortion_db, i) for i, b in bands if b.distortion_db is not None]
                floors = [b.floor_db for _, b in bands if b.floor_db is not None]
                worst = max(found) if found else (None, None)
                rows.append(
                    DistortionRow(
                        drive_level_dbfs=level,
                        low_hz=low,
                        high_hz=high,
                        take_ids=tuple(i for i, _ in bands),
                        distortion_db=worst[0],
                        distortion_take_id=worst[1],
                        floor_db=max(floors) if floors else None,
                        resolved=sum(b.resolved for _, b in bands),
                        unresolvable=sum(b.unresolvable for _, b in bands),
                    )
                )
        return tuple(rows)

    def result(self) -> dict[str, Any]:
        return {
            "result": "rig-converter-distortion",
            "units": {
                "level": LEVEL_UNITS,
                "stimulus": STIMULUS_UNITS,
                "relative": DISTORTION_UNITS,
                "frequency": "Hz",
            },
            "analysis": {
                "window": f"kaiser, beta {KAISER_BETA}",
                "detection_margin_db": DETECTION_MARGIN_DB,
                "max_harmonic": self.max_harmonic,
                "intermodulation": "pairs of driven tones, second and third order",
                "bands_hz": [list(band) for band in self.bands_hz],
            },
            "take_ids": [t.take_id for t in self.takes],
            "rows": [row.result() for row in self.rows],
            "takes": [t.result() for t in self.takes],
            "unusable": [
                {"take_id": t.take_id, "problems": list(t.problems)} for t in self.unusable
            ],
        }


def measure_converter_distortion(
    take_ids: Iterable[str],
    *,
    role: str = LOOPBACK,
    max_harmonic: int = DEFAULT_MAX_HARMONIC,
    manifest: Path = MANIFEST_PATH,
    data_folder: Path = DATA_FOLDER,
) -> ConverterDistortion:
    """The converter distortion of loopback takes `take_ids`, each read by its ID
    and its input `role` (`loopback` by default) compared with its exact multitone
    stimulus. A take that cannot be read or does not hold such a loopback is kept,
    unusable, with its reasons. Raises ValueError for no take, a take ID given
    twice or `max_harmonic` below 2."""
    ids = tuple(take_ids)
    if not ids:
        raise ValueError("give one or more loopback take IDs")
    if len(set(ids)) != len(ids):
        raise ValueError(f"each take ID once, not {ids}")
    if isinstance(max_harmonic, bool) or int(max_harmonic) != max_harmonic or max_harmonic < 2:
        raise ValueError(f"max_harmonic is a whole number from 2, not {max_harmonic}")
    bands = octave_bands()
    takes = tuple(
        measure_loopback_take(
            take_id,
            role=role,
            max_harmonic=int(max_harmonic),
            bands=bands,
            manifest=manifest,
            data_folder=data_folder,
        )
        for take_id in ids
    )
    return ConverterDistortion(takes=takes, max_harmonic=int(max_harmonic), bands_hz=bands)


def write_converter_distortion(report: ConverterDistortion, folder: Path = RESULT_FOLDER) -> Path:
    """Write `result.json` into `folder`; return its path."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "result.json"
    path.write_text(json.dumps(report.result(), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return path


def measure_loopback_take(
    take_id: str,
    *,
    role: str = LOOPBACK,
    max_harmonic: int = DEFAULT_MAX_HARMONIC,
    bands: Sequence[tuple[float, float]] | None = None,
    manifest: Path = MANIFEST_PATH,
    data_folder: Path = DATA_FOLDER,
) -> LoopbackDistortion:
    """One loopback take compared with its exact stimulus (see the module)."""
    bands = tuple(octave_bands() if bands is None else bands)

    def refused(*problems: str, **known: Any) -> LoopbackDistortion:
        return LoopbackDistortion(
            take_id=take_id,
            role=role,
            level=known.pop("level", None),
            drive_level_dbfs=known.pop("drive_level_dbfs", None),
            frequencies_hz=known.pop("frequencies_hz", ()),
            problems=tuple(problems),
            **known,
        )

    try:
        take = load_take(take_id, manifest=manifest, data_folder=data_folder)
    except TakeError as error:
        return refused(f"the take cannot be read: {error}")
    try:
        tones, options = multitone_from_reference(take.stimulus)
    except ValueError as error:
        return refused(f"its stimulus is not a multitone: {error}", level=take.level)
    known: dict[str, Any] = {
        "level": take.level,
        "drive_level_dbfs": float(tones.level_dbfs),
        "frequencies_hz": tuple(float(f) for f in tones.frequencies_hz),
    }
    try:
        tones_frames, window = _check_stimulus(take, tones, options)
    except ValueError as error:
        return refused(f"its drive is not its stimulus: {error}", **known)
    drive = take.drive
    assert drive is not None
    rate = drive.sample_rate

    try:
        item = take.input(role)
    except KeyError:
        roles = ", ".join(i.role for i in take.inputs)
        return refused(f"it has no {role!r} input (it has {roles})", **known)
    if "playback_starts_at" not in item.timing:
        return refused(
            f"its {role!r} input is on the {item.settings.get('clock')!r} clock, not the "
            "playback clock, so where the drive is in it is not known",
            **known,
        )
    if item.sample_rate != rate:
        return refused(
            f"its {role!r} input is at {item.sample_rate} Hz, the drive at {rate}", **known
        )
    try:
        signal, scale = _one_channel(np.asarray(item.samples), None)
    except ValueError as error:
        return refused(f"its {role!r} input cannot be read: {error}", **known)
    starts = int(item.timing["playback_starts_at"])
    start_frame = int(drive.playback["start_frame"])
    sounding = tones_frames[1] - tones_frames[0]
    _, missing, clipped = _segment(signal, scale, starts + tones_frames[0] - start_frame, sounding)
    known.update(sample_rate=rate, speakers=tuple(options["speakers"]))
    known.update(clipped_frames=clipped, missing_frames=missing)
    problems = []
    if clipped:
        problems.append(
            f"the loopback is clipped: {clipped} of the {sounding} frames the tones sound are "
            "at the input's full scale"
        )
    if missing:
        problems.append(
            f"{missing} of the {sounding} frames the tones sound are missing from the loopback "
            "or not finite"
        )
    if problems:
        return refused(*problems, **known)

    first, last = window
    into = first - start_frame
    length = last - first
    loopback, _, _ = _segment(signal, scale, starts + into, length)
    channel = SPEAKERS.index(options["speakers"][0])
    played = drive.as_played()[into : into + length, channel]
    reader = _Reader(length, rate)
    resolution = reader.resolution_hz
    frequencies = known["frequencies_hz"]
    known.update(window_frames=window, resolution_hz=resolution)

    ordered = sorted(frequencies)
    close = [(a, b) for a, b in zip(ordered, ordered[1:], strict=False) if b - a < resolution]
    if close:
        return refused(
            f"the window of {length} frames resolves {resolution:.3g} Hz, so driven tones "
            f"{close[0][0]} and {close[0][1]} Hz cannot be read apart",
            **known,
        )

    loopback = loopback - loopback.mean()
    candidates = _candidate_products(frequencies, max_harmonic)
    components = [*frequencies, *candidates]
    floors_dbfs = _band_floors(reader, loopback, components, bands)
    driven = tuple(
        Driven(f, _db(reader.read(played, f)), _db(reader.read(loopback, f))) for f in frequencies
    )
    driven_power = math.fsum(10 ** (d.loopback_dbfs / 10) for d in driven)
    driven_dbfs = _db(math.sqrt(driven_power))
    faint = []
    for tone in driven:
        index = _band_index(tone.frequency_hz, bands)
        floor = None if index is None else floors_dbfs[index]
        if floor is not None and not tone.loopback_dbfs >= floor + DETECTION_MARGIN_DB:
            faint.append(tone)
    if faint:
        return refused(
            f"driven tone {faint[0].frequency_hz} Hz reads {faint[0].loopback_dbfs:.1f} dBFS in "
            "the loopback, not clear of its floor: is the loopback connected?",
            **known,
        )

    products = []
    for frequency, (kinds, order, sources) in candidates.items():
        index = _band_index(frequency, bands)
        band = None if index is None else bands[index]
        reason = _unresolvable(frequency, frequencies, candidates, resolution, rate, band)
        if reason is not None:
            products.append(
                Product(frequency, kinds, order, sources, UNRESOLVABLE, band_hz=band, reason=reason)
            )
            continue
        assert index is not None
        level = _db(reader.read(loopback, frequency))
        floor = floors_dbfs[index]
        status = (
            RESOLVED if floor is not None and level >= floor + DETECTION_MARGIN_DB else BELOW_FLOOR
        )
        products.append(
            Product(
                frequency,
                kinds,
                order,
                sources,
                status,
                level_dbfs=level,
                relative_db=level - driven_dbfs,
                stimulus_dbfs=_db(reader.read(played, frequency)),
                band_hz=band,
            )
        )

    band_results = []
    for index, (low, high) in enumerate(bands):
        inside = [p for p in products if p.band_hz == (low, high)]
        floor = floors_dbfs[index]
        band_results.append(
            BandDistortion(
                low_hz=low,
                high_hz=high,
                floor_dbfs=floor,
                floor_db=None if floor is None else floor - driven_dbfs,
                distortion_db=_power_sum_db(
                    [p.relative_db for p in inside if p.status == RESOLVED]
                ),
                resolved=sum(p.status == RESOLVED for p in inside),
                below_floor=sum(p.status == BELOW_FLOOR for p in inside),
                unresolvable=sum(p.status == UNRESOLVABLE for p in inside),
            )
        )
    return LoopbackDistortion(
        take_id=take_id,
        role=role,
        problems=(),
        driven=driven,
        driven_dbfs=driven_dbfs,
        products=tuple(products),
        bands=tuple(band_results),
        **known,
    )


class _Reader:
    """Reads a component's RMS from `frames` samples under the Kaiser window."""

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

    def read(self, samples: np.ndarray, frequency: float) -> float:
        """The RMS of a cosine at `frequency` in `samples`."""
        phasor = np.exp(-2j * np.pi * (frequency / self.rate) * self._n)
        amplitude = 2 * abs(np.dot(self.window * samples, phasor)) / self.gain
        return amplitude / math.sqrt(2)

    def spectrum(self, samples: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Each Fourier bin's frequency and its reading as a cosine's RMS."""
        values = np.abs(np.fft.rfft(self.window * samples)) * 2 / self.gain / math.sqrt(2)
        return np.fft.rfftfreq(self.frames, 1 / self.rate), values


def _check_stimulus(
    take: Take, tones: Multitone, options: Mapping[str, Any]
) -> tuple[tuple[int, int], tuple[int, int]]:
    """The tones' and the window's frames on the playback clock, once the saved
    drive and its playback table are checked against the reference."""
    drive = take.drive
    if drive is None:
        raise ValueError("the take kept no drive")
    rate = drive.sample_rate
    if options["sample_rate"] != rate:
        raise ValueError(f"the reference is at {options['sample_rate']} Hz, the drive at {rate}")
    speakers = tuple(options["speakers"])
    channels = drive.samples.shape[1]
    if not speakers or any(s not in SPEAKERS[:channels] for s in speakers):
        raise ValueError(f"the reference names speakers {speakers}")
    lead = round(options["lead_s"] * rate)
    tail = round(options["tail_s"] * rate)
    fade = round(tones.fade_s * rate)
    settle = round(options["settle_s"] * rate)
    waveform = multitone_waveform(tones, rate) * 10 ** (tones.level_dbfs / 20)
    length = len(waveform)
    if len(drive.samples) != lead + length + tail:
        raise ValueError(
            f"the drive is {len(drive.samples)} frames; its reference makes {lead + length + tail}"
        )
    expected = np.zeros((lead + length + tail, channels))
    for speaker in speakers:
        expected[lead : lead + length, SPEAKERS.index(speaker)] = waveform
    off = np.abs(drive.samples - np.rint(expected * DRIVE_FULL_SCALE))
    if off.max() > 1:
        frame = int(np.argmax(off.max(axis=1)))
        raise ValueError(
            f"the saved drive differs from what its reference makes, first by {int(off.max())} "
            f"steps of 24 bits at drive frame {frame}"
        )
    playback = drive.playback
    keys = ("start_frame", f"{TONES}_start_frame", f"{TONES}_end_frame")
    keys += (f"{WINDOW}_start_frame", f"{WINDOW}_end_frame")
    if any(not isinstance(playback.get(key), int) for key in keys):
        raise ValueError(f"the drive's playback table lacks {', '.join(keys)}")
    start, *frames = (int(playback[key]) for key in keys)
    want = [lead, lead + length, lead + fade + settle, lead + length - fade]
    if [f - start for f in frames] != want:
        raise ValueError(
            f"the playback table puts the tones and the window at {frames} with playback from "
            f"{start}; the reference puts them at {[start + w for w in want]}"
        )
    if want[3] - want[2] < 2:
        raise ValueError("the reference leaves no steady window")
    return (frames[0], frames[1]), (frames[2], frames[3])


def _candidate_products(
    frequencies: Sequence[float], max_harmonic: int
) -> dict[float, tuple[tuple[str, ...], int, tuple[str, ...]]]:
    """Every product frequency above 0 Hz: (kinds, lowest order, sources), in order
    of frequency. Products that fall on the same frequency are one."""
    found: dict[float, tuple[set[str], int, list[str]]] = {}

    def add(frequency: float, kind: str, order: int, source: str) -> None:
        frequency = abs(frequency)
        if frequency <= 0:
            return
        key = _key(frequency)
        kinds, lowest, sources = found.setdefault(key, (set(), order, []))
        kinds.add(kind)
        sources.append(source)
        found[key] = (kinds, min(lowest, order), sources)

    for f in frequencies:
        for n in range(2, max_harmonic + 1):
            add(n * f, "harmonic", n, f"H{n}({_hz(f)})")
    for i, a in enumerate(frequencies):
        for b in frequencies[i + 1 :]:
            add(a + b, "intermodulation", 2, f"{_hz(a)} + {_hz(b)}")
            add(a - b, "intermodulation", 2, f"{_hz(a)} - {_hz(b)}")
            for x, y in ((a, b), (b, a)):
                add(2 * x + y, "intermodulation", 3, f"2 x {_hz(x)} + {_hz(y)}")
                add(2 * x - y, "intermodulation", 3, f"2 x {_hz(x)} - {_hz(y)}")
    return {
        f: (tuple(sorted(kinds)), order, tuple(sources))
        for f, (kinds, order, sources) in sorted(found.items())
    }


def _unresolvable(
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


def _band_floors(
    reader: _Reader,
    loopback: np.ndarray,
    components: Sequence[float],
    bands: Sequence[tuple[float, float]],
) -> list[float | None]:
    """Each band's floor in dBFS: the power mean of the loopback's reading at the
    bins far from every component, 0 Hz and the Nyquist frequency; None for a band
    with no such bin."""
    bins, values = reader.spectrum(loopback)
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
