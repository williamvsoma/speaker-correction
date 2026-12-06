"""The acoustic sum residual of one matched set (D-14, D-16, A-01, A-09, Q-25).

The sum test (GLOSSARY.md, Sum test) adds the left-only and right-only recordings
sample by sample, with their signs, and subtracts the sum from the recording of
both speakers together:

    residual = both - (left + right)

on the playback grid. Distortion each speaker makes on its own is in its solo
take, so it cancels; the interference between the speakers is in the signed sum,
so it cancels too (measurement.md, Stimuli). What is left is whatever the both
take holds that the two solos do not, together with the noise of three
recordings. Whether that is more than the floor is for the repeats to show
(#175); this module gives one set's residual.

`measure_sum_residual(set_id, repeat, pressure=, grid=)` reads the set's three
takes from the take manifest (by the `sum_test` table `sum_test.matched_set`
gives each take) and takes, for each routing (`left`, `right`, `both`):

- `grid`: the take's measurement input on the playback grid
  (`playback_grid.prepare_playback_grid_take`), for its origin and valid span;
- `pressure`: the calibrated pressure of that input over its whole valid span,
  in the representation `umik_take.calibrate_umik_take` returns
  (`CalibratedUmikTake`): sample 0 of the pressure is grid position
  `grid.valid[0]`. The calibration is never read here, so pressure from another
  calibrated mic (the XLR fallback) uses the same seam.

Nothing is normalised take by take: the three pressures must be in the same
units and on the same calibration constant (P-12), and the residual is in those
units. The residual is taken over the common span: the grid positions every
take's pressure has a usable sample for.

Before anything is subtracted the set is checked, and every mismatch found is
raised together as `SumResidualMismatch`, each with its take ID:

- the set is complete, each routing listed once, and the solos share the both
  take's stimulus, position and level, with each speaker's samples the same in
  its solo and in the both take (as `sum_test.sum_test_sets` pairs them, but
  naming the take, and unaffected by other sets in the manifest);
- each take's saved drive is the routed drive its `sum_test` table names: each
  speaker that plays has exactly those samples, any other channel is silent, the
  whole drive played, and the drives are at the pressure's rate;
- capture is matched to the both take's: the same capture setup and rate, the
  same value of any capture entry naming a gain, and the same mic and input
  settings (device, channel, clock, drift correction, monitoring, any gain) on
  the measurement input;
- timing: each grid take is the take's measurement input, from the recording
  the manifest names, at the pressure's rate, on its own take's clock map or the
  playback clock;
- pressure: the take's, on the playback grid, one channel, finite, as long as
  the grid take's valid span; units and calibration constant the same in all
  three; and the common span not empty.

Clipping is reported, not refused: any input of a take with a sample on a rail
(`capture_faults.rails`) is listed with its take ID, role and count in
`SumResidual.clipping`, and the residual says it is not clean (`clean`). A
clipped take's residual holds the clipping, not an acoustic joint effect (Q-25).

The per-band level is the residual's mean-square in each octave band over the
common span (by FFT, so the bands' powers add to the whole), beside the both
take's and the solo sum's in the same band, in dB re 20 µPa for pascals or re
full scale for relative units.
"""

import math
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np

from speaker_correction.audio_device import MEASUREMENT
from speaker_correction.capture_faults import rails
from speaker_correction.playback_grid import PlaybackGridTake
from speaker_correction.sum_test import _PLAYS, ROUTINGS, speaker_reference
from speaker_correction.takes import DATA_FOLDER, MANIFEST_PATH, Take, TakeError, load_take
from speaker_correction.umik_take import CalibratedUmikTake

OCTAVE_CENTRES_HZ = tuple(1000.0 * 2.0**k for k in range(-5, 5))
"""Octave bands centred from 31.25 Hz to 16 kHz, each from centre/sqrt(2) to
centre*sqrt(2)."""

PA_REFERENCE = 20e-6
"""Levels in pascals are in dB re 20 µPa (dB SPL)."""

MATCHED_CAPTURE = ("setup", "sample_rate")
"""The take's capture entries that must be the same in all three takes."""


class SumResidualMismatch(ValueError):
    """The set's takes are not matched well enough for a sum residual.

    `problems` holds each (take ID, what is wrong); the message lists them all."""

    def __init__(self, set_id: str, repeat: int, problems: Sequence[tuple[str, str]]):
        self.problems = tuple(problems)
        lines = "; ".join(f"take {take!r}: {what}" for take, what in self.problems)
        super().__init__(f"sum test set {set_id!r} repeat {repeat} is not matched: {lines}")


@dataclass(frozen=True)
class Clipping:
    """`samples` samples of take `take_id`'s input `role` lie on a rail."""

    take_id: str
    role: str
    samples: int


@dataclass(frozen=True)
class BandLevel:
    """One band's levels over the common span, in dB re `SumResidual.reference`
    (-inf for silence). `supported` is whether the band lies inside every
    pressure's correction band."""

    low_hz: float
    high_hz: float
    residual_db: float
    both_db: float
    solo_sum_db: float
    supported: bool

    @property
    def residual_to_both_db(self) -> float:
        """The residual's level below (negative) or above the both take's."""
        if self.residual_db == -math.inf:
            return -math.inf
        return self.residual_db - self.both_db


@dataclass(frozen=True, eq=False)
class SumResidual:
    """One sum test set's residual on the playback grid.

    `span` is the common span, (start, stop) grid positions, half-open. `both`,
    `solo_sum` (left + right, signed) and `residual` (both - solo_sum) are
    read-only (frames,) arrays over it, in `units`. `aligned` gives each routing's
    pressure over the span. `bands` the per-band levels, `reference` the level
    reference (20 µPa for pascals, 1 for relative full scale), `clipping` every
    clipped input."""

    set_id: str
    repeat: int
    takes: Mapping[str, str]
    sample_rate: int
    units: str
    pa_per_full_scale: float | None
    reference: float
    span: tuple[int, int]
    aligned: Mapping[str, np.ndarray]
    both: np.ndarray
    solo_sum: np.ndarray
    residual: np.ndarray
    bands: tuple[BandLevel, ...]
    clipping: tuple[Clipping, ...]

    @property
    def clean(self) -> bool:
        """No input of the three takes clipped."""
        return not self.clipping

    @property
    def residual_db(self) -> float:
        """The residual's whole level over the span."""
        return _db(_mean_square(self.residual), self.reference)

    @property
    def both_db(self) -> float:
        return _db(_mean_square(self.both), self.reference)

    def describe(self) -> str:
        """The result in a few lines."""
        start, stop = self.span
        unit = "dB SPL" if self.units == "Pa" else "dB re full scale"
        lines = [
            f"sum test set {self.set_id!r} repeat {self.repeat}: "
            + ", ".join(f"{r} {self.takes[r]!r}" for r in ROUTINGS),
            f"common span: grid positions {start} to {stop} "
            f"({(stop - start) / self.sample_rate:.3f} s), in {self.units}",
            f"residual {self.residual_db:.1f} {unit}, both {self.both_db:.1f} {unit}",
        ]
        for band in self.bands:
            mark = "" if band.supported else " (outside the correction band)"
            lines.append(
                f"  {band.low_hz:8.1f}-{band.high_hz:8.1f} Hz: residual {band.residual_db:7.1f}, "
                f"both {band.both_db:7.1f}, left+right {band.solo_sum_db:7.1f}, "
                f"residual to both {band.residual_to_both_db:7.1f} dB{mark}"
            )
        if self.clipping:
            lines.append(
                "clipped, so the residual is not an acoustic result: "
                + ", ".join(
                    f"take {c.take_id!r} {c.role} ({c.samples} samples)" for c in self.clipping
                )
            )
        return "\n".join(lines)


def measure_sum_residual(
    set_id: str,
    repeat: int,
    *,
    pressure: Mapping[str, CalibratedUmikTake],
    grid: Mapping[str, PlaybackGridTake],
    bands: Sequence[float] = OCTAVE_CENTRES_HZ,
    manifest: Path = MANIFEST_PATH,
    data_folder: Path = DATA_FOLDER,
) -> SumResidual:
    """The residual of sum test set `set_id`, repeat `repeat`: the both take's
    pressure less the signed sum of the left and right takes', on the playback
    grid (module docstring).

    `pressure` and `grid` map each routing (`left`, `right`, `both`) to its
    take's calibrated pressure and playback-grid take. `bands` are the octave
    bands' centres. Raises `SumResidualMismatch`, listing every problem with its
    take ID, when the set is missing or not matched."""
    takes, references, problems = _paired_takes(set_id, repeat, Path(manifest))
    if problems:
        raise SumResidualMismatch(set_id, repeat, problems)
    for name, given in (("pressure", pressure), ("grid", grid)):
        absent = [r for r in ROUTINGS if r not in given]
        problems += [(takes[r], f"no {name} is given for the {r} take") for r in absent]
    if problems:
        raise SumResidualMismatch(set_id, repeat, problems)

    loaded = {}
    for r in ROUTINGS:
        try:
            loaded[r] = load_take(takes[r], manifest=Path(manifest), data_folder=Path(data_folder))
        except TakeError as error:
            problems.append((takes[r], str(error)))
    if problems:
        raise SumResidualMismatch(set_id, repeat, problems)
    rate = pressure["both"].sample_rate
    for r in ROUTINGS:
        problems += _drive_problems(r, loaded[r], references, rate)
        problems += _timing_problems(loaded[r], grid[r], pressure[r], rate)
    problems += _capture_problems(loaded, grid)
    problems += _calibration_problems(takes, pressure)
    if problems:
        raise SumResidualMismatch(set_id, repeat, problems)

    usable = {
        r: (
            grid[r].valid[0] + pressure[r].usable_span[0],
            grid[r].valid[0] + pressure[r].usable_span[1],
        )
        for r in ROUTINGS
    }
    start = max(u[0] for u in usable.values())
    stop = min(u[1] for u in usable.values())
    if start >= stop:
        raise SumResidualMismatch(
            set_id,
            repeat,
            [
                (takes[r], f"its usable pressure covers grid positions {u[0]} to {u[1]}")
                for r, u in usable.items()
            ]
            + [("?", "the three takes have no grid position in common")],
        )

    aligned = {}
    for r in ROUTINGS:
        first = start - grid[r].valid[0]
        segment = np.array(pressure[r].samples[first : first + stop - start, 0], dtype=np.float64)
        segment.flags.writeable = False
        aligned[r] = segment
    solo_sum = aligned["left"] + aligned["right"]
    residual = aligned["both"] - solo_sum
    for array in (solo_sum, residual):
        array.flags.writeable = False

    units = pressure["both"].units
    reference = PA_REFERENCE if units == "Pa" else 1.0
    supported = (
        max(pressure[r].correction_band_hz[0] for r in ROUTINGS),
        min(pressure[r].correction_band_hz[1] for r in ROUTINGS),
    )
    return SumResidual(
        set_id=set_id,
        repeat=repeat,
        takes=MappingProxyType(takes),
        sample_rate=rate,
        units=units,
        pa_per_full_scale=pressure["both"].pa_per_full_scale,
        reference=reference,
        span=(start, stop),
        aligned=MappingProxyType(aligned),
        both=aligned["both"],
        solo_sum=solo_sum,
        residual=residual,
        bands=_band_levels(residual, aligned["both"], solo_sum, rate, bands, reference, supported),
        clipping=tuple(c for r in ROUTINGS for c in _clipping(loaded[r])),
    )


def _paired_takes(
    set_id: str, repeat: int, manifest: Path
) -> tuple[dict[str, str], dict[str, str], list[tuple[str, str]]]:
    """The set's take ID by routing and each speaker's reference, as the both
    take names it, with every problem found pairing them: a routing missing or
    listed twice, a malformed `sum_test` table, and a solo whose stimulus,
    position, level or speaker samples differ from the both take's."""
    listed = []
    if manifest.exists():
        with manifest.open("rb") as file:
            listed = tomllib.load(file).get("take", [])
    entries: dict[str, list[dict[str, Any]]] = {r: [] for r in ROUTINGS}
    problems: list[tuple[str, str]] = []
    for entry in listed:
        table = entry.get("sum_test")
        if not isinstance(table, dict) or (table.get("set"), table.get("repeat")) != (
            set_id,
            repeat,
        ):
            continue
        routing = table.get("routing")
        if routing not in ROUTINGS:
            problems.append((entry.get("id", "?"), f"its sum_test routing is {routing!r}"))
            continue
        entries[routing].append(entry)
    if not any(entries.values()) and not problems:
        return {}, {}, [("?", "the manifest lists no such set")]
    for routing, found in entries.items():
        if not found:
            problems.append(("?", f"the set has no {routing} take"))
        elif len(found) > 1:
            ids = ", ".join(repr(e.get("id")) for e in found)
            problems += [
                (e.get("id", "?"), f"the {routing} routing is listed as {ids}") for e in found
            ]
    if problems:
        return {}, {}, problems

    chosen = {r: entries[r][0] for r in ROUTINGS}
    both = chosen["both"]
    references = {s: both["sum_test"].get(f"{s}_sha256") for s in _PLAYS["both"]}
    for routing in ("left", "right"):
        entry = chosen[routing]
        for what in ("stimulus", "position", "level"):
            if entry.get(what) != both.get(what):
                problems.append(
                    (
                        entry["id"],
                        f"its {what} is {entry.get(what)!r}, the both take's {both.get(what)!r}",
                    )
                )
        for speaker in _PLAYS[routing]:
            if entry["sum_test"].get(f"{speaker}_sha256") != references[speaker]:
                problems.append(
                    (
                        entry["id"],
                        f"the {speaker} speaker's samples are not those it gets in the both take",
                    )
                )
    return {r: chosen[r]["id"] for r in ROUTINGS}, references, problems


def _drive_problems(
    routing: str, take: Take, references: Mapping[str, str], rate: int
) -> list[tuple[str, str]]:
    """The take's saved drive against the routed drive its set names."""
    tid = take.take_id
    drive = take.drive
    if drive is None:
        return [(tid, "the take keeps no drive, so its speakers' samples cannot be checked")]
    problems = []
    if drive.sample_rate != rate:
        problems.append((tid, f"its drive is at {drive.sample_rate} Hz, the pressure at {rate}"))
    played = drive.as_played()
    for speaker, channel in drive.routing.items():
        samples = played[:, int(channel)]
        if speaker in _PLAYS[routing]:
            if speaker_reference(samples) != references.get(speaker):
                problems.append(
                    (tid, f"the {speaker} speaker's saved drive is not the samples its set names")
                )
        elif np.any(samples):
            problems.append((tid, f"the {speaker} speaker is not silent in the {routing} take"))
    missing = [s for s in _PLAYS[routing] if s not in drive.routing]
    if missing:
        problems.append((tid, f"its drive has no channel for {', '.join(missing)}"))
    frames, frames_played = drive.playback.get("frames"), drive.playback.get("frames_played")
    if frames is None or frames_played != frames:
        problems.append(
            (tid, f"its drive did not play whole: {frames_played} of {frames} frames played")
        )
    return problems


def _timing_problems(
    take: Take, grid: PlaybackGridTake, pressure: CalibratedUmikTake, rate: int
) -> list[tuple[str, str]]:
    """The grid take and pressure against the take they are said to be of."""
    tid = take.take_id
    problems = []
    if grid.take_id != tid:
        problems.append((tid, f"the grid take given is of take {grid.take_id!r}"))
    if pressure.take_id != tid:
        problems.append((tid, f"the pressure given is of take {pressure.take_id!r}"))
    if problems:
        return problems
    try:
        item = take.input(grid.role)
    except KeyError:
        return [(tid, f"it has no {grid.role} input")]
    if grid.role != MEASUREMENT:
        problems.append((tid, f"the grid take is its {grid.role} input, not {MEASUREMENT}"))
    if pressure.role != grid.role:
        problems.append(
            (tid, f"the pressure is of its {pressure.role} input, the grid take of {grid.role}")
        )
    if (grid.file, grid.sha256) != (item.file, item.sha256):
        problems.append((tid, "the grid take is not of the recording the manifest names"))
    if grid.clock is not None and grid.clock.take_id != tid:
        problems.append(
            (tid, f"its grid take was placed by take {grid.clock.take_id!r}'s clock map")
        )
    if grid.sample_rate != rate or pressure.sample_rate != rate:
        problems.append(
            (
                tid,
                f"its grid take is at {grid.sample_rate} Hz and pressure at "
                f"{pressure.sample_rate}, not {rate}",
            )
        )
    if pressure.grid != "playback":
        problems.append(
            (tid, f"its pressure is on the {pressure.grid} grid, not the playback grid")
        )
    samples = np.asarray(pressure.samples)
    if samples.ndim != 2 or samples.shape[1] != 1:
        problems.append((tid, f"its pressure is not one channel: shape {samples.shape}"))
    elif not np.isfinite(samples).all():
        problems.append((tid, "its pressure holds a value that is not finite"))
    length = grid.valid[1] - grid.valid[0]
    if samples.shape[0] != length:
        problems.append(
            (
                tid,
                f"its pressure has {samples.shape[0]} samples, its grid take's valid span {length}",
            )
        )
    first, end = pressure.usable_span
    if not 0 <= first <= end <= samples.shape[0]:
        problems.append(
            (tid, f"its pressure's usable span {pressure.usable_span} is not within it")
        )
    return problems


def _capture_problems(
    loaded: Mapping[str, Take], grid: Mapping[str, PlaybackGridTake]
) -> list[tuple[str, str]]:
    """Differences in capture between the takes, named against the both take."""
    reference = loaded["both"]
    ref_item = _input_or_none(reference, grid["both"].role)
    problems = []
    for r in ("left", "right"):
        take = loaded[r]
        for key in MATCHED_CAPTURE:
            if take.capture.get(key) != reference.capture.get(key):
                problems.append(
                    (
                        take.take_id,
                        f"capture {key} {take.capture.get(key)!r}, the both take's "
                        f"{reference.capture.get(key)!r}",
                    )
                )
        gains = {k for k in (*take.capture, *reference.capture) if "gain" in k}
        for key in sorted(gains - set(MATCHED_CAPTURE)):
            if take.capture.get(key) != reference.capture.get(key):
                problems.append(
                    (
                        take.take_id,
                        f"capture {key} {take.capture.get(key)!r}, the both take's "
                        f"{reference.capture.get(key)!r}",
                    )
                )
        item = _input_or_none(take, grid[r].role)
        if item is None or ref_item is None:
            continue
        if item.mic != ref_item.mic:
            problems.append((take.take_id, f"mic {item.mic!r}, the both take's {ref_item.mic!r}"))
        for key in sorted({*item.settings, *ref_item.settings}):
            if item.settings.get(key) != ref_item.settings.get(key):
                problems.append(
                    (
                        take.take_id,
                        f"input setting {key} {item.settings.get(key)!r}, the both "
                        f"take's {ref_item.settings.get(key)!r}",
                    )
                )
    return problems


def _calibration_problems(
    takes: Mapping[str, str], pressure: Mapping[str, CalibratedUmikTake]
) -> list[tuple[str, str]]:
    """The three pressures on one calibration: same units, same constant."""
    both = pressure["both"]
    problems = []
    for r in ("left", "right"):
        p = pressure[r]
        if p.units != both.units:
            problems.append((takes[r], f"pressure in {p.units}, the both take's in {both.units}"))
        elif p.pa_per_full_scale != both.pa_per_full_scale:
            problems.append(
                (
                    takes[r],
                    f"pressure at {p.pa_per_full_scale} Pa per full scale, the both "
                    f"take's at {both.pa_per_full_scale}",
                )
            )
    return problems


def _input_or_none(take: Take, role: str):
    try:
        return take.input(role)
    except KeyError:
        return None


def _clipping(take: Take) -> list[Clipping]:
    found = []
    for item in take.inputs:
        samples = np.asarray(item.samples)
        low, high = rails(samples)
        count = int(np.count_nonzero((samples <= low) | (samples >= high)))
        if count:
            found.append(Clipping(take.take_id, item.role, count))
    return found


def _band_levels(residual, both, solo_sum, rate, centres, reference, supported):
    spectra = [_power_spectrum(x) for x in (residual, both, solo_sum)]
    frequencies = np.fft.rfftfreq(len(residual), 1 / rate)
    out = []
    for centre in centres:
        low, high = centre / math.sqrt(2), centre * math.sqrt(2)
        inside = (frequencies >= low) & (frequencies < high)
        levels = [_db(float(p[inside].sum()), reference) for p in spectra]
        out.append(
            BandLevel(
                low_hz=low,
                high_hz=high,
                residual_db=levels[0],
                both_db=levels[1],
                solo_sum_db=levels[2],
                supported=supported[0] <= low and high <= supported[1],
            )
        )
    return tuple(out)


def _power_spectrum(x: np.ndarray) -> np.ndarray:
    """Each rfft bin's share of the mean square of `x` (they sum to it)."""
    n = len(x)
    power = np.abs(np.fft.rfft(x)) ** 2 / n**2
    power[1 : (n + 1) // 2] *= 2
    return power


def _mean_square(x: np.ndarray) -> float:
    return float(np.mean(np.square(x))) if len(x) else 0.0


def _db(mean_square: float, reference: float) -> float:
    if mean_square <= 0:
        return -math.inf
    return 10 * math.log10(mean_square / reference**2)
