"""The speakers' own bass roll-off, from the close-up sweeps of each woofer and port
(P-07, P-41; training.md, Target; experiment design, target.md).

**The close-up source groups.** The manifest labels a close-up take by its
position, one for each speaker's woofer and port (`CLOSE_UP_POSITIONS`):
`close-up-left-woofer`, `close-up-left-port`, `close-up-right-woofer`,
`close-up-right-port`. A group is every take at that position; the four must all
be there, or `MissingCloseUpPath` names the ones that are not. Each take is a sweep
take (`sweep_stimulus.record_sweep_take`) on that speaker alone, and its response
comes from `sweep_response.extract_sweep_response`, which checks the take's sweep
reference against the drive that played. A take whose reference, drive or window
do not match, that played on another speaker, whose recording is missing frames
or clipped, or whose sweep does not resolve the reference band, is refused with
`UnusableReference`. Nothing falls back to a default cutoff.

**The mic.** The responses come from the take's input on the playback clock: the
measurement input when it is on it (an XLR mic through the AudioBox), else the
timing input (the M7 condenser), or the `role` given. Every take must use the same
mic, so the mic's own bass response is common to all four and is not removed: it
is stated in the result as an assumption. The UMIK-1 is on its own clock; its
takes join once the P-34 step puts them on the playback grid.

**Combination (Keele's near-field sum).** Close up, each source's pressure is
proportional to its volume velocity over its area, so its far-field contribution
is its near-field pressure times its radius. Each speaker's response is the
complex sum on the playback clock

    P(f) = H_woofer(f) + sqrt(S_port / S_woofer) * H_port(f)

with the radiating areas `near_field.woofer_area_cm2` and
`near_field.port_area_cm2` from `rig/measured.toml` (missing, `MissingMeasurement`).
The sum is complex because below the port's tuning the port and woofer are in
opposite phase: that cancellation is the vented box's fade. Both takes are
referenced to the moment the drive went out and the mic is a few centimetres from
each source, so their phases are comparable. Repeated takes of one source are
averaged as complex responses.

**Normalization.** Each response is read in cells of 1/24 octave (mean power of
the FFT bins in the cell) from just above the lowest frequency every sweep resolves
to `ANALYSIS_TOP_HZ`, then smoothed over 1/6 octave in dB. A speaker's shape is
its level in dB less its mean level over `REFERENCE_BAND_HZ`, where the speakers
are flat and the near field holds. Units cancel: the responses are mic full scale
per drive full scale, so the sweep levels do not matter while the speakers are
linear.

**The common shape.** The mean of the two speakers' shapes in dB (target.md,
One roll-off for the pair). The fade top is the lowest frequency where it comes
within `FLAT_TOLERANCE_DB` of 0 dB; the target is the common shape below it and
0 dB above it (D-03). The lowest frequency analysed must be at least
`FADE_DEPTH_DB` down, or the fade was not measured (`UnmeasuredFade`). Below
the lowest frequency, the target goes on at the slope of its bottom half octave
(at least 6 dB an octave). The target filter is the minimum-phase response with
that level (target.md, Roll-off as a filter), a `shared_target.BassRolloff`.

**Uncertainty**, reported, not folded in: half the difference between the two
speakers at each frequency, the spread of repeated takes of a source, the ripple
of the common shape over the reference band, how far the fade moves with the port
weight 25 % up or down, and how far the filter misses the target.

`write_bass_rolloff` writes `result.json` (every speaker's and source's estimate,
the basis of the common shape, the uncertainty) and `target.npz` (the target's
level, its filter, its sample rate and the takes and sweep references it came
from); `load_bass_rolloff` reads the filter back. Nothing here plays or records.
"""

import json
import math
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from speaker_correction.audio_device import MEASUREMENT, TIMING
from speaker_correction.measurement import SPEAKERS
from speaker_correction.rig import MEASURED_PATH, read_measured
from speaker_correction.shared_target import BassRolloff
from speaker_correction.sweep_response import (
    NotOnPlaybackGrid,
    SweepResponse,
    SweepWindowError,
    extract_sweep_response,
)
from speaker_correction.takes import DATA_FOLDER, MANIFEST_PATH, load_take

SOURCES = ("woofer", "port")

CLOSE_UP_POSITIONS = {
    (speaker, source): f"close-up-{speaker}-{source}" for speaker in SPEAKERS for source in SOURCES
}
"""The manifest position that labels each speaker's close-up source group."""

WOOFER_AREA_KEY = "near_field.woofer_area_cm2"
PORT_AREA_KEY = "near_field.port_area_cm2"
"""The radiating areas in rig/measured.toml that weight the port against the woofer."""

REFERENCE_BAND_HZ = (200.0, 500.0)
"""Where each speaker's shape is set to 0 dB: above the fade, and low enough that a
mic a few centimetres from the woofer hears it as a whole."""

ANALYSIS_TOP_HZ = 1000.0
"""The top of the analysed band."""

CELLS_PER_OCTAVE = 24
SMOOTHING_OCTAVES = 1 / 6

EDGE_OCTAVES = 0.5
"""The analysis starts this far above the highest sweep start: the deconvolution rings
at the sweep's band edge, and what rings before the drive went out is cut with the
response's start. A woofer read 2 % off a sixth of an octave above the edge, which
where woofer and port cancel is several dB."""

FADE_DEPTH_DB = 12.0
"""The lowest frequency analysed must be this far below the reference, or the
sweeps did not measure the fade."""

FLAT_TOLERANCE_DB = 0.1
"""The fade ends where the common shape comes within this of 0 dB."""

MIN_EXTENSION_SLOPE_DB = 6.0
"""The least slope, in dB an octave, at which the target goes on falling below the
lowest frequency analysed."""

FLOOR_DB = -120.0
"""The target's level at 0 Hz and its lowest bound."""

FILTER_FFT_SIZE = 2**17
"""The frequency grid the minimum-phase filter is made on: 0.37 Hz at 48 kHz."""

FILTER_TAIL = 1e-12
"""The filter is cut where what is left of its energy is below this fraction."""

AREA_SENSITIVITY = 1.25
"""The port weight is moved up and down by this factor to see how far the fade moves."""

UPPER_FADE_DB = -20.0
"""Uncertainties in the fade are reported over its top 20 dB, where the target asks
for most of what it asks; further down, a small change in the woofer and port's
cancellation moves the level by many dB and the target by next to nothing."""

RESULT_FILE = "result.json"
TARGET_FILE = "target.npz"


class MissingCloseUpPath(LookupError):
    """A speaker's woofer or port has no close-up take in the manifest."""


class UnusableReference(ValueError):
    """A close-up take cannot give a response referenced to its sweep."""


class UnmeasuredFade(ValueError):
    """The close-up sweeps do not reach far enough down to show the fade."""


@dataclass(frozen=True, eq=False)
class SourceEstimate:
    """One source's close-up group: its takes, their sweep references and levels,
    and its contribution to the speaker (weighted, in dB re the speaker's
    reference level). `repeat_spread_db` is the standard deviation across its
    takes at each frequency, None for a single take."""

    take_ids: tuple[str, ...]
    references: tuple[str, ...]
    sweep_levels_dbfs: tuple[float, ...]
    weight: float
    shape_db: np.ndarray
    repeat_spread_db: np.ndarray | None


@dataclass(frozen=True, eq=False)
class SpeakerEstimate:
    """One speaker's bass roll-off: its woofer and port combined, in dB re its
    level over the reference band (`reference_level_db`, in dB re mic full scale
    per drive full scale)."""

    speaker: str
    sources: Mapping[str, SourceEstimate]
    port_weight: float
    reference_level_db: float
    shape_db: np.ndarray
    minus_3_db_hz: float | None
    minus_6_db_hz: float | None
    minus_10_db_hz: float | None


@dataclass(frozen=True, eq=False)
class BassRolloffEstimate:
    """Both speakers' roll-offs, their common shape and the target it gives."""

    frequencies_hz: np.ndarray
    speakers: Mapping[str, SpeakerEstimate]
    common_db: np.ndarray
    between_speakers_db: np.ndarray
    fade_top_hz: float
    target_db: np.ndarray
    target: BassRolloff
    sample_rate: int
    role: str
    mic: str
    woofer_area_cm2: float
    port_area_cm2: float
    reference_ripple_db: float
    area_sensitivity_db: float
    filter_error_db: float

    @property
    def upper_fade(self) -> np.ndarray:
        """Which frequencies are in the fade's top 20 dB (`UPPER_FADE_DB`)."""
        return (self.frequencies_hz < self.fade_top_hz) & (self.common_db >= UPPER_FADE_DB)

    @property
    def take_ids(self) -> tuple[str, ...]:
        return tuple(
            take
            for s in self.speakers.values()
            for src in s.sources.values()
            for take in src.take_ids
        )

    @property
    def references(self) -> tuple[str, ...]:
        return tuple(
            ref
            for s in self.speakers.values()
            for src in s.sources.values()
            for ref in src.references
        )


def close_up_groups(*, manifest: Path = MANIFEST_PATH) -> dict[tuple[str, str], tuple[str, ...]]:
    """The take IDs of each (speaker, source) close-up group, in manifest order.
    Raises `MissingCloseUpPath` naming every group with no take."""
    if not Path(manifest).is_file():
        raise MissingCloseUpPath(
            f"{manifest} does not exist: the close-up groups are read from the take manifest"
        )
    with Path(manifest).open("rb") as file:
        listed = tomllib.load(file).get("take", [])
    groups = {
        key: tuple(e["id"] for e in listed if e.get("position") == position)
        for key, position in CLOSE_UP_POSITIONS.items()
    }
    missing = [CLOSE_UP_POSITIONS[key] for key, ids in groups.items() if not ids]
    if missing:
        raise MissingCloseUpPath(
            f"{manifest} has no close-up take at position {', '.join(missing)}: every "
            "speaker's woofer and port is needed for its bass roll-off (P-07); no "
            "default cutoff stands in for it"
        )
    return groups


def estimate_bass_rolloff(
    *,
    manifest: Path = MANIFEST_PATH,
    data_folder: Path = DATA_FOLDER,
    measured: Path = MEASURED_PATH,
    role: str | None = None,
) -> BassRolloffEstimate:
    """The speakers' bass roll-off from the four close-up source groups (see the
    module's docstring for how they are combined)."""
    groups = close_up_groups(manifest=manifest)
    woofer_area = _area(WOOFER_AREA_KEY, measured)
    port_area = _area(PORT_AREA_KEY, measured)
    port_weight = math.sqrt(port_area / woofer_area)

    responses = {
        key: [_response(take, key, role, manifest, data_folder) for take in ids]
        for key, ids in groups.items()
    }
    every = [r for group in responses.values() for r, _ in group]
    rates = {r.sample_rate for r in every}
    if len(rates) != 1:
        raise UnusableReference(
            f"the close-up takes are at different sample rates: {sorted(rates)}"
        )
    rate = rates.pop()
    mics = {mic for group in responses.values() for _, mic in group}
    roles = {r.role for r in every}
    if len(mics) != 1:
        raise UnusableReference(
            f"the close-up takes were heard by different mics ({sorted(mics)}): the "
            "woofer and port must share one mic for their shapes to compare"
        )

    size = max(FILTER_FFT_SIZE, 1 << (max(len(r.impulse_response) for r in every) - 1).bit_length())
    bins = np.fft.rfftfreq(size, 1 / rate)
    # Inside every sweep's own range and what it resolves, clear of its bottom edge.
    low = max(max(r.resolved_band_hz[0], r.sweep.start_hz) for r in every) * 2**EDGE_OCTAVES
    low = max(low, 4 * rate / size)
    count = int(math.floor(CELLS_PER_OCTAVE * math.log2(ANALYSIS_TOP_HZ / low))) + 1
    grid = low * 2.0 ** (np.arange(count) / CELLS_PER_OCTAVE)
    reference = (grid >= REFERENCE_BAND_HZ[0]) & (grid <= REFERENCE_BAND_HZ[1])
    if low >= REFERENCE_BAND_HZ[0] or not reference.any():
        raise UnmeasuredFade(
            f"the close-up sweeps resolve nothing below {low:.1f} Hz, above the reference "
            f"band's {REFERENCE_BAND_HZ[0]:.0f} Hz: the fade was not measured"
        )

    spectra = {
        key: [np.fft.rfft(r.impulse_response, size) for r, _ in group]
        for key, group in responses.items()
    }

    def speaker_shape(speaker: str, weight: float):
        woofer = np.mean(spectra[(speaker, "woofer")], axis=0)
        port = weight * np.mean(spectra[(speaker, "port")], axis=0)
        level = _smoothed_db(woofer + port, bins, grid)
        reference_level = float(np.mean(level[reference]))
        return level - reference_level, reference_level, woofer, port

    speakers = {}
    for speaker in SPEAKERS:
        shape, reference_level, woofer, port = speaker_shape(speaker, port_weight)
        sources = {}
        for source, combined, weight in (("woofer", woofer, 1.0), ("port", port, port_weight)):
            group = responses[(speaker, source)]
            spread = None
            if len(group) > 1:
                takes = [_smoothed_db(s, bins, grid) for s in spectra[(speaker, source)]]
                spread = _read_only(np.std(takes, axis=0))
            sources[source] = SourceEstimate(
                take_ids=tuple(r.take_id for r, _ in group),
                references=tuple(r.reference for r, _ in group),
                sweep_levels_dbfs=tuple(r.sweep_level_dbfs for r, _ in group),
                weight=weight,
                shape_db=_read_only(_smoothed_db(combined, bins, grid) - reference_level),
                repeat_spread_db=spread,
            )
        speakers[speaker] = SpeakerEstimate(
            speaker=speaker,
            sources=sources,
            port_weight=port_weight,
            reference_level_db=reference_level,
            shape_db=_read_only(shape),
            minus_3_db_hz=_rises_to(grid, shape, -3.0),
            minus_6_db_hz=_rises_to(grid, shape, -6.0),
            minus_10_db_hz=_rises_to(grid, shape, -10.0),
        )

    left, right = (speakers[s].shape_db for s in SPEAKERS)
    common = (left + right) / 2
    if common[0] > -FADE_DEPTH_DB:
        raise UnmeasuredFade(
            f"at {grid[0]:.1f} Hz, the lowest frequency the close-up sweeps resolve, the "
            f"speakers are only {-common[0]:.1f} dB down, not {FADE_DEPTH_DB:.0f}: the fade "
            "was not measured, so its shape is not known; sweep lower"
        )
    fade_top = _fade_top(grid, common)
    target_db = np.where(grid < fade_top, np.minimum(common, 0.0), 0.0)
    filter_taps, filter_db = _minimum_phase_filter(grid, target_db, rate)
    corner = _rises_to(grid, target_db, -3.0)
    target = BassRolloff(filter_taps, corner, rate)

    # How far the fade's top 20 dB moves with the port weight 25 % up or down.
    upper = (grid < fade_top) & (common >= UPPER_FADE_DB)
    moved = 0.0
    for factor in (AREA_SENSITIVITY, 1 / AREA_SENSITIVITY):
        other = np.mean([speaker_shape(s, port_weight * factor)[0] for s in SPEAKERS], axis=0)
        moved = max(moved, float(np.max(np.abs(other[upper] - common[upper]))))
    checked = target_db > -40.0

    return BassRolloffEstimate(
        frequencies_hz=_read_only(grid),
        speakers=speakers,
        common_db=_read_only(common),
        between_speakers_db=_read_only(np.abs(left - right) / 2),
        fade_top_hz=fade_top,
        target_db=_read_only(target_db),
        target=target,
        sample_rate=rate,
        role=", ".join(sorted(roles)),
        mic=mics.pop(),
        woofer_area_cm2=woofer_area,
        port_area_cm2=port_area,
        reference_ripple_db=float(np.std(common[reference])),
        area_sensitivity_db=moved,
        filter_error_db=float(np.max(np.abs(filter_db[checked] - target_db[checked]))),
    )


def write_bass_rolloff(estimate: BassRolloffEstimate, folder: Path) -> tuple[Path, Path]:
    """Write `result.json` and `target.npz` into `folder`; return their paths."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    f = estimate.frequencies_hz
    fade = estimate.upper_fade

    def rounded(values) -> list[float]:
        return [round(float(v), 3) for v in values]

    speakers = {}
    for name, speaker in estimate.speakers.items():
        sources = {}
        for source, item in speaker.sources.items():
            sources[source] = {
                "position": CLOSE_UP_POSITIONS[(name, source)],
                "weight": item.weight,
                "takes": [
                    {"take_id": t, "reference": r, "sweep_level_dbfs": level}
                    for t, r, level in zip(
                        item.take_ids, item.references, item.sweep_levels_dbfs, strict=True
                    )
                ],
                "shape_db": rounded(item.shape_db),
                "repeat_spread_db": None
                if item.repeat_spread_db is None
                else {
                    "max_in_upper_fade": round(float(np.max(item.repeat_spread_db[fade])), 3),
                    "per_frequency": rounded(item.repeat_spread_db),
                },
            }
        speakers[name] = {
            "port_weight": speaker.port_weight,
            "reference_level_db": round(speaker.reference_level_db, 3),
            "minus_3_db_hz": _hz(speaker.minus_3_db_hz),
            "minus_6_db_hz": _hz(speaker.minus_6_db_hz),
            "minus_10_db_hz": _hz(speaker.minus_10_db_hz),
            "shape_db": rounded(speaker.shape_db),
            "sources": sources,
        }
    between = estimate.between_speakers_db
    result = {
        "what": "the speakers' own bass roll-off from the close-up woofer and port sweeps "
        "(P-07, P-41)",
        "sample_rate": estimate.sample_rate,
        "input": {"role": estimate.role, "mic": estimate.mic},
        "areas_cm2": {"woofer": estimate.woofer_area_cm2, "port": estimate.port_area_cm2},
        "combination": "each speaker's response is the complex sum on the playback clock "
        "H_woofer + sqrt(S_port / S_woofer) * H_port (Keele's near-field sum), the areas "
        f"from rig/measured.toml ({WOOFER_AREA_KEY}, {PORT_AREA_KEY}); repeated takes of "
        "one source are averaged as complex responses",
        "normalization": f"levels read in 1/{CELLS_PER_OCTAVE}-octave cells, smoothed over "
        f"1/{round(1 / SMOOTHING_OCTAVES)} octave in dB, and set to 0 dB by their mean over "
        f"{REFERENCE_BAND_HZ[0]:.0f}-{REFERENCE_BAND_HZ[1]:.0f} Hz; responses are mic full "
        "scale per drive full scale, so the sweep levels cancel",
        "reference_band_hz": list(REFERENCE_BAND_HZ),
        "frequencies_hz": [round(float(v), 3) for v in f],
        "speakers": speakers,
        "common": {
            "basis": "mean of the two speakers' shapes in dB",
            "shape_db": rounded(estimate.common_db),
            "between_speakers_db": {
                "what": "half the difference between the two speakers' shapes",
                "max_in_upper_fade": round(float(np.max(between[fade])), 3),
                "per_frequency": rounded(between),
            },
        },
        "target": {
            "fade_top_hz": round(estimate.fade_top_hz, 3),
            "corner_hz": round(estimate.target.corner_hz, 3),
            "target_db": rounded(estimate.target_db),
            "taps": len(estimate.target.impulse_response),
            "rule": f"the common shape below the fade top (where it comes within "
            f"{FLAT_TOLERANCE_DB} dB of 0 dB), 0 dB above it; below "
            f"{f[0]:.1f} Hz it goes on at its bottom half octave's slope; a minimum-phase "
            "filter with that level",
        },
        "uncertainty": {
            "between_speakers_max_in_upper_fade_db": round(float(np.max(between[fade])), 3),
            "reference_ripple_db": round(estimate.reference_ripple_db, 3),
            "port_weight_25_percent_in_upper_fade_db": round(estimate.area_sensitivity_db, 3),
            "filter_error_db": round(estimate.filter_error_db, 3),
            "repeat_spread": "per source, where it has more than one take",
            "assumptions": [
                "the close mic's own bass response is common to all four groups and is not removed",
                "the mic stood the same few centimetres from woofer and port, so the "
                "difference in their acoustic delays is negligible in the bass",
                "the repeatability floor is not yet measured; whether the two speakers "
                "differ beyond it is open, so the common shape is used for both",
            ],
        },
    }
    result_path = folder / RESULT_FILE
    result_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    groups = [
        CLOSE_UP_POSITIONS[(name, source)]
        for name, speaker in estimate.speakers.items()
        for source, item in speaker.sources.items()
        for _ in item.take_ids
    ]
    target_path = folder / TARGET_FILE
    np.savez(
        target_path,
        sample_rate=np.int64(estimate.sample_rate),
        impulse_response=estimate.target.impulse_response,
        corner_hz=np.float64(estimate.target.corner_hz),
        fade_top_hz=np.float64(estimate.fade_top_hz),
        frequencies_hz=estimate.frequencies_hz,
        target_db=estimate.target_db,
        measured_db=estimate.common_db,
        left_db=estimate.speakers["left"].shape_db,
        right_db=estimate.speakers["right"].shape_db,
        reference_band_hz=np.array(REFERENCE_BAND_HZ),
        take_ids=np.array(estimate.take_ids),
        groups=np.array(groups),
        sweep_references=np.array(estimate.references),
    )
    return result_path, target_path


def load_bass_rolloff(path: Path) -> BassRolloff:
    """The target filter `write_bass_rolloff` wrote, as the shared target takes it."""
    with np.load(Path(path)) as saved:
        return BassRolloff(
            np.array(saved["impulse_response"]),
            float(saved["corner_hz"]),
            int(saved["sample_rate"]),
        )


def _area(key: str, measured: Path) -> float:
    if not Path(measured).is_file():
        raise ValueError(
            f"{measured} does not exist: the woofer and port areas are read from the "
            "measured-values file"
        )
    value = read_measured(key, Path(measured))
    if isinstance(value, bool) or not isinstance(value, int | float) or not 0 < value < math.inf:
        raise ValueError(f"{measured}: {key} is an area in cm², above 0, not {value!r}")
    return float(value)


def _response(
    take_id: str,
    key: tuple[str, str],
    role: str | None,
    manifest: Path,
    data_folder: Path,
) -> tuple[SweepResponse, str]:
    """The take's response on the playback clock and the mic that heard it."""
    speaker, source = key
    where = f"close-up take {take_id!r} ({speaker} {source})"
    take = load_take(take_id, manifest=manifest, data_folder=data_folder)
    if role is None:
        on_grid = [
            item.role
            for name in (MEASUREMENT, TIMING)
            for item in take.inputs
            if item.role == name and "playback_starts_at" in item.timing
        ]
        if not on_grid:
            raise UnusableReference(
                f"{where} has no measurement or timing input on the playback clock, so "
                "woofer and port cannot share a timing reference (P-34)"
            )
        chosen = on_grid[0]
    else:
        chosen = role
    try:
        response = extract_sweep_response(
            take_id, role=chosen, manifest=manifest, data_folder=data_folder
        )
    except (SweepWindowError, NotOnPlaybackGrid, KeyError) as error:
        raise UnusableReference(f"{where}: {error}") from error
    if response.speakers != (speaker,):
        raise UnusableReference(
            f"{where}: its sweep played on {'+'.join(response.speakers)}, not the {speaker} "
            "speaker alone"
        )
    if not response.usable:
        raise UnusableReference(f"{where}: {'; '.join(response.problems)}")
    low, high = response.resolved_band_hz
    if high < ANALYSIS_TOP_HZ:
        raise UnusableReference(
            f"{where}: its sweep resolves only up to {high:.0f} Hz, below the analysed "
            f"band's top of {ANALYSIS_TOP_HZ:.0f} Hz"
        )
    return response, take.input(chosen).mic


def _smoothed_db(spectrum: np.ndarray, bins: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """The level of `spectrum` in dB on `grid`: the mean power of the bins in each
    cell, then a moving mean in dB over the smoothing width (narrower at the ends,
    so it stays centred)."""
    power = np.abs(spectrum) ** 2
    half = 2 ** (0.5 / CELLS_PER_OCTAVE)
    total = np.concatenate([[0.0], np.cumsum(power)])
    lo = np.searchsorted(bins, grid / half)
    hi = np.searchsorted(bins, grid * half)
    counts = hi - lo
    cell = np.where(
        counts > 0,
        (total[hi] - total[lo]) / np.maximum(counts, 1),
        np.interp(grid, bins, power),
    )
    level = 10 * np.log10(np.maximum(cell, 1e-300))
    width = round(SMOOTHING_OCTAVES * CELLS_PER_OCTAVE / 2)
    smoothed = np.empty_like(level)
    for index in range(len(level)):
        reach = min(width, index, len(level) - 1 - index)
        smoothed[index] = np.mean(level[index - reach : index + reach + 1])
    return smoothed


def _rises_to(grid: np.ndarray, shape_db: np.ndarray, level_db: float) -> float | None:
    """The lowest frequency at which the shape, rising from the bottom, reaches
    `level_db`, interpolated on a log frequency axis; None if it starts above it."""
    if shape_db[0] >= level_db:
        return None
    above = np.flatnonzero(shape_db >= level_db)
    if not len(above):
        return None
    i = int(above[0])
    a, b = shape_db[i - 1], shape_db[i]
    fraction = (level_db - a) / (b - a)
    return float(np.exp(np.log(grid[i - 1]) + fraction * np.log(grid[i] / grid[i - 1])))


def _fade_top(grid: np.ndarray, common_db: np.ndarray) -> float:
    above = np.flatnonzero(common_db >= -FLAT_TOLERANCE_DB)
    return float(grid[above[0]])


def _minimum_phase_filter(
    grid: np.ndarray, target_db: np.ndarray, rate: int
) -> tuple[np.ndarray, np.ndarray]:
    """The minimum-phase filter with the target's level, and its level on `grid`."""
    size = FILTER_FFT_SIZE
    bins = np.fft.rfftfreq(size, 1 / rate)
    octaves = np.log2(grid)
    bottom = octaves <= octaves[0] + 0.5
    slope = max(float(np.polyfit(octaves[bottom], target_db[bottom], 1)[0]), MIN_EXTENSION_SLOPE_DB)
    level = np.zeros(len(bins))
    inside = (bins >= grid[0]) & (bins <= grid[-1])
    level[inside] = np.interp(np.log2(bins[inside]), octaves, target_db)
    below = (bins > 0) & (bins < grid[0])
    level[below] = target_db[0] - slope * (octaves[0] - np.log2(bins[below]))
    level[0] = FLOOR_DB
    level = np.maximum(level, FLOOR_DB)

    cepstrum = np.fft.irfft(level * (np.log(10.0) / 20.0), size)
    fold = np.zeros(size)
    fold[0] = 1.0
    fold[1 : size // 2] = 2.0
    fold[size // 2] = 1.0
    taps = np.fft.irfft(np.exp(np.fft.rfft(cepstrum * fold)), size)
    remaining = np.cumsum((taps**2)[::-1])[::-1]
    keep = int(np.argmax(remaining < FILTER_TAIL * remaining[0])) or size
    taps = taps[:keep]
    response = np.fft.rfft(taps, size)
    achieved = np.interp(grid, bins, 20 * np.log10(np.maximum(np.abs(response), 1e-300)))
    return taps, achieved


def _hz(value: float | None) -> float | None:
    return None if value is None else round(value, 3)


def _read_only(array: np.ndarray) -> np.ndarray:
    array = np.array(array, dtype=np.float64)
    array.flags.writeable = False
    return array
