"""How much the room response stretched between two sweep snapshots (P-10, P-17, P-34).

When the speed of sound changes, every arrival of a room's impulse response comes a
little later or sooner, in proportion to its time of flight: the response stretches
or shrinks. P-17 interpolates that stretch between the sweeps of a long take.
`estimate_room_stretch` measures it between two snapshots: two impulse responses of
the same speakers on the same playback grid (`sweep_response.extract_sweep_response`,
lag 0 the moment a drive frame went out).

The `factor` maps the earlier snapshot's times onto the later's about a reference
time (`reference_frame`, lag 0 by default):

    later(reference + factor * (t - reference) + shift) = earlier(t)

A factor above 1 is a stretch (sound slower, the room colder), below 1 a shrink.
`shift_frames` is what moved without stretching, at the reference time: a residual
alignment error, or a latency the stretch does not scale.

The estimate is read from local delays. The earlier response is cut into overlapping
Hann windows of `WINDOW_FRAMES`; each window that holds enough of the response
(within `DYNAMIC_RANGE_DB` of the strongest) is cross-correlated with the later
response, to a fraction of a frame, within the delays `max_stretch` allows. A window
whose content the later response does not hold again (normalized correlation below
`MIN_CORRELATION`) is left out, and so is one whose best delay lies on the edge of
the allowed delays, since its true delay is outside them. The delays are then fitted
by a straight line in the windows' times: its slope is `factor - 1`, its value at the
reference time `shift_frames`.

Normalizing removes gain, so a window over a weak reflection can match a stronger
arrival within reach. The fit is therefore robust: while the window farthest from the
line misses it by more than `OUTLIER_FRAMES`, that window is dropped and the line
refitted. Dropped windows do not count towards `MIN_WINDOWS`.

A single arrival has a delay but no stretch. When fewer than `MIN_WINDOWS` windows
agree, or they span less than `MIN_SPAN_S`, the response lacks the timing information
to tell a stretch: `factor` is None, `estimated` is False and `problems` says why.
When the windows left still miss the line by more than `MAX_RESIDUAL_FRAMES` RMS,
their delays do not agree on one stretch, and `factor` is None too.
Problems of the snapshots themselves (missing or clipped frames) are listed too.
Nothing here plays or records.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from speaker_correction.takes import DATA_FOLDER, MANIFEST_PATH

if TYPE_CHECKING:
    from speaker_correction.sweep_response import SweepResponse

WINDOW_FRAMES = 256
"""Each local delay is read over this many frames (5.3 ms at 48 kHz), the windows
overlapping by half."""

DYNAMIC_RANGE_DB = 40.0
"""A window is read only if its energy is within this of the strongest window's."""

MIN_CORRELATION = 0.8
"""A window is used only if the later response holds its content again, to this
normalized correlation."""

MIN_WINDOWS = 4
"""The fewest windows that make a stretch estimate."""

OUTLIER_FRAMES = 0.5
"""A window whose delay misses the fitted line by more than this many frames is
dropped from the fit."""

MAX_RESIDUAL_FRAMES = 0.25
"""The largest RMS error of the fit, in frames, at which the windows' delays still
agree on one stretch."""

MIN_SPAN_S = 0.01
"""The shortest time the used windows must span to make a stretch estimate."""

MAX_STRETCH = 0.005
"""The largest stretch looked for by default: 0.5%, nearly 3 degrees Celsius."""

FACTOR_TOLERANCE = 1e-5
"""How close the factor comes to a known stretch of a generated room whose
reflections reach 0.3 s, recorded through a 100 Hz to 16 kHz sweep: 10 parts per
million, about 0.006 degrees Celsius. On those rooms it came within 2.2e-6."""

_UPSAMPLE = 16
"""The cross-correlation is read on a grid this much finer than a frame."""


@dataclass(frozen=True, eq=False)
class RoomStretch:
    """The stretch of the room response from the earlier snapshot to the later.

    `factor` (None when it could not be estimated) maps earlier times onto later ones
    about `reference_frame`; `shift_frames` is the delay left at that time.
    `span_frames` is the comparison span used, in lags on the playback clock, from the
    first used window's start to the last one's end. `window_times` and
    `window_delays` are each used window's time (its energy centroid in the earlier
    response) and its delay in the later, in frames; `residual_frames` is the fit's
    RMS error and `factor_error` the standard error of the factor."""

    earlier_take_id: str
    later_take_id: str
    sample_rate: int
    factor: float | None
    reference_frame: int
    shift_frames: float | None
    span_frames: tuple[int, int] | None
    window_times: np.ndarray
    window_delays: np.ndarray
    residual_frames: float | None
    factor_error: float | None
    problems: tuple[str, ...]

    @property
    def estimated(self) -> bool:
        """Whether the responses held enough timing information for a factor."""
        return self.factor is not None

    @property
    def usable(self) -> bool:
        """Whether a factor was estimated from snapshots with no problems."""
        return self.estimated and not self.problems

    @property
    def windows(self) -> int:
        """How many windows the factor was fitted on."""
        return len(self.window_times)

    @property
    def reference_time_s(self) -> float:
        """The reference time after playback, in seconds."""
        return self.reference_frame / self.sample_rate

    @property
    def span_s(self) -> tuple[float, float] | None:
        """The comparison span after playback, in seconds."""
        if self.span_frames is None:
            return None
        return (self.span_frames[0] / self.sample_rate, self.span_frames[1] / self.sample_rate)


def estimate_room_stretch(
    earlier: str | SweepResponse,
    later: str | SweepResponse,
    *,
    reference_frame: int = 0,
    span_frames: tuple[int, int] | None = None,
    max_stretch: float = MAX_STRETCH,
    role: str | None = None,
    response_frames: int | None = None,
    manifest: Path = MANIFEST_PATH,
    data_folder: Path = DATA_FOLDER,
) -> RoomStretch:
    """The stretch of the room response from snapshot `earlier` to snapshot `later`.

    Each snapshot is a `SweepResponse` or a sweep take's ID; an ID is read with
    `extract_sweep_response` from input `role` (on the playback clock), with
    `response_frames`, `manifest` and `data_folder`. Both must be on the playback
    grid at one sample rate, of the same speakers.

    `reference_frame` is the lag the stretch is taken about (0, the moment a drive
    frame went out, by default). `span_frames` limits the comparison to those lags
    (both responses' common length by default). `max_stretch` is the largest stretch
    or shrink looked for. ValueError for settings or snapshots it cannot compare.
    """
    if isinstance(reference_frame, bool) or int(reference_frame) != reference_frame:
        raise ValueError(f"reference_frame is a whole frame, not {reference_frame}")
    reference_frame = int(reference_frame)
    if reference_frame < 0:
        raise ValueError(f"reference_frame is a lag at or after playback, not {reference_frame}")
    if not (math.isfinite(max_stretch) and 0 < max_stretch < 0.5):
        raise ValueError(f"max_stretch is above 0 and below 0.5, not {max_stretch}")

    first = _snapshot(earlier, role, response_frames, manifest, data_folder)
    second = _snapshot(later, role, response_frames, manifest, data_folder)
    _check_same_grid(first, second)
    rate = first.sample_rate
    h1 = np.asarray(first.impulse_response, dtype=np.float64)
    h2 = np.asarray(second.impulse_response, dtype=np.float64)
    common = min(len(h1), len(h2))
    if span_frames is None:
        span_frames = (0, common)
    lo, hi = (int(value) for value in span_frames)
    if (lo, hi) != tuple(span_frames) or not 0 <= lo < hi <= common:
        raise ValueError(
            f"span_frames is (start, end) lags within the responses' {common} frames, "
            f"not {span_frames}"
        )

    reach = math.ceil(max_stretch * max(abs(hi - reference_frame), abs(lo - reference_frame)))
    starts, times, delays = _local_delays(h1, h2, lo, hi, reach + 4)

    problems = [
        f"{name} snapshot {snap.take_id!r}: {problem}"
        for name, snap in (("earlier", first), ("later", second))
        for problem in snap.problems
    ]
    factor = shift = residual = error = None
    span = None
    starts, times, delays = _drop_outliers(starts, times, delays, reference_frame)
    span_s = (times.max() - times.min()) / rate if len(times) else 0.0
    if len(times) < MIN_WINDOWS or span_s < MIN_SPAN_S:
        problems.insert(
            0,
            f"too little timing information to estimate a stretch: {len(times)} windows "
            f"agree over {span_s * 1000:.1f} ms of the response; it takes {MIN_WINDOWS} "
            f"over {MIN_SPAN_S * 1000:g} ms",
        )
    else:
        design, fitted, (fit_shift, slope) = _fit_line(times, delays, reference_frame)
        residual = float(np.sqrt(np.mean((delays - fitted) ** 2)))
        span = (int(starts.min()), int(min(hi, starts.max() + WINDOW_FRAMES)))
        if residual > MAX_RESIDUAL_FRAMES:
            problems.insert(
                0,
                "the windows' delays do not agree on one stretch: they miss the fitted "
                f"line by {residual:.2f} frames RMS, above {MAX_RESIDUAL_FRAMES:g}",
            )
        else:
            dof = max(len(times) - 2, 1)
            sigma2 = float(np.sum((delays - fitted) ** 2)) / dof
            covariance = sigma2 * np.linalg.inv(design.T @ design)
            factor = float(1.0 + slope)
            shift = float(fit_shift)
            error = float(np.sqrt(covariance[1, 1]))

    times.flags.writeable = False
    delays.flags.writeable = False
    return RoomStretch(
        earlier_take_id=first.take_id,
        later_take_id=second.take_id,
        sample_rate=rate,
        factor=factor,
        reference_frame=reference_frame,
        shift_frames=shift,
        span_frames=span,
        window_times=times,
        window_delays=delays,
        residual_frames=residual,
        factor_error=error,
        problems=tuple(problems),
    )


def _snapshot(
    snapshot: str | SweepResponse,
    role: str | None,
    response_frames: int | None,
    manifest: Path,
    data_folder: Path,
) -> SweepResponse:
    """The snapshot's response, read from its take when given by ID."""
    if not isinstance(snapshot, str):
        return snapshot
    if role is None:
        raise ValueError(
            f"take {snapshot!r} is read from one of its inputs: give the role of one on "
            "the playback clock"
        )
    # Imported here: sweep_response imports the audio device's module, which the
    # package root does not load.
    from speaker_correction.sweep_response import extract_sweep_response

    return extract_sweep_response(
        snapshot,
        role=role,
        response_frames=response_frames,
        manifest=manifest,
        data_folder=data_folder,
    )


def _check_same_grid(first: SweepResponse, second: SweepResponse) -> None:
    """Refuse snapshots that do not share a timing reference, rate and speakers."""
    names = f"snapshots {first.take_id!r} and {second.take_id!r}"
    if first.timing_reference != second.timing_reference:
        raise ValueError(
            f"{names} are timed from {first.timing_reference!r} and "
            f"{second.timing_reference!r}, not one playback grid"
        )
    if first.sample_rate != second.sample_rate:
        raise ValueError(
            f"{names} are at {first.sample_rate} and {second.sample_rate} Hz, not one grid"
        )
    if tuple(first.speakers) != tuple(second.speakers):
        raise ValueError(
            f"{names} are of speakers {first.speakers} and {second.speakers}: a stretch "
            "compares one path"
        )


def _fit_line(
    times: np.ndarray, delays: np.ndarray, reference_frame: int
) -> tuple[np.ndarray, np.ndarray, tuple[float, float]]:
    """The least-squares line of the delays in the windows' times: the design matrix,
    the fitted delays, and the line's (value at the reference time, slope)."""
    design = np.column_stack([np.ones(len(times)), times - reference_frame])
    (shift, slope), *_ = np.linalg.lstsq(design, delays, rcond=None)
    return design, design @ np.array([shift, slope]), (float(shift), float(slope))


def _drop_outliers(
    starts: np.ndarray, times: np.ndarray, delays: np.ndarray, reference_frame: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The windows left once those off the line are dropped, the farthest first and the
    line refitted each time, until every one left lies within `OUTLIER_FRAMES` of it."""
    keep = np.ones(len(times), dtype=bool)
    while keep.sum() > 2:
        _, fitted, _ = _fit_line(times[keep], delays[keep], reference_frame)
        misses = np.abs(delays[keep] - fitted)
        worst = int(np.argmax(misses))
        if misses[worst] <= OUTLIER_FRAMES:
            break
        keep[np.flatnonzero(keep)[worst]] = False
    return starts[keep], times[keep], delays[keep]


def _local_delays(
    h1: np.ndarray, h2: np.ndarray, lo: int, hi: int, reach: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each usable window's first lag, its time in `h1` (its energy centroid) and the delay, in
    frames, at which `h2` holds the same content again."""
    hop = WINDOW_FRAMES // 2
    taper = np.hanning(WINDOW_FRAMES + 2)[1:-1]
    starts = list(range(lo, hi - WINDOW_FRAMES + 1, hop)) or [lo]
    pieces = []
    for start in starts:
        piece = h1[start : start + WINDOW_FRAMES]
        pieces.append(piece * taper[: len(piece)])
    energies = np.array([float(np.sum(piece**2)) for piece in pieces])
    strongest = energies.max(initial=0.0)
    if strongest <= 0:
        return np.zeros(0, dtype=int), np.zeros(0), np.zeros(0)
    floor = strongest * 10 ** (-DYNAMIC_RANGE_DB / 10)

    padded = np.concatenate([np.zeros(reach), h2[:hi], np.zeros(reach + WINDOW_FRAMES)])
    size = 1 << (WINDOW_FRAMES + 2 * reach + WINDOW_FRAMES).bit_length()
    used, times, delays = [], [], []
    for start, piece, energy in zip(starts, pieces, energies, strict=True):
        if energy < floor:
            continue
        # h2[start - reach :] against the window, delays -reach to +reach.
        other = padded[start : start + len(piece) + 2 * reach]
        spectrum = np.conj(np.fft.rfft(piece, size)) * np.fft.rfft(other, size)
        fine = np.fft.irfft(spectrum, size * _UPSAMPLE) * _UPSAMPLE
        allowed = fine[: 2 * reach * _UPSAMPLE + 1]
        peak = int(np.argmax(allowed))
        if not 0 < peak < len(allowed) - 1:
            # On the edge of the allowed delays: the true delay is outside them.
            continue
        a, b, c = allowed[peak - 1 : peak + 2]
        bend = a - 2 * b + c
        offset = 0.5 * (a - c) / bend if bend < 0 else 0.0
        delay = (peak + offset) / _UPSAMPLE - reach
        whole = int(round(delay))
        # Normalized so that the same content, however shifted, correlates to 1:
        # sum(w h1 h2) <= sqrt(sum(w h1^2) sum(w h2^2)).
        match = padded[start + reach + whole : start + reach + whole + len(piece)]
        w = taper[: len(piece)]
        own = h1[start : start + len(piece)]
        scale = math.sqrt(float(np.sum(w * own**2)) * float(np.sum(w * match**2)))
        if scale <= 0 or allowed[peak] / scale < MIN_CORRELATION:
            continue
        weight = piece**2
        times.append(start + float(np.sum(np.arange(len(piece)) * weight) / np.sum(weight)))
        used.append(start)
        delays.append(delay)
    return np.array(used, dtype=int), np.array(times), np.array(delays)
