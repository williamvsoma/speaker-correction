"""A map from the UMIK-1's clock to the playback clock, fitted to the fixed sweep
markers of a long take (D-19, P-11, P-17, P-34).

The timing mic records on the playback clock and knows its capture origin: the
sample of its recording where playback began (`MicMarkers.playback_starts_at`).
The UMIK-1 records on its own clock, from a moment before playback that no take
records, and its clock runs at a slightly different rate, which can change
through a take. Each marker found on both mics is one event seen on both clocks.

The playback grid counts samples of the playback clock from the capture origin:
a sound that reaches the timing mic at its sample `p` lies at `p - origin`. The
UMIK-1 hears each marker later than the timing mic by the fixed relative path
delay, the difference between the two mics' acoustic paths (plus any difference
in their capture). The markers cannot tell that delay from the UMIK-1's unknown
start, so it comes from a separate reference under the same geometry and is
given here (`path_delay`, in samples on the playback clock). Marker `k` then
reached the UMIK-1 at

    playback position = timing position - origin + path_delay

and the map sends its UMIK-1 position there. A UMIK-1 sample mapped onto the
playback grid keeps its own acoustic delay from the speakers: it is not pulled
onto the timing mic's arrival or onto the drive frame.

Between consecutive fit markers the map is a straight line (the time stretch is
interpolated between sweeps, P-17): each interval has its own rate, the
UMIK-1's samples per playback sample less one, in parts per million. The path
delay is the same at both ends of an interval, so it never enters a rate. Before
the first and after the last fit marker the end intervals' lines go on.

A marker is used when the plan's fit names it, it is found cleanly on both mics,
and the caller has not held it out as an independent check. A held-out marker
can be moved anywhere without changing the map, so it can test the map later.
The fit markers' first and last playback positions are the fit span. An analysis
span, in drive frames, is bracketed when a used fit marker plays at or before its
start and one at or after its end; `ClockFit.bracketed` flags it when not.
"""

from collections.abc import Collection
from dataclasses import dataclass

import numpy as np

from speaker_correction.audio_device import MEASUREMENT, TIMING
from speaker_correction.sweep_markers import FOUND, TakeMarkers

HELD_OUT = "held out as a check"
NOT_IN_FIT = "not in the plan's fit"
NOT_FOUND_ON = "not found on the {role} mic ({status})"


@dataclass(frozen=True)
class ClockInterval:
    """The UMIK-1's rate between two consecutive fit markers. `rate_ppm` is how
    much faster than the playback clock it ran there, in parts per million."""

    first: str
    last: str
    playback_span: tuple[float, float]
    measurement_span: tuple[float, float]
    rate_ppm: float


@dataclass(frozen=True)
class ClockFit:
    """The map from the UMIK-1's samples to the playback grid of one long take.

    `measurement_positions` and `playback_positions` are where each of
    `fit_markers` lies on each clock, both strictly increasing; the map runs
    straight between them. `span` is the fit span on the playback grid.
    `analysis_frames` is the span of the drive the analysis uses, and `bracketed`
    whether the fit markers bracket it. `unused` gives each other marker of the
    plan with the reason it was left out of the fit."""

    take_id: str
    sample_rate: int
    capture_origin: int
    path_delay: float
    fit_markers: tuple[str, ...]
    fit_frames: tuple[int, ...]
    measurement_positions: tuple[float, ...]
    playback_positions: tuple[float, ...]
    intervals: tuple[ClockInterval, ...]
    analysis_frames: tuple[int, int]
    bracketed: bool
    unused: dict[str, str]

    @property
    def span(self) -> tuple[float, float]:
        """The playback positions of the first and last fit markers."""
        return self.playback_positions[0], self.playback_positions[-1]

    def to_playback(self, measurement: np.ndarray | float) -> np.ndarray:
        """Positions on the playback grid of the given UMIK-1 sample positions."""
        return _straight(measurement, self.measurement_positions, self.playback_positions)

    def to_measurement(self, playback: np.ndarray | float) -> np.ndarray:
        """The UMIK-1 sample positions of the given playback-grid positions: where
        to read the UMIK-1 to resample it onto the playback grid."""
        return _straight(playback, self.playback_positions, self.measurement_positions)


def fit_playback_clock(
    markers: TakeMarkers,
    *,
    path_delay: float,
    held_out: Collection[str] = (),
    analysis_frames: tuple[int, int] | None = None,
    measurement_role: str = MEASUREMENT,
    timing_role: str = TIMING,
) -> ClockFit:
    """Fit the map from the measurement mic's clock to the playback clock from the
    markers found on it and on the timing mic.

    `path_delay` is the measurement mic's acoustic path less the timing mic's, in
    samples on the playback clock, from a separate reference under the same
    geometry. `held_out` names markers kept out of the fit as independent checks.
    `analysis_frames` is the span of the drive, `(start, end)` frames, the map is
    to cover; by default from the plan's first marker to its last.

    ValueError when the measurement mic is on the playback clock or the timing mic
    has no capture origin, a held-out ID is not in the plan, fewer than two fit
    markers are usable, or their positions do not increase on both clocks."""
    plan = markers.plan
    measurement = markers.mic(measurement_role)
    timing = markers.mic(timing_role)
    if measurement.playback_starts_at is not None:
        raise ValueError(
            f"the {measurement_role} input is on the playback clock: it needs no clock map"
        )
    origin = timing.playback_starts_at
    if origin is None:
        raise ValueError(f"the {timing_role} input has no capture origin (playback_starts_at)")
    if not np.isfinite(path_delay):
        raise ValueError(f"the path delay is a number of samples, not {path_delay}")
    held = set(held_out)
    unknown = sorted(held - set(plan.ids))
    if unknown:
        raise ValueError(f"held-out markers not in the plan: {', '.join(unknown)}")
    if analysis_frames is None:
        analysis_frames = (plan.frames[0], plan.frames[-1])
    start, end = analysis_frames
    if not start <= end:
        raise ValueError(f"the analysis span {analysis_frames} ends before it starts")

    fit = set(plan.fit)
    used, frames, umik, playback, unused = [], [], [], [], {}
    for marker, frame, m_match, t_match in zip(
        plan.ids, plan.frames, measurement.matches, timing.matches, strict=True
    ):
        if not m_match.marker == t_match.marker == marker:
            raise ValueError(f"take {markers.take_id!r}: the mics' matches are not in plan order")
        if marker in held:
            unused[marker] = HELD_OUT
        elif marker not in fit:
            unused[marker] = NOT_IN_FIT
        elif m_match.position is None or m_match.status != FOUND:
            unused[marker] = NOT_FOUND_ON.format(role=measurement_role, status=m_match.status)
        elif t_match.position is None or t_match.status != FOUND:
            unused[marker] = NOT_FOUND_ON.format(role=timing_role, status=t_match.status)
        else:
            used.append(marker)
            frames.append(frame)
            umik.append(float(m_match.position))
            playback.append(float(t_match.position) - origin + path_delay)
    if len(used) < 2:
        raise ValueError(
            f"take {markers.take_id!r}: {len(used)} usable fit marker(s), the fit needs two"
        )
    for k in range(1, len(used)):
        if not (umik[k] > umik[k - 1] and playback[k] > playback[k - 1]):
            raise ValueError(
                f"take {markers.take_id!r}: markers {used[k - 1]} and {used[k]} do not "
                "follow each other on both clocks"
            )
    intervals = tuple(
        ClockInterval(
            first=used[k],
            last=used[k + 1],
            playback_span=(playback[k], playback[k + 1]),
            measurement_span=(umik[k], umik[k + 1]),
            rate_ppm=((umik[k + 1] - umik[k]) / (playback[k + 1] - playback[k]) - 1) * 1e6,
        )
        for k in range(len(used) - 1)
    )
    return ClockFit(
        take_id=markers.take_id,
        sample_rate=plan.sample_rate,
        capture_origin=origin,
        path_delay=float(path_delay),
        fit_markers=tuple(used),
        fit_frames=tuple(frames),
        measurement_positions=tuple(umik),
        playback_positions=tuple(playback),
        intervals=intervals,
        analysis_frames=(start, end),
        bracketed=frames[0] <= start and frames[-1] >= end,
        unused=unused,
    )


def _straight(x, xp, fp) -> np.ndarray:
    """Piecewise-linear through (xp, fp), the end segments carried on beyond."""
    x = np.asarray(x, dtype=float)
    xp, fp = np.asarray(xp), np.asarray(fp)
    y = np.interp(x, xp, fp)
    before, after = x < xp[0], x > xp[-1]
    y = np.where(before, fp[0] + (x - xp[0]) * (fp[1] - fp[0]) / (xp[1] - xp[0]), y)
    return np.where(after, fp[-1] + (x - xp[-1]) * (fp[-1] - fp[-2]) / (xp[-1] - xp[-2]), y)
