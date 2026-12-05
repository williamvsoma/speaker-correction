"""Fixed sweep markers located to a fraction of a sample in each mic stream of a
long take (D-19, D-23, P-11, P-34).

A long take plays the same fixed sweep, the marker, at its start, its end and at
its schedule's interval between (`long_take`). The clock estimate needs a time for
each of those events in both mics' recordings: the timing mic, on the playback
clock, and the UMIK-1, on its own. `locate_sweep_markers` loads a take's mic
streams by its ID and, for each marker of its plan, searches the window the plan
schedules it in for the marker's sweep.

Within a window the recording is cross-correlated with the sweep. The
cross-correlation of a recorded sweep with the played one is the impulse response
from the speakers to the mic, so its strongest peak is the marker's strongest
arrival on that fixed path. The peak is located between samples by evaluating the
cross-correlation band-limited, from its spectrum, at fractional lags around the
strongest sample. A position is the index into the mic's samples at which the
marker's sweep starts, as that arrival, so on one mic every marker is timed on the
same path.

Where a window is depends on the mic's clock:

- an input on the playback clock knows at which of its samples playback began
  (`playback_starts_at` in its timing), so marker `k` is scheduled there plus
  the plan's `frames[k]`;
- an input on its own clock (the UMIK-1) does not: its capture opens before
  playback starts, and its timing does not record how long before. Marker `k` is
  scheduled at the plan's `frames[k]`, as if playback began at its first sample.

The window runs `search_s` before and after the scheduled position, widened by
`max_drift_ppm` of the frames from the last marker found. While an input on its
own clock has no marker found yet, the window also runs `start_allowance_s`
further on, for the unknown time its capture ran before playback began, so the
first marker's window runs from the recording's first sample. That end is kept
a whole sweep before the next marker's earliest start, so no lag searched overlaps
the next sweep, and a first marker that was not heard is missing rather than the
next one found under its ID. Each marker found moves
the schedule of those after it onto the mic's own clock: the next window is
placed from it, so drift does not accumulate past a window.

Each match keeps its marker's ID and its roles in the plan: whether the
time-stretch fit uses it, and, for a marker with two neighbours, the P-17 check
that predicts it from them alone. Its status is one of:

- `FOUND`: one clear peak, and the samples around it do not reach full scale;
- `MISSING`: no peak stands `min_peak_ratio` above the window's median (the
  sweep was not heard, the window is digital silence, so its median is zero, or
  it lies outside the recording); no position;
- `AMBIGUOUS`: a second peak, more than `distinct_s` from the strongest, reaches
  `ambiguity` of it, so either could be the marker's arrival;
- `CLIPPED`: a sample of the recorded sweep reaches the input's full scale, so
  its shape, and its position, are not to be trusted.

An ambiguous or clipped match keeps the position of its strongest peak, for a
person to look at; only `FOUND` positions are offered for the clock estimate
(`MicMarkers.positions`). Nothing here opens a device.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.fft
import scipy.optimize

from speaker_correction.log_sweep import log_sweep_waveform
from speaker_correction.long_take import MarkerCheck, MarkerPlan, take_marker_plan
from speaker_correction.sweep_stimulus import sweep_from_reference
from speaker_correction.takes import DATA_FOLDER, MANIFEST_PATH, load_take

FOUND = "found"
MISSING = "missing"
AMBIGUOUS = "ambiguous"
CLIPPED = "clipped"
STATUSES = (FOUND, MISSING, AMBIGUOUS, CLIPPED)

SEARCH_S = 0.5
"""How far before and after its scheduled position a marker is searched for."""

START_ALLOWANCE_S = 5.0
"""How long an input on its own clock may have recorded before playback began.
Until one of its markers is found, each is searched for this much further on.
Its capture opens before playback starts (`audio_device.play_and_capture`), and
its timing does not record the gap."""

MAX_DRIFT_PPM = 200.0
"""The most the mics' clocks are allowed to differ from the playback clock, in
parts per million; ten times the typical 20 ppm (measurement.md, P-11)."""

MIN_PEAK_RATIO = 30.0
"""How many times the window's median the cross-correlation's peak must be for
the marker to be heard. Noise alone peaks about 6 times its median."""

AMBIGUITY = 0.8
"""A second peak this large, relative to the strongest, makes a match ambiguous."""

DISTINCT_S = 0.001
"""Peaks less than this apart are one arrival."""

_FULL_SCALE = {np.dtype(np.int16): 2**15, np.dtype(np.int32): 2**23}
"""Full scale of the native samples the take manifest holds (16 or 24 bits)."""


@dataclass(frozen=True)
class MarkerMatch:
    """Where one marker's sweep was found in one mic stream.

    `position` is the fractional index into the mic's samples at which the sweep
    starts, as its strongest arrival; None when `status` is `MISSING`.
    `scheduled` is where the window was centred and `window` the first and last
    sample index searched. `peak_ratio` is the peak over the window's median and
    `runner_up` the strongest distinct other peak relative to it. `fit` says
    whether the time-stretch fit uses the marker; `check` is the P-17 check that
    predicts it from its two neighbours, None for the start and end markers."""

    marker: str
    status: str
    position: float | None
    scheduled: float
    window: tuple[int, int]
    peak_ratio: float
    runner_up: float
    fit: bool
    check: MarkerCheck | None


@dataclass(frozen=True)
class MicMarkers:
    """Every marker of a take's plan, located in one mic's recording.

    `playback_starts_at` is the input's capture origin: the index of playback's
    first frame in its samples, for an input on the playback clock; None for one
    on its own clock (the UMIK-1)."""

    role: str
    mic: str
    sample_rate: int
    matches: tuple[MarkerMatch, ...]
    playback_starts_at: int | None = None

    def positions(self) -> dict[str, float]:
        """The position of each marker found cleanly, by ID: what the clock
        estimate may use."""
        return {m.marker: m.position for m in self.matches if m.status == FOUND}

    def flagged(self) -> tuple[MarkerMatch, ...]:
        """The markers missing, ambiguous or clipped, in plan order."""
        return tuple(m for m in self.matches if m.status != FOUND)


@dataclass(frozen=True)
class TakeMarkers:
    """A take's markers located in each of its mic streams, in the take's order."""

    take_id: str
    plan: MarkerPlan
    mics: tuple[MicMarkers, ...]

    def mic(self, role: str) -> MicMarkers:
        """The markers located in the input with this role."""
        for item in self.mics:
            if item.role == role:
                return item
        raise KeyError(f"take {self.take_id!r} has no input with role {role!r}")


def locate_sweep_markers(
    take_id: str,
    *,
    manifest: Path = MANIFEST_PATH,
    data_folder: Path = DATA_FOLDER,
    search_s: float = SEARCH_S,
    start_allowance_s: float = START_ALLOWANCE_S,
    max_drift_ppm: float = MAX_DRIFT_PPM,
    min_peak_ratio: float = MIN_PEAK_RATIO,
    ambiguity: float = AMBIGUITY,
    distinct_s: float = DISTINCT_S,
) -> TakeMarkers:
    """Load take `take_id` from the manifest and the data folder, and locate every
    marker of its plan (`long_take.take_marker_plan`) in each of its mic streams.

    ValueError for a take without markers, or with an input that is not one
    channel at the plan's sample rate."""
    take = load_take(take_id, manifest=manifest, data_folder=data_folder)
    plan = take_marker_plan(take)
    mics = []
    for item in take.inputs:
        if item.sample_rate != plan.sample_rate:
            raise ValueError(
                f"take {take_id!r}: the {item.role} input is at {item.sample_rate} Hz and "
                f"the markers at {plan.sample_rate} Hz"
            )
        samples = np.asarray(item.samples)
        if samples.ndim == 2 and samples.shape[1] != 1:
            raise ValueError(
                f"take {take_id!r}: the {item.role} input has {samples.shape[1]} channels, "
                "not one"
            )
        start = _playback_start(item.timing)
        matches = locate_in_recording(
            samples.reshape(-1),
            plan,
            playback_starts_at=start,
            search_s=search_s,
            start_allowance_s=start_allowance_s,
            max_drift_ppm=max_drift_ppm,
            min_peak_ratio=min_peak_ratio,
            ambiguity=ambiguity,
            distinct_s=distinct_s,
        )
        mics.append(MicMarkers(item.role, item.mic, item.sample_rate, matches, start))
    return TakeMarkers(take_id=take_id, plan=plan, mics=tuple(mics))


def locate_in_recording(
    samples: np.ndarray,
    plan: MarkerPlan,
    *,
    playback_starts_at: int | None = None,
    full_scale: float | None = None,
    search_s: float = SEARCH_S,
    start_allowance_s: float = START_ALLOWANCE_S,
    max_drift_ppm: float = MAX_DRIFT_PPM,
    min_peak_ratio: float = MIN_PEAK_RATIO,
    ambiguity: float = AMBIGUITY,
    distinct_s: float = DISTINCT_S,
) -> tuple[MarkerMatch, ...]:
    """Every marker of `plan` located in one mic's `samples` (one channel, at the
    plan's rate), in plan order.

    `playback_starts_at` is the index of playback's first frame in `samples`, for
    an input on the playback clock; None for one on its own clock, whose windows run
`start_allowance_s` further on until a marker is found. `full_scale`
    is the magnitude a sample clips at; by default 2**15 for int16 samples and
    2**23 for int32 (24-bit), and none for floats."""
    samples = np.asarray(samples)
    if samples.ndim != 1:
        raise ValueError(f"a mic stream is one channel, not shape {samples.shape}")
    if full_scale is None:
        full_scale = _FULL_SCALE.get(samples.dtype)
    if not (
        search_s >= 0
        and start_allowance_s >= 0
        and max_drift_ppm >= 0
        and min_peak_ratio > 0
        and 0 < ambiguity
    ):
        raise ValueError(
            "the search, start allowance, drift, peak ratio and ambiguity must be positive"
        )
    rate = plan.sample_rate
    sweep, _ = sweep_from_reference(plan.reference)
    template = log_sweep_waveform(sweep, rate)
    signal = samples.astype(np.float64)
    checks = {check.marker: check for check in plan.checks}
    fit = set(plan.fit)

    anchor = float(playback_starts_at or 0)  # where drive frame 0 lies in `samples`
    anchor_frame = 0
    unanchored = playback_starts_at is None  # own clock, and no marker found yet
    matches = []
    for k, (marker, frame) in enumerate(zip(plan.ids, plan.frames, strict=True)):
        scheduled = anchor + frame
        half = search_s * rate + max_drift_ppm * 1e-6 * abs(frame - anchor_frame)
        after = half
        if unanchored:
            # Capture began an unknown time before playback: search on over the
            # allowance, but stop where the sweep at the window's last lag would
            # still end before the next marker's earliest start, so no lag in the
            # window overlaps the next marker's sweep and takes it for this one.
            after += start_allowance_s * rate
            if k + 1 < len(plan.frames):
                upcoming = plan.frames[k + 1] * (1 - max_drift_ppm * 1e-6) - 1
                after = min(after, upcoming - len(template) - scheduled)
        status, position, window, ratio, runner_up = _locate(
            signal,
            template,
            scheduled,
            half,
            after,
            full_scale,
            min_peak_ratio=min_peak_ratio,
            ambiguity=ambiguity,
            distinct=max(1, round(distinct_s * rate)),
        )
        if status == FOUND:
            anchor, anchor_frame = position - frame, frame
            unanchored = False
        matches.append(
            MarkerMatch(
                marker=marker,
                status=status,
                position=position,
                scheduled=scheduled,
                window=window,
                peak_ratio=ratio,
                runner_up=runner_up,
                fit=marker in fit,
                check=checks.get(marker),
            )
        )
    return tuple(matches)


def _playback_start(timing: Mapping) -> int | None:
    value = timing.get("playback_starts_at")
    return None if value is None else int(value)


def _locate(
    signal: np.ndarray,
    template: np.ndarray,
    scheduled: float,
    before: float,
    after: float,
    full_scale: float | None,
    *,
    min_peak_ratio: float,
    ambiguity: float,
    distinct: int,
) -> tuple[str, float | None, tuple[int, int], float, float]:
    """(status, position, window, peak ratio, runner-up) for one marker."""
    length = len(template)
    first = max(0, int(np.floor(scheduled - before)))
    last = min(len(signal) - length, int(np.ceil(scheduled + after)))
    window = (first, last)
    if last - first < 2:
        return MISSING, None, window, 0.0, 0.0

    segment = signal[first : last + length]
    n = scipy.fft.next_fast_len(len(segment), real=True)
    spectrum = scipy.fft.rfft(segment, n) * np.conj(scipy.fft.rfft(template, n))
    correlation = scipy.fft.irfft(spectrum, n)[: last - first + 1]
    magnitude = np.abs(correlation)
    peak = int(np.argmax(magnitude))
    median = float(np.median(magnitude))
    if not median > 0:
        # Digital silence over most of the window: nothing was heard there, and
        # the peak, zero or not, has no floor to stand above.
        return MISSING, None, window, 0.0, 0.0
    ratio = float(magnitude[peak] / median)
    if not ratio >= min_peak_ratio:
        return MISSING, None, window, ratio, 0.0

    others = magnitude.copy()
    others[max(0, peak - distinct) : peak + distinct + 1] = 0
    runner_up = float(others.max() / magnitude[peak])

    sign = np.sign(correlation[peak])
    weights = np.full(len(spectrum), 2.0)
    weights[0] = 1.0
    if n % 2 == 0:
        weights[-1] = 1.0
    bins = np.arange(len(spectrum))

    def negative(lag: float) -> float:
        turns = np.exp(2j * np.pi * bins * lag / n)
        return -sign * float(np.sum(weights * (spectrum * turns).real)) / n

    found = scipy.optimize.minimize_scalar(
        negative, bounds=(peak - 1.0, peak + 1.0), method="bounded", options={"xatol": 1e-5}
    )
    position = first + float(found.x)

    if runner_up >= ambiguity:
        return AMBIGUOUS, position, window, ratio, runner_up
    if full_scale is not None:
        start = max(0, int(np.floor(position)))
        stretch = signal[start : start + length + 1]
        if stretch.size and (stretch.max() >= full_scale - 1 or stretch.min() <= -full_scale):
            return CLIPPED, position, window, ratio, runner_up
    return FOUND, position, window, ratio, runner_up
