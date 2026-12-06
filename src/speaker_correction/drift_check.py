"""The P-17 check: each interior sweep marker of a long take predicted from its two
neighbours by time-stretch interpolation, and compared with its recording (P-10,
P-17, P-34).

A long take (`long_take`) plays the same fixed sweep, the marker, at its start, its
end and every ten minutes between. Its marker plan names the check's assignments:
each marker with a marker on either side is predicted from those two alone.
`predict_neighbour_sweeps` reads each marker's impulse response from the take
(`sweep_response.extract_marker_response`, on the playback grid) and makes each
assignment's prediction with `predict_sweep`, which is given the two neighbours and
the interior marker's time, never its response.

`predict_sweep` measures the room stretch from the earlier neighbour to the later
(`room_stretch.estimate_room_stretch`): `later(ref + F (t - ref) + s) = earlier(t)`.
The interior marker sits a `fraction` a of the way from one to the other in time
(the sweeps' first frames on the playback clock). Its stretch from the earlier one
is taken as `f = F ** a`, and the shift as `a s`, so stretch and shift grow at a
steady rate between the neighbours. Each neighbour is resampled onto the interior's
times, the earlier by `f` and the later back by `F / f`, and the two are averaged
weighted by nearness, `(1 - a)` and `a`. Averaging only after resampling keeps the
treble that averaging two shifted responses sample by sample would cancel
(measurement.md, Tracking drift).

The prediction is compared with the recorded interior response by frequency band:
each band's discrepancy is the energy of the difference relative to the energy of
the recorded response there, in dB. A band the marker's sweep does not resolve is
not scored. Each prediction reports the schedule's nominal spacing between the two
neighbours and the actual span between them on the playback clock: the end marker
follows the material's last frame, so the last assignment's span is shorter.

No pass or fail is decided here: `sweep_spacing.check_sweep_spacing` judges the
discrepancies against criteria set before measuring, and the five-minute rerun
follows a failed check (`long_take.marker_schedule`). Nothing here plays or
records.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from speaker_correction.room_stretch import MAX_STRETCH, RoomStretch, estimate_room_stretch
from speaker_correction.takes import DATA_FOLDER, MANIFEST_PATH

if TYPE_CHECKING:
    from speaker_correction.sweep_response import SweepResponse

DRIFT_BANDS_HZ: tuple[tuple[float, float], ...] = (
    (100.0, 500.0),
    (500.0, 2000.0),
    (2000.0, 8000.0),
    (8000.0, 16000.0),
)
"""The bands each prediction is scored in by default, (low, high) in Hz: two
octaves each from 125 Hz, the top one where a residual stretch shows first."""

_HALF_WIDTH = 32
"""The resampling kernel reaches this many frames either side of a point."""

_KAISER_BETA = 8.0
"""The resampling kernel's Kaiser window: about 80 dB of stopband."""


@dataclass(frozen=True, eq=False)
class SweepPrediction:
    """One marker predicted from its two neighbours and compared with its recording.

    `times_frames` are the earlier neighbour's, the marker's and the later
    neighbour's sweep starts on the playback clock; `fraction` is how far the marker
    lies from the earlier to the later. `nominal_spacing_s` is the neighbours'
    spacing on the take's schedule, `actual_span_s` the span between their sweeps.
    `stretch` is the room stretch between the neighbours and `factor` the stretch
    interpolated for the marker from the earlier one (None when no stretch could be
    estimated). `predicted` (None then too) and `recorded` are the marker's
    predicted and recorded impulse responses; `discrepancy_db` gives, for each band
    of `bands_hz`, the energy of their difference relative to the recorded one (None
    for a band not scored)."""

    marker: str
    neighbours: tuple[str, str]
    sample_rate: int
    times_frames: tuple[int, int, int]
    nominal_spacing_s: float
    actual_span_s: float
    fraction: float
    stretch: RoomStretch
    factor: float | None
    predicted: np.ndarray | None
    recorded: np.ndarray
    bands_hz: tuple[tuple[float, float], ...]
    discrepancy_db: tuple[float | None, ...]
    problems: tuple[str, ...]

    @property
    def times_s(self) -> tuple[float, float, float]:
        """The three sweeps' starts on the playback clock, in seconds."""
        a, b, c = self.times_frames
        return (a / self.sample_rate, b / self.sample_rate, c / self.sample_rate)

    @property
    def usable(self) -> bool:
        """Whether the marker was predicted and scored in every band, from markers
        with no problems."""
        return self.predicted is not None and not self.problems


@dataclass(frozen=True, eq=False)
class NeighbourPredictions:
    """Every P-17 assignment of long take `take_id`, in the plan's order. `schedule`
    names the take's marker schedule, a marker every `interval_s` seconds."""

    take_id: str
    role: str | None
    schedule: str
    interval_s: float
    bands_hz: tuple[tuple[float, float], ...]
    predictions: tuple[SweepPrediction, ...]


def predict_neighbour_sweeps(
    take_id: str,
    *,
    role: str,
    bands_hz: Sequence[tuple[float, float]] = DRIFT_BANDS_HZ,
    max_stretch: float = MAX_STRETCH,
    response_frames: int | None = None,
    manifest: Path = MANIFEST_PATH,
    data_folder: Path = DATA_FOLDER,
) -> NeighbourPredictions:
    """Predict every marker of long take `take_id` that has a marker on either side
    from those two (the plan's check assignments), and compare each with its
    recording in `bands_hz`.

    The markers' responses are read from input `role` (on the playback clock), each
    `response_frames` long (the marker's silence after its sweep by default).
    `max_stretch` is the largest stretch looked for between two neighbours. A take
    with no interior marker gives no prediction. ValueError for bands that are not
    (low, high) above 0 Hz, and for a take with no marker plan.
    """
    bands = _check_bands(bands_hz)
    # Imported here: sweep_response imports the audio device's module, which the
    # package root does not load.
    from speaker_correction.long_take import take_marker_plan
    from speaker_correction.sweep_response import extract_marker_response
    from speaker_correction.takes import load_take

    plan = take_marker_plan(load_take(take_id, manifest=manifest, data_folder=data_folder))
    responses: dict[str, SweepResponse] = {}

    def response(marker: str) -> SweepResponse:
        if marker not in responses:
            responses[marker] = extract_marker_response(
                take_id,
                marker,
                role=role,
                response_frames=response_frames,
                manifest=manifest,
                data_folder=data_folder,
            )
        return responses[marker]

    index = {marker: k for k, marker in enumerate(plan.ids)}
    predictions = []
    for check in plan.checks:
        before, after = check.fit
        steps = index[after] - index[before]
        earlier, recorded, later = response(before), response(check.marker), response(after)
        predictions.append(
            _compare(
                check.marker,
                earlier,
                recorded,
                later,
                nominal_spacing_s=steps * plan.schedule.interval_s,
                bands=bands,
                max_stretch=max_stretch,
            )
        )
    return NeighbourPredictions(
        take_id=take_id,
        role=role,
        schedule=plan.schedule.name,
        interval_s=float(plan.schedule.interval_s),
        bands_hz=bands,
        predictions=tuple(predictions),
    )


def predict_sweep(
    earlier: SweepResponse,
    later: SweepResponse,
    *,
    at_frame: int,
    max_stretch: float = MAX_STRETCH,
) -> tuple[np.ndarray | None, RoomStretch, float | None]:
    """The response a sweep starting at playback frame `at_frame` is predicted to
    give, from the `earlier` and `later` sweeps' responses alone.

    Returns the predicted response (as long as the shorter neighbour's), the room
    stretch from `earlier` to `later`, and the stretch interpolated from `earlier`
    to `at_frame`. The prediction and the interpolated stretch are None when the
    neighbours' stretch could not be estimated (`RoomStretch.problems` says why).
    ValueError when `at_frame` does not lie strictly between the neighbours' sweeps.
    """
    start, end = earlier.sweep_frames[0], later.sweep_frames[0]
    if not start < at_frame < end:
        raise ValueError(
            f"the predicted sweep starts at playback frame {at_frame}, not between its "
            f"neighbours' at {start} and {end}"
        )
    stretch = estimate_room_stretch(earlier, later, max_stretch=max_stretch)
    if stretch.factor is None or stretch.shift_frames is None:
        return None, stretch, None
    fraction = (at_frame - start) / (end - start)
    big, shift, ref = stretch.factor, stretch.shift_frames, stretch.reference_frame
    factor = big**fraction
    h1 = np.asarray(earlier.impulse_response, dtype=np.float64)
    h2 = np.asarray(later.impulse_response, dtype=np.float64)
    lags = np.arange(min(len(h1), len(h2)), dtype=np.float64)
    unshifted = lags - ref - fraction * shift
    from_earlier = _resample(h1, ref + unshifted / factor)
    from_later = _resample(h2, ref + (big / factor) * unshifted + shift)
    predicted = (1 - fraction) * from_earlier + fraction * from_later
    predicted.flags.writeable = False
    return predicted, stretch, factor


def _compare(
    marker: str,
    earlier: SweepResponse,
    recorded: SweepResponse,
    later: SweepResponse,
    *,
    nominal_spacing_s: float,
    bands: tuple[tuple[float, float], ...],
    max_stretch: float,
) -> SweepPrediction:
    """The prediction of `marker` from its neighbours, scored against `recorded`."""
    at = recorded.sweep_frames[0]
    start, end = earlier.sweep_frames[0], later.sweep_frames[0]
    rate = recorded.sample_rate
    # The recorded response is passed to nothing but the comparison below.
    predicted, stretch, factor = predict_sweep(earlier, later, at_frame=at, max_stretch=max_stretch)
    problems = [
        f"neighbours {earlier.marker} and {later.marker}: {problem}" for problem in stretch.problems
    ]
    problems += [f"{marker}: {problem}" for problem in recorded.problems]

    actual = np.asarray(recorded.impulse_response, dtype=np.float64)
    discrepancy: list[float | None] = [None] * len(bands)
    resolved_lo, resolved_hi = recorded.resolved_band_hz
    if predicted is not None:
        length = min(len(actual), len(predicted))
        frequencies = np.fft.rfftfreq(length, 1 / rate)
        heard = np.fft.rfft(actual[:length])
        missed = heard - np.fft.rfft(predicted[:length])
        for k, (low, high) in enumerate(bands):
            inside = (frequencies >= max(low, resolved_lo)) & (
                frequencies <= min(high, resolved_hi)
            )
            energy = float(np.sum(np.abs(heard[inside]) ** 2))
            if not inside.any() or energy <= 0:
                problems.append(
                    f"{marker}: the {low:g}-{high:g} Hz band is not scored: the marker "
                    f"resolves {resolved_lo:.0f} to {resolved_hi:.0f} Hz"
                )
                continue
            error = float(np.sum(np.abs(missed[inside]) ** 2))
            discrepancy[k] = 10 * math.log10(error / energy) if error > 0 else -math.inf

    return SweepPrediction(
        marker=marker,
        neighbours=(str(earlier.marker), str(later.marker)),
        sample_rate=rate,
        times_frames=(start, at, end),
        nominal_spacing_s=float(nominal_spacing_s),
        actual_span_s=(end - start) / rate,
        fraction=(at - start) / (end - start),
        stretch=stretch,
        factor=factor,
        predicted=predicted,
        recorded=recorded.impulse_response,
        bands_hz=bands,
        discrepancy_db=tuple(discrepancy),
        problems=tuple(problems),
    )


def _check_bands(bands_hz: Sequence[tuple[float, float]]) -> tuple[tuple[float, float], ...]:
    """The bands as (low, high) floats, once each is checked."""
    bands = tuple((float(low), float(high)) for low, high in bands_hz)
    if not bands:
        raise ValueError("give at least one band to score the predictions in")
    for low, high in bands:
        if not (math.isfinite(low) and math.isfinite(high) and 0 < low < high):
            raise ValueError(f"a band is (low, high) Hz with 0 < low < high, not {(low, high)}")
    return bands


def _resample(h: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """`h` read at fractional frame `positions`, band-limited (a Kaiser-windowed sinc
    reaching `_HALF_WIDTH` frames either side); frames outside `h` count as 0."""
    base = np.floor(positions).astype(np.int64)
    offsets = np.arange(-_HALF_WIDTH + 1, _HALF_WIDTH + 1)
    taps = base[:, None] + offsets[None, :]
    x = positions[:, None] - taps
    window = np.i0(_KAISER_BETA * np.sqrt(np.clip(1 - (x / _HALF_WIDTH) ** 2, 0, None)))
    weights = np.sinc(x) * window / np.i0(_KAISER_BETA)
    inside = (taps >= 0) & (taps < len(h))
    values = np.where(inside, h[np.clip(taps, 0, len(h) - 1)], 0.0)
    return np.sum(weights * values, axis=1)
