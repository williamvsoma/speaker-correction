"""The UMIK-1 alone scored against the same timing tolerance (P-11, P-34, D-19).

The agreed setup times the UMIK-1 from a condenser on the playback clock (D-19).
P-11 leaves open whether the UMIK-1 alone, with sweep markers, can stay within
the timing tolerance. `check_umik_only_timing` scores one long take captured by
the UMIK-1 alone (`measurement.umik_only_setup`) against that question.

The markers are the long take's fixed sweeps, played on one fixed path from the
speakers to the mic (`long_take`, `sweep_markers`). Before the take, they are
split in two: the fit sweeps, from which the USB clock is fitted, and the
held-out sweeps, which the fit never sees. By default (`default_fit`) every other
marker from the second is a fit sweep, so the start marker, the end marker and
markers between are held out. The clock is a straight line from each fit sweep's
known playback time (its frame in the drive) to its position in the UMIK-1's
samples: the slope is the clock's rate, given as its drift in parts per million,
and the intercept takes up both the unknown time the capture ran before playback
and the fixed travel time from speaker to mic.

The check is made band by band, with the bands and limits set before the take
(`timing_tolerances`). Each marker is timed in each band against one recorded
reference, the first fit sweep found: on a fixed path the two recordings differ
only by a delay, which is the slope of their cross-spectrum's phase over the band.
Each band has its own clock fit from the fit sweeps, and each held-out sweep's
residual is where it was found less where that fit predicts it, in samples at the
tolerances' rate. A held-out sweep within every band's tolerance passes.

The verdict:

- `FAIL`: a held-out sweep found is outside a band's tolerance;
- `INCOMPLETE`: otherwise, when a planned marker is missing, ambiguous or clipped
  (an incomplete capture), fewer than two fit sweeps are found, the start, the end
  or the markers between have no held-out sweep found, or a band holds none of
  the marker's sweep;
- `PASS`: otherwise.

A residual cannot tell a clock that changed rate from a path whose travel time
changed (the mic or a speaker moved, the air warmed): either moves a held-out
sweep from where the fit puts it. Every result says so (`CAVEAT`). Whether a
failure sends the rig to the two-mic setup or the XLR mic is the long alignment
check's to say (#143), not this one's. Nothing here opens a device.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from speaker_correction.audio_device import MEASUREMENT
from speaker_correction.long_take import MarkerPlan, take_marker_plan
from speaker_correction.sweep_markers import (
    FOUND,
    MarkerMatch,
    locate_in_recording,
)
from speaker_correction.sweep_stimulus import sweep_from_reference
from speaker_correction.takes import DATA_FOLDER, MANIFEST_PATH, load_take
from speaker_correction.timing_tolerances import TimingTolerances

PASS = "pass"
FAIL = "fail"
INCOMPLETE = "incomplete"

RESULT_NAME = "rig-umik-only"
"""The trial's name: its result is `results/rig-umik-only/result.json`."""

START, INTERIOR, END = "start", "interior", "end"
PARTS = (START, INTERIOR, END)

CAVEAT = (
    "A residual is a held-out sweep's distance from where the clock fit puts it. "
    "Clock error and changing acoustic travel time from speaker to mic (a moved "
    "mic or speaker, warmer air) can enter the same residual; this check cannot "
    "tell them apart."
)

LEAVES = (
    "This scores the UMIK-1 alone for P-11. Whether the rig uses the two-mic "
    "setup or the XLR mic is decided by the long alignment check (#143)."
)


@dataclass(frozen=True)
class ClockFit:
    """A straight line from playback frame to position in the mic's samples:
    `offset` is where playback frame 0 lies, `drift_ppm` how fast the mic's
    clock runs against the playback clock, and `rms_samples` how far the fit
    sweeps lie from the line."""

    drift_ppm: float
    offset: float
    rms_samples: float
    markers: tuple[str, ...]

    def predict(self, frame: float) -> float:
        return self.offset + frame * (1 + self.drift_ppm * 1e-6)


@dataclass(frozen=True)
class MarkerResidual:
    """One held-out sweep scored: its part of the take (start, interior, end),
    its playback frame, its status in the recording, and, when found, its
    residual in each band (samples at the tolerances' rate) and whether that is
    within the band's tolerance. Empty mappings when it was not found."""

    marker: str
    part: str
    frame: int
    status: str
    residual_samples: dict[str, float] = field(default_factory=dict)
    within: dict[str, bool] = field(default_factory=dict)


@dataclass(frozen=True)
class UmikOnlyTiming:
    """The UMIK-1-only timing check on one long take."""

    take_id: str
    mic: str
    verdict: str
    reasons: tuple[str, ...]
    fit: tuple[str, ...]
    held_out: tuple[str, ...]
    clock: ClockFit | None
    band_fits: dict[str, ClockFit]
    residuals: tuple[MarkerResidual, ...]
    coverage: dict[str, bool]
    flagged: tuple[MarkerMatch, ...]
    tolerances: TimingTolerances
    marker_reference: str
    caveat: str = CAVEAT

    def report(self) -> dict[str, Any]:
        """The trial's `result.json` object (`results/rig-umik-only/`): `name`,
        `metrics` (verdict, drift, worst residual by band) and the detail."""
        worst = {}
        for band in self.tolerances.bands:
            values = [
                abs(r.residual_samples[band.name])
                for r in self.residuals
                if band.name in r.residual_samples
            ]
            worst[band.name] = max(values) if values else None
        return {
            "name": RESULT_NAME,
            "metrics": {
                "verdict": self.verdict,
                "drift_ppm": None if self.clock is None else self.clock.drift_ppm,
                "worst_residual_samples": worst,
            },
            "take_id": self.take_id,
            "mic": self.mic,
            "marker_reference": self.marker_reference,
            "reasons": list(self.reasons),
            "fit": list(self.fit),
            "held_out": list(self.held_out),
            "clock": None if self.clock is None else _fit_row(self.clock),
            "band_fits": {name: _fit_row(fit) for name, fit in self.band_fits.items()},
            "bands": self.tolerances.rows(),
            "tolerance_sample_rate": self.tolerances.sample_rate,
            "residuals": {
                r.marker: {
                    "part": r.part,
                    "frame": r.frame,
                    "status": r.status,
                    "bands": {
                        name: {
                            "residual_samples": value,
                            "tolerance_samples": self.tolerances.band(name).tolerance_samples,
                            "within": r.within[name],
                        }
                        for name, value in r.residual_samples.items()
                    },
                }
                for r in self.residuals
            },
            "coverage": dict(self.coverage),
            "flagged": {m.marker: m.status for m in self.flagged},
            "caveat": self.caveat,
            "leaves": LEAVES,
        }


def _fit_row(fit: ClockFit) -> dict[str, Any]:
    return {
        "drift_ppm": fit.drift_ppm,
        "offset_samples": fit.offset,
        "rms_samples": fit.rms_samples,
        "markers": list(fit.markers),
    }


def default_fit(plan: MarkerPlan) -> tuple[str, ...]:
    """The fit sweeps fixed before the take: every other marker from the second,
    never the start or end marker, so those and the markers between the fit
    sweeps are held out."""
    return tuple(plan.ids[1:-1:2])


def check_umik_only_timing(
    take_id: str,
    tolerances: TimingTolerances,
    *,
    fit: Sequence[str] | None = None,
    role: str = MEASUREMENT,
    manifest: Path = MANIFEST_PATH,
    data_folder: Path = DATA_FOLDER,
    **locate: float,
) -> UmikOnlyTiming:
    """Score long take `take_id`'s UMIK-1 (its input with `role`, on its own
    clock) against `tolerances`: fit the clock from the `fit` sweeps (by default
    `default_fit`) and their playback frames, and check every other marker.
    `locate` passes on to `sweep_markers.locate_in_recording`.

    ValueError for a take without markers, an input on the playback clock or not
    one channel at the plan's rate, or a fit that is not at least two markers of
    the plan leaving the start, the end and a marker between held out."""
    take = load_take(take_id, manifest=manifest, data_folder=data_folder)
    plan = take_marker_plan(take)
    fit = default_fit(plan) if fit is None else tuple(fit)
    held_out = _check_fit(plan, fit)
    item = _input(take, role)
    if item.timing.get("playback_starts_at") is not None:
        raise ValueError(
            f"take {take_id!r}: the {role} input is on the playback clock, not its own"
        )
    if item.sample_rate != plan.sample_rate:
        raise ValueError(
            f"take {take_id!r}: the {role} input is at {item.sample_rate} Hz and the "
            f"markers at {plan.sample_rate} Hz"
        )
    samples = np.asarray(item.samples)
    if samples.ndim == 2 and samples.shape[1] == 1:
        samples = samples[:, 0]
    if samples.ndim != 1:
        raise ValueError(f"take {take_id!r}: the {role} input is not one channel")

    matches = locate_in_recording(samples, plan, playback_starts_at=None, **locate)
    by_id = {m.marker: m for m in matches}
    frames = dict(zip(plan.ids, plan.frames, strict=True))
    found = {m.marker: m.position for m in matches if m.status == FOUND}
    flagged = tuple(m for m in matches if m.status != FOUND)
    reasons = [f"{m.marker} is {m.status}" for m in flagged]

    fit_found = [marker for marker in fit if marker in found]
    clock = None
    band_fits: dict[str, ClockFit] = {}
    band_positions: dict[str, dict[str, float]] = {}
    unusable = []
    if len(fit_found) < 2:
        reasons.append(f"only {len(fit_found)} fit sweeps found; the clock needs two")
    else:
        clock = _fit_clock(fit_found, frames, found)
        sweep, options = sweep_from_reference(plan.reference)
        reference = fit_found[0]
        signal = samples.astype(np.float64)
        for band in tolerances.bands:
            low, high = max(band.low_hz, sweep.start_hz), min(band.high_hz, sweep.stop_hz)
            if not low < high:
                unusable.append(band.name)
                reasons.append(f"band {band.name} holds none of the marker's sweep")
                continue
            band_positions[band.name] = _band_positions(
                signal,
                found,
                reference,
                (low, high),
                plan,
                lead=round(options["lead_s"] * plan.sample_rate),
                tail=round(options["tail_s"] * plan.sample_rate),
            )
            band_fits[band.name] = _fit_clock(fit_found, frames, band_positions[band.name])

    scale = tolerances.sample_rate / plan.sample_rate
    residuals = []
    for marker in held_out:
        part = _part(plan, marker)
        values: dict[str, float] = {}
        within: dict[str, bool] = {}
        if marker in found and band_fits:
            for name, band_fit in band_fits.items():
                residual = (band_positions[name][marker] - band_fit.predict(frames[marker])) * scale
                values[name] = float(residual)
                within[name] = tolerances.within(residual)[name]
                if not within[name]:
                    reasons.append(
                        f"{marker} ({part}) is {residual:+.4f} samples off in band {name}, "
                        f"outside its {tolerances.band(name).tolerance_samples:.4f}"
                    )
        residuals.append(
            MarkerResidual(marker, part, frames[marker], by_id[marker].status, values, within)
        )

    coverage = {
        part: any(r.part == part and r.residual_samples for r in residuals) for part in PARTS
    }
    for part, covered in coverage.items():
        if not covered and clock is not None:
            reasons.append(f"no held-out sweep found and scored at the {part}")

    if any(not ok for r in residuals for ok in r.within.values()):
        verdict = FAIL
    elif reasons:
        verdict = INCOMPLETE
    else:
        verdict = PASS
    return UmikOnlyTiming(
        take_id=take_id,
        mic=item.mic,
        verdict=verdict,
        reasons=tuple(reasons),
        fit=fit,
        held_out=held_out,
        clock=clock,
        band_fits=band_fits,
        residuals=tuple(residuals),
        coverage=coverage,
        flagged=flagged,
        tolerances=tolerances,
        marker_reference=plan.reference,
    )


def _input(take, role: str):
    for item in take.inputs:
        if item.role == role:
            return item
    raise ValueError(f"take {take.take_id!r} has no {role} input")


def _check_fit(plan: MarkerPlan, fit: tuple[str, ...]) -> tuple[str, ...]:
    """The held-out markers, in plan order, once the fit is known to leave the
    start, the end and a marker between held out."""
    unknown = [marker for marker in fit if marker not in plan.ids]
    if unknown:
        raise ValueError(f"{', '.join(unknown)} is not a marker of the take's plan")
    if len(set(fit)) != len(fit) or len(fit) < 2:
        raise ValueError(f"the clock is fitted from at least two distinct sweeps, not {fit}")
    if plan.ids[0] in fit:
        raise ValueError(f"the start marker {plan.ids[0]} is held out, not a fit sweep")
    if plan.ids[-1] in fit:
        raise ValueError(f"the end marker {plan.ids[-1]} is held out, not a fit sweep")
    held_out = tuple(marker for marker in plan.ids if marker not in fit)
    if not any(marker in plan.ids[1:-1] for marker in held_out):
        raise ValueError("a marker between the start and the end is held out, not all fitted")
    return held_out


def _part(plan: MarkerPlan, marker: str) -> str:
    if marker == plan.ids[0]:
        return START
    if marker == plan.ids[-1]:
        return END
    return INTERIOR


def _fit_clock(
    markers: Sequence[str], frames: dict[str, int], positions: dict[str, float]
) -> ClockFit:
    x = np.array([frames[m] for m in markers], dtype=np.float64)
    y = np.array([positions[m] for m in markers], dtype=np.float64)
    slope, offset = np.polyfit(x, y, 1)
    rms = float(np.sqrt(np.mean((y - (offset + slope * x)) ** 2)))
    return ClockFit(float((slope - 1) * 1e6), float(offset), rms, tuple(markers))


def _band_positions(
    signal: np.ndarray,
    found: dict[str, float],
    reference: str,
    band: tuple[float, float],
    plan: MarkerPlan,
    *,
    lead: int,
    tail: int,
) -> dict[str, float]:
    """Each found marker's position timed within `band` (Hz): the delay between
    its recording and the reference marker's, from the slope of their
    cross-spectrum's phase over the band, added to its whole-sample start.
    On a fixed path the two differ by that delay alone."""
    length = lead + plan.sweep_frames + tail
    n = length
    rate = plan.sample_rate
    freqs = np.fft.rfftfreq(n, 1 / rate)
    in_band = (freqs >= band[0]) & (freqs <= band[1])
    omega = 2 * np.pi * freqs[in_band] / rate  # radians per sample

    def spectrum(position: float) -> tuple[int, np.ndarray]:
        start = int(round(position)) - lead
        segment = np.zeros(length)
        piece = signal[max(0, start) : start + length]
        segment[max(0, -start) : max(0, -start) + len(piece)] = piece
        return start, np.fft.rfft(segment)[in_band]

    _, ref = spectrum(found[reference])
    positions = {}
    for marker, position in found.items():
        start, this = spectrum(position)
        cross = this * np.conj(ref)
        weights = np.abs(cross)
        phase = np.angle(cross)
        delay = -float(np.sum(weights * omega * phase) / np.sum(weights * omega**2))
        positions[marker] = start + lead + delay
    return positions
