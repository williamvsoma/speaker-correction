"""The repeatability floor: matched repeats subtracted sample by sample, by
frequency band and drive level (measurement.md, P-34, Q-15, A-03, A-10).

`measure_repeat_difference(reference, repeat)` takes two calibrated recordings
in the representation `calibrate_umik_take` returns (`CalibratedUmikTake`):
samples on the playback grid, their units and the pascals of full scale, the
usable span and the band the correction is supported in. It never reads a
calibration file itself, so a calibrated XLR take on the shared clock can be
compared the same way.

What makes two takes a matched repeat is read from the take manifest by take
ID: the same stimulus, mic position, gain and drive level. The drive level is
the take's `level`; the gain is the `gain` key of its capture table. What may
differ, and is kept for the caller to group by, is when and how the mic was
set: the day, the input's timing table and the mounting (the capture table's
`mount`, so a remount shows, P-34). A take that records no gain cannot be shown
to match and is a mismatch.

The comparison also needs a common calibration and a common time base: both
on the playback grid, at one sample rate, in the same units with the same
pascals of full scale, from the same calibration file where each states one,
with the same channels and a usable interval in common, every sample finite
within it (outside it nothing is read). Anything else makes
the comparison unusable. A mismatched or unusable comparison is returned with
its reasons and no difference; nothing is subtracted.

The difference is `repeat - reference` over the samples both takes can use
(the intersection of their usable spans, by playback-grid sample). Each band's
RMS is read from that interval's spectrum (rectangular, so the bands' mean
squares add up to the whole), per channel. The relative difference in dB is
the residual's RMS over the reference take's RMS in the same band and
interval, which is reported beside it. A band with no frequency bin in the
interval is not resolved; a band outside the correction's supported band is
marked, since the mic phase removed there is an assumption.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Protocol

import numpy as np

from speaker_correction.takes import MANIFEST_PATH, Scalar, manifest_entry

GAIN_KEY = "gain"
"""The capture-table key that records the take's gain."""

MOUNT_KEY = "mount"
"""The capture-table key that identifies the mic's mounting."""

MATCHED = ("stimulus", "position", "gain", "level")
"""What two takes must share to be repeats of each other."""


class CalibratedPressure(Protocol):
    """What a calibrated recording gives: `CalibratedUmikTake`'s fields."""

    take_id: str
    role: str
    samples: np.ndarray
    sample_rate: int
    units: str
    pa_per_full_scale: float | None
    grid: str
    usable_span: tuple[int, int]
    correction_band_hz: tuple[float, float]


def octave_bands() -> tuple[tuple[float, float], ...]:
    """Octave bands centred on 1 kHz times powers of two, 31.25 Hz to 16 kHz,
    each from its centre over sqrt 2 to its centre times sqrt 2."""
    centres = 1000.0 * 2.0 ** np.arange(-5, 5)
    return tuple((float(c / np.sqrt(2)), float(c * np.sqrt(2))) for c in centres)


@dataclass(frozen=True, eq=False)
class RepeatTake:
    """One take of a comparison as the manifest records it: what must match
    (stimulus, position, gain, level) and what identifies when and how it was
    captured (day, the input's timing table, the mounting)."""

    take_id: str
    role: str
    stimulus: str | None
    position: str | None
    level: str | None
    gain: Scalar | None
    mount: Scalar | None
    day: str | None
    timing: Mapping[str, Scalar]


@dataclass(frozen=True, eq=False)
class BandDifference:
    """The difference in one band, [low_hz, high_hz), per channel.

    `residual_rms` is the RMS of repeat - reference, `reference_rms` the RMS of
    the reference take, both in the comparison's units over its interval;
    `relative_db` is 20 log10 of their ratio. `resolved` is False when no
    frequency bin of the interval falls in the band (then every value is NaN).
    `supported` is True when the band lies inside the correction's supported
    band."""

    low_hz: float
    high_hz: float
    residual_rms: np.ndarray
    reference_rms: np.ndarray
    relative_db: np.ndarray
    resolved: bool
    supported: bool


@dataclass(frozen=True, eq=False)
class RepeatDifference:
    """What two takes give as a repeat (module docstring).

    `mismatches` says why the takes are not repeats of each other, `unusable`
    why their recordings cannot be compared; when either holds anything,
    `interval`, `residual_rms` and `reference_rms` are None and `bands` empty.
    Otherwise `interval` is (start, stop) on the playback grid and the totals
    are per channel over it, in `units`."""

    reference: RepeatTake
    repeat: RepeatTake
    units: str
    pa_per_full_scale: float | None
    sample_rate: int
    mismatches: tuple[str, ...]
    unusable: tuple[str, ...]
    interval: tuple[int, int] | None
    bands: tuple[BandDifference, ...]
    residual_rms: np.ndarray | None
    reference_rms: np.ndarray | None

    @property
    def usable(self) -> bool:
        return not self.mismatches and not self.unusable

    def describe(self) -> str:
        """The comparison in a few lines."""
        a, b = self.reference, self.repeat
        head = (
            f"take {b.take_id!r} against {a.take_id!r} ({a.stimulus}, position {a.position}, "
            f"level {a.level} / {b.level}, gain {a.gain} / {b.gain})"
        )
        when = f"days {a.day} / {b.day}"
        mounting = (
            f"same mount {a.mount}" if a.mount == b.mount else f"remount {a.mount} -> {b.mount}"
        )
        if not self.usable:
            reasons = [f"mismatched: {r}" for r in self.mismatches]
            reasons += [f"unusable: {r}" for r in self.unusable]
            return "\n".join([f"{head}; {when}; {mounting}", *reasons])
        assert self.interval is not None and self.residual_rms is not None
        start, stop = self.interval
        lines = [
            f"{head}; {when}; {mounting}",
            f"samples {start} to {stop} on the playback grid, in {self.units}",
        ]
        for band in self.bands:
            if not band.resolved:
                state = "not resolved"
            else:
                state = ", ".join(
                    f"{r:.3g} against {ref:.3g} ({db:+.1f} dB)"
                    for r, ref, db in zip(
                        band.residual_rms, band.reference_rms, band.relative_db, strict=True
                    )
                )
            note = "" if band.supported else " (outside the correction's supported band)"
            lines.append(f"  {band.low_hz:8.1f} to {band.high_hz:8.1f} Hz: {state}{note}")
        return "\n".join(lines)


def measure_repeat_difference(
    reference: CalibratedPressure,
    repeat: CalibratedPressure,
    *,
    bands: Sequence[tuple[float, float]] | None = None,
    manifest: Path = MANIFEST_PATH,
) -> RepeatDifference:
    """Subtract `reference` from `repeat`, two calibrated recordings of matched
    takes on the playback grid, and give the difference by band (module
    docstring). `bands` are (low_hz, high_hz) pairs, octave bands by default.

    A mismatched or unusable comparison is returned with its reasons, not
    raised. Raises ValueError for bands that are empty or not 0 <= low < high,
    and as `manifest_entry` does for a take the manifest does not list."""
    chosen = octave_bands() if bands is None else tuple(bands)
    _check_bands(chosen)
    ref_entry = manifest_entry(reference.take_id, manifest=Path(manifest))
    rep_entry = manifest_entry(repeat.take_id, manifest=Path(manifest))
    ref_take = _repeat_take(reference, ref_entry)
    rep_take = _repeat_take(repeat, rep_entry)

    mismatches = _mismatches(ref_take, rep_take)
    unusable = _unusable(reference, repeat, ref_entry, rep_entry)
    interval = None
    if not unusable:
        start = max(reference.usable_span[0], repeat.usable_span[0])
        stop = min(
            reference.usable_span[1],
            repeat.usable_span[1],
            reference.samples.shape[0],
            repeat.samples.shape[0],
        )
        if stop <= start:
            unusable.append(
                f"the usable spans {tuple(reference.usable_span)} and "
                f"{tuple(repeat.usable_span)} share no sample"
            )
        else:
            interval = (start, stop)
            for take in (reference, repeat):
                if not np.isfinite(np.asarray(take.samples)[start:stop]).all():
                    unusable.append(
                        f"take {take.take_id!r} holds a sample that is not finite "
                        f"in samples {start} to {stop}"
                    )

    common = dict(
        reference=ref_take,
        repeat=rep_take,
        units=reference.units,
        pa_per_full_scale=reference.pa_per_full_scale,
        sample_rate=reference.sample_rate,
        mismatches=tuple(mismatches),
        unusable=tuple(unusable),
    )
    if mismatches or unusable or interval is None:
        return RepeatDifference(
            **common, interval=None, bands=(), residual_rms=None, reference_rms=None
        )

    start, stop = interval
    ref = np.asarray(reference.samples, dtype=float).reshape(reference.samples.shape[0], -1)
    rep = np.asarray(repeat.samples, dtype=float).reshape(repeat.samples.shape[0], -1)
    ref = ref[start:stop]
    residual = rep[start:stop] - ref
    frequencies, residual_power = _power(residual, reference.sample_rate)
    _, reference_power = _power(ref, reference.sample_rate)
    low_ok, high_ok = reference.correction_band_hz
    results = []
    for low, high in chosen:
        inside = (frequencies >= low) & (frequencies < high)
        resolved = bool(inside.any())
        if resolved:
            r = np.sqrt(residual_power[inside].sum(axis=0))
            f = np.sqrt(reference_power[inside].sum(axis=0))
        else:
            r = f = np.full(ref.shape[1], np.nan)
        results.append(
            BandDifference(
                low_hz=low,
                high_hz=high,
                residual_rms=_frozen(r),
                reference_rms=_frozen(f),
                relative_db=_frozen(_db(r, f)),
                resolved=resolved,
                supported=bool(low >= low_ok and high <= high_ok),
            )
        )
    return RepeatDifference(
        **common,
        interval=interval,
        bands=tuple(results),
        residual_rms=_frozen(np.sqrt(np.mean(residual**2, axis=0))),
        reference_rms=_frozen(np.sqrt(np.mean(ref**2, axis=0))),
    )


def _check_bands(bands: tuple[tuple[float, float], ...]) -> None:
    if not bands:
        raise ValueError("at least one band is needed")
    for band in bands:
        low, high = band
        if not (np.isfinite(low) and np.isfinite(high) and 0 <= low < high):
            raise ValueError(f"a band runs from low to high Hz, 0 <= low < high, not {band}")


def _repeat_take(take: CalibratedPressure, entry: Mapping[str, Any]) -> RepeatTake:
    capture = entry.get("capture", {})
    timing: Mapping[str, Scalar] = {}
    for item in entry.get("input", []):
        if item.get("role") == take.role:
            timing = item.get("timing", {})
    return RepeatTake(
        take_id=take.take_id,
        role=take.role,
        stimulus=entry.get("stimulus"),
        position=entry.get("position"),
        level=entry.get("level"),
        gain=capture.get(GAIN_KEY),
        mount=capture.get(MOUNT_KEY),
        day=entry.get("day"),
        timing=MappingProxyType(dict(timing)),
    )


def _mismatches(a: RepeatTake, b: RepeatTake) -> list[str]:
    reasons = []
    for name in MATCHED:
        x, y = getattr(a, name), getattr(b, name)
        if x is None or y is None:
            missing = [t.take_id for t, v in ((a, x), (b, y)) if v is None]
            reasons.append(f"no {name} recorded for take {', '.join(map(repr, missing))}")
        elif x != y:
            what = "drive level" if name == "level" else name
            reasons.append(
                f"{what} differs: take {a.take_id!r} {name} {x!r}, take {b.take_id!r} {y!r}"
            )
    return reasons


def _unusable(
    a: CalibratedPressure,
    b: CalibratedPressure,
    a_entry: Mapping[str, Any],
    b_entry: Mapping[str, Any],
) -> list[str]:
    reasons = []
    if a.take_id == b.take_id:
        reasons.append(f"take {a.take_id!r} is compared with itself")
    for take, entry in ((a, a_entry), (b, b_entry)):
        if take.grid != "playback":
            reasons.append(
                f"take {take.take_id!r} is on the {take.grid} grid, not the playback grid (P-34)"
            )
        roles = [item.get("role") for item in entry.get("input", [])]
        if take.role not in roles:
            reasons.append(f"take {take.take_id!r} has no input with role {take.role!r}")
    if a.role != b.role:
        reasons.append(f"the takes are of different inputs (role {a.role!r} and {b.role!r})")
    if a.sample_rate != b.sample_rate:
        reasons.append(f"sample rate {a.sample_rate} Hz against {b.sample_rate} Hz")
    if a.units != b.units:
        reasons.append(f"units {a.units!r} against {b.units!r}")
    elif not _same_scale(a.pa_per_full_scale, b.pa_per_full_scale):
        reasons.append(
            f"no common calibration: {a.pa_per_full_scale} and {b.pa_per_full_scale} Pa "
            "at full scale"
        )
    a_file, b_file = _calibration_file(a), _calibration_file(b)
    if a_file != b_file:
        reasons.append(f"no common calibration: calibration files {a_file} and {b_file}")
    a_channels = int(np.prod(a.samples.shape[1:]))
    b_channels = int(np.prod(b.samples.shape[1:]))
    if a_channels != b_channels:
        reasons.append(f"{a_channels} channel(s) against {b_channels}")
    return reasons


def _same_scale(x: float | None, y: float | None) -> bool:
    if x is None or y is None:
        return x is None and y is None
    return bool(np.isclose(x, y, rtol=1e-12, atol=0))


def _calibration_file(take: CalibratedPressure) -> tuple[str, str] | None:
    """The calibration file a take states, by serial and checksum, if any."""
    estimate = getattr(take, "estimate", None)
    if estimate is None:
        return None
    return (estimate.calibration.serial, estimate.calibration.sha256)


def _power(x: np.ndarray, rate: int) -> tuple[np.ndarray, np.ndarray]:
    """Each rfft bin's share of the mean square of x (frames, channels)."""
    frames = x.shape[0]
    power = np.abs(np.fft.rfft(x, axis=0)) ** 2 / frames**2
    power[1 : (frames + 1) // 2] *= 2
    return np.fft.rfftfreq(frames, 1 / rate), power


def _db(residual: np.ndarray, reference: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return 20 * np.log10(residual / reference)


def _frozen(x: np.ndarray) -> np.ndarray:
    x = np.array(x, dtype=float)
    x.flags.writeable = False
    return x
