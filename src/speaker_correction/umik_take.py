"""UMIK-1 takes with the mic's level and estimated phase removed (P-16, P-12, A-05).

`calibrate_umik_take(take_id)` reads the take's UMIK-1 recording through the
take manifest, checks its 90° calibration file (`umik_calibration`) and passes
the recording through the inverse of the mic's minimum-phase estimate
(`umik_phase`). Where timing is needed, the caller passes the recording already
put on the playback grid (`samples=`, P-34) and only the manifest is read.

What it keeps:
- Time origin: the inverse is minimum phase and causal, so sample n of the
  result is sample n of the recording; nothing is shifted or trimmed.
- Polarity: the inverse is positive in the passband; nothing is flipped.
- Relative level: every take is scaled by the same constant (P-12). Nothing is
  normalised, so a louder take stays louder by what it was (D-21).

Units. `units="relative"` (the default) gives full-scale units with the mic's
curve removed: a sample of 1 is digital full scale. `units="Pa"` multiplies by
one fixed constant, the pascals of digital full scale, from the file's
sensitivity factor (`pa_per_full_scale`). A file without a sensitivity cannot
give pascals: it raises `MissingSensitivity` for an absolute analysis, and a
relative result records `sensitivity_db` None.

How the sensitivity is read (assumed, to check against REW's SPL reading on the
rig): the UMIK-1's nominal sensitivity is -18 dBFS for a 94 dB SPL sine at
1 kHz, at its stated analog gain of 18 dB, and the file's Sens Factor is how
many dB this mic reads above that. The dBFS here is REW's, in which a
full-scale sine reads 0 dBFS, 3 dB above this project's RMS dBFS
(GLOSSARY.md, dBFS). A file stating another gain is refused for pascals.

What the result states: the usable span of samples (the start, where the
inverse has no history before the recording, is left out until its tail is
`SETTLE_DB` down), the band the correction is supported in (the estimate's
`supported_hz`; outside it the mic phase removed is an assumption), and whether
the units are relative or Pa.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from speaker_correction.rig import MEASURED_PATH
from speaker_correction.takes import DATA_FOLDER, MANIFEST_PATH, load_take, manifest_entry
from speaker_correction.umik_calibration import (
    UMIK_1_MIC,
    UmikCalibration,
    read_umik_90_calibration,
)
from speaker_correction.umik_phase import UmikPhaseEstimate, estimate_umik_phase

Units = Literal["relative", "Pa"]
UNITS = ("relative", "Pa")

Grid = Literal["recording", "playback"]

PA_AT_94_DB_SPL = 20e-6 * 10 ** (94 / 20)
"""94 dB SPL in pascals (RMS), the level miniDSP's sensitivity refers to."""

NOMINAL_DBFS_AT_94_DB_SPL = -18.0
"""The UMIK-1's nominal reading of a 94 dB SPL sine at 1 kHz, in REW's dBFS (a
full-scale sine reads 0 dBFS), at its nominal analog gain. The file's
sensitivity factor is this mic's reading above it."""

NOMINAL_ANALOG_GAIN_DB = 18.0
"""The analog gain the nominal sensitivity is for (the file's AGain)."""

SETTLE_DB = -60.0
"""The usable span starts where the energy left in the inverse's tail is this
far below its whole energy."""


@dataclass(frozen=True, eq=False)
class CalibratedUmikTake:
    """A UMIK-1 recording with the mic's level and estimated phase removed.

    `samples` is (frames, channels), float, read-only, at `sample_rate`, in
    `units`: "relative" is full scale with the mic curve removed, "Pa" pascals.
    `pa_per_full_scale` is the constant between them (None in relative units).
    `grid` says whether the samples are the take's recording as captured or the
    playback-grid samples the caller gave. `usable_span` is (start, stop): the
    samples before start still carry the inverse's start-up. `correction_band_hz`
    is the band the correction is supported in. `sensitivity_db` is the file's
    sensitivity factor, None when it gives none.

    The analyses that take calibrated pressure read it in this representation
    (`sum_residual`), so pressure calibrated another way, such as an XLR take,
    can be given in it too: `estimate` is then None.
    """

    take_id: str
    role: str
    samples: np.ndarray
    sample_rate: int
    units: Units
    pa_per_full_scale: float | None
    grid: Grid
    usable_span: tuple[int, int]
    correction_band_hz: tuple[float, float]
    sensitivity_db: float | None
    estimate: UmikPhaseEstimate | None

    @property
    def calibration(self) -> UmikCalibration | None:
        return None if self.estimate is None else self.estimate.calibration

    def describe(self) -> str:
        """What the samples are, in one sentence."""
        start, stop = self.usable_span
        low, high = self.correction_band_hz
        units = (
            f"pascals ({self.pa_per_full_scale:.4g} Pa at full scale)"
            if self.units == "Pa"
            else "relative full-scale units"
        )
        sensitivity = (
            f"sensitivity {self.sensitivity_db:+.3f} dB"
            if self.sensitivity_db is not None
            else "no sensitivity in the file, so no absolute SPL"
        )
        return (
            f"take {self.take_id!r} UMIK-1 ({self.role}, {self.grid} grid) in {units}; "
            f"usable samples {start} to {stop} of {self.samples.shape[0]}; correction "
            f"supported from {low:.1f} Hz to {high:.1f} Hz; {sensitivity}"
        )


def pa_per_full_scale(sensitivity_db: float) -> float:
    """The pressure, in pascals, of a sample at digital full scale, for a mic
    whose sensitivity factor is `sensitivity_db` (module docstring)."""
    reading_dbfs = NOMINAL_DBFS_AT_94_DB_SPL + sensitivity_db
    sine_rms = 10 ** (reading_dbfs / 20) / np.sqrt(2)
    return float(PA_AT_94_DB_SPL / sine_rms)


def calibrate_umik_take(
    take_id: str,
    *,
    units: Units = "relative",
    samples: np.ndarray | None = None,
    estimate: UmikPhaseEstimate | None = None,
    path: Path | None = None,
    manifest: Path = MANIFEST_PATH,
    measured: Path = MEASURED_PATH,
    data_folder: Path = DATA_FOLDER,
) -> CalibratedUmikTake:
    """Take `take_id`'s UMIK-1 recording with the mic's level and estimated
    phase removed, in relative full-scale units or, with `units="Pa"`, pascals.

    Without `samples`, the recording is loaded through the manifest from the
    data folder and read on full scale (24-bit over 2**23, 16-bit over 2**15).
    With `samples`, those are used instead: the take's UMIK-1 recording already
    put on the playback grid (P-34), float in full-scale units, time along the
    first axis, at the estimate's rate; only the manifest is read.

    `path`, `manifest` and `measured` find and check the calibration file as
    `read_umik_90_calibration` does. `estimate` reuses one estimate for every
    take of the same mic; it must come from the same calibration file.

    Raises `MissingSensitivity` for `units="Pa"` when the file gives no
    sensitivity, `CalibrationError` as the calibration reader does, and
    ValueError for unknown units, an estimate from another file, a recording at
    another rate, or samples that are empty, not float or not finite.
    """
    if units not in UNITS:
        raise ValueError(f"units must be one of {UNITS}, not {units!r}")
    calibration = read_umik_90_calibration(
        take_id, path=path, manifest=Path(manifest), measured=Path(measured)
    )
    scale = _pa_per_full_scale(calibration) if units == "Pa" else None
    if estimate is None:
        estimate = estimate_umik_phase(calibration)
    elif (estimate.calibration.serial, estimate.calibration.sha256) != (
        calibration.serial,
        calibration.sha256,
    ):
        raise ValueError(
            f"the estimate comes from calibration file {estimate.calibration.file} "
            f"(serial {estimate.calibration.serial}), not from {calibration.file}, the one "
            f"take {take_id!r} is checked against"
        )

    role = _umik_role(take_id, Path(manifest))
    if samples is None:
        recording, rate = _load_recording(take_id, role, Path(manifest), Path(data_folder))
        grid: Grid = "recording"
    else:
        recording, rate = _given_samples(samples), estimate.sample_rate
        grid = "playback"
    if rate != estimate.sample_rate:
        raise ValueError(
            f"take {take_id!r}'s UMIK-1 recording is at {rate} Hz; the estimate is for "
            f"{estimate.sample_rate} Hz (D-23)"
        )

    corrected = estimate.apply_inverse(recording)
    if scale is not None:
        corrected = corrected * scale
    corrected.flags.writeable = False
    frames = corrected.shape[0]
    return CalibratedUmikTake(
        take_id=take_id,
        role=role,
        samples=corrected,
        sample_rate=rate,
        units=units,
        pa_per_full_scale=scale,
        grid=grid,
        usable_span=(min(_settle(estimate), frames), frames),
        correction_band_hz=estimate.supported_hz,
        sensitivity_db=calibration.sensitivity_db,
        estimate=estimate,
    )


def _pa_per_full_scale(calibration: UmikCalibration) -> float:
    sensitivity = calibration.require_sensitivity()
    gain = calibration.analog_gain_db
    if gain is not None and gain != NOMINAL_ANALOG_GAIN_DB:
        raise ValueError(
            f"{calibration.file} states an analog gain of {gain:g} dB; its sensitivity is "
            f"read against the nominal at {NOMINAL_ANALOG_GAIN_DB:g} dB, so no pascals "
            "come from it"
        )
    return pa_per_full_scale(sensitivity)


def _umik_role(take_id: str, manifest: Path) -> str:
    """The role of the take's one UMIK-1 input (the calibration reader has
    already checked there is exactly one)."""
    entry = manifest_entry(take_id, manifest=manifest)
    [role] = [
        item["role"]
        for item in entry.get("input", [])
        if isinstance(item.get("mic"), str) and item["mic"].startswith(UMIK_1_MIC)
    ]
    return role


def _load_recording(
    take_id: str, role: str, manifest: Path, data_folder: Path
) -> tuple[np.ndarray, int]:
    item = load_take(take_id, manifest=manifest, data_folder=data_folder).input(role)
    bits = {np.dtype(np.int16): 16, np.dtype(np.int32): 24}[item.samples.dtype]
    return item.samples.astype(float) / 2 ** (bits - 1), item.sample_rate


def _given_samples(samples: np.ndarray) -> np.ndarray:
    x = np.asarray(samples)
    if not np.issubdtype(x.dtype, np.floating):
        raise ValueError(
            f"playback-grid samples are float in full scale units, not {x.dtype}; "
            "integer PCM is read from the take"
        )
    if x.ndim not in (1, 2):
        raise ValueError(
            f"playback-grid samples are (frames,) or (frames, channels), not shape {x.shape}"
        )
    if x.shape[0] == 0 or x.size == 0:
        raise ValueError("the playback-grid samples hold no sample")
    if not np.isfinite(x).all():
        raise ValueError("the playback-grid samples hold a value that is not finite")
    return x.astype(float).reshape(x.shape[0], -1)


def _settle(estimate: UmikPhaseEstimate) -> int:
    """The first sample at which what is left of the inverse's energy is
    SETTLE_DB down: before it, the missing history before the recording shows."""
    h = np.asarray(estimate.inverse_impulse_response)
    tail = np.cumsum((h**2)[::-1])[::-1]
    return int(np.argmax(tail <= tail[0] * 10 ** (SETTLE_DB / 10)))
