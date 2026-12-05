"""The upright UMIK-1's 90° level calibration file (P-16).

miniDSP supplies two calibration files for each UMIK-1 serial number: one for
the mic pointed at the sound (0°) and one for the mic pointed up with the sound
arriving from the side (90°). The mic stands upright at the measurement point
(measurement.md, Mic positions), so its takes are corrected with the 90° file
for its own serial number.

`read_umik_90_calibration(take_id)` finds the UMIK-1 input of a take in the take
manifest and reads the calibration file for it. It checks every record of the
mic's serial and angle against the others, and refuses on any disagreement:

- the take: its UMIK-1 input's mic identity, `UMIK-1 serial <serial>`, and the
  angle the mic stood at, `umik_angle_deg` in the take's capture table;
- the file's name, as miniDSP names it: `<serial>.txt` for the 0° file and
  `<serial>_90deg.txt` for the 90° one (an angle written `<n>deg` in the name,
  or in the header, wins over the unmarked default of 0°);
- the file's header, `"Sens Factor =-1.378dB, AGain =18dB, SERNO: 7012345"`;
- `calibration.umik_serial` and `calibration.umik_angle_deg` in
  `rig/measured.toml`, once the sitting that checks the file has committed them.

The file lists, for each frequency, how many decibels the mic reads above a
perfect one: the mic's relative level curve. The frequency correction is that
curve negated (`correction_db`). The sensitivity factor in the header sets the
absolute level (SPL) and is kept apart from the curve: a file without one gives
`sensitivity_db` None, and an absolute-SPL analysis calls `require_sensitivity`.
"""

import hashlib
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from speaker_correction.rig import MEASURED_PATH, MissingMeasurement, read_measured
from speaker_correction.takes import MANIFEST_PATH, manifest_entry

UMIK_1_ANGLE_DEG = 90
"""The upright UMIK-1's angle: the speakers reach it from the side (P-16)."""

UMIK_1_MIC = "UMIK-1"
"""How a take's input names the UMIK-1, followed by ` serial <serial>`."""

TAKE_ANGLE_KEY = "umik_angle_deg"
"""The key in a take's capture table that records the UMIK-1's angle."""

FILE_KEY = "calibration.umik_file"
SERIAL_KEY = "calibration.umik_serial"
ANGLE_KEY = "calibration.umik_angle_deg"

MAX_LEVEL_DB = 20.0
"""A calibration curve further than this from 0 dB at any point is refused as not
a calibration curve: the UMIK-1 is within 1 dB from 20 Hz to 20 kHz."""

_SERIAL = r"[0-9][0-9-]*"
_NUMBER = r"[-+]?(?:\d+\.?\d*|\.\d+)"
_MIC = re.compile(rf"{re.escape(UMIK_1_MIC)}(?:\s+serial\s+(?P<serial>{_SERIAL}))?\s*")
_NAME_SERIAL = re.compile(rf"(?P<serial>{_SERIAL})(?![0-9])")
_ANGLE = re.compile(r"(?<![0-9.])(?P<angle>\d+)\s*(?:deg|°)", re.IGNORECASE)
_SENS = re.compile(rf"Sens\s*Factor\s*=\s*(?P<value>{_NUMBER})\s*dB", re.IGNORECASE)
_GAIN = re.compile(rf"AGain\s*=\s*(?P<value>{_NUMBER})\s*dB", re.IGNORECASE)
_SERNO = re.compile(rf"SERNO\s*:\s*(?P<serial>{_SERIAL})", re.IGNORECASE)
_SEPARATORS = re.compile(r"[\s,;]+")


class CalibrationError(ValueError):
    """The calibration file is not the upright UMIK-1's for this take, or its curve
    is not a level curve."""


class MissingSensitivity(CalibrationError, LookupError):
    """The calibration file gives no sensitivity, so no absolute SPL comes from it."""


@dataclass(frozen=True, eq=False)
class UmikCalibration:
    """A verified 90° calibration file for the UMIK-1 of one take.

    `frequencies_hz` and `response_db` are the file's curve, read-only: how many
    dB the mic reads above a perfect mic at each frequency. `coverage_hz` is the
    lowest and highest frequency the file lists. `sensitivity_db` is the file's
    sensitivity factor and `analog_gain_db` its stated gain, each None when the
    file gives none. `file` and `sha256` identify the file that was checked.
    """

    take_id: str
    serial: str
    angle_deg: int
    file: Path
    sha256: str
    frequencies_hz: np.ndarray
    response_db: np.ndarray
    sensitivity_db: float | None
    analog_gain_db: float | None
    root: Path

    @property
    def coverage_hz(self) -> tuple[float, float]:
        return float(self.frequencies_hz[0]), float(self.frequencies_hz[-1])

    def correction_db(self, frequencies_hz: Any) -> np.ndarray:
        """The level correction in dB at each frequency: the negated curve, read
        between the file's points on a log-frequency axis. Adding it to a level the
        mic recorded gives what a perfect mic would have. A frequency outside the
        file's coverage is refused: the file says nothing there."""
        frequencies = np.asarray(frequencies_hz, dtype=float)
        low, high = self.coverage_hz
        outside = ~np.isfinite(frequencies) | (frequencies < low) | (frequencies > high)
        if outside.any():
            first = float(frequencies[outside].flat[0])
            raise CalibrationError(
                f"{first:.1f} Hz is outside the calibration file's coverage, "
                f"{low:.1f} Hz to {high:.1f} Hz ({self.file})"
            )
        return -np.interp(np.log10(frequencies), np.log10(self.frequencies_hz), self.response_db)

    def require_sensitivity(self) -> float:
        """The sensitivity factor in dB, for an analysis that needs absolute SPL.
        Raises `MissingSensitivity` when the file gives none."""
        if self.sensitivity_db is None:
            raise MissingSensitivity(
                f"{self.file} gives no sensitivity factor, so no absolute SPL can be "
                f"read from UMIK-1 serial {self.serial}; the level curve alone corrects "
                "only relative level"
            )
        return self.sensitivity_db

    def measured_entries(self) -> dict[str, str | int]:
        """The verified identity, as the entries of `rig/measured.toml` that the
        sitting checking the file commits: the file's path from the repository
        root, the serial and the angle."""
        try:
            where = self.file.relative_to(self.root).as_posix()
        except ValueError:
            where = str(self.file)
        return {FILE_KEY: where, SERIAL_KEY: self.serial, ANGLE_KEY: self.angle_deg}


def read_umik_90_calibration(
    take_id: str,
    *,
    path: Path | None = None,
    manifest: Path = MANIFEST_PATH,
    measured: Path = MEASURED_PATH,
) -> UmikCalibration:
    """The 90° calibration of the UMIK-1 recorded with take `take_id`.

    `path` names the calibration file; without it, the file is the one
    `calibration.umik_file` names in `measured`, relative to the repository root
    (the folder holding `rig/`). Only the manifest is read for the take, not its
    recordings. Raises `CalibrationError` when the take records no UMIK-1, serial
    or angle, when any record of the serial or angle disagrees, when the file is
    not for 90° or its curve is not a valid level curve.
    """
    measured = Path(measured)
    root = measured.resolve().parent.parent
    take_serial, take_angle = _take_provenance(take_id, manifest)
    if take_angle != UMIK_1_ANGLE_DEG:
        raise CalibrationError(
            f"take {take_id!r} records the UMIK-1 at {take_angle:g}°; its 90° file is for "
            f"the upright mic at {UMIK_1_ANGLE_DEG}° (P-16)"
        )

    if path is None:
        path = Path(read_measured(FILE_KEY, measured))
    path = Path(path)
    if not path.is_absolute():
        path = root / path
    path = path.resolve()
    if not path.is_file():
        raise CalibrationError(f"there is no calibration file at {path}")
    data = path.read_bytes()
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("latin-1")
    header, frequencies, response = _parse(path, text)

    serials = {f"take {take_id!r}": take_serial}
    angles: dict[str, float] = {f"take {take_id!r}": take_angle}
    name_serial = _NAME_SERIAL.match(path.stem)
    if name_serial:
        serials[f"file name {path.name!r}"] = name_serial["serial"]
    header_serial = _SERNO.search(header)
    if not header_serial:
        raise CalibrationError(f"{path} has no serial number (SERNO) in its header")
    serials["file header"] = header_serial["serial"]
    name_angle = _ANGLE.search(path.stem)
    header_angle = _ANGLE.search(header)
    if name_angle:
        angles[f"file name {path.name!r}"] = int(name_angle["angle"])
    if header_angle:
        angles["file header"] = int(header_angle["angle"])
    if not (name_angle or header_angle):
        # miniDSP marks only the 90° file; the unmarked one is the 0° file.
        angles[f"file name {path.name!r} (unmarked, miniDSP's 0° file)"] = 0
    for key, records in [(SERIAL_KEY, serials), (ANGLE_KEY, angles)]:
        try:
            records[f"{key} in {measured}"] = read_measured(key, measured)
        except MissingMeasurement:
            pass

    file_angles = {where: a for where, a in angles.items() if where.startswith("file")}
    if any(a != UMIK_1_ANGLE_DEG for a in file_angles.values()):
        raise CalibrationError(
            f"{path} is not the 90° file: {_listing(file_angles, '°')}; the upright "
            f"UMIK-1 takes its {UMIK_1_ANGLE_DEG}° file (P-16)"
        )
    if len({str(s) for s in serials.values()}) > 1:
        raise CalibrationError(f"the UMIK-1's serial disagrees: {_listing(serials)}")
    if any(not _is_number(a) or a != UMIK_1_ANGLE_DEG for a in angles.values()):
        raise CalibrationError(f"the UMIK-1's angle disagrees: {_listing(angles, '°')}")

    return UmikCalibration(
        take_id=take_id,
        serial=take_serial,
        angle_deg=UMIK_1_ANGLE_DEG,
        file=path,
        sha256=hashlib.sha256(data).hexdigest(),
        frequencies_hz=_read_only(frequencies),
        response_db=_read_only(response),
        sensitivity_db=_header_number(_SENS, header),
        analog_gain_db=_header_number(_GAIN, header),
        root=root,
    )


def _take_provenance(take_id: str, manifest: Path) -> tuple[str, float]:
    """The serial and angle the manifest records for the take's UMIK-1."""
    entry = manifest_entry(take_id, manifest=Path(manifest))
    umiks = [
        item
        for item in entry.get("input", [])
        if isinstance(item.get("mic"), str) and item["mic"].startswith(UMIK_1_MIC)
    ]
    if not umiks:
        raise CalibrationError(f"take {take_id!r} has no UMIK-1 input in {manifest}")
    if len(umiks) > 1:
        raise CalibrationError(f"take {take_id!r} has {len(umiks)} UMIK-1 inputs, not one")
    [umik] = umiks
    mic = _MIC.fullmatch(umik["mic"])
    if not mic or not mic["serial"]:
        raise CalibrationError(
            f"take {take_id!r} input {umik.get('role')!r} is {umik['mic']!r}: it records "
            f"no serial, as {UMIK_1_MIC!r} followed by ' serial <serial>'"
        )
    capture: Mapping[str, Any] = entry.get("capture", {})
    angle = capture.get(TAKE_ANGLE_KEY)
    if not _is_number(angle):
        raise CalibrationError(
            f"take {take_id!r} records no UMIK-1 angle: its capture has no number "
            f"{TAKE_ANGLE_KEY!r}"
        )
    return mic["serial"], angle


def _parse(path: Path, text: str) -> tuple[str, np.ndarray, np.ndarray]:
    """The header text and the (frequency, dB) curve of a calibration file."""
    header: list[str] = []
    points: list[tuple[float, float]] = []
    for number, line in enumerate(text.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        if not points and not re.match(r"[-+.0-9]", line):
            header.append(line)
            continue
        fields = [field for field in _SEPARATORS.split(line) if field]
        try:
            values = [float(field) for field in fields]
        except ValueError:
            values = []
        if len(values) != 2:
            raise CalibrationError(
                f"{path} line {number}: {line!r} is not a frequency and a level in dB"
            )
        points.append((values[0], values[1]))

    if len(points) < 2:
        raise CalibrationError(f"{path} lists {len(points)} points; a curve needs at least two")
    frequencies = np.array([f for f, _ in points])
    response = np.array([db for _, db in points])
    if not (np.isfinite(frequencies).all() and np.isfinite(response).all()):
        raise CalibrationError(f"{path} holds a value that is not finite")
    if (frequencies <= 0).any():
        raise CalibrationError(f"{path} lists a frequency that is not positive")
    if (np.diff(frequencies) <= 0).any():
        raise CalibrationError(f"{path} lists frequencies that are not strictly increasing")
    worst = int(np.argmax(np.abs(response)))
    if abs(response[worst]) > MAX_LEVEL_DB:
        raise CalibrationError(
            f"{path} gives {response[worst]:.1f} dB at {frequencies[worst]:g} Hz, more than "
            f"{MAX_LEVEL_DB:g} dB from 0: not a level calibration curve"
        )
    return "\n".join(header), frequencies, response


def _header_number(pattern: re.Pattern[str], header: str) -> float | None:
    found = pattern.search(header)
    return float(found["value"]) if found else None


def _is_number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def _listing(records: Mapping[str, Any], unit: str = "") -> str:
    return ", ".join(f"{where} gives {value}{unit}" for where, value in records.items())


def _read_only(array: np.ndarray) -> np.ndarray:
    array = np.array(array, dtype=float)
    array.flags.writeable = False
    return array
