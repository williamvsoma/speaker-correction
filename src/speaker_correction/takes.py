"""Takes: lossless FLAC in the data folder, named in the take manifest (ADR 0004).

`write_take` saves each mic input of a take as FLAC under the data folder,
`~/data/speaker-correction/`, and adds one entry to the take manifest,
`rig/takes.toml`: the take ID, mic position, level, day, stimulus, portion
(`training`, `validation` or `locked_test`, D-31) and capture references, and for
each input its role, mic, settings, timing metadata, data-folder-relative file path
and SHA-256 checksum. Only the manifest is tracked; the recordings are copied between
the machines with rsync (`rig/sync-takes.sh`).

A take recorded by the measurement program also keeps its drive: the exact speaker
channels that passed the pre-check and played, as 24-bit FLAC beside the mic
inputs (`takes/<id>/drive.flac`), with its own checksum, the routing of its channels
to the speakers, where on the playback clock it played and the level it was checked
at. The drive can be played again from the manifest and the data folder alone,
sample for sample, on either machine.

A long take also lists its sweep markers as `[take.markers]` (`long_take`): the
marker's reference, their IDs and frames, and the drift check's assignments.
A step of the level check keeps its series and step number in a `level_check`
table (`level_check_noise`).

`load_take` reads a take by ID. It refuses a recording that is missing, whose
bytes no longer match the checksum, or whose path leads out of the data folder.

FLAC holds integer PCM, so a mic's native samples are passed as integers: int16
for 16-bit PCM, or int32 holding 24-bit values (-2**23 to 2**23 - 1) for 24-bit
PCM. They are read back as the same integers, in the same dtype. Samples are
(frames, channels); a one-dimensional signal is one channel.
"""

import hashlib
import math
import os
import re
import shutil
import tempfile
import tomllib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import soundfile

from speaker_correction.portions import Portion

MANIFEST_PATH = Path(__file__).resolve().parents[2] / "rig" / "takes.toml"
"""The take manifest, `rig/takes.toml`, at the repository root."""

DATA_FOLDER = Path.home() / "data" / "speaker-correction"
"""Where each machine keeps the recordings, outside the repository (ADR 0004)."""

TAKES_DIR = "takes"
"""The recordings of take `t` are in `takes/t/` under the data folder."""

_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")

_SUBTYPES = {
    np.dtype(np.int16): ("PCM_16", 16, 0),
    np.dtype(np.int32): ("PCM_24", 24, 8),
}
"""dtype -> (FLAC subtype, bits, shift). libsndfile takes and gives 24-bit PCM as
int32 in the top 24 bits, so 24-bit samples are shifted by 8 on the way."""

Scalar = str | int | float | bool

DRIVE_FILE = "drive.flac"
"""The drive of take `t` is `takes/t/drive.flac` under the data folder."""

DRIVE_BITS = 24
DRIVE_FULL_SCALE = 2**23
"""A drive is kept as 24-bit integers; full scale (1.0) is 2**23 of them."""

_DRIVE_KEYS = ("file", "sha256", "routing", "playback", "level")


class TakeError(ValueError):
    """A take cannot be written or read as the manifest says."""


class UnknownTake(TakeError, LookupError):
    """The manifest lists no take with this ID."""


class DuplicateTake(TakeError):
    """A take ID is listed, or recorded, more than once."""


class MissingRecording(TakeError):
    """A recording the manifest names is not in the data folder."""


class ChangedRecording(TakeError):
    """A recording's bytes, or what they decode to, differ from what the manifest
    recorded for it."""


class OutsideDataFolder(TakeError):
    """A recording's path leads out of the data folder."""


@dataclass(frozen=True, eq=False)
class MicInput:
    """One mic's recording within a take.

    `role` names what the input is for in the take (the UMIK-1 that measures the
    room, the condenser that supplies timing), and is unique within it. `mic`
    identifies the mic. `timing` holds the timing metadata of this input (its
    clock, marker positions, offset), as given by the capture. `settings` holds
    the input's device identity and capture settings as read back from the device
    (its device, channel, clock, sample rate, drift correction, software
    monitoring).

    On a loaded take, `file` and `sha256` are the data-folder-relative path and
    checksum the manifest names for it.
    """

    role: str
    mic: str
    samples: np.ndarray
    sample_rate: int
    timing: Mapping[str, Scalar] = field(default_factory=dict)
    file: str | None = None
    sha256: str | None = None
    settings: Mapping[str, Scalar] = field(default_factory=dict)


@dataclass(frozen=True, eq=False)
class Drive:
    """The drive a take played: the final speaker channels exactly as they passed
    the pre-check and went to the device.

    `samples` are (frames, channels) 24-bit integers in int32 (-2**23 to
    2**23 - 1), one channel per output of the device; `as_played` gives them as
    the floats that played, full scale at 1.0. `routing` names the output channel
    each speaker is fed from. `playback` says where on the playback clock it
    played (its clock, first and end frame, frames, frames played). `level` is the
    level it was checked at: each speaker's RMS level, sample peak and true peak
    in dBFS, the limits it was checked against and the verdict.

    On a loaded take, `file` and `sha256` are the data-folder-relative path and
    checksum the manifest names for it.
    """

    samples: np.ndarray
    sample_rate: int
    routing: Mapping[str, Scalar] = field(default_factory=dict)
    playback: Mapping[str, Scalar] = field(default_factory=dict)
    level: Mapping[str, Scalar] = field(default_factory=dict)
    file: str | None = None
    sha256: str | None = None

    def as_played(self) -> np.ndarray:
        """The samples as the device was given them: float64, full scale at 1.0."""
        return self.samples.astype(np.float64) / DRIVE_FULL_SCALE


@dataclass(frozen=True, eq=False)
class Take:
    """A take as the manifest lists it, with its recordings decoded.

    `markers` is the take's `[take.markers]` table, empty when it has none: the
    fixed sweep markers of a long take, with their reference, IDs, frames in the
    drive and the plan's fit and check assignments (`long_take`)."""

    take_id: str
    position: str
    level: str
    day: str
    stimulus: str
    portion: Portion
    capture: Mapping[str, Scalar]
    inputs: tuple[MicInput, ...]
    drive: Drive | None = None
    markers: Mapping[str, Scalar] = field(default_factory=dict)
    sum_test: Mapping[str, Scalar] | None = None
    level_check: Mapping[str, Scalar] | None = None

    def input(self, role: str) -> MicInput:
        """The input with this role."""
        for item in self.inputs:
            if item.role == role:
                return item
        raise KeyError(f"take {self.take_id!r} has no input with role {role!r}")


def write_take(
    take_id: str,
    *,
    position: str,
    level: str,
    day: str,
    stimulus: str,
    portion: str,
    inputs: Iterable[MicInput],
    capture: Mapping[str, Scalar] | None = None,
    drive: Drive | None = None,
    markers: Mapping[str, Scalar] | None = None,
    sum_test: Mapping[str, Scalar] | None = None,
    level_check: Mapping[str, Scalar] | None = None,
    manifest: Path = MANIFEST_PATH,
    data_folder: Path = DATA_FOLDER,
) -> Take:
    """Save a take's inputs, and its drive if given, as FLAC under the data folder
    and list it in the manifest. `markers`, if given and not empty, is listed as
    the take's `[take.markers]` table, of plain values as the capture table is.

    `sum_test`, for a take of a sum test set (D-16), names its set, repeat, routing
    and the reference of each speaker's samples (`sum_test.RoutedDrive`); it is kept
    beside the stimulus in the entry's `sum_test` table.

    `level_check`, for a step of the level check (D-22), names its series and step
    (`level_check_noise.LevelCheckNoise.level_check_entries`); it is kept beside the
    stimulus in the entry's `level_check` table, of plain values.

    Nothing is listed for a take whose recordings were not all written and read
    back unchanged: on any failure the manifest is left as it was and the take's
    folder is removed. Raises `DuplicateTake` if the manifest already lists the
    take ID or its folder already holds recordings.
    """
    _check_name("take ID", take_id)
    portion = Portion(portion)
    inputs = tuple(inputs)
    if not inputs:
        raise TakeError(f"take {take_id!r} has no input")
    roles = [item.role for item in inputs]
    for role in roles:
        _check_name("role", role)
        if roles.count(role) > 1:
            raise TakeError(f"take {take_id!r} has two inputs with role {role!r}")
        if drive is not None and f"{role}.flac" == DRIVE_FILE:
            raise TakeError(f"take {take_id!r}: role {role!r} would share the drive's file")
    for name, value in [("position", position), ("level", level), ("day", day)]:
        if not isinstance(value, str) or not value:
            raise TakeError(f"take {take_id!r} needs a {name} (text)")
    if not isinstance(stimulus, str) or not stimulus:
        raise TakeError(f"take {take_id!r} needs a stimulus reference (text)")
    capture = dict(capture or {})
    _check_table(f"take {take_id!r} capture", capture)
    markers = dict(markers or {})
    _check_table(f"take {take_id!r} markers", markers)
    if sum_test is not None:
        sum_test = dict(sum_test)
        _check_table(f"take {take_id!r} sum_test", sum_test)
    if level_check is not None:
        level_check = dict(level_check)
        _check_table(f"take {take_id!r} level_check", level_check)
    encoded = [_encode(take_id, item) for item in inputs]
    for item in inputs:
        _check_table(f"take {take_id!r} input {item.role!r} timing", item.timing)
        _check_table(f"take {take_id!r} input {item.role!r} settings", item.settings)
    drive_samples = None if drive is None else _encode_drive(take_id, drive)

    manifest = Path(manifest)
    text = manifest.read_text(encoding="utf-8") if manifest.exists() else ""
    if any(entry.get("id") == take_id for entry in tomllib.loads(text).get("take", [])):
        raise DuplicateTake(f"{manifest} already lists take {take_id!r}")

    root = Path(data_folder)
    takes_dir = root / TAKES_DIR
    takes_dir.mkdir(parents=True, exist_ok=True)
    final = takes_dir / take_id
    if final.exists() or final.is_symlink():
        raise DuplicateTake(
            f"{final} already holds recordings of take {take_id!r}; it is not overwritten"
        )

    partial = Path(tempfile.mkdtemp(prefix=f".{take_id}.partial-", dir=takes_dir))
    moved = False
    try:
        written = []
        for item, (samples, subtype, _, shift) in zip(inputs, encoded, strict=True):
            path = partial / f"{item.role}.flac"
            soundfile.write(
                path, samples << shift, item.sample_rate, format="FLAC", subtype=subtype
            )
            decoded, rate = _decode(path, samples.dtype, shift)
            if rate != item.sample_rate or not np.array_equal(decoded, samples):
                raise ChangedRecording(
                    f"take {take_id!r} input {item.role!r} did not read back as written"
                )
            relative = f"{TAKES_DIR}/{take_id}/{item.role}.flac"
            written.append(
                MicInput(
                    role=item.role,
                    mic=item.mic,
                    samples=decoded,
                    sample_rate=rate,
                    timing=MappingProxyType(dict(item.timing)),
                    file=relative,
                    sha256=_sha256(path),
                    settings=MappingProxyType(dict(item.settings)),
                )
            )
        written_drive = None
        if drive is not None:
            path = partial / DRIVE_FILE
            shift = _SUBTYPES[np.dtype(np.int32)][2]
            soundfile.write(
                path, drive_samples << shift, drive.sample_rate, format="FLAC", subtype="PCM_24"
            )
            decoded, rate = _decode(path, drive_samples.dtype, shift)
            if rate != drive.sample_rate or not np.array_equal(decoded, drive_samples):
                raise ChangedRecording(f"take {take_id!r}: the drive did not read back as written")
            written_drive = Drive(
                samples=decoded,
                sample_rate=rate,
                routing=MappingProxyType(dict(drive.routing)),
                playback=MappingProxyType(dict(drive.playback)),
                level=MappingProxyType(dict(drive.level)),
                file=f"{TAKES_DIR}/{take_id}/{DRIVE_FILE}",
                sha256=_sha256(path),
            )
        _check_inside(take_id, root, partial)
        partial.rename(final)
        moved = True
        take = Take(
            take_id=take_id,
            position=position,
            level=level,
            day=day,
            stimulus=stimulus,
            portion=portion,
            capture=MappingProxyType(capture),
            inputs=tuple(written),
            drive=written_drive,
            markers=MappingProxyType(markers),
            sum_test=None if sum_test is None else MappingProxyType(sum_test),
            level_check=None if level_check is None else MappingProxyType(level_check),
        )
        _append_entry(manifest, text, take, [bits for _, _, bits, _ in encoded])
        return take
    except BaseException:
        shutil.rmtree(final if moved else partial, ignore_errors=True)
        raise


def load_take(
    take_id: str,
    *,
    manifest: Path = MANIFEST_PATH,
    data_folder: Path = DATA_FOLDER,
) -> Take:
    """The take with this ID: its metadata from the manifest and each input's
    samples, decoded from its FLAC after the checksum is checked."""
    manifest = Path(manifest)
    entry = manifest_entry(take_id, manifest=manifest)

    root = Path(data_folder)
    inputs = []
    for item in entry.get("input", []):
        where = f"take {take_id!r} input {item.get('role')!r}"
        for key in ("role", "mic"):
            if key not in item or item[key] in ("", None):
                raise TakeError(f"{manifest}: {where} has no {key}")
        samples, rate = _read_listed(take_id, where, item, root, manifest)
        inputs.append(
            MicInput(
                role=item["role"],
                mic=item["mic"],
                samples=samples,
                sample_rate=rate,
                timing=MappingProxyType(dict(item.get("timing", {}))),
                file=item["file"],
                sha256=item["sha256"],
                settings=MappingProxyType(dict(item.get("settings", {}))),
            )
        )
    if not inputs:
        raise TakeError(f"{manifest}: take {take_id!r} has no input")

    drive = None
    if "drive" in entry:
        item = entry["drive"]
        where = f"take {take_id!r} drive"
        if item.get("bits") != DRIVE_BITS:
            raise TakeError(f"{manifest}: {where} has {item.get('bits')} bits, not {DRIVE_BITS}")
        samples, rate = _read_listed(take_id, where, item, root, manifest)
        drive = Drive(
            samples=samples,
            sample_rate=rate,
            routing=MappingProxyType(dict(item.get("routing", {}))),
            playback=MappingProxyType(dict(item.get("playback", {}))),
            level=MappingProxyType(dict(item.get("level", {}))),
            file=item["file"],
            sha256=item["sha256"],
        )

    return Take(
        take_id=take_id,
        position=entry["position"],
        level=entry["level"],
        day=entry["day"],
        stimulus=entry["stimulus"],
        portion=Portion(entry["portion"]),
        capture=MappingProxyType(dict(entry.get("capture", {}))),
        inputs=tuple(inputs),
        drive=drive,
        markers=MappingProxyType(dict(entry.get("markers", {}))),
        sum_test=MappingProxyType(dict(entry["sum_test"])) if "sum_test" in entry else None,
        level_check=(
            MappingProxyType(dict(entry["level_check"])) if "level_check" in entry else None
        ),
    )


def _read_listed(
    take_id: str, where: str, item: Mapping[str, Any], root: Path, manifest: Path
) -> tuple[np.ndarray, int]:
    """The samples and rate of one FLAC the manifest lists, once its path, checksum
    and contents are checked against the entry."""
    for key in ("file", "sha256", "sample_rate", "channels", "frames", "bits"):
        if key not in item or item[key] in ("", None):
            raise TakeError(f"{manifest}: {where} has no {key}")
    path = _check_inside(take_id, root, root / item["file"])
    if not path.is_file():
        raise MissingRecording(f"{where}: {root / item['file']} is missing")
    if _sha256(path) != item["sha256"]:
        raise ChangedRecording(f"{where}: {path} does not match its SHA-256 checksum in {manifest}")
    dtype = {16: np.dtype(np.int16), 24: np.dtype(np.int32)}.get(item["bits"])
    if dtype is None:
        raise TakeError(f"{manifest}: {where} has {item['bits']} bits, not 16 or 24")
    samples, rate = _decode(path, dtype, _SUBTYPES[dtype][2])
    if (rate, samples.shape) != (item["sample_rate"], (item["frames"], item["channels"])):
        raise ChangedRecording(f"{where}: {path} does not hold what {manifest} lists")
    return samples, rate


def take_listed(take_id: str, *, manifest: Path = MANIFEST_PATH) -> bool:
    """Whether the manifest lists a take with this ID (False if there is no manifest)."""
    manifest = Path(manifest)
    if not manifest.exists():
        return False
    with manifest.open("rb") as file:
        listed = tomllib.load(file).get("take", [])
    return any(entry.get("id") == take_id for entry in listed)


def manifest_entry(take_id: str, *, manifest: Path = MANIFEST_PATH) -> dict[str, Any]:
    """The manifest's entry for this take, as parsed TOML, without reading its
    recordings: for what the manifest alone records about a take (its mics, its
    capture settings)."""
    manifest = Path(manifest)
    with manifest.open("rb") as file:
        listed = tomllib.load(file).get("take", [])
    found = [entry for entry in listed if entry.get("id") == take_id]
    if not found:
        raise UnknownTake(f"{manifest} lists no take {take_id!r}")
    if len(found) > 1:
        raise DuplicateTake(f"{manifest} lists take {take_id!r} {len(found)} times")
    return found[0]


def _check_name(what: str, name: Any) -> None:
    if not isinstance(name, str) or not _NAME.fullmatch(name):
        raise TakeError(
            f"{what} {name!r} is not a plain name (letters, digits, '.', '_', '-', "
            "not starting with '.', '_' or '-')"
        )


def _check_table(what: str, table: Mapping[str, Any]) -> None:
    for key, value in table.items():
        if not isinstance(key, str) or not key:
            raise TakeError(f"{what}: key {key!r} is not text")
        if not isinstance(value, Scalar):
            raise TakeError(f"{what}: {key!r} is {value!r}, not text, a number or true/false")
        if isinstance(value, float) and not math.isfinite(value):
            raise TakeError(f"{what}: {key!r} is {value!r}, not a finite number")


def _encode(take_id: str, item: MicInput) -> tuple[np.ndarray, str, int, int]:
    """The input's samples as (frames, channels), with FLAC subtype, bits and shift."""
    where = f"take {take_id!r} input {item.role!r}"
    samples = np.asarray(item.samples)
    if samples.dtype not in _SUBTYPES:
        raise TakeError(
            f"{where}: samples are {samples.dtype}; FLAC holds integer PCM, so pass the "
            "native samples as int16 (16-bit) or int32 holding 24-bit values"
        )
    if samples.ndim == 1:
        samples = samples[:, np.newaxis]
    if samples.ndim != 2 or samples.shape[0] == 0 or samples.shape[1] == 0:
        raise TakeError(f"{where}: samples of shape {samples.shape} are not (frames, channels)")
    subtype, bits, shift = _SUBTYPES[samples.dtype]
    if bits == 24 and (samples.min() < -(2**23) or samples.max() >= 2**23):
        raise TakeError(f"{where}: int32 samples exceed 24 bits (-2**23 to 2**23 - 1)")
    if (
        isinstance(item.sample_rate, bool)
        or not isinstance(item.sample_rate, int)
        or item.sample_rate <= 0
    ):
        raise TakeError(f"{where}: sample rate {item.sample_rate!r} is not a positive integer")
    if not isinstance(item.mic, str) or not item.mic:
        raise TakeError(f"{where} needs the mic's identity (text)")
    return np.ascontiguousarray(samples), subtype, bits, shift


def _encode_drive(take_id: str, drive: Drive) -> np.ndarray:
    """The drive's samples, checked to be (frames, channels) 24-bit integers."""
    where = f"take {take_id!r} drive"
    samples = np.asarray(drive.samples)
    if samples.dtype != np.int32:
        raise TakeError(f"{where}: samples are {samples.dtype}, not int32 holding 24-bit values")
    if samples.ndim != 2 or samples.shape[0] == 0 or samples.shape[1] == 0:
        raise TakeError(f"{where}: samples of shape {samples.shape} are not (frames, channels)")
    if samples.min() < -DRIVE_FULL_SCALE or samples.max() >= DRIVE_FULL_SCALE:
        raise TakeError(f"{where}: int32 samples exceed 24 bits (-2**23 to 2**23 - 1)")
    if (
        isinstance(drive.sample_rate, bool)
        or not isinstance(drive.sample_rate, int)
        or drive.sample_rate <= 0
    ):
        raise TakeError(f"{where}: sample rate {drive.sample_rate!r} is not a positive integer")
    for name in ("routing", "playback", "level"):
        _check_table(f"{where} {name}", getattr(drive, name))
    return np.ascontiguousarray(samples)


def _decode(path: Path, dtype: np.dtype, shift: int) -> tuple[np.ndarray, int]:
    samples, rate = soundfile.read(path, dtype=dtype.name, always_2d=True)
    return samples >> shift, rate


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _check_inside(take_id: str, root: Path, path: Path) -> Path:
    """The path, resolved, if it lies inside the data folder."""
    resolved_root = root.resolve()
    resolved = path.resolve()
    if not resolved.is_relative_to(resolved_root) or resolved == resolved_root:
        raise OutsideDataFolder(
            f"take {take_id!r}: {path} lies outside the data folder {resolved_root}"
        )
    return resolved


def _append_entry(manifest: Path, text: str, take: Take, bits: list[int]) -> None:
    """Add the take's entry to the end of the manifest, keeping what is above it.

    The new text is parsed back and checked before it replaces the manifest in
    one rename, so the manifest is never left half written.
    """
    lines = [
        "",
        "[[take]]",
        f"id = {_toml(take.take_id)}",
        f"position = {_toml(take.position)}",
        f"level = {_toml(take.level)}",
        f"day = {_toml(take.day)}",
        f"stimulus = {_toml(take.stimulus)}",
        f"portion = {_toml(str(take.portion))}",
        f"capture = {_toml(take.capture)}",
    ]
    if take.sum_test is not None:
        lines.append(f"sum_test = {_toml(take.sum_test)}")
    if take.level_check is not None:
        lines.append(f"level_check = {_toml(take.level_check)}")
    if take.drive is not None:
        frames, channels = take.drive.samples.shape
        lines += [
            "",
            "[take.drive]",
            f"file = {_toml(take.drive.file)}",
            f"sha256 = {_toml(take.drive.sha256)}",
            f"sample_rate = {take.drive.sample_rate}",
            f"channels = {channels}",
            f"frames = {frames}",
            f"bits = {DRIVE_BITS}",
            f"routing = {_toml(take.drive.routing)}",
            f"playback = {_toml(take.drive.playback)}",
            f"level = {_toml(take.drive.level)}",
        ]
    if take.markers:
        lines += ["", "[take.markers]"]
        lines += [f"{_toml(key)} = {_toml(value)}" for key, value in take.markers.items()]
    for item, item_bits in zip(take.inputs, bits, strict=True):
        frames, channels = item.samples.shape
        lines += [
            "",
            "[[take.input]]",
            f"role = {_toml(item.role)}",
            f"mic = {_toml(item.mic)}",
            f"file = {_toml(item.file)}",
            f"sha256 = {_toml(item.sha256)}",
            f"sample_rate = {item.sample_rate}",
            f"channels = {channels}",
            f"frames = {frames}",
            f"bits = {item_bits}",
            f"timing = {_toml(item.timing)}",
            f"settings = {_toml(item.settings)}",
        ]
    if text and not text.endswith("\n"):
        text += "\n"
    new_text = text + "\n".join(lines) + "\n"

    entry = tomllib.loads(new_text)["take"][-1]
    expected = {
        "id": take.take_id,
        "position": take.position,
        "level": take.level,
        "day": take.day,
        "stimulus": take.stimulus,
        "portion": str(take.portion),
        "capture": dict(take.capture),
    }
    if take.sum_test is not None:
        expected["sum_test"] = dict(take.sum_test)
    if take.level_check is not None:
        expected["level_check"] = dict(take.level_check)
    drive = take.drive
    if (
        {key: entry.get(key) for key in expected} != expected
        or [
            (i["role"], i["mic"], i["file"], i["sha256"], i["timing"], i["settings"])
            for i in entry["input"]
        ]
        != [
            (i.role, i.mic, i.file, i.sha256, dict(i.timing), dict(i.settings)) for i in take.inputs
        ]
        or (
            drive is not None
            and [entry["drive"].get(key) for key in _DRIVE_KEYS]
            != [drive.file, drive.sha256, *(dict(getattr(drive, key)) for key in _DRIVE_KEYS[2:])]
        )
        or entry.get("markers", {}) != dict(take.markers)
    ):
        raise TakeError(f"take {take.take_id!r}: its manifest entry does not read back")

    fd, temporary = tempfile.mkstemp(prefix=".takes-", suffix=".toml", dir=manifest.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as file:
            file.write(new_text)
        os.replace(temporary, manifest)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


_ESCAPES = {
    '"': '\\"',
    "\\": "\\\\",
    "\b": "\\b",
    "\t": "\\t",
    "\n": "\\n",
    "\f": "\\f",
    "\r": "\\r",
}


def _toml(value: Any) -> str:
    """A TOML value: a basic string, a number, true/false, or an inline table of them."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, str):
        out = []
        for char in value:
            if char in _ESCAPES:
                out.append(_ESCAPES[char])
            elif ord(char) < 0x20 or ord(char) == 0x7F:
                out.append(f"\\u{ord(char):04X}")
            else:
                out.append(char)
        return '"' + "".join(out) + '"'
    if isinstance(value, Mapping):
        if not value:
            return "{}"
        return "{ " + ", ".join(f"{_toml(k)} = {_toml(v)}" for k, v in value.items()) + " }"
    raise TakeError(f"{value!r} cannot be written to the take manifest")
