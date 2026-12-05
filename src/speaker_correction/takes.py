"""Takes: lossless FLAC in the data folder, named in the take manifest (ADR 0004).

`write_take` saves each mic input of a take as FLAC under the data folder,
`~/data/speaker-correction/`, and adds one entry to the take manifest,
`rig/takes.toml`: the take ID, mic position, level, day, stimulus, portion
(`training`, `validation` or `locked_test`, D-31) and capture references, and for
each input its role, mic, timing metadata, data-folder-relative file path and
SHA-256 checksum. Only the manifest is tracked; the recordings are copied between
the machines with rsync (`rig/sync-takes.sh`).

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
    clock, marker positions, offset), as given by the capture.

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


@dataclass(frozen=True, eq=False)
class Take:
    """A take as the manifest lists it, with its recordings decoded."""

    take_id: str
    position: str
    level: str
    day: str
    stimulus: str
    portion: Portion
    capture: Mapping[str, Scalar]
    inputs: tuple[MicInput, ...]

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
    manifest: Path = MANIFEST_PATH,
    data_folder: Path = DATA_FOLDER,
) -> Take:
    """Save a take's inputs as FLAC under the data folder and list it in the manifest.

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
    for name, value in [("position", position), ("level", level), ("day", day)]:
        if not isinstance(value, str) or not value:
            raise TakeError(f"take {take_id!r} needs a {name} (text)")
    if not isinstance(stimulus, str) or not stimulus:
        raise TakeError(f"take {take_id!r} needs a stimulus reference (text)")
    capture = dict(capture or {})
    _check_table(f"take {take_id!r} capture", capture)
    encoded = [_encode(take_id, item) for item in inputs]
    for item in inputs:
        _check_table(f"take {take_id!r} input {item.role!r} timing", item.timing)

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
                )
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
        for key in ("role", "mic", "file", "sha256", "sample_rate", "channels", "frames", "bits"):
            if key not in item or item[key] in ("", None):
                raise TakeError(f"{manifest}: {where} has no {key}")
        path = _check_inside(take_id, root, root / item["file"])
        if not path.is_file():
            raise MissingRecording(f"{where}: {root / item['file']} is missing")
        if _sha256(path) != item["sha256"]:
            raise ChangedRecording(
                f"{where}: {path} does not match its SHA-256 checksum in {manifest}"
            )
        dtype = {16: np.dtype(np.int16), 24: np.dtype(np.int32)}.get(item["bits"])
        if dtype is None:
            raise TakeError(f"{manifest}: {where} has {item['bits']} bits, not 16 or 24")
        samples, rate = _decode(path, dtype, _SUBTYPES[dtype][2])
        if (rate, samples.shape) != (item["sample_rate"], (item["frames"], item["channels"])):
            raise ChangedRecording(f"{where}: {path} does not hold what {manifest} lists")
        inputs.append(
            MicInput(
                role=item["role"],
                mic=item["mic"],
                samples=samples,
                sample_rate=rate,
                timing=MappingProxyType(dict(item.get("timing", {}))),
                file=item["file"],
                sha256=item["sha256"],
            )
        )
    if not inputs:
        raise TakeError(f"{manifest}: take {take_id!r} has no input")

    return Take(
        take_id=take_id,
        position=entry["position"],
        level=entry["level"],
        day=entry["day"],
        stimulus=entry["stimulus"],
        portion=Portion(entry["portion"]),
        capture=MappingProxyType(dict(entry.get("capture", {}))),
        inputs=tuple(inputs),
    )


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
    if {key: entry[key] for key in expected} != expected or [
        (i["role"], i["mic"], i["file"], i["sha256"], i["timing"]) for i in entry["input"]
    ] != [(i.role, i.mic, i.file, i.sha256, dict(i.timing)) for i in take.inputs]:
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
