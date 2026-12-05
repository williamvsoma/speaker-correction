"""Whether the takes a queued job names are in the data folder yet (ADR 0004, D-31).

A recorded-data experiment names its takes in its queue declaration,
`required_takes = ["<take ID>", ...]`, by their IDs in the take manifest,
`rig/takes.toml` in the runner's checkout. The recordings are copied into the
data folder (`~/data/speaker-correction/` by default) with rsync, so a job may be
merged before its takes arrive. `check_takes` tells the runner whether it may
dispatch the job:

- refused: a named take is in the `locked_test` portion and the job does not
  declare `opens_locked_test = true`, which only the locked-test evaluation does
  (D-31). Every named take's portion is read from the manifest before any FLAC
  is opened or hashed, so a refused job never touches a locked recording;
- waiting: the manifest is missing or lists no entry (or more than one) for a
  named take, or one of its FLAC files is not in the data folder or does not
  match its SHA-256 checksum yet, as while a copy is under way;
- ready: every named take's files are present with their checksums.

Each reason names the take and what is missing, for `jobs list` and the runner's
log. The checksum of a file is remembered while its size, modification time and
inode stay the same, so a runner looking every minute does not hash hours of
audio each time. Nothing here decodes audio or writes into the data folder.
"""

import tomllib
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from speaker_correction.portions import Portion
from speaker_correction.takes import DATA_FOLDER, OutsideDataFolder, _check_inside, _sha256

MANIFEST = Path("rig") / "takes.toml"
"""The take manifest, relative to the top of a checkout."""

READY = "ready"
WAITING = "waiting"
REFUSED = "refused"


@dataclass(frozen=True)
class Readiness:
    state: str
    reason: str = ""
    """Why the job waits or is refused; empty when ready."""


def resolve_data_root(data_root: Path | str | None = None) -> Path:
    """The data folder as an absolute path: `data_root`, `~` expanded, or
    `~/data/speaker-correction/` when none is given."""
    return Path(data_root if data_root is not None else DATA_FOLDER).expanduser().resolve()


def check_portions(
    take_ids: Iterable[str], *, manifest: Path, opens_locked_test: bool = False
) -> Readiness:
    """Whether the job may open the named takes, from the manifest alone.

    Refused if any named take is in the locked test and `opens_locked_test` is
    false; waiting if a take has no single readable entry; ready otherwise.
    Opens no recording.
    """
    readiness, _ = _portions(tuple(take_ids), Path(manifest), opens_locked_test)
    return readiness


def check_takes(
    take_ids: Iterable[str],
    *,
    manifest: Path,
    data_folder: Path = DATA_FOLDER,
    opens_locked_test: bool = False,
) -> Readiness:
    """Whether every named take is in the data folder, as `check_portions` and
    then each FLAC the manifest names, by its path and SHA-256 checksum."""
    take_ids = tuple(take_ids)
    readiness, entries = _portions(take_ids, Path(manifest), opens_locked_test)
    if readiness.state != READY:
        return readiness
    root = Path(data_folder)
    for take_id in take_ids:
        inputs = entries[take_id].get("input", [])
        if not isinstance(inputs, list) or not inputs:
            return Readiness(WAITING, f"the take manifest lists no recording for take {take_id!r}")
        for item in inputs:
            problem = _file_problem(take_id, item, root)
            if problem:
                return Readiness(WAITING, problem)
    return Readiness(READY)


def _portions(
    take_ids: tuple[str, ...], manifest: Path, opens_locked_test: bool
) -> tuple[Readiness, dict[str, dict[str, Any]]]:
    if not manifest.is_file():
        return Readiness(WAITING, f"the take manifest {manifest} does not exist"), {}
    try:
        listed = tomllib.loads(manifest.read_text(encoding="utf-8")).get("take", [])
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as error:
        return Readiness(WAITING, f"the take manifest {manifest} cannot be read: {error}"), {}
    if not isinstance(listed, list):
        listed = []

    entries: dict[str, dict[str, Any]] = {}
    waiting = ""
    for take_id in take_ids:
        found = [e for e in listed if isinstance(e, dict) and e.get("id") == take_id]
        if len(found) != 1:
            count = "no entry" if not found else f"{len(found)} entries"
            waiting = waiting or f"the take manifest has {count} for take {take_id!r}"
            continue
        [entry] = found
        try:
            portion = Portion(entry.get("portion"))
        except ValueError:
            waiting = waiting or (
                f"take {take_id!r} has portion {entry.get('portion')!r} in the take manifest, "
                "not training, validation or locked_test"
            )
            continue
        if portion is Portion.LOCKED_TEST and not opens_locked_test:
            # Refused before any recording is opened: the locked test is opened
            # once, by the locked-test evaluation, after the choices are frozen.
            return Readiness(
                REFUSED,
                f"take {take_id!r} is in the locked_test portion; only the locked-test "
                "evaluation opens it, declaring opens_locked_test = true (D-31)",
            ), {}
        entries[take_id] = entry
    if waiting:
        return Readiness(WAITING, waiting), {}
    return Readiness(READY), entries


def _file_problem(take_id: str, item: Any, root: Path) -> str:
    """Why this input's recording is not ready, or "" when it is."""
    if not isinstance(item, dict) or not item.get("file") or not item.get("sha256"):
        return f"take {take_id!r} has an input without a file or checksum in the take manifest"
    where = f"take {take_id!r} input {item.get('role')!r}"
    try:
        path = _check_inside(take_id, root, root / item["file"])
    except OutsideDataFolder as error:
        return str(error)
    if not path.is_file():
        return f"{where}: {root / item['file']} is not in the data folder yet"
    if _checksum(path) != item["sha256"]:
        return (
            f"{where}: {root / item['file']} does not match its checksum yet "
            "(still being copied, or changed)"
        )
    return ""


_checksums: dict[tuple[str, int, int, int, int], str] = {}
"""SHA-256 by (path, device, inode, size, modification time)."""


def _checksum(path: Path) -> str:
    status = path.stat()
    key = (str(path), status.st_dev, status.st_ino, status.st_size, status.st_mtime_ns)
    if key not in _checksums:
        _checksums[key] = _sha256(path)
    return _checksums[key]
