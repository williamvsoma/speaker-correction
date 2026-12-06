"""The frozen linear baseline bundle: the linear-only baseline's four paths
and where they came from, as Route A's joint training starts from them
(P-05, P-32, D-31).

A bundle is two files in one folder, as Stage 3 freezes them in
`results/stage-3/`:

- `linear-baseline.npz`: the exact fit. One float64 array per path
  (`simulation.PATHS`: left_to_left, right_to_right, left_to_right,
  right_to_left; the first channel named is the input's, the second the
  speaker's), and the timing the fit used: `lookahead` (samples),
  `sample_rate` (Hz) and `alignment` (the left and then the right speaker's
  delay in samples, D-05). Nothing else, and no pickled objects.
- `baseline.json`: the record. `format` and `version`; `filters` (the npz's
  file name and SHA-256); `paths` (each path's tap count and the SHA-256 of
  its taps as little-endian float64, `taps_sha256`); `timing` (sample rate,
  lookahead, lookback, alignment, the `LinearFilters` convention); `fit` and
  `output` (the fixed fit and output configuration, as the fit recorded
  them); `target_sha256` and `forward_model_sha256`; and `validation` (the
  paired validation take IDs, the manifest that names them and the playback
  record of their checked playback).

`write_baseline_bundle` writes one from fitted `LinearFilters`;
`read_baseline_bundle` reads it back and refuses (`BundleRefused`) any file
that does not hold together: a checksum that differs, timing or tap counts
the record and the npz disagree on, a missing field, an unknown format.
`BaselineBundle.check` holds a bundle's record, its filters' SHA-256 and
its filters against the record again; `joint_training.initialize_corrector`
calls it, so a start is only ever made from filters the record vouches for.

The bundle's filters are read-only `LinearFilters`, and the corrector trains
its own copy of them: nothing joint training does reaches the baseline or
its files (P-32).

NumPy only: this module does not import torch. Nothing here plays.
"""

import hashlib
import io
import json
import math
import os
import re
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy

from speaker_correction.simulation import PATHS, LinearFilters

FORMAT = "speaker-correction frozen linear baseline"
FORMAT_VERSION = 1
FILTERS_FILE = "linear-baseline.npz"
RECORD_FILE = "baseline.json"
STAGE_3_FOLDER = Path(__file__).resolve().parents[2] / "results" / "stage-3"
"""Where Stage 3 freezes the baseline, under the checkout (whatever the
working directory)."""

VALIDATION_MANIFEST = "rig/takes.toml"
VALIDATION_PLAYBACK = "results/real-linear-validation/playback.json"
TIMING_ARRAYS = ("lookahead", "sample_rate", "alignment")

_SHA256 = re.compile(r"[0-9a-f]{64}")


class BundleRefused(ValueError):
    """A bundle whose files do not hold together, or that this reader cannot
    take as the frozen baseline exactly as written."""


def taps_sha256(taps: numpy.ndarray) -> str:
    """The SHA-256 of a path's taps as little-endian float64, in hex."""
    return hashlib.sha256(numpy.asarray(taps, dtype="<f8").tobytes()).hexdigest()


@dataclass(frozen=True)
class BaselineBundle:
    """A bundle read back: the frozen `filters` (read-only), the whole
    `record` as `baseline.json` holds it, the npz's SHA-256
    (`filters_sha256`, the baseline's identity) and the `folder` it was read
    from."""

    filters: LinearFilters
    record: dict
    filters_sha256: str
    folder: Path | None = None

    def check(self) -> None:
        """Refuse (`BundleRefused`) a record that does not hold every field
        it must, a `filters_sha256` that is not the one the record names,
        and filters that are not the ones the record names: every path's tap
        count and checksum, the sample rate, lookahead, lookback and
        alignment."""
        where = str(self.folder or "the bundle")
        if not isinstance(self.record, dict):
            raise _refuse(where, f"the record must be one table, not {type(self.record).__name__}")
        _check_record(self.record, where)
        if self.filters_sha256 != self.record["filters"]["sha256"]:
            raise _refuse(
                where,
                f"the bundle's filters sha256 is {self.filters_sha256!r}, the record says "
                f"{self.record['filters']['sha256']}",
            )
        _check_filters_against(self.filters, self.record, where)


def _refuse(where: str, problem: str) -> BundleRefused:
    return BundleRefused(f"{where}: {problem}")


def _sha256(value: Any) -> bool:
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None


def _finite_json(value: Any) -> bool:
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, Mapping):
        return all(isinstance(k, str) and _finite_json(v) for k, v in value.items())
    if isinstance(value, list | tuple):
        return all(_finite_json(v) for v in value)
    return value is None or isinstance(value, str | int | bool)


def _take_ids(value: Any) -> bool:
    return (
        isinstance(value, list | tuple)
        and len(value) > 0
        and all(isinstance(t, str) and t for t in value)
        and len(set(value)) == len(value)
    )


def _timing(filters: LinearFilters) -> dict:
    return {
        "sample_rate": filters.sample_rate,
        "lookahead": filters.lookahead,
        "lookback": filters.lookback,
        "alignment": list(filters.alignment),
    }


def filters_npz(filters: LinearFilters) -> bytes:
    """The bytes of `linear-baseline.npz` for `filters`: one float64 array per
    path and their `lookahead`, `sample_rate` and `alignment`, no pickles.
    The freeze bundle (`frozen_corrector`) keeps its linear filters in this
    form too."""
    if filters.sample_rate is None:
        raise ValueError("the filters must carry their sample rate: the npz records it")
    buffer = io.BytesIO()
    numpy.savez(
        buffer,
        **{name: numpy.asarray(getattr(filters, name), dtype="<f8") for name in PATHS},
        lookahead=numpy.int64(filters.lookahead),
        sample_rate=numpy.int64(filters.sample_rate),
        alignment=numpy.array(filters.alignment, dtype=numpy.int64),
    )
    return buffer.getvalue()


def write_baseline_bundle(
    filters: LinearFilters,
    folder: str | os.PathLike,
    *,
    fit: Mapping[str, Any],
    output: Mapping[str, Any],
    target_sha256: str,
    forward_model_sha256: str,
    validation_take_ids: Sequence[str],
    validation_manifest: str = VALIDATION_MANIFEST,
    validation_playback: str = VALIDATION_PLAYBACK,
) -> tuple[Path, Path]:
    """Write `filters` as `linear-baseline.npz` and its record as
    `baseline.json` into `folder` (made if absent); return both paths.

    `fit` and `output` are the fixed fit and output configuration (plain JSON
    values: names, numbers, lists, tables). `target_sha256` and
    `forward_model_sha256` are the SHA-256 in hex of the common target and
    the frozen forward model the fit used, and `validation_take_ids` the
    paired validation takes (`validation_manifest` names them,
    `validation_playback` records their checked playback). Everything is
    checked before anything is written."""
    if not isinstance(filters, LinearFilters):
        raise ValueError(
            f"the bundle holds the four linear paths (LinearFilters), not {type(filters).__name__}"
        )
    if filters.sample_rate is None:
        raise ValueError("the filters must carry their sample rate: the bundle records it")
    for name, value in (
        ("target_sha256", target_sha256),
        ("forward_model_sha256", forward_model_sha256),
    ):
        if not _sha256(value):
            raise ValueError(f"{name} must be a SHA-256 in lowercase hex, not {value!r}")
    if not _take_ids(validation_take_ids):
        raise ValueError(
            f"the validation take IDs must be distinct, non-empty names, at least one: "
            f"{validation_take_ids!r}"
        )
    for name, value in (("fit", fit), ("output", output)):
        if not isinstance(value, Mapping) or not _finite_json(value):
            raise ValueError(f"{name} must be a table of plain, finite JSON values: {value!r}")
    for name, value in (
        ("validation_manifest", validation_manifest),
        ("validation_playback", validation_playback),
    ):
        if not isinstance(value, str) or not value:
            raise ValueError(f"{name} must be a path in the checkout, not {value!r}")

    raw = filters_npz(filters)
    record = {
        "format": FORMAT,
        "version": FORMAT_VERSION,
        "filters": {"file": FILTERS_FILE, "sha256": hashlib.sha256(raw).hexdigest()},
        "paths": {
            name: {
                "taps": int(getattr(filters, name).size),
                "sha256": taps_sha256(getattr(filters, name)),
            }
            for name in PATHS
        },
        "timing": _timing(filters),
        "fit": json.loads(json.dumps(dict(fit))),
        "output": json.loads(json.dumps(dict(output))),
        "target_sha256": target_sha256,
        "forward_model_sha256": forward_model_sha256,
        "validation": {
            "take_ids": list(validation_take_ids),
            "manifest": validation_manifest,
            "playback": validation_playback,
        },
    }
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    npz_path = folder / FILTERS_FILE
    json_path = folder / RECORD_FILE
    npz_path.write_bytes(raw)
    json_path.write_text(json.dumps(record, indent=2) + "\n")
    return npz_path, json_path


def read_baseline_bundle(folder: str | os.PathLike = STAGE_3_FOLDER) -> BaselineBundle:
    """Read the bundle in `folder` (`results/stage-3` unless given) and check
    it: the record's format and version, every field it must hold, the npz's
    SHA-256, the npz holding exactly the four paths and their timing, and
    each path's tap count and checksum and the timing against the record.
    Refuses (`BundleRefused`) anything else."""
    folder = Path(folder)
    where = str(folder)
    json_path = folder / RECORD_FILE
    if not json_path.is_file():
        raise _refuse(where, f"there is no {RECORD_FILE}")
    try:
        record = json.loads(json_path.read_text())
    except (ValueError, UnicodeDecodeError) as error:
        raise _refuse(where, f"{RECORD_FILE} is not JSON: {error}") from None
    if not isinstance(record, dict):
        raise _refuse(where, f"{RECORD_FILE} must hold one table")
    _check_record(record, where)

    npz_path = folder / record["filters"]["file"]
    if not npz_path.is_file():
        raise _refuse(where, f"there is no {record['filters']['file']}")
    raw = npz_path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != record["filters"]["sha256"]:
        raise _refuse(
            where,
            f"{npz_path.name} does not match the sha256 in {RECORD_FILE}: it is {digest}, "
            f"the record says {record['filters']['sha256']}",
        )
    filters = filters_from_npz(raw, where)
    _check_filters_against(filters, record, where)
    return BaselineBundle(filters=filters, record=record, filters_sha256=digest, folder=folder)


def _check_record(record: dict, where: str) -> None:
    if record.get("format") != FORMAT:
        raise _refuse(where, f"the format is {record.get('format')!r}, not {FORMAT!r}")
    if record.get("version") != FORMAT_VERSION:
        raise _refuse(
            where, f"the version is {record.get('version')!r}; this reader takes {FORMAT_VERSION}"
        )
    filters = record.get("filters")
    if not isinstance(filters, dict):
        raise _refuse(where, "the record names no filters file")
    name = filters.get("file")
    if not isinstance(name, str) or not name or Path(name).name != name or name in (".", ".."):
        raise _refuse(where, f"the filters file must be a file name in the folder, not {name!r}")
    if not _sha256(filters.get("sha256")):
        raise _refuse(
            where, f"the filters file's sha256 is not a SHA-256: {filters.get('sha256')!r}"
        )
    paths = record.get("paths")
    if not isinstance(paths, dict) or sorted(paths) != sorted(PATHS):
        raise _refuse(
            where,
            f"the record's paths must be the four {list(PATHS)}, not "
            f"{sorted(paths) if isinstance(paths, dict) else paths!r}",
        )
    for path in PATHS:
        entry = paths[path]
        if not (
            isinstance(entry, dict)
            and isinstance(entry.get("taps"), int)
            and not isinstance(entry.get("taps"), bool)
            and _sha256(entry.get("sha256"))
        ):
            raise _refuse(where, f"the record's {path} must give its taps and their sha256")
    timing = record.get("timing")
    if not isinstance(timing, dict) or sorted(timing) != sorted(
        ["sample_rate", "lookahead", "lookback", "alignment"]
    ):
        raise _refuse(
            where,
            "the record's timing must give the sample rate, lookahead, lookback and alignment",
        )
    for key in ("target_sha256", "forward_model_sha256"):
        if not _sha256(record.get(key)):
            raise _refuse(
                where, f"{key} must be a SHA-256 in lowercase hex, not {record.get(key)!r}"
            )
    for key in ("fit", "output"):
        if not isinstance(record.get(key), dict):
            raise _refuse(where, f"the record's {key} configuration must be a table")
    validation = record.get("validation")
    if not (
        isinstance(validation, dict)
        and _take_ids(validation.get("take_ids"))
        and isinstance(validation.get("manifest"), str)
        and isinstance(validation.get("playback"), str)
    ):
        raise _refuse(
            where,
            "the record's validation must name distinct take IDs (at least one), their "
            "manifest and their playback record",
        )


def filters_from_npz(raw: bytes, where: str, file: str = FILTERS_FILE) -> LinearFilters:
    """The `LinearFilters` an npz written by `filters_npz` holds; refuses
    (`BundleRefused`, naming `where` and the `file`) anything else."""
    try:
        with numpy.load(io.BytesIO(raw), allow_pickle=False) as arrays:
            held = {name: arrays[name] for name in arrays.files}
    except (ValueError, OSError, EOFError, zipfile.BadZipFile) as error:
        raise _refuse(where, f"{file} is not a NumPy npz of plain arrays: {error}") from None
    expected = {*PATHS, *TIMING_ARRAYS}
    if set(held) != expected:
        missing = sorted(expected - set(held))
        extra = sorted(set(held) - expected)
        raise _refuse(
            where,
            f"{file} must hold the four paths and their timing and nothing else "
            f"(missing {missing}, extra {extra})",
        )
    for name in PATHS:
        if held[name].dtype != numpy.float64 or held[name].ndim != 1:
            raise _refuse(where, f"{file}'s {name} must be one row of float64 taps")
    lookahead, sample_rate, alignment = (held[name] for name in TIMING_ARRAYS)
    if (
        lookahead.shape != ()
        or sample_rate.shape != ()
        or alignment.shape != (2,)
        or not all(a.dtype.kind in "iu" for a in (lookahead, sample_rate, alignment))
    ):
        raise _refuse(
            where,
            f"{file}'s lookahead and sample rate must be whole numbers and its alignment two",
        )
    try:
        return LinearFilters(
            *(held[name] for name in PATHS),
            int(lookahead),
            sample_rate=int(sample_rate),
            alignment=tuple(int(d) for d in alignment),
        )
    except ValueError as error:
        raise _refuse(where, f"{file}'s filters are not usable: {error}") from None


def _check_filters_against(filters: LinearFilters, record: dict, where: str) -> None:
    if not isinstance(filters, LinearFilters):
        raise _refuse(
            where, f"the bundle's filters are not LinearFilters: {type(filters).__name__}"
        )
    timing = record["timing"]
    held = _timing(filters)
    for key, label in (
        ("sample_rate", "sample rate"),
        ("lookahead", "lookahead"),
        ("lookback", "lookback"),
        ("alignment", "alignment"),
    ):
        if held[key] != timing[key]:
            raise _refuse(
                where, f"the filters' {label} is {held[key]}, the record says {timing[key]}"
            )
    for name in PATHS:
        taps = getattr(filters, name)
        entry = record["paths"][name]
        if taps.size != entry["taps"]:
            raise _refuse(where, f"{name} has {taps.size} taps, the record says {entry['taps']}")
        if taps_sha256(taps) != entry["sha256"]:
            raise _refuse(where, f"{name}'s taps do not match their sha256 in the record")
