"""The stretches of a long take that fits and analyses may use (P-17, risk 3).

`sweep_spacing.check_long_take_neighbours` writes one record per long take,
`results/neighbour-check/<take-id>.json`. Its `usable_spans` name each stretch
between two consecutive markers and whether later fits may use it: usable,
unusable (next to a marker that failed the check) or unchecked. Every fit and
analysis of a real long take reads that record through `load_accepted_stretches`,
so only the accepted stretches, the usable ones, reach it: drift the check found,
such as a door opened mid-take, is then not explained as distortion.

The record gives each stretch in frames into the take's drive, from one marker's
sweep start to the next's. The reader puts them on the take's playback grid with
the drive's playback table in the manifest (`start_frame` plus the frame into the
drive) and checks each against the table's `<marker>_start_frame`, so a record
that does not belong to the take as listed is not used.

A take with no record, an unreadable record or no accepted stretch yields no
stretch, and `AcceptedStretches.reason` says which, for the caller to report. A
take the manifest does not list is `takes.UnknownTake`; one listed without a
drive or markers is not a long take, a ValueError. Nothing here reads a recording,
plays or records.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from speaker_correction.sweep_spacing import RESULTS_FOLDER, UNCHECKED, UNUSABLE, USABLE
from speaker_correction.takes import MANIFEST_PATH, manifest_entry

_DISPOSITIONS = (USABLE, UNUSABLE, UNCHECKED)


@dataclass(frozen=True)
class AcceptedStretch:
    """The stretch from marker `start`'s sweep start to marker `end`'s, frames
    `start_frame` (included) to `end_frame` (not included) on the playback clock."""

    start: str
    end: str
    start_frame: int
    end_frame: int

    @property
    def frames(self) -> int:
        return self.end_frame - self.start_frame


@dataclass(frozen=True)
class LeftOutStretch:
    """A stretch the record does not accept: its `disposition` (unusable or
    unchecked) and the check's `reason`."""

    start: str
    end: str
    disposition: str
    reason: str


@dataclass(frozen=True)
class AcceptedStretches:
    """What long take `take_id`'s neighbour-check record, `record`, accepts.

    `stretches` are the accepted stretches on the playback grid (on `clock`, at
    `sample_rate`), in order; `left_out` the record's other stretches. When there
    is no accepted stretch, `reason` says why (no record, an unreadable record, or
    none accepted); it is None otherwise. Iterating gives the stretches."""

    take_id: str
    record: Path
    stretches: tuple[AcceptedStretch, ...] = ()
    left_out: tuple[LeftOutStretch, ...] = ()
    reason: str | None = None
    sample_rate: int | None = None
    clock: str | None = None

    def __iter__(self) -> Iterator[AcceptedStretch]:
        return iter(self.stretches)

    def __len__(self) -> int:
        return len(self.stretches)


class _Unreadable(ValueError):
    pass


def load_accepted_stretches(
    take_id: str,
    *,
    results_folder: Path = RESULTS_FOLDER,
    manifest: Path = MANIFEST_PATH,
) -> AcceptedStretches:
    """The accepted stretches of long take `take_id` (a manifest ID), read from
    `<results_folder>/<take_id>.json` as `check_long_take_neighbours` wrote it,
    on the take's playback grid.

    No record, an unreadable one (not JSON, another take's, a sample rate or
    marker frames that disagree with the manifest, keys missing or of the wrong
    kind) or one accepting no stretch gives no stretch and the reason.
    `takes.UnknownTake` when the manifest does not list the take; ValueError when
    it lists it without a drive or markers."""
    entry = manifest_entry(take_id, manifest=manifest)
    drive, markers = entry.get("drive"), entry.get("markers")
    if not isinstance(drive, Mapping) or not markers:
        raise ValueError(
            f"take {take_id!r} is not a long take: the manifest gives it no drive and markers"
        )
    playback = drive.get("playback", {})
    path = Path(results_folder) / f"{take_id}.json"
    found = AcceptedStretches(take_id=take_id, record=path)
    if not path.is_file():
        return _nothing(found, f"take {take_id!r} has no neighbour-check record at {path}")
    try:
        record = _read(path)
        stretches, left_out = _stretches(take_id, record, drive, playback)
    except _Unreadable as error:
        return _nothing(
            found, f"take {take_id!r}'s neighbour-check record {path} is unreadable: {error}"
        )
    found = AcceptedStretches(
        take_id=take_id,
        record=path,
        stretches=stretches,
        left_out=left_out,
        sample_rate=int(drive["sample_rate"]),
        clock=playback.get("clock"),
    )
    if not stretches:
        return _nothing(
            found,
            f"take {take_id!r}'s neighbour-check record {path} has no accepted stretch: "
            + "; ".join(f"{s.start}-{s.end} {s.disposition} ({s.reason})" for s in left_out),
        )
    return found


def _nothing(found: AcceptedStretches, reason: str) -> AcceptedStretches:
    return AcceptedStretches(
        take_id=found.take_id,
        record=found.record,
        left_out=found.left_out,
        reason=reason,
        sample_rate=found.sample_rate,
        clock=found.clock,
    )


def _read(path: Path) -> dict[str, Any]:
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError) as error:
        raise _Unreadable(f"it cannot be read ({error})") from error
    except json.JSONDecodeError as error:
        raise _Unreadable(f"it is not JSON ({error})") from error
    if not isinstance(record, dict):
        raise _Unreadable("it is not a JSON object")
    return record


def _stretches(
    take_id: str,
    record: Mapping[str, Any],
    drive: Mapping[str, Any],
    playback: Mapping[str, Any],
) -> tuple[tuple[AcceptedStretch, ...], tuple[LeftOutStretch, ...]]:
    if record.get("take_id") != take_id:
        raise _Unreadable(f"it is the record of take {record.get('take_id')!r}")
    rate = record.get("sample_rate")
    if rate != drive.get("sample_rate"):
        raise _Unreadable(f"it is at {rate} Hz, the take's drive at {drive.get('sample_rate')} Hz")
    spans = record.get("usable_spans")
    if not isinstance(spans, list) or not spans:
        raise _Unreadable(f"its usable_spans are a list of stretches, not {spans!r}")
    start = playback.get("start_frame")
    if not _whole(start):
        raise _Unreadable("the take's drive has no playback start_frame to place it by")
    accepted, left_out = [], []
    for span in spans:
        if not isinstance(span, Mapping):
            raise _Unreadable(f"a usable span is a JSON object, not {span!r}")
        ends = (span.get("start"), span.get("end"))
        frames = (span.get("start_frame"), span.get("end_frame"))
        disposition, reason = span.get("disposition"), span.get("reason")
        if not all(isinstance(m, str) for m in ends):
            raise _Unreadable(f"a usable span names its start and end markers, not {ends!r}")
        where = f"{ends[0]}-{ends[1]}"
        if not all(_whole(f) for f in frames):
            raise _Unreadable(f"{where}'s start_frame and end_frame are whole frames, not {frames}")
        if disposition not in _DISPOSITIONS:
            raise _Unreadable(
                f"{where}'s disposition is one of {', '.join(_DISPOSITIONS)}, not {disposition!r}"
            )
        on_grid = tuple(start + f for f in frames)
        for marker, frame in zip(ends, on_grid, strict=True):
            listed = playback.get(f"{marker}_start_frame")
            if listed != frame:
                raise _Unreadable(
                    f"it puts {marker}'s sweep at playback frame {frame}; the manifest's "
                    f"playback table has {listed}"
                )
        if on_grid[1] <= on_grid[0]:
            raise _Unreadable(f"{where} ends at frame {on_grid[1]}, before it starts")
        if disposition == USABLE:
            accepted.append(AcceptedStretch(ends[0], ends[1], *on_grid))
        else:
            left_out.append(LeftOutStretch(ends[0], ends[1], disposition, str(reason)))
    return tuple(accepted), tuple(left_out)


def _whole(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)
