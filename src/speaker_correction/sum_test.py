"""Matched solo and both-together takes for the sum test (D-16, D-14).

The sum test adds the two aligned solo recordings and compares the sum with the
recording of both speakers together (GLOSSARY.md, Sum test). That only means
something if each speaker's input is the same in its solo and both-together takes
(measurement.md, Stimuli). So the three versions are routed here from one pair of
per-speaker samples:

- `left`: the left speaker's samples on channel 0, channel 1 silent;
- `right`: the right speaker's samples on channel 1, channel 0 silent;
- `both`: both, each on its own channel.

`matched_set` puts the two speakers' samples on the 24-bit grid first
(`measurement.quantize_drive`), the grid the drive is saved on, so each solo
channel is, sample for sample, the channel its speaker gets in the both-together
version, and the samples routed are the samples checked, played and saved. Every
routed version then goes through the pre-check (P-27, P-28, P-35) from the
playback history the caller gives, and all three go through it again one after
another in the order they are to play (each from the previous verdict's
`projected`, back to back, with no cooling between them); if any check is refused,
the whole set is, so a set never starts that the pre-check would stop partway.
`record_sum_test_take` plays one routed version through `measurement.record_take`,
which runs the pre-check again on the final channels from the session's own
history before anything plays.

Each take keeps, beside its stimulus, a `sum_test` table in the take manifest: the
plan's set and repeat identifiers, the routing, and for each speaker that plays the
SHA-256 of exactly the samples it was sent (`speaker_reference`). The drive itself
is kept as the take's drive (`takes/<id>/drive.flac`). `sum_test_sets` reads the
manifest back and pairs the interleaved takes by set and repeat, refusing takes
whose speaker samples do not match. Nothing here plays.
"""

import hashlib
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np

from speaker_correction.measurement import SPEAKERS, quantize_drive, record_take
from speaker_correction.playback import PlaybackRefused
from speaker_correction.precheck import SustainedLimits, Verdict, precheck
from speaker_correction.sustained import SustainedState
from speaker_correction.takes import (
    DRIVE_FULL_SCALE,
    MANIFEST_PATH,
    _check_name,
)

ROUTINGS = ("left", "right", "both")
"""The three versions of a sum test stimulus, in the order `matched_set` gives them."""

_PLAYS = {"left": ("left",), "right": ("right",), "both": SPEAKERS}
"""The speakers each routing feeds."""


class SumTestError(ValueError):
    """Takes listed for a sum test set cannot be paired as one matched set."""


class RoutedSignalRefused(PlaybackRefused):
    """One routed version of a set failed the pre-check, so no version of the set
    is given to play. `routing` names the version; `verdict` holds each failed limit,
    its speaker and its excess."""

    def __init__(self, routing: str, verdict: Verdict):
        super().__init__(verdict)
        self.routing = routing
        self.args = (f"the {routing} version of the sum test set {verdict}",)


def speaker_reference(samples: np.ndarray) -> str:
    """The SHA-256 of one speaker's samples as they play: on the 24-bit grid, as
    little-endian 32-bit integers, one per frame."""
    grid = quantize_drive(np.asarray(samples, dtype=np.float64).reshape(-1))
    return hashlib.sha256(grid.astype("<i4").tobytes()).hexdigest()


@dataclass(frozen=True, eq=False)
class RoutedDrive:
    """One version of a sum test set: the final speaker channels, (frames, 2) floats
    on the 24-bit grid (read-only), as the pre-check passed them.

    `routing` is `left`, `right` or `both`; `references` gives, for each speaker it
    feeds, the `speaker_reference` of its samples; `verdict` is the pre-check's
    verdict from the history `matched_set` was given."""

    set_id: str
    repeat: int
    routing: str
    samples: np.ndarray
    references: Mapping[str, str]
    verdict: Verdict

    def manifest_table(self) -> dict[str, Any]:
        """The take's `sum_test` table: set, repeat, routing and one
        `<speaker>_sha256` per speaker it feeds."""
        table: dict[str, Any] = {"set": self.set_id, "repeat": self.repeat, "routing": self.routing}
        for speaker, reference in self.references.items():
            table[f"{speaker}_sha256"] = reference
        return table


def matched_set(
    left: np.ndarray,
    right: np.ndarray,
    *,
    set_id: str,
    repeat: int,
    sample_rate: float,
    limits: SustainedLimits,
    history: Sequence[SustainedState],
    order: Sequence[str] = ROUTINGS,
) -> dict[str, RoutedDrive]:
    """The left-alone, right-alone and both-together versions of one stimulus, made
    from the same per-speaker samples and each passed by the pre-check.

    `left` and `right` are each speaker's samples, (frames,) floats with full scale
    at 1.0, of equal length. They are put on the 24-bit grid once and routed from
    there, so each solo's speaker channel is exactly that speaker's channel in the
    `both` version and the other channel is silent. `set_id` and `repeat` are the
    plan's identifiers of the set and of this repeat of it.

    Each version is pre-checked from `history` against `limits`, and then the three
    are pre-checked one after another in `order`, the order they are to play (each
    from the previous verdict's `projected`, back to back), so a set that passes is
    not refused partway by the pre-check. A refusal raises `RoutedSignalRefused`
    naming the version refused, and nothing is returned. The versions are given in
    `ROUTINGS` order whatever `order` is; an `order` that is not the three
    routings once each is a ValueError. Speaker samples that are not one
    channel, differ in length, have no frames, are silent on the grid or do not fit
    it, and a `set_id` that is not a plain name or a `repeat` that is not a whole
    number from 1, are ValueErrors.
    """
    _check_name("sum test set", set_id)
    order = tuple(order)
    if sorted(order) != sorted(ROUTINGS):
        raise ValueError(f"an order lists {ROUTINGS} once each, not {order!r}")
    if isinstance(repeat, bool) or not isinstance(repeat, int) or repeat < 1:
        raise ValueError(f"a repeat is a whole number from 1, not {repeat!r}")
    pair = [np.asarray(left), np.asarray(right)]
    for speaker, samples in zip(SPEAKERS, pair, strict=True):
        if samples.ndim != 1 or samples.size == 0:
            raise ValueError(
                f"the {speaker} speaker's samples are (frames,) with frames, "
                f"not shape {samples.shape}"
            )
    if pair[0].size != pair[1].size:
        raise ValueError(
            f"the speakers' samples differ in length: left {pair[0].size}, right {pair[1].size}"
        )
    both = quantize_drive(np.stack(pair, axis=1)) / DRIVE_FULL_SCALE
    for channel, speaker in enumerate(SPEAKERS):
        if not np.any(both[:, channel]):
            raise ValueError(f"the {speaker} speaker's samples are silent on the 24-bit grid")
    references = {
        speaker: speaker_reference(both[:, channel]) for channel, speaker in enumerate(SPEAKERS)
    }

    routed = {}
    for routing in ROUTINGS:
        plays = _PLAYS[routing]
        samples = np.zeros_like(both)
        for channel, speaker in enumerate(SPEAKERS):
            if speaker in plays:
                samples[:, channel] = both[:, channel]
        samples.flags.writeable = False
        verdict = precheck(samples, sample_rate, limits, history)
        if not verdict.plays:
            raise RoutedSignalRefused(routing, verdict)
        routed[routing] = RoutedDrive(
            set_id=set_id,
            repeat=repeat,
            routing=routing,
            samples=samples,
            references=MappingProxyType({speaker: references[speaker] for speaker in plays}),
            verdict=verdict,
        )

    played = list(history)
    for routing in order:
        verdict = precheck(routed[routing].samples, sample_rate, limits, played)
        if not verdict.plays:
            raise RoutedSignalRefused(routing, verdict)
        played = list(verdict.projected)
    return routed


def record_sum_test_take(routed: RoutedDrive, **take: Any) -> str:
    """Play one routed version as a take (`measurement.record_take`, with the same
    keywords), keeping its `sum_test` table in the manifest, and return the take ID.

    The pre-check runs again on the final channels from the session's history
    before anything plays; a refusal raises `TakeFailed('refused', ...)` and lists
    nothing."""
    if "sum_test" in take:
        raise TypeError("the sum_test table comes from the routed drive")
    return record_take(np.array(routed.samples), sum_test=routed.manifest_table(), **take)


@dataclass(frozen=True)
class SumTestSet:
    """The takes the manifest lists for one repeat of one sum test set.

    `takes` maps each routing recorded to its take ID, in manifest order;
    `references` each speaker's `speaker_reference`, the same in every take of the
    set that feeds it. `complete` once all three routings are listed."""

    set_id: str
    repeat: int
    stimulus: str
    position: str
    level: str
    takes: dict[str, str] = field(default_factory=dict)
    references: dict[str, str] = field(default_factory=dict)

    @property
    def complete(self) -> bool:
        return set(self.takes) == set(ROUTINGS)


def sum_test_sets(*, manifest: Path = MANIFEST_PATH) -> list[SumTestSet]:
    """Every sum test set and repeat the manifest lists, in the order its first take
    appears, with its takes paired by routing.

    Raises `SumTestError` for a take whose `sum_test` table is malformed, a routing
    listed twice in one set and repeat, takes of one set and repeat whose stimulus,
    position or level differ, or a speaker whose samples differ between them."""
    manifest = Path(manifest)
    if not manifest.exists():
        return []
    with manifest.open("rb") as file:
        listed = tomllib.load(file).get("take", [])
    sets: dict[tuple[str, int], SumTestSet] = {}
    for entry in listed:
        table = entry.get("sum_test")
        if table is None:
            continue
        take_id = entry.get("id")
        where = f"{manifest}: take {take_id!r}"
        set_id, repeat, routing = (table.get(key) for key in ("set", "repeat", "routing"))
        if not isinstance(set_id, str) or not isinstance(repeat, int) or routing not in ROUTINGS:
            raise SumTestError(f"{where} has a malformed sum_test table {table!r}")
        expected = {f"{speaker}_sha256" for speaker in _PLAYS[routing]}
        given = set(table) - {"set", "repeat", "routing"}
        if given != expected:
            raise SumTestError(
                f"{where}: a {routing} take names {sorted(expected)}, not {sorted(given)}"
            )
        key = (set_id, repeat)
        found = sets.get(key)
        if found is None:
            found = sets[key] = SumTestSet(
                set_id, repeat, entry["stimulus"], entry["position"], entry["level"]
            )
        name = f"sum test set {set_id!r} repeat {repeat}"
        if routing in found.takes:
            raise SumTestError(
                f"{where}: {name} lists the {routing} routing twice "
                f"(also take {found.takes[routing]!r})"
            )
        for what in ("stimulus", "position", "level"):
            if entry[what] != getattr(found, what):
                raise SumTestError(
                    f"{where}: {name} has {what} {entry[what]!r}, "
                    f"not {getattr(found, what)!r} as its other takes"
                )
        for speaker in _PLAYS[routing]:
            reference = table[f"{speaker}_sha256"]
            known = found.references.setdefault(speaker, reference)
            if reference != known:
                raise SumTestError(
                    f"{where}: the {speaker} speaker's samples differ from those in the other "
                    f"takes of {name}, so they cannot be paired"
                )
        found.takes[routing] = take_id
    return list(sets.values())
