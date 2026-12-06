"""Recorded takes as Stage 1 fit inputs, through the take manifest (D-19, D-23,
D-31, P-34, ADR 0004).

The Stage 1 fits (`forward_model.fit_forward_model`, `linear_baseline`) read
takes that pair a source `x` (speakers, frames) with mic samples `y` (frames,) at
a `position`, and declare their portion (`portions.Take`). Generated takes
(`simulated_takes.SimulatedTake`) are one source of them; `load_recorded_takes`
is the other: it reads takes named by their IDs in the take manifest,
`rig/takes.toml`, from the shared data folder, and gives each as a
`RecordedTake` the same fits read.

For each ID, before any FLAC is opened, the manifest entry is read: a
`locked_test` take is refused (`portions.LockedTestClosed`, D-31), and so is a
near-field take (a `close-up-...` position, read by `bass_rolloff`), which is
not at a listening position. Then every recording of the take is read and its
checksum checked (`takes.load_take`), and its references are resolved:

- the exact drive that played (24-bit, 48 kHz, passed by the pre-check), its
  routing to the two speakers and where it played on the playback clock;
- the capture table and its rate, the mic input read and its clock;
- the position, level, day, session (the capture table's `session`, when it
  names one) and source (the stimulus reference; none for a generated sweep);
- a sweep take's sweep, and a long take's marker plan with every marker's
  sweep, checked against the saved drive (`sweep_response`), so a stimulus
  reference that does not make the drive is refused.

The mic input is put on the playback grid by `playback_grid`
(`prepare_playback_grid_take`), so sample `i` of `y` and frame `i` of `x` are
the same playback-grid position: frame `i` of the drive left the interface at
grid position `i`. How it is put there is the alignment mode, an input (tests
give it as a fixture) or, on real takes, `alignment.mode` in
`rig/measured.toml`, which is refused while it is missing:

- `two-mic`: the measurement mic (the UMIK-1) is on its own clock and is
  resampled onto the grid by its take's clock map (`playback_clock.ClockFit`),
  supplied per take (D-19, P-34);
- `shared-clock`: the measurement mic records through the interface, on the
  playback clock, at its capture origin (the XLR fallback, D-19).

Only the usable span reaches the fit: the grid positions the input has samples
for, from where playback began. Of a long take, only the stretches its
neighbour-check record `results/neighbour-check/<take-id>.json` accepts
(`accepted_stretches.load_accepted_stretches`); a long take with no record or
no accepted stretch is refused. Each accepted stretch is one `RecordedTake`,
`<take-id>:<start marker>-<end marker>`. The fit takes each as starting from
rest, though the drive played before it; the error that leaves is the room's
response to the frames before the stretch, over its first room-response length.

`RecordedTakes.training` is what a fit reads; `validation` is kept apart, and
each take declares its portion, so the fits refuse a validation take passed to
them (D-31). Nothing here plays or records.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np

from speaker_correction.accepted_stretches import AcceptedStretch, load_accepted_stretches
from speaker_correction.audio_device import MEASUREMENT
from speaker_correction.long_take import MarkerPlan, take_marker_plan
from speaker_correction.playback_clock import ClockFit
from speaker_correction.playback_grid import SAMPLE_RATE, prepare_playback_grid_take
from speaker_correction.portions import LockedTestClosed, Portion
from speaker_correction.portions import Take as StageTake
from speaker_correction.rig import MEASURED_PATH, read_measured
from speaker_correction.sweep_response import (
    SweepWindowError,
    _check_marker_window,
    _check_window,
)
from speaker_correction.sweep_spacing import RESULTS_FOLDER
from speaker_correction.sweep_stimulus import REFERENCE_KIND, sweep_from_reference
from speaker_correction.takes import (
    DATA_FOLDER,
    MANIFEST_PATH,
    Drive,
    Take,
    load_take,
    manifest_entry,
)

ALIGNMENT_MODE_KEY = "alignment.mode"
"""The key in `rig/measured.toml` naming how the measurement mic is aligned."""

TWO_MIC = "two-mic"
"""The UMIK-1 on its own clock, put on the grid by sweep markers (D-19, P-34)."""

SHARED_CLOCK = "shared-clock"
"""The XLR measurement mic through the interface, on the playback clock (D-19)."""

ALIGNMENT_MODES = (TWO_MIC, SHARED_CLOCK)

NEAR_FIELD_PREFIX = "close-up-"
"""The positions of the near-field takes (`bass_rolloff.CLOSE_UP_POSITIONS`)."""

SPEAKERS = ("left", "right")

SWEEP_KIND = "sweep"
"""The kind of sound of a take whose stimulus is a generated sweep."""

MATERIAL_KIND = "material"
"""The kind of sound of any other take: the manifest records no finer kind."""


class NearFieldTake(ValueError):
    """A near-field (close-up) take is not a listening-position fit input."""


class UnusableTake(ValueError):
    """A take's references do not hold together, or it has nothing to fit."""


@dataclass(frozen=True)
class TakeReferences:
    """What a recorded take was resolved from: the manifest entry's references,
    the drive's and the input's files and checksums, and the alignment used."""

    take_id: str
    position: str
    level: str
    day: str
    session: str | None
    stimulus: str
    source: str | None
    portion: Portion
    sample_rate: int
    capture: Mapping[str, Any]
    drive_file: str
    drive_sha256: str
    routing: Mapping[str, int]
    playback: Mapping[str, Any]
    role: str
    mic: str
    input_file: str
    input_sha256: str
    input_clock: str | None
    alignment_mode: str
    clock: ClockFit | None
    markers: MarkerPlan | None
    record: Path | None


@dataclass(frozen=True, eq=False, kw_only=True)
class RecordedTake(StageTake):
    """A recorded take, or one accepted stretch of a long take, as the Stage 1
    fits read it.

    `x` is the drive that played, (2, frames) floats at full scale 1.0, left then
    right; `y` the measurement mic at the same playback-grid positions, at its
    input's full scale 1.0. `span` is those positions, `(start, stop)`, grid
    position 0 being where playback began. `stretch` is the accepted stretch of a
    long take it holds, None for a whole take. `references` is what it was
    resolved from."""

    x: np.ndarray
    y: np.ndarray
    sample_rate: int
    span: tuple[int, int]
    stretch: AcceptedStretch | None = None
    references: TakeReferences = field(repr=False)

    @property
    def frames(self) -> int:
        return self.x.shape[1]


@dataclass(frozen=True)
class RecordedTakes:
    """The loaded takes by portion. `training` is the fit's input; `validation`
    is for choosing settings and never fitted on (D-31)."""

    training: tuple[RecordedTake, ...]
    validation: tuple[RecordedTake, ...]

    @property
    def takes(self) -> tuple[RecordedTake, ...]:
        return (*self.training, *self.validation)


def load_recorded_takes(
    take_ids: Iterable[str],
    *,
    alignment_mode: str | None = None,
    clocks: Mapping[str, ClockFit] | None = None,
    role: str = MEASUREMENT,
    manifest: Path = MANIFEST_PATH,
    data_folder: Path = DATA_FOLDER,
    results_folder: Path = RESULTS_FOLDER,
    measured: Path = MEASURED_PATH,
) -> RecordedTakes:
    """The takes `take_ids` (manifest IDs, each named once) as Stage 1 fit inputs.

    `alignment_mode` is `two-mic` or `shared-clock`; when not given it is read
    from `alignment.mode` in `measured` (`rig.MissingMeasurement` while the rig
    has not committed it). In `two-mic`, `clocks` gives each take's clock map by
    ID. `role` is the input that measures. `results_folder` holds the long
    takes' neighbour-check records.

    Refused, before any FLAC is opened: no ID, an ID named twice, a take the
    manifest does not list (`takes.UnknownTake`), a `locked_test` take
    (`portions.LockedTestClosed`), a near-field take (`NearFieldTake`), an
    unknown alignment mode, a clock map for a take not named or in the
    shared-clock mode. Then, reading each take: a recording missing or changed
    (`takes.TakeError`), and `UnusableTake` for a take without its drive or the
    input `role`, off 48 kHz, a drive not passed by the pre-check or not routed
    to both speakers, a stimulus or marker reference the drive does not match,
    an input not on the clock the mode reads, a two-mic take without its clock
    map, a long take with no neighbour-check record or no accepted stretch, and
    a span with no sample on the grid."""
    if isinstance(take_ids, str):
        raise TypeError(f"give the take IDs as a list, not the one string {take_ids!r}")
    ids = list(take_ids)
    if not ids:
        raise ValueError("no take ID: name the takes to load from the take manifest")
    twice = sorted({i for i in ids if ids.count(i) > 1})
    if twice:
        raise ValueError(f"take IDs {twice} are named more than once")
    mode = alignment_mode
    if mode is None:
        mode = read_measured(ALIGNMENT_MODE_KEY, Path(measured))
    if mode not in ALIGNMENT_MODES:
        raise ValueError(f"the alignment mode is one of {', '.join(ALIGNMENT_MODES)}, not {mode!r}")
    clocks = dict(clocks or {})
    stray = sorted(set(clocks) - set(ids))
    if stray:
        raise ValueError(f"clock maps are given for takes {stray}, which are not loaded")
    if mode == SHARED_CLOCK and clocks:
        raise ValueError(
            "the shared-clock mode reads inputs on the playback clock: they need no clock map"
        )

    entries = {take_id: manifest_entry(take_id, manifest=manifest) for take_id in ids}
    for take_id, entry in entries.items():
        portion = Portion(entry.get("portion"))
        if portion is Portion.LOCKED_TEST:
            raise LockedTestClosed(
                f"take {take_id!r} is in the locked test: it is opened once, through "
                "open_locked_test, after every choice is frozen (D-31), never as a fit input"
            )
        position = str(entry.get("position"))
        if position.startswith(NEAR_FIELD_PREFIX):
            raise NearFieldTake(
                f"take {take_id!r} is a near-field take at {position}: it serves the bass "
                "roll-off (bass_rolloff), not the listening-position fit"
            )

    loaded: list[RecordedTake] = []
    for take_id in ids:
        loaded += _load(
            take_id,
            mode=mode,
            clock=clocks.get(take_id),
            role=role,
            manifest=Path(manifest),
            data_folder=Path(data_folder),
            results_folder=Path(results_folder),
        )
    return RecordedTakes(
        training=tuple(t for t in loaded if t.portion is Portion.TRAINING),
        validation=tuple(t for t in loaded if t.portion is Portion.VALIDATION),
    )


def _load(
    take_id: str,
    *,
    mode: str,
    clock: ClockFit | None,
    role: str,
    manifest: Path,
    data_folder: Path,
    results_folder: Path,
) -> list[RecordedTake]:
    take = load_take(take_id, manifest=manifest, data_folder=data_folder)
    where = f"take {take_id!r}"
    drive = take.drive
    if drive is None:
        raise UnusableTake(f"{where} kept no drive: the fit needs the exact drive that played")
    routing = _check_drive(where, take, drive)
    try:
        item = take.input(role)
    except KeyError as error:
        raise UnusableTake(f"{where} has no {role} input") from error
    rates = {
        "the drive": drive.sample_rate,
        f"the {role} input": item.sample_rate,
        "the capture": take.capture.get("sample_rate", SAMPLE_RATE),
    }
    for name, rate in rates.items():
        if rate != SAMPLE_RATE:
            raise UnusableTake(f"{where}: {name} is at {rate} Hz, not {SAMPLE_RATE} (D-23)")

    on_playback_clock = item.timing.get("playback_starts_at") is not None
    if mode == SHARED_CLOCK and not on_playback_clock:
        raise UnusableTake(
            f"{where}: its {role} input is on its own clock, and the shared-clock mode reads "
            "an input on the playback clock (D-19)"
        )
    if mode == TWO_MIC:
        if on_playback_clock:
            raise UnusableTake(
                f"{where}: its {role} input is on the playback clock, and the two-mic mode "
                "reads the UMIK-1 on its own clock through the take's clock map (D-19)"
            )
        if clock is None:
            raise UnusableTake(
                f"{where}: the two-mic mode needs the take's clock map (fit_playback_clock) "
                "to put its UMIK-1 on the playback grid (P-34)"
            )

    plan = _check_stimulus(where, take, drive)
    grid = prepare_playback_grid_take(
        take_id, clock=clock, role=role, manifest=manifest, data_folder=data_folder
    )
    if grid.full_scale is None:
        raise UnusableTake(f"{where}: its {role} input has no full scale")

    record = None
    start = int(drive.playback["start_frame"])
    if plan is None:
        spans: list[tuple[int, int, AcceptedStretch | None]] = [(0, grid.valid[1], None)]
    else:
        accepted = load_accepted_stretches(
            take_id, results_folder=results_folder, manifest=manifest
        )
        if accepted.reason is not None:
            raise UnusableTake(f"{where} is a long take with nothing accepted: {accepted.reason}")
        record = accepted.record
        spans = [(s.start_frame - start, s.end_frame - start, s) for s in accepted]

    references = TakeReferences(
        take_id=take_id,
        position=take.position,
        level=take.level,
        day=take.day,
        session=_session(where, take),
        stimulus=take.stimulus,
        source=_source(take.stimulus),
        portion=take.portion,
        sample_rate=SAMPLE_RATE,
        capture=take.capture,
        drive_file=str(drive.file),
        drive_sha256=str(drive.sha256),
        routing=MappingProxyType(routing),
        playback=drive.playback,
        role=item.role,
        mic=item.mic,
        input_file=str(item.file),
        input_sha256=str(item.sha256),
        input_clock=None if item.settings.get("clock") is None else str(item.settings["clock"]),
        alignment_mode=mode,
        clock=clock,
        markers=plan,
        record=record,
    )

    played = drive.as_played()
    out = []
    for first, stop, stretch in spans:
        lo, hi = max(first, grid.valid[0], 0), min(stop, grid.valid[1])
        name = take_id if stretch is None else f"{take_id}:{stretch.start}-{stretch.end}"
        if hi <= lo:
            raise UnusableTake(
                f"{where}: {name} covers grid positions {first} to {stop}, and its {role} "
                f"input has samples only from {grid.valid[0]} to {grid.valid[1]}"
            )
        x = np.zeros((len(SPEAKERS), hi - lo))
        end = min(hi, len(played))
        if end > lo:
            for speaker, channel in enumerate(routing.values()):
                x[speaker, : end - lo] = played[lo:end, channel]
        y = grid.segment(lo, hi) / grid.full_scale
        x.flags.writeable = False
        y.flags.writeable = False
        excerpt = (
            take.stimulus if stretch is None else f"{take.stimulus} [{stretch.start}-{stretch.end}]"
        )
        out.append(
            RecordedTake(
                take_id=name,
                source=references.source,
                excerpt=excerpt,
                position=take.position,
                level=take.level,
                kind=SWEEP_KIND if references.source is None else MATERIAL_KIND,
                day=take.day,
                session=references.session,
                portion=take.portion,
                x=x,
                y=y,
                sample_rate=SAMPLE_RATE,
                span=(lo, hi),
                stretch=stretch,
                references=references,
            )
        )
    return out


def _check_drive(where: str, take: Take, drive: Drive) -> dict[str, int]:
    """The drive's channel for each speaker, left then right, once the drive is
    checked to be the one the pre-check passed and its playback table to place it."""
    if drive.level.get("precheck") != "plays":
        raise UnusableTake(
            f"{where}: its drive's level table does not record that the pre-check passed it"
        )
    channels = drive.samples.shape[1]
    routing = {}
    for speaker in SPEAKERS:
        channel = drive.routing.get(speaker)
        if isinstance(channel, bool) or not isinstance(channel, int) or not 0 <= channel < channels:
            raise UnusableTake(
                f"{where}: its drive routes {speaker} to {channel!r}, not one of its "
                f"{channels} channels"
            )
        routing[speaker] = channel
    if len(set(routing.values())) != len(SPEAKERS):
        raise UnusableTake(f"{where}: its drive feeds both speakers from one channel")
    playback = drive.playback
    start, frames = playback.get("start_frame"), playback.get("frames")
    if not isinstance(start, int) or isinstance(start, bool):
        raise UnusableTake(f"{where}: its drive's playback table has no start_frame")
    if frames != len(drive.samples):
        raise UnusableTake(
            f"{where}: its drive's playback table lists {frames} frames, the drive holds "
            f"{len(drive.samples)}"
        )
    return routing


def _check_stimulus(where: str, take: Take, drive: Drive) -> MarkerPlan | None:
    """The long take's marker plan (None for another take), once a sweep take's
    sweep, or every marker's sweep, is checked against the saved drive."""
    try:
        if take.stimulus.split(" ", 1)[0] == REFERENCE_KIND:
            sweep, options = sweep_from_reference(take.stimulus)
            _check_window(take.take_id, sweep, options, drive)
        if not take.markers:
            return None
        plan = take_marker_plan(take)
        if plan.sample_rate != drive.sample_rate or plan.drive_frames != len(drive.samples):
            raise UnusableTake(
                f"{where}: its marker plan is {plan.drive_frames} frames at {plan.sample_rate} Hz, "
                f"its drive {len(drive.samples)} at {drive.sample_rate} Hz"
            )
        sweep, options = sweep_from_reference(plan.reference)
        for marker, frame in zip(plan.ids, plan.frames, strict=True):
            _check_marker_window(take.take_id, marker, frame, sweep, options, drive)
        return plan
    except (SweepWindowError, ValueError) as error:
        if isinstance(error, UnusableTake):
            raise
        raise UnusableTake(f"{where}: its stimulus reference does not hold: {error}") from error


def _session(where: str, take: Take) -> str | None:
    session = take.capture.get("session")
    if session is not None and not (isinstance(session, str) and session):
        raise UnusableTake(f"{where}: its capture table's session is {session!r}, not text")
    return session


def _source(stimulus: str) -> str | None:
    """The source a stimulus reference names: none for a generated sweep."""
    return None if stimulus.split(" ", 1)[0] == REFERENCE_KIND else stimulus
