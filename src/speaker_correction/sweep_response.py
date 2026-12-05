"""The impulse response a recorded sweep take holds, referenced to playback (D-08, P-34).

`extract_sweep_response` reads a take by its ID from the take manifest and its data
folder. The take must have been recorded from a `sweep_stimulus.SweepStimulus`: its
stimulus is the sweep's reference, its saved drive is the exact speaker channels
that played, and the drive's playback table names the sweep's frames on the playback
clock (`sweep_start_frame`, `sweep_end_frame`). These three are checked against each
other before anything is computed: the drive is made again from the reference and
must match the saved drive, within one 24-bit step, inside the sweep's window, and be
silent outside it. A take whose window or drive does not match its reference is
refused with `SweepWindowError`.

`extract_marker_response` does the same for one sweep marker of a long take
(`long_take`): the marker plan says where its block lies in the drive, the playback
table names its sweep as `<marker>_start_frame` and `<marker>_end_frame`, and the
drive's block must be what the plan's marker reference makes.

The recording must already be on the playback grid: an input of the take on the
playback clock (the timing mic through the AudioBox), whose timing says at which of
its samples playback began (`playback_starts_at`), or samples the caller has put on
that grid (the UMIK-1 after the P-34 alignment step), with the index at which
playback began. The common timing reference is the playback clock: lag 0 of the
impulse response is the moment a drive frame went out, so a response's first
arrival is its delay after playback, the same for every take and every mic.

The response is the recording divided by the exact sweep that played, frequency by
frequency, over the sweep and the `response_frames` that follow it (by default the
take's tail of silence). Its units are `RESPONSE_UNITS`: mic full scale per drive
full scale, so a response does not depend on the level the sweep played at, as long
as the speakers are linear there. The drive's original metadata (its level, routing
and playback table) comes back with it, so a caller comparing responses can check the
levels they were measured at against a common prescribed drive reference (A-01).

What the result reports instead of refusing:

- `missing_frames`: frames of the analysed span the recording does not cover, or
  holds as a non-finite number. They are taken as silence.
- `clipped_frames`: frames of the analysed span at the recording's full scale.
- `resolved`: which frequencies the sweep can resolve, where its energy per octave
  is within `RESOLUTION_DB` of its median over its range; `unresolved_bands_hz`
  names the others. The response holds next to nothing there.

`problems` lists these in words; a response with none is `usable`. Nothing here
plays or records.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from speaker_correction.log_sweep import LogSweep, log_sweep_waveform
from speaker_correction.measurement import SPEAKERS
from speaker_correction.sweep_stimulus import SWEEP, sweep_from_reference
from speaker_correction.takes import (
    DATA_FOLDER,
    DRIVE_FULL_SCALE,
    MANIFEST_PATH,
    Drive,
    Scalar,
    Take,
    load_take,
)

RESPONSE_UNITS = "mic full scale per drive full scale"
"""The units of every impulse response here: a mic sample at its full scale (1.0)
answering to a drive sample at its full scale (1.0)."""

TIMING_REFERENCE = "playback clock"
"""Lag 0 of every impulse response is the moment a drive frame went out on the
playback clock."""

RESOLUTION_DB = 20.0
"""A frequency is resolved where the sweep's energy per octave there is at most this
far below its median over the sweep's range."""

REGULARIZATION_DB = 40.0
"""How far below the sweep's typical energy per octave the division is regularized,
so frequencies the sweep hardly plays are not amplified."""

_FULL_SCALES = {np.dtype(np.int16): 2**15, np.dtype(np.int32): 2**23}
"""Native mic samples: int16 for 16-bit PCM, int32 holding 24-bit values."""


class SweepWindowError(ValueError):
    """A take's sweep reference, drive and sweep window do not match, so no response
    can be referenced to its playback."""


class NotOnPlaybackGrid(ValueError):
    """The recording is not on the playback grid: where playback began in it is
    not known."""


@dataclass(frozen=True, eq=False)
class SweepResponse:
    """The impulse response of one sweep take, referenced to playback.

    `impulse_response[k]` is the response `k` frames after a drive frame went out on
    the playback clock (`TIMING_REFERENCE`), in `units`. `sweep_frames` is where the
    sweep played on that clock and `analysed_frames` the span of recording divided by
    it. `sweep`, `reference` and `speakers` say what played; `drive` is the take's
    drive with its original metadata (level, routing, playback table).

    `frequencies_hz` are the frequencies of the division and `resolved` says which
    of them the sweep resolves. `missing_frames` and `clipped_frames` count the
    analysed frames the recording lacks or holds at full scale."""

    take_id: str
    role: str | None
    reference: str
    sweep: LogSweep
    speakers: tuple[str, ...]
    sample_rate: int
    impulse_response: np.ndarray
    units: str
    timing_reference: str
    sweep_frames: tuple[int, int]
    analysed_frames: tuple[int, int]
    drive: Drive
    frequencies_hz: np.ndarray
    resolved: np.ndarray
    missing_frames: int
    clipped_frames: int
    marker: str | None = None

    @property
    def drive_level(self) -> Mapping[str, Scalar]:
        """The level the drive was checked at, as the manifest keeps it."""
        return self.drive.level

    @property
    def sweep_level_dbfs(self) -> float:
        """The sweep's RMS level as its reference names it (the padding excluded)."""
        return self.sweep.level_dbfs

    @property
    def resolved_band_hz(self) -> tuple[float, float]:
        """The lowest and highest frequency the sweep resolves."""
        found = self.frequencies_hz[self.resolved]
        return (float(found[0]), float(found[-1]))

    @property
    def unresolved_bands_hz(self) -> tuple[tuple[float, float], ...]:
        """Each run of frequencies the sweep does not resolve, (lowest, highest)."""
        bands = []
        start = None
        for index, ok in enumerate(self.resolved):
            if not ok and start is None:
                start = index
            elif ok and start is not None:
                bands.append((start, index - 1))
                start = None
        if start is not None:
            bands.append((start, len(self.resolved) - 1))
        f = self.frequencies_hz
        return tuple((float(f[a]), float(f[b])) for a, b in bands)

    @property
    def problems(self) -> tuple[str, ...]:
        """What makes the response doubtful, in words."""
        found = []
        frames = self.analysed_frames[1] - self.analysed_frames[0]
        if self.missing_frames:
            found.append(
                f"{self.missing_frames} of {frames} analysed frames are missing from the "
                "recording and were taken as silence"
            )
        if self.clipped_frames:
            found.append(
                f"{self.clipped_frames} of {frames} analysed frames are clipped at the "
                "recording's full scale"
            )
        return tuple(found)

    @property
    def usable(self) -> bool:
        """Whether nothing is missing or clipped."""
        return not self.problems


def extract_sweep_response(
    take_id: str,
    *,
    role: str | None = None,
    recording: np.ndarray | None = None,
    playback_starts_at: int | None = None,
    full_scale: float | None = None,
    response_frames: int | None = None,
    manifest: Path = MANIFEST_PATH,
    data_folder: Path = DATA_FOLDER,
) -> SweepResponse:
    """The playback-referenced impulse response of sweep take `take_id`.

    Give either `role`, an input of the take on the playback clock, or `recording`,
    one channel of samples already on the playback grid with `playback_starts_at`,
    the index in it at which the drive's first frame went out. Integer samples are
    native mic samples (int16, or int32 holding 24 bits); floats are at `full_scale`
    (1.0 by default). A float recording that was resampled may have lost its clipped
    peaks' flat tops, so its clipping is read only where it reaches full scale.

    `response_frames` is the length of the response (the take's tail of silence
    after the sweep by default). Raises `SweepWindowError` when the take's reference,
    drive and sweep window do not match, `NotOnPlaybackGrid` when the input is not on
    the playback clock, and ValueError for other arguments it cannot use.
    """
    take = load_take(take_id, manifest=manifest, data_folder=data_folder)
    if (role is None) == (recording is None):
        raise ValueError("give the input's role or a recording on the playback grid, not both")
    drive = take.drive
    if drive is None:
        raise SweepWindowError(f"take {take_id!r} kept no drive, so it has no sweep to divide by")
    try:
        sweep, options = sweep_from_reference(take.stimulus)
    except ValueError as error:
        raise SweepWindowError(f"take {take_id!r}: its stimulus is not a sweep: {error}") from error
    window, lead, tail = _check_window(take_id, sweep, options, drive)
    return _divide(
        take,
        take.stimulus,
        sweep,
        options,
        window,
        tail,
        role=role,
        recording=recording,
        playback_starts_at=playback_starts_at,
        full_scale=full_scale,
        response_frames=response_frames,
        marker=None,
    )


def extract_marker_response(
    take_id: str,
    marker: str,
    *,
    role: str | None = None,
    recording: np.ndarray | None = None,
    playback_starts_at: int | None = None,
    full_scale: float | None = None,
    response_frames: int | None = None,
    manifest: Path = MANIFEST_PATH,
    data_folder: Path = DATA_FOLDER,
) -> SweepResponse:
    """The playback-referenced impulse response of sweep marker `marker` (`marker00`,
    `marker01`, ...) of long take `take_id` (`long_take.record_long_take`).

    As `extract_sweep_response`, over the marker's own block. Its sweep's window is
    the drive's playback table's `<marker>_start_frame` and `<marker>_end_frame`,
    which must be where the take's marker plan puts it, and the drive's block (the
    silence before, the sweep, the silence after) must match what the plan's marker
    reference makes, within one 24-bit step. Lag 0 is the moment a drive frame went
    out on the playback clock, counted from the marker's sweep's first frame.
    `response_frames` is the reference's silence after the sweep by default.
    Raises `SweepWindowError` for a take with no such marker, or whose drive does
    not hold it where its plan puts it.
    """
    # Imported here: long_take imports the modules this one is imported with.
    from speaker_correction.long_take import take_marker_plan

    take = load_take(take_id, manifest=manifest, data_folder=data_folder)
    if (role is None) == (recording is None):
        raise ValueError("give the input's role or a recording on the playback grid, not both")
    drive = take.drive
    if drive is None:
        raise SweepWindowError(f"take {take_id!r} kept no drive, so it has no marker to divide by")
    try:
        plan = take_marker_plan(take)
    except ValueError as error:
        raise SweepWindowError(f"take {take_id!r}: {error}") from error
    if marker not in plan.ids:
        raise SweepWindowError(f"take {take_id!r} has markers {plan.ids}, not {marker!r}")
    sweep, options = sweep_from_reference(plan.reference)
    frame = plan.frames[plan.ids.index(marker)]
    window, tail = _check_marker_window(take_id, marker, frame, sweep, options, drive)
    return _divide(
        take,
        plan.reference,
        sweep,
        options,
        window,
        tail,
        role=role,
        recording=recording,
        playback_starts_at=playback_starts_at,
        full_scale=full_scale,
        response_frames=response_frames,
        marker=marker,
    )


def _divide(
    take: Take,
    reference: str,
    sweep: LogSweep,
    options: Mapping,
    window: tuple[int, int],
    tail: int,
    *,
    role: str | None,
    recording: np.ndarray | None,
    playback_starts_at: int | None,
    full_scale: float | None,
    response_frames: int | None,
    marker: str | None,
) -> SweepResponse:
    """The response to the sweep that played at `window` on the playback clock, read
    from the take's input `role` or from `recording`; `tail` is the silence after
    the sweep, the response's default length."""
    take_id = take.take_id
    drive = take.drive
    assert drive is not None
    rate = drive.sample_rate

    if role is not None:
        if playback_starts_at is not None or full_scale is not None:
            raise ValueError("a take's input says itself where playback began and its scale")
        item = take.input(role)
        if "playback_starts_at" not in item.timing:
            raise NotOnPlaybackGrid(
                f"take {take_id!r} input {role!r} is on the {item.settings.get('clock')!r} "
                "clock, not the playback clock: put it on the playback grid first (P-34)"
            )
        if item.sample_rate != rate:
            raise NotOnPlaybackGrid(
                f"take {take_id!r} input {role!r} is at {item.sample_rate} Hz, the drive at {rate}"
            )
        samples = item.samples
        playback_starts_at = int(item.timing["playback_starts_at"])
    else:
        samples = np.asarray(recording)
        if playback_starts_at is None or isinstance(playback_starts_at, bool):
            raise NotOnPlaybackGrid(
                "a recording on the playback grid comes with playback_starts_at, the index "
                "at which the drive's first frame went out"
            )
        playback_starts_at = int(playback_starts_at)
    signal, scale = _one_channel(samples, full_scale)

    if response_frames is None:
        response_frames = tail
    if isinstance(response_frames, bool) or int(response_frames) != response_frames:
        raise ValueError(f"response_frames is a whole number of frames, not {response_frames}")
    response_frames = int(response_frames)
    if response_frames < 1:
        raise ValueError(
            f"take {take_id!r}: give response_frames of 1 or more (its tail is {tail} frames)"
        )

    sweep_start, sweep_end = window
    length = sweep_end - sweep_start
    span = length + response_frames
    into = sweep_start - int(drive.playback["start_frame"])
    segment, missing, clipped = _segment(signal, scale, playback_starts_at + into, span)

    speakers = options["speakers"]
    played = drive.as_played()[into : into + length, SPEAKERS.index(speakers[0])]
    size = 1 << (span + length - 1).bit_length()
    frequencies = np.fft.rfftfreq(size, 1 / rate)
    spectrum = np.fft.rfft(played, size)
    power = np.abs(spectrum) ** 2
    density = power * frequencies
    inside = (frequencies >= sweep.start_hz) & (frequencies <= sweep.stop_hz)
    typical = float(np.median(density[inside]))
    resolved = (frequencies > 0) & (density >= typical * 10 ** (-RESOLUTION_DB / 10))
    floor = np.full_like(power, np.inf)
    floor[1:] = typical * 10 ** (-REGULARIZATION_DB / 10) / frequencies[1:]
    response = np.fft.rfft(segment, size) * np.conj(spectrum) / (power + floor)
    impulse = np.fft.irfft(response, size)[:response_frames]
    impulse.flags.writeable = False
    frequencies.flags.writeable = False
    resolved.flags.writeable = False

    return SweepResponse(
        take_id=take_id,
        role=role,
        reference=reference,
        sweep=sweep,
        speakers=tuple(speakers),
        sample_rate=rate,
        impulse_response=impulse,
        units=RESPONSE_UNITS,
        timing_reference=TIMING_REFERENCE,
        sweep_frames=window,
        analysed_frames=(sweep_start, sweep_start + span),
        drive=drive,
        frequencies_hz=frequencies,
        resolved=resolved,
        missing_frames=missing,
        clipped_frames=clipped,
        marker=marker,
    )


def _check_window(
    take_id: str, sweep: LogSweep, options: Mapping, drive: Drive
) -> tuple[tuple[int, int], int, int]:
    """The sweep's frames on the playback clock, the lead and the tail in frames,
    once the drive and its playback table are checked against the reference."""
    where = f"take {take_id!r}"
    rate = drive.sample_rate
    lead = round(options["lead_s"] * rate)
    tail = round(options["tail_s"] * rate)
    length = round(sweep.duration_s * rate)
    frames = len(drive.samples)
    if options["sample_rate"] == rate and frames != lead + length + tail:
        raise SweepWindowError(
            f"{where}: the drive is {frames} frames; its reference makes {lead + length + tail}"
        )
    window = _check_sweep_block(where, SWEEP, lead, sweep, options, drive)
    return window, lead, tail


def _check_marker_window(
    take_id: str, marker: str, frame: int, sweep: LogSweep, options: Mapping, drive: Drive
) -> tuple[tuple[int, int], int]:
    """The marker's sweep's frames on the playback clock and the silence after it in
    frames, once the drive's block and its playback table are checked against the
    marker's reference and `frame`, where the plan puts its sweep in the drive."""
    where = f"take {take_id!r} marker {marker!r}"
    window = _check_sweep_block(where, marker, frame, sweep, options, drive)
    return window, round(options["tail_s"] * drive.sample_rate)


def _check_sweep_block(
    where: str, name: str, into: int, sweep: LogSweep, options: Mapping, drive: Drive
) -> tuple[int, int]:
    """The frames on the playback clock of sweep `name`, which the reference puts
    `into` frames into the drive, once the drive's playback table and its block (the
    reference's silence before, the sweep and the silence after) are checked."""
    rate = drive.sample_rate
    if options["sample_rate"] != rate:
        raise SweepWindowError(
            f"{where}: the reference is at {options['sample_rate']} Hz, the drive at {rate}"
        )
    playback = drive.playback
    keys = ("start_frame", "end_frame", f"{name}_start_frame", f"{name}_end_frame")
    if any(not isinstance(playback.get(key), int) for key in keys):
        raise SweepWindowError(f"{where}: the drive's playback table lacks {', '.join(keys)}")
    start, end, sweep_start, sweep_end = (int(playback[key]) for key in keys)
    lead = round(options["lead_s"] * rate)
    tail = round(options["tail_s"] * rate)
    length = round(sweep.duration_s * rate)
    frames = len(drive.samples)
    if (sweep_start - start, sweep_end - sweep_start) != (into, length):
        raise SweepWindowError(
            f"{where}: the sweep window is playback frames {sweep_start} to {sweep_end} with "
            f"playback from {start}; its reference puts the sweep at {start + into} to "
            f"{start + into + length}"
        )
    if sweep_end > end:
        raise SweepWindowError(
            f"{where}: playback ended at frame {end}, before the sweep's end at {sweep_end}"
        )
    if not 0 <= into - lead or into + length + tail > frames:
        raise SweepWindowError(
            f"{where}: the sweep's block, drive frames {into - lead} to {into + length + tail}, "
            f"is not within the drive's {frames}"
        )
    speakers = tuple(options["speakers"])
    if not speakers or any(name not in SPEAKERS[: drive.samples.shape[1]] for name in speakers):
        raise SweepWindowError(f"{where}: the reference names speakers {speakers}")

    waveform = log_sweep_waveform(sweep, rate)
    waveform = waveform * 10 ** (sweep.level_dbfs / 20) / math.sqrt(np.mean(waveform**2))
    first = into - lead
    expected = np.zeros((lead + length + tail, drive.samples.shape[1]))
    for speaker in speakers:
        expected[lead : lead + length, SPEAKERS.index(speaker)] = waveform
    block = drive.samples[first : first + len(expected)]
    off = np.abs(block - np.rint(expected * DRIVE_FULL_SCALE))
    if off.max() > 1:
        frame = first + int(np.argmax(off.max(axis=1)))
        raise SweepWindowError(
            f"{where}: the saved drive differs from the sweep its reference makes, first by "
            f"{int(off.max())} steps of 24 bits at drive frame {frame}"
        )
    return (sweep_start, sweep_end)


def _one_channel(samples: np.ndarray, full_scale: float | None) -> tuple[np.ndarray, float]:
    """The recording as one channel, and its full scale in its own units."""
    if samples.ndim == 2 and samples.shape[1] == 1:
        samples = samples[:, 0]
    if samples.ndim != 1 or samples.size == 0:
        raise ValueError(f"a recording is one channel of samples, not shape {samples.shape}")
    if np.issubdtype(samples.dtype, np.integer):
        if samples.dtype not in _FULL_SCALES:
            raise ValueError(f"integer samples are int16 or int32 (24 bits), not {samples.dtype}")
        if full_scale is not None:
            raise ValueError("native integer samples carry their own full scale")
        return samples, float(_FULL_SCALES[samples.dtype])
    if not np.issubdtype(samples.dtype, np.floating):
        raise ValueError(f"a recording holds integer or float samples, not {samples.dtype}")
    scale = 1.0 if full_scale is None else float(full_scale)
    if not (math.isfinite(scale) and scale > 0):
        raise ValueError(f"full_scale is a positive number, not {full_scale}")
    return samples, scale


def _segment(
    signal: np.ndarray, scale: float, first: int, span: int
) -> tuple[np.ndarray, int, int]:
    """`span` samples of the recording from index `first`, in full-scale units, with
    the count of samples missing (taken as 0) and of samples at full scale."""
    segment = np.zeros(span)
    lo, hi = max(first, 0), min(first + span, len(signal))
    present = signal[lo:hi] if hi > lo else signal[:0]
    if np.issubdtype(signal.dtype, np.integer):
        values = present.astype(np.float64) / scale
        clipped = int(np.count_nonzero((present <= -scale) | (present >= scale - 1)))
        finite = np.ones(len(present), dtype=bool)
    else:
        values = present.astype(np.float64) / scale
        finite = np.isfinite(values)
        clipped = int(np.count_nonzero(finite & (np.abs(values) >= 1.0)))
        values = np.where(finite, values, 0.0)
    if hi > lo:
        segment[lo - first : hi - first] = values
    missing = span - len(present) + int(np.count_nonzero(~finite))
    return segment, missing, clipped
