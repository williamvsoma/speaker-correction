"""Each speaker's first arrival at the reference position, read from the two
reference sweeps on the playback clock, and the delay that aligns them (D-05,
P-33, P-34).

`measure_speaker_timing` reads two takes by ID from the take manifest and the data
folder: the left speaker's reference sweep and the right speaker's, both recorded
at the reference position (`T0`) from a `sweep_stimulus.SweepStimulus`. Each take
is checked as `sweep_response.extract_sweep_response` checks it: its stimulus is a
sweep, its saved drive is the exact sweep that reference makes, the drive's
playback table names where the sweep played on the playback clock, and the mic
heard it whole, neither missing nor clipped. The left take must have played the
sweep through the left speaker alone and the right take through the right alone.

The mic input read is `role` (the measurement mic by default), whose timing names
where on its samples the drive's first frame went out (`playback_starts_at`). The
recording from there on is divided by the exact sweep that played
(`sweep_response.extract_sweep_response`), so lag 0 of the response is the moment
the drive went out on the playback clock, the same reference for both takes however
late each recording started. `playback_grid` is not used here: the input is already
on the playback clock, and a short reference sweep holds no markers to place it.
The Stage 1 function `alignment.first_arrival` reads the speaker's first arrival
from that response, and `alignment.align_speakers` then gives the delay for each
speaker's drive that makes its first arrival match the later one: the nearer
speaker is delayed, the farther not at all.

Only an input on the playback clock can be read here: the XLR mic of the shared-clock
fallback, or the timing mic beside the UMIK-1 (`role="timing"`). The UMIK-1 on its own
clock is refused, since a short reference sweep holds no markers to put it on the grid.

A take that cannot give a timing is refused with `UnusableReference`. Nothing here
plays or records.
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from speaker_correction.alignment import align_speakers, first_arrival
from speaker_correction.measurement import MEASUREMENT
from speaker_correction.sweep_response import (
    TIMING_REFERENCE,
    NotOnPlaybackGrid,
    SweepWindowError,
    extract_sweep_response,
)
from speaker_correction.takes import DATA_FOLDER, MANIFEST_PATH, TakeError, load_take

RESULT_FOLDER = Path("results") / "real-speaker-timing"
"""Where the command writes `result.json`, relative to the top of the checkout."""

RESULT_FILE = "result.json"

MEASURED_TABLE = "speaker_timing"
"""The table of `rig/measured.toml` the sitting commits the timing to."""

MIN_AFTER_SWEEP_S = 0.05
"""How long the recording must run on after the sweep's last frame went out, in
seconds: 2400 frames at 48 kHz, the travel time over 17 m."""

MIN_PEAK_RATIO = 20.0
"""How far the response's strongest peak must stand above its median magnitude
(26 dB) for the take to hold a first arrival. A mic that heard only its own
noise gives about 6. A starting value, to be checked on the rig."""

TIE = "tie"
"""`nearer` when both first arrivals fall on the same sample."""


class UnusableReference(ValueError):
    """A reference sweep take cannot give its speaker's first arrival on the
    playback clock."""


@dataclass(frozen=True)
class SpeakerTiming:
    """The two speakers' first arrivals at `reference_position` and their delays.

    Arrivals are in samples (and seconds) after the drive frame went out on the
    playback clock (`timing_reference`), read from mic input `role`. `nearer` is
    "left", "right" or "tie". The delays are what each speaker's drive is delayed
    by so both first arrivals meet there: the nearer speaker's is the difference,
    the other's 0."""

    reference_position: str
    left_take: str
    right_take: str
    role: str
    sample_rate: int
    timing_reference: str
    left_arrival_samples: int
    right_arrival_samples: int
    left_arrival_seconds: float
    right_arrival_seconds: float
    nearer: str
    left_delay_samples: int
    right_delay_samples: int

    def measured_lines(self) -> list[str]:
        """The `[speaker_timing]` table for `rig/measured.toml`."""
        return [
            f"[{MEASURED_TABLE}]",
            f"reference_position = {json.dumps(self.reference_position)}",
            f"left_arrival_samples = {self.left_arrival_samples}",
            f"right_arrival_samples = {self.right_arrival_samples}",
            f"left_delay_samples = {self.left_delay_samples}",
            f"right_delay_samples = {self.right_delay_samples}",
        ]


def measure_speaker_timing(
    left_take: str,
    right_take: str,
    *,
    role: str = MEASUREMENT,
    manifest: Path = MANIFEST_PATH,
    data_folder: Path = DATA_FOLDER,
) -> SpeakerTiming:
    """The speakers' first arrivals and delays from the left speaker's reference
    sweep `left_take` and the right speaker's `right_take`, read from mic input
    `role`. UnusableReference for a pair of takes that cannot give them."""
    if left_take == right_take:
        raise UnusableReference(
            f"the left and right reference sweeps are two takes, not {left_take!r} twice"
        )
    arrivals = {}
    positions = {}
    rates = {}
    for speaker, take_id in (("left", left_take), ("right", right_take)):
        positions[speaker], rates[speaker], arrivals[speaker] = _first_arrival(
            speaker, take_id, role, manifest, data_folder
        )
    if positions["left"] != positions["right"]:
        raise UnusableReference(
            f"the reference sweeps were taken at different positions: {left_take!r} at "
            f"{positions['left']!r}, {right_take!r} at {positions['right']!r}"
        )
    if rates["left"] != rates["right"]:
        raise UnusableReference(
            f"the reference sweeps are at {rates['left']} and {rates['right']} Hz"
        )
    position, rate = positions["left"], rates["left"]
    left, right = arrivals["left"], arrivals["right"]
    left_delay, right_delay = align_speakers({position: (left, right)}, position)
    nearer = TIE if left == right else ("left" if left < right else "right")
    return SpeakerTiming(
        reference_position=position,
        left_take=left_take,
        right_take=right_take,
        role=role,
        sample_rate=rate,
        timing_reference=TIMING_REFERENCE,
        left_arrival_samples=left,
        right_arrival_samples=right,
        left_arrival_seconds=left / rate,
        right_arrival_seconds=right / rate,
        nearer=nearer,
        left_delay_samples=left_delay,
        right_delay_samples=right_delay,
    )


def write_speaker_timing(timing: SpeakerTiming, folder: Path) -> Path:
    """Write `timing` as `result.json` in `folder` and return its path."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / RESULT_FILE
    path.write_text(json.dumps(asdict(timing), indent=2) + "\n", encoding="utf-8")
    return path


def _first_arrival(
    speaker: str, take_id: str, role: str, manifest: Path, data_folder: Path
) -> tuple[str, int, int]:
    """The take's position, sample rate and `speaker`'s first arrival on the
    playback clock, once the take is checked as a usable reference sweep."""
    where = f"the {speaker} reference sweep {take_id!r}"
    try:
        take = load_take(take_id, manifest=manifest, data_folder=data_folder)
        item = take.input(role)
    except (TakeError, KeyError) as error:
        raise UnusableReference(f"{where}: {error}") from error
    origin = item.timing.get("playback_starts_at")
    if origin is None:
        raise UnusableReference(
            f"{where}: input {role!r} ({item.mic}) is on its own clock, not the playback "
            "clock, and a reference sweep holds no markers to place it; read an input on "
            "the playback clock (the XLR mic, or --role timing)"
        )
    drive = take.drive
    if drive is None:
        raise UnusableReference(f"{where}: it kept no drive, so it has no sweep to time")
    try:
        # A capture as long as the drive loses the end of the tail to the output's
        # latency: the response is read over what was recorded after the sweep.
        sweep_end = int(drive.playback["sweep_end_frame"]) - int(drive.playback["start_frame"])
        recorded = min(len(item.samples) - int(origin), len(drive.samples))
        after = recorded - sweep_end
        margin = round(MIN_AFTER_SWEEP_S * drive.sample_rate)
        if after < margin:
            raise ValueError(
                f"the recording ends {after} frames after the sweep; it needs {margin} "
                "to hear the sweep's end arrive"
            )
        response = extract_sweep_response(
            take_id,
            role=role,
            response_frames=after,
            manifest=manifest,
            data_folder=data_folder,
        )
    except (SweepWindowError, NotOnPlaybackGrid, KeyError, TypeError, ValueError) as error:
        raise UnusableReference(f"{where}: {error}") from error
    if response.speakers != (speaker,):
        raise UnusableReference(
            f"{where} played through {'+'.join(response.speakers)}, not the {speaker} speaker alone"
        )
    if not response.usable:
        raise UnusableReference(f"{where}: {'; '.join(response.problems)}")
    magnitude = np.abs(response.impulse_response)
    ratio = float(magnitude.max() / max(float(np.median(magnitude)), np.finfo(float).tiny))
    if not ratio >= MIN_PEAK_RATIO:
        raise UnusableReference(
            f"{where} holds no first arrival: its response peaks {ratio:.1f} times its "
            f"median, under {MIN_PEAK_RATIO:g}"
        )
    try:
        arrival = first_arrival(response.impulse_response)
    except ValueError as error:
        raise UnusableReference(f"{where}: {error}") from error
    return take.position, int(response.sample_rate), arrival
