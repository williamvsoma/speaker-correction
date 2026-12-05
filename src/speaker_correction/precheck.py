"""The playback pre-check: every signal is checked before it plays (P-27).

The peak limit is digital full scale (D-27), for the stored samples and for the
waveform reconstructed from them alike. Each speaker's signal is checked in turn:
its stored sample peak against full scale, then its true peak (P-35, `true_peak`),
then the four sustained levels of its woofer and tweeter bands, the highest fast
(0.8 s) and slow (20 s) average of each, against the four sustained limits (P-28,
`sustained.measure_sustained`). Every limit is checked on its own, so a
sample above full scale fails the true peak too, the waveform passing through it.
A level exactly at its limit passes; no margin is added. Each limit exceeded is
reported as a `Failure`: the channel, the limit (full scale for a peak; the band
and the fast or slow average for a sustained limit), the measured level, the
limit in dBFS and the excess in dB, so the caller can explain a refusal. The four limits are the
agreed starting values (P-28) until William commits the four he measured on his
music to `rig/measured.toml` (Q-24, ADR 0003); `load_sustained_limits` gives
whichever applies, and the check only ever reads them. The check never alters
the signal, and nothing here plays or records.

A stereo signal is one signal per speaker, and each speaker carries its own: the
peaks and all four sustained levels are measured on each channel alone, never on
a sum, mean or mix of the two. A quiet channel cannot hide a violation on the
other, nor can opposite polarity cancel one. The signal plays only if both
speakers' signals pass. More than the two speakers is refused as an error, so a
stereo array with its axes swapped is never read as thousands of short signals.

The averages carry on from one sound to the next and fall during silence
(level-limits.md, The check), so ten sweeps in a row are judged as one long sound.
The caller keeps the playback history: one `SustainedState` per speaker, starting
cold (`cold_state`). `precheck` takes it as `state` and gives, beside the verdict,
the state each speaker would be in after the whole candidate (`Verdict.projected`).
It only projects: the history it was given is never changed, so inspecting or
refusing a sound leaves it as it was. The caller carries forward the projection of
a sound that played in full, `played` for the samples that played when playback
stopped part way, and `advance_silence` for a rest between sounds, as if that
silence had played. `shortest_rest` chooses, with the check, the rest a refused
sound needs. A refused sound adds nothing. The true peak is still checked on each sound alone.
"""

import argparse
import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass, fields
from os import PathLike
from pathlib import Path
from typing import Any

import numpy
import soundfile

from speaker_correction.rig import MEASURED_PATH, MissingMeasurement, read_measured
from speaker_correction.sustained import SustainedLevels, SustainedState, measure_sustained, rest
from speaker_correction.true_peak import true_peak

PlaybackHistory = tuple[SustainedState, ...]
"""Where each speaker's sustained measurement stands after what it has played: one
`SustainedState` per speaker, left (0) then right (1)."""

SPEAKERS = 2
"""The rig's two speakers, left (0) and right (1). A signal holds one channel per
speaker, or one channel for a single speaker."""

FULL_SCALE = 1.0
"""Full scale for floating-point samples: the largest magnitude the converter can
output. Anything larger is cut off."""

WOOFER_FAST_LIMIT_DBFS = -11.0
"""The woofer band's fast (0.8 s) average limit, an RMS level in dBFS: the agreed
starting value (P-28) until it is measured on William's music (Q-24). It lives
here, not in a configuration file, so the agent cannot change it (Q-22)."""

TWEETER_FAST_LIMIT_DBFS = -24.0
"""The tweeter band's fast (0.8 s) average limit, an RMS level in dBFS: the agreed
starting value (P-28), 13 dB below the woofer's, until it is measured on William's
music (Q-24). Kept here for the same reason (Q-22)."""

WOOFER_SLOW_LIMIT_DBFS = -14.0
"""The woofer band's slow (20 s) average limit, an RMS level in dBFS: the agreed
starting value (P-28), 3 dB below its fast limit, until it is measured on
William's music (Q-24). Kept here for the same reason (Q-22)."""

TWEETER_SLOW_LIMIT_DBFS = -27.0
"""The tweeter band's slow (20 s) average limit, an RMS level in dBFS: the agreed
starting value (P-28), 3 dB below its fast limit, until it is measured on
William's music (Q-24). Kept here for the same reason (Q-22)."""


@dataclass(frozen=True)
class SustainedLimits:
    """The four sustained limits, RMS levels in dBFS, one per sustained level
    (`sustained.SustainedLevels`). A level above its limit is refused."""

    woofer_fast: float
    woofer_slow: float
    tweeter_fast: float
    tweeter_slow: float


STARTING_SUSTAINED_LIMITS = SustainedLimits(
    woofer_fast=WOOFER_FAST_LIMIT_DBFS,
    woofer_slow=WOOFER_SLOW_LIMIT_DBFS,
    tweeter_fast=TWEETER_FAST_LIMIT_DBFS,
    tweeter_slow=TWEETER_SLOW_LIMIT_DBFS,
)
"""The agreed starting limits (P-28), used until the four are measured (Q-24)."""

SUSTAINED_LIMITS_TABLE = "sustained_limits"
"""The table of `rig/measured.toml` that holds the four measured limits, each
under its field name and `_dbfs`, as in `sustained_limits.woofer_fast_dbfs`."""


def load_sustained_limits(path: str | PathLike[str] | None = None) -> SustainedLimits:
    """The sustained limits the pre-check compares with.

    `path` is the rig's measured-values file, `rig/measured.toml` when omitted.
    With no `sustained_limits` table in it, these are the agreed starting values
    (P-28). With the table, they are the four William measured on his music
    (Q-24), read from `sustained_limits.woofer_fast_dbfs`, `.woofer_slow_dbfs`,
    `.tweeter_fast_dbfs` and `.tweeter_slow_dbfs`. A table missing one of them
    raises `MissingMeasurement` naming it: three measured values are never
    mixed with a starting one. A value that is not a finite number, or a key
    the table should not hold, raises `ValueError` naming the key. The file is
    only read.
    """
    path = Path(MEASURED_PATH if path is None else path)
    try:
        table: Any = read_measured(SUSTAINED_LIMITS_TABLE, path)
    except MissingMeasurement:
        return STARTING_SUSTAINED_LIMITS
    if not isinstance(table, dict):
        raise ValueError(f"{path}: {SUSTAINED_LIMITS_TABLE} must be a table of four limits")

    names = [field.name for field in fields(SustainedLimits)]
    keys = {f"{name}_dbfs": name for name in names}
    unknown = sorted(set(table) - set(keys))
    if unknown:
        raise ValueError(
            f"{path}: {SUSTAINED_LIMITS_TABLE}.{unknown[0]} is not a sustained limit; "
            f"the table holds {', '.join(keys)}"
        )
    values: dict[str, float] = {}
    for key, name in keys.items():
        dotted = f"{SUSTAINED_LIMITS_TABLE}.{key}"
        if key not in table:
            raise MissingMeasurement(dotted, path)
        value = table[key]
        is_number = isinstance(value, int | float) and not isinstance(value, bool)
        if not is_number or not math.isfinite(value):
            raise ValueError(f"{path}: {dotted} must be a finite level in dBFS, not {value!r}")
        values[name] = float(value)
    return SustainedLimits(**values)


FULL_SCALE_DBFS = 0.0
"""Full scale in dBFS: the limit of the sample peak and the true peak (D-27, P-35)."""


@dataclass(frozen=True)
class Failure:
    """One limit a signal exceeds on one speaker's channel, and by how many decibels:
    enough for the calling program to explain a refusal (P-27).

    `limit` names it: "sample peak", "true peak", one of the four sustained averages
    ("woofer fast average" ...), or "finite samples" for a sample that is not a
    finite number. `speaker` is the channel it failed on, 0 the left, 1 the right
    (a one-channel signal is 0). `measured_dbfs` is what was measured: the peak in
    dBFS for a peak, the highest value the average reached (an RMS level in dBFS)
    for a sustained limit. `limit_dbfs` is the limit it is compared with, full
    scale (0 dBFS) for a peak. `excess_db` is `measured_dbfs - limit_dbfs`. `band`
    ("woofer" or "tweeter") and `average` ("fast" or "slow") say which sustained
    limit failed, None for a peak. A sample that is not a finite number has no
    level: both dBFS values are None and the excess is infinite.
    """

    limit: str
    speaker: int
    excess_db: float
    measured_dbfs: float | None = None
    limit_dbfs: float | None = None
    band: str | None = None
    average: str | None = None

    @property
    def full_scale(self) -> bool:
        """True when the failed limit is full scale: the sample peak or the true peak."""
        return self.band is None and self.limit_dbfs == FULL_SCALE_DBFS

    def __str__(self) -> str:
        head = f"speaker {self.speaker}: "
        if self.measured_dbfs is None or self.limit_dbfs is None:
            return head + "a sample is not a finite number"
        head += f"{self.limit} exceeds its limit by {self.excess_db:.2f} dB"
        if self.full_scale:
            return head + f" (peak {self.measured_dbfs:+.2f} dBFS, full scale 0 dBFS)"
        return head + f" (maximum {self.measured_dbfs:.2f} dBFS, limit {self.limit_dbfs:.2f} dBFS)"


@dataclass(frozen=True)
class Verdict:
    """Whether a signal may play. It plays only if it fails no limit.

    `projected` is the state each speaker's sustained measurement would be in after
    the whole signal, carrying on from the state it was checked from: the history
    to carry forward if it plays in full. It is a projection, whether the signal
    plays or not; a refused signal's is for inspection only. None when a sample is
    not a finite number, as there is then nothing to project.
    """

    failures: tuple[Failure, ...]
    projected: PlaybackHistory | None = None

    @property
    def plays(self) -> bool:
        return not self.failures

    def __str__(self) -> str:
        if self.plays:
            return "plays: within every limit checked"
        return "refused: " + "; ".join(str(failure) for failure in self.failures)


def cold_state(sample_rate: float, speakers: int = SPEAKERS) -> PlaybackHistory:
    """The playback history at the start of a session: every speaker's averages
    cold, at `sample_rate`."""
    if not 1 <= speakers <= SPEAKERS:
        raise ValueError(f"the rig has 1 or {SPEAKERS} speakers, not {speakers}")
    return (SustainedState.cold(sample_rate),) * speakers


def precheck(
    samples: numpy.ndarray,
    sample_rate: float,
    limits: SustainedLimits | None = None,
    state: Sequence[SustainedState] | None = None,
) -> Verdict:
    """Check digital samples before they play.

    `samples` is one speaker's signal, shape (frames,), or one signal per speaker,
    shape (frames, speakers) for one or both speakers, with full scale at 1.0. Every
    limit is checked on each speaker's channel alone; the signal plays only if every
    channel passes. More than two speakers is a ValueError. The samples are read, never
    altered. The sample rate sets the crossover filter and the running average (P-28).
    `limits` are the sustained limits to compare with; when omitted they are
    loaded from `rig/measured.toml` by `load_sustained_limits`.

    `state` is what each speaker has played so far, one `SustainedState` per channel
    at this sample rate (`cold_state` when omitted): the sustained averages carry on
    from it, and the verdict's `projected` gives each speaker's state after the
    signal. `state` itself is never changed.
    """
    signals = _speaker_signals(samples, sample_rate)
    state = _state_for(signals, sample_rate, state)
    if limits is None:
        limits = load_sustained_limits()

    failures: list[Failure] = []
    projected: list[SustainedState] = []
    for speaker in range(signals.shape[1]):
        signal = signals[:, speaker]
        failures.extend(_sample_peak_failures(signal, speaker))
        failures.extend(_true_peak_failures(signal, speaker))
        if not numpy.all(numpy.isfinite(signal)):
            continue  # already refused as not finite; an average of NaN says nothing more
        measurement = measure_sustained(signal, sample_rate, state[speaker])
        failures.extend(_sustained_failures(measurement.levels, speaker, limits))
        projected.append(measurement.state)
    finite = len(projected) == signals.shape[1]
    return Verdict(tuple(failures), tuple(projected) if finite else None)


def played(
    state: Sequence[SustainedState], samples: numpy.ndarray, sample_rate: float
) -> PlaybackHistory:
    """The playback history after `samples` played, carrying on from `state`: for a
    sound stopped part way, the samples that did play. Nothing is checked, and
    `state` is not changed. Samples that are not finite numbers are a ValueError:
    they never play.
    """
    signals = _speaker_signals(samples, sample_rate)
    state = _state_for(signals, sample_rate, state)
    if not numpy.all(numpy.isfinite(signals)):
        raise ValueError("samples that are not finite numbers never play")
    return tuple(
        measure_sustained(signals[:, speaker], sample_rate, state[speaker]).state
        for speaker in range(signals.shape[1])
    )


def advance_silence(state: Sequence[SustainedState], seconds: float) -> PlaybackHistory:
    """The playback history after `seconds` of silence on every speaker, as if that
    many zero samples had played on each channel: both averages of both bands fall,
    the fast one faster, as a coil cools, and the next sound is judged from there.
    No silence leaves the history as it was. `state` is not changed."""
    if not (math.isfinite(seconds) and seconds >= 0):
        raise ValueError(f"a rest is a finite number of seconds, 0 or more, not {seconds}")
    return tuple(rest(speaker, round(seconds * speaker.sample_rate)) for speaker in state)


REST_RESOLUTION_S = 0.1
"""The step `shortest_rest` counts a rest in."""

LONGEST_REST_S = 24 * 3600.0
"""The longest rest `shortest_rest` tries. A day of silence leaves every average at
about exp(-4320) of where it stood: a cold start for any sound."""


def shortest_rest(
    state: Sequence[SustainedState],
    samples: numpy.ndarray,
    sample_rate: float,
    limits: SustainedLimits | None = None,
    resolution_s: float = REST_RESOLUTION_S,
) -> float:
    """The shortest rest after `state`, in whole steps of `resolution_s` seconds,
    after which `samples` passes the pre-check: 0 if it passes straight away.

    The rest is chosen with the check itself, `precheck` from `advance_silence`, so
    it holds for every limit at once. Resting only lowers the averages, so the
    shortest one is found by doubling, then halving. A sound refused even from a
    cold start (a peak over full scale, a level over a limit on its own) has no such
    rest and is a ValueError. `state` is not changed.
    """
    if not (math.isfinite(resolution_s) and resolution_s > 0):
        raise ValueError(f"the resolution must be a positive number of seconds, not {resolution_s}")
    if limits is None:
        limits = load_sustained_limits()
    history = tuple(state)

    def plays_after(steps: int) -> bool:
        after_rest = advance_silence(history, steps * resolution_s)
        return precheck(samples, sample_rate, limits, after_rest).plays

    if plays_after(0):
        return 0.0
    cold = precheck(samples, sample_rate, limits, cold_state(sample_rate, len(history)))
    if not cold.plays:
        raise ValueError(
            f"no rest lets this sound play: it is refused even from a cold start ({cold})"
        )
    longest = math.ceil(LONGEST_REST_S / resolution_s)
    refused, plays = 0, 1
    while not plays_after(plays):
        if plays >= longest:
            raise ValueError(f"no rest of up to {LONGEST_REST_S} s lets this sound play")
        refused, plays = plays, min(2 * plays, longest)
    while plays - refused > 1:
        middle = (refused + plays) // 2
        if plays_after(middle):
            plays = middle
        else:
            refused = middle
    return plays * resolution_s


def _speaker_signals(samples: numpy.ndarray, sample_rate: float) -> numpy.ndarray:
    if not sample_rate > 0:
        raise ValueError(f"the sample rate must be positive, not {sample_rate}")
    signals = numpy.asarray(samples, dtype=numpy.float64)
    if signals.ndim == 1:
        signals = signals[:, numpy.newaxis]
    if signals.ndim != 2:
        raise ValueError(f"samples must be (frames,) or (frames, speakers), not {signals.shape}")
    if not 1 <= signals.shape[1] <= SPEAKERS:
        raise ValueError(
            f"samples must hold one signal per speaker, 1 or {SPEAKERS} speakers in "
            f"(frames, speakers), not {signals.shape[1]} (shape {signals.shape})"
        )
    return signals


def _state_for(
    signals: numpy.ndarray, sample_rate: float, state: Sequence[SustainedState] | None
) -> PlaybackHistory:
    speakers = signals.shape[1]
    if state is None:
        return cold_state(sample_rate, speakers)
    state = tuple(state)
    if len(state) != speakers:
        raise ValueError(
            f"the state holds {len(state)} speaker(s) and the samples {speakers}: "
            "one state per speaker's signal"
        )
    for speaker, speaker_state in enumerate(state):
        if speaker_state.sample_rate != sample_rate:
            raise ValueError(
                f"speaker {speaker}'s state is at sample rate {speaker_state.sample_rate}, "
                f"the samples at {sample_rate}"
            )
    return state


def _sample_peak_failures(signal: numpy.ndarray, speaker: int) -> list[Failure]:
    if not numpy.all(numpy.isfinite(signal)):
        # A NaN compares false with everything, so it would slip past the peak check.
        return [Failure("finite samples", speaker, math.inf)]
    if signal.size == 0:
        return []
    return _peak_failures("sample peak", float(numpy.max(numpy.abs(signal))), speaker)


def _true_peak_failures(signal: numpy.ndarray, speaker: int) -> list[Failure]:
    if not numpy.all(numpy.isfinite(signal)):
        return []  # already refused as not finite; a waveform through NaN says nothing more
    return _peak_failures("true peak", true_peak(signal), speaker)


def _peak_failures(name: str, peak: float, speaker: int) -> list[Failure]:
    if not peak > FULL_SCALE:
        return []
    level = FULL_SCALE_DBFS + 20 * math.log10(peak / FULL_SCALE)
    return [Failure(name, speaker, level - FULL_SCALE_DBFS, level, FULL_SCALE_DBFS)]


def _sustained_failures(
    levels: SustainedLevels, speaker: int, limits: SustainedLimits
) -> list[Failure]:
    failures: list[Failure] = []
    for band in ("woofer", "tweeter"):
        for average in ("fast", "slow"):
            level = getattr(levels, f"{band}_{average}")
            limit = getattr(limits, f"{band}_{average}")
            if level > limit:
                name = f"{band} {average} average"
                failures.append(Failure(name, speaker, level - limit, level, limit, band, average))
    return failures


def precheck_file(
    path: str | PathLike[str],
    limits: SustainedLimits | None = None,
    state: Sequence[SustainedState] | None = None,
) -> Verdict:
    """Read a sound file and check it with `precheck`, against `limits` if given,
    carrying on from `state` if given.

    Samples are decoded as 64-bit floating point without clipping, so a
    floating-point file that holds a sample beyond full scale is refused rather
    than cut off on reading. The file is only read.
    """
    samples, sample_rate = soundfile.read(path, dtype="float64", always_2d=True)
    return precheck(samples, sample_rate, limits, state)


def main(argv: list[str] | None = None) -> int:
    """Check each file named and print its verdict. Exit 1 if any is refused."""
    parser = argparse.ArgumentParser(
        prog="precheck", description="Check sound files against the playback limits (P-27)."
    )
    parser.add_argument(
        "--measured",
        metavar="TOML",
        help="the rig's measured-values file to take the sustained limits from "
        "(default: rig/measured.toml)",
    )
    parser.add_argument(
        "--in-sequence",
        action="store_true",
        help="judge the files as played one after another, the averages carrying on "
        "from each file that plays to the next; a refused file adds nothing "
        "(default: each file from a cold start)",
    )
    parser.add_argument(
        "--rest",
        type=float,
        default=None,
        metavar="SECONDS",
        help="with --in-sequence, the silence between one file and the next (default: 0)",
    )
    parser.add_argument("files", nargs="+")
    arguments = parser.parse_args(argv)
    if arguments.rest is None:
        arguments.rest = 0.0
    elif not arguments.in_sequence:
        parser.error("--rest only applies with --in-sequence")  # exits 2, not silently ignored
    elif not (math.isfinite(arguments.rest) and arguments.rest >= 0):
        parser.error(f"--rest must be a finite number of seconds, 0 or more, not {arguments.rest}")

    try:
        limits = load_sustained_limits(arguments.measured)
    except (LookupError, ValueError, OSError) as error:
        parser.error(str(error))  # exits 2: nothing is judged against limits it cannot read
    refused = False
    history: PlaybackHistory | None = None
    for path in arguments.files:
        try:
            verdict = precheck_file(path, limits, history)
        except ValueError as error:
            parser.error(f"{path}: {error}")  # exits 2: e.g. another sample rate mid-sequence
        refused = refused or not verdict.plays
        print(f"{path}: {verdict}")
        if arguments.in_sequence:
            if verdict.plays:
                history = verdict.projected
            if history is not None:
                history = advance_silence(history, arguments.rest)
    return 1 if refused else 0


if __name__ == "__main__":
    sys.exit(main())
