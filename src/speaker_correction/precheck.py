"""The playback pre-check: every signal is checked before it plays (P-27).

The peak limit is digital full scale (D-27), for the stored samples and for the
waveform reconstructed from them alike. Each speaker's signal is checked in turn:
its stored sample peak against full scale, then its true peak (P-35, `true_peak`),
then the four sustained levels of its woofer and tweeter bands, the highest fast
(0.8 s) and slow (20 s) average of each, against the four sustained limits (P-28,
`sustained.measure_sustained_levels`). Every limit is checked on its own, so a
sample above full scale fails the true peak too, the waveform passing through it.
A level exactly at its limit passes; no margin is added. The four limits are the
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
"""

import argparse
import math
import sys
from dataclasses import dataclass, fields
from os import PathLike
from pathlib import Path
from typing import Any

import numpy
import soundfile

from speaker_correction.rig import MEASURED_PATH, MissingMeasurement, read_measured
from speaker_correction.sustained import measure_sustained_levels
from speaker_correction.true_peak import true_peak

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


@dataclass(frozen=True)
class Failure:
    """One limit a signal exceeds, and by how many decibels."""

    limit: str
    speaker: int
    excess_db: float

    def __str__(self) -> str:
        return f"speaker {self.speaker}: {self.limit} exceeds its limit by {self.excess_db:.2f} dB"


@dataclass(frozen=True)
class Verdict:
    """Whether a signal may play. It plays only if it fails no limit."""

    failures: tuple[Failure, ...]

    @property
    def plays(self) -> bool:
        return not self.failures

    def __str__(self) -> str:
        if self.plays:
            return "plays: within every limit checked"
        return "refused: " + "; ".join(str(failure) for failure in self.failures)


def precheck(
    samples: numpy.ndarray, sample_rate: float, limits: SustainedLimits | None = None
) -> Verdict:
    """Check digital samples before they play.

    `samples` is one speaker's signal, shape (frames,), or one signal per speaker,
    shape (frames, speakers) for one or both speakers, with full scale at 1.0. Every
    limit is checked on each speaker's channel alone; the signal plays only if every
    channel passes. More than two speakers is a ValueError. The samples are read, never
    altered. The sample rate sets the crossover filter and the running average (P-28).
    `limits` are the sustained limits to compare with; when omitted they are
    loaded from `rig/measured.toml` by `load_sustained_limits`.
    """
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

    if limits is None:
        limits = load_sustained_limits()

    failures: list[Failure] = []
    for speaker in range(signals.shape[1]):
        failures.extend(_sample_peak_failures(signals[:, speaker], speaker))
        failures.extend(_true_peak_failures(signals[:, speaker], speaker))
        failures.extend(_sustained_failures(signals[:, speaker], sample_rate, speaker, limits))
    return Verdict(tuple(failures))


def _sample_peak_failures(signal: numpy.ndarray, speaker: int) -> list[Failure]:
    if not numpy.all(numpy.isfinite(signal)):
        # A NaN compares false with everything, so it would slip past the peak check.
        return [Failure("finite samples", speaker, math.inf)]
    if signal.size == 0:
        return []
    peak = float(numpy.max(numpy.abs(signal)))
    if peak > FULL_SCALE:
        return [Failure("sample peak", speaker, 20 * math.log10(peak / FULL_SCALE))]
    return []


def _true_peak_failures(signal: numpy.ndarray, speaker: int) -> list[Failure]:
    if not numpy.all(numpy.isfinite(signal)):
        return []  # already refused as not finite; a waveform through NaN says nothing more
    peak = true_peak(signal)
    if peak > FULL_SCALE:
        return [Failure("true peak", speaker, 20 * math.log10(peak / FULL_SCALE))]
    return []


def _sustained_failures(
    signal: numpy.ndarray, sample_rate: float, speaker: int, limits: SustainedLimits
) -> list[Failure]:
    if not numpy.all(numpy.isfinite(signal)):
        return []  # already refused as not finite; an average of NaN says nothing more
    levels = measure_sustained_levels(signal, sample_rate)
    failures: list[Failure] = []
    for name, level, limit in (
        ("woofer fast average", levels.woofer_fast, limits.woofer_fast),
        ("woofer slow average", levels.woofer_slow, limits.woofer_slow),
        ("tweeter fast average", levels.tweeter_fast, limits.tweeter_fast),
        ("tweeter slow average", levels.tweeter_slow, limits.tweeter_slow),
    ):
        if level > limit:
            failures.append(Failure(name, speaker, level - limit))
    return failures


def precheck_file(path: str | PathLike[str], limits: SustainedLimits | None = None) -> Verdict:
    """Read a sound file and check it with `precheck`, against `limits` if given.

    Samples are decoded as 64-bit floating point without clipping, so a
    floating-point file that holds a sample beyond full scale is refused rather
    than cut off on reading. The file is only read.
    """
    samples, sample_rate = soundfile.read(path, dtype="float64", always_2d=True)
    return precheck(samples, sample_rate, limits)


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
    parser.add_argument("files", nargs="+")
    arguments = parser.parse_args(argv)

    try:
        limits = load_sustained_limits(arguments.measured)
    except (LookupError, ValueError, OSError) as error:
        parser.error(str(error))  # exits 2: nothing is judged against limits it cannot read
    refused = False
    for path in arguments.files:
        verdict = precheck_file(path, limits)
        refused = refused or not verdict.plays
        print(f"{path}: {verdict}")
    return 1 if refused else 0


if __name__ == "__main__":
    sys.exit(main())
