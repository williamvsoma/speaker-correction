"""The playback pre-check: every signal is checked before it plays (P-27).

The peak limit is digital full scale (D-27), for the stored samples and for the
waveform reconstructed from them alike. Each speaker's signal is checked in turn:
its stored sample peak against full scale, then its true peak (P-35, `true_peak`),
then the highest fast (0.8 s) average of its woofer and tweeter bands against each
band's fast sustained limit (P-28, `sustained`). Every limit is checked on its own,
so a sample above full scale fails the true peak too, the waveform passing through
it. The slow averages are later checks that add their failures to the same verdict.
The check never alters the signal, and nothing here plays or records.
"""

import argparse
import math
import sys
from dataclasses import dataclass
from os import PathLike

import numpy
import soundfile

from speaker_correction.sustained import (
    FAST_TIME_CONSTANT_S,
    highest_average_dbfs,
    tweeter_band,
    woofer_band,
)
from speaker_correction.true_peak import true_peak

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


def precheck(samples: numpy.ndarray, sample_rate: float) -> Verdict:
    """Check digital samples before they play.

    `samples` is one speaker's signal, shape (frames,), or one signal per speaker,
    shape (frames, speakers), with full scale at 1.0. The samples are read, never
    altered. The sample rate sets the crossover filter and the running average (P-28).
    """
    if not sample_rate > 0:
        raise ValueError(f"the sample rate must be positive, not {sample_rate}")
    signals = numpy.asarray(samples, dtype=numpy.float64)
    if signals.ndim == 1:
        signals = signals[:, numpy.newaxis]
    if signals.ndim != 2:
        raise ValueError(f"samples must be (frames,) or (frames, speakers), not {signals.shape}")

    failures: list[Failure] = []
    for speaker in range(signals.shape[1]):
        failures.extend(_sample_peak_failures(signals[:, speaker], speaker))
        failures.extend(_true_peak_failures(signals[:, speaker], speaker))
        failures.extend(_sustained_failures(signals[:, speaker], sample_rate, speaker))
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


def _sustained_failures(signal: numpy.ndarray, sample_rate: float, speaker: int) -> list[Failure]:
    if not numpy.all(numpy.isfinite(signal)):
        return []  # already refused as not finite; an average of NaN says nothing more
    failures: list[Failure] = []
    for name, band, limit in (
        ("woofer fast average", woofer_band, WOOFER_FAST_LIMIT_DBFS),
        ("tweeter fast average", tweeter_band, TWEETER_FAST_LIMIT_DBFS),
    ):
        level = highest_average_dbfs(band(signal, sample_rate), sample_rate, FAST_TIME_CONSTANT_S)
        if level > limit:
            failures.append(Failure(name, speaker, level - limit))
    return failures


def precheck_file(path: str | PathLike[str]) -> Verdict:
    """Read a sound file and check it with `precheck`.

    Samples are decoded as 64-bit floating point without clipping, so a
    floating-point file that holds a sample beyond full scale is refused rather
    than cut off on reading. The file is only read.
    """
    samples, sample_rate = soundfile.read(path, dtype="float64", always_2d=True)
    return precheck(samples, sample_rate)


def main(argv: list[str] | None = None) -> int:
    """Check each file named and print its verdict. Exit 1 if any is refused."""
    parser = argparse.ArgumentParser(
        prog="precheck", description="Check sound files against the playback limits (P-27)."
    )
    parser.add_argument("files", nargs="+")
    arguments = parser.parse_args(argv)

    refused = False
    for path in arguments.files:
        verdict = precheck_file(path)
        refused = refused or not verdict.plays
        print(f"{path}: {verdict}")
    return 1 if refused else 0


if __name__ == "__main__":
    sys.exit(main())
