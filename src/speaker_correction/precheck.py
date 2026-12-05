"""The playback pre-check: every signal is checked before it plays (P-27).

The peak limit is digital full scale (D-27), for the stored samples and for the
waveform reconstructed from them alike. Each speaker's signal is checked in turn:
its stored sample peak against full scale, then its true peak (P-35, `true_peak`),
then the four sustained levels of its woofer and tweeter bands, the highest fast
(0.8 s) and slow (20 s) average of each, against the four sustained limits (P-28,
`sustained.measure_sustained_levels`). Every limit is checked on its own, so a
sample above full scale fails the true peak too, the waveform passing through it.
A level exactly at its limit passes; no margin is added. The check never alters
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
from dataclasses import dataclass
from os import PathLike

import numpy
import soundfile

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
    shape (frames, speakers) for one or both speakers, with full scale at 1.0. Every
    limit is checked on each speaker's channel alone; the signal plays only if every
    channel passes. More than two speakers is a ValueError. The samples are read, never
    altered. The sample rate sets the crossover filter and the running average (P-28).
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
    levels = measure_sustained_levels(signal, sample_rate)
    failures: list[Failure] = []
    for name, level, limit in (
        ("woofer fast average", levels.woofer_fast, WOOFER_FAST_LIMIT_DBFS),
        ("woofer slow average", levels.woofer_slow, WOOFER_SLOW_LIMIT_DBFS),
        ("tweeter fast average", levels.tweeter_fast, TWEETER_FAST_LIMIT_DBFS),
        ("tweeter slow average", levels.tweeter_slow, TWEETER_SLOW_LIMIT_DBFS),
    ):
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
