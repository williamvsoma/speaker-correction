"""Test signals at a fixed level, checked before they play (P-22, P-27).

A generator makes a waveform of any height; `prepare_test_signal` sets it to the
requested RMS level in dBFS (GLOSSARY.md, RMS level: the root mean square of the
samples, full scale at 1.0, so a steady tone whose peaks touch full scale reads
-3 dBFS) and runs the playback pre-check on exactly those samples, with the
sustained limits and the playback history the caller supplies. Every generator
shares this path, so a signal's level means the same whichever made it, and a
signal the pre-check refuses comes back as a `SignalRefused` the caller can report.

The level is set on each speaker's channel alone, as the pre-check checks it: a
stereo waveform has each non-silent channel at the requested level, and a silent
channel stays silent. Nothing is clipped or limited to make a signal pass (R-17):
a waveform whose crest factor puts its peak over full scale at the requested level
is refused for its peak. Nothing here plays.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy

from speaker_correction.precheck import (
    Failure,
    SustainedLimits,
    Verdict,
    precheck,
)
from speaker_correction.sustained import FULL_SCALE, SustainedState


def rms_level_dbfs(samples: numpy.ndarray) -> float:
    """The RMS level of `samples` in dBFS, full scale at 1.0: a steady tone whose
    peaks touch full scale reads -3 dBFS. Silence, or no samples, reads minus infinity."""
    signal = numpy.asarray(samples, dtype=numpy.float64)
    if signal.size == 0:
        return -math.inf
    mean_square = float(numpy.mean(numpy.square(signal)))
    if mean_square == 0:
        return -math.inf
    return 10 * math.log10(mean_square / FULL_SCALE**2)


@dataclass(frozen=True)
class CheckedTestSignal:
    """A test signal at its fixed level that passed the pre-check. `samples` are
    exactly the samples checked (read-only), (frames,) or (frames, speakers) as
    generated; `verdict.projected` is the playback history to carry forward once
    they have played in full."""

    samples: numpy.ndarray
    level_dbfs: float
    verdict: Verdict


class SignalRefused(Exception):
    """A test signal at its fixed level failed the pre-check, and must not play.
    `failures` say which limit failed on which speaker and by how many decibels;
    `samples` are the refused samples, for inspection."""

    def __init__(self, samples: numpy.ndarray, level_dbfs: float, verdict: Verdict):
        self.samples = samples
        self.level_dbfs = level_dbfs
        self.verdict = verdict
        super().__init__(f"test signal at {level_dbfs:.2f} dBFS RMS {verdict}")

    @property
    def failures(self) -> tuple[Failure, ...]:
        return self.verdict.failures


def prepare_test_signal(
    waveform: numpy.ndarray,
    level_dbfs: float,
    sample_rate: float,
    *,
    limits: SustainedLimits,
    history: Sequence[SustainedState],
    reference_rms: float | None = None,
) -> CheckedTestSignal:
    """Set a generated `waveform` to `level_dbfs` RMS on each speaker's channel and
    check the result with the pre-check, from `history` against `limits`.

    `waveform` is (frames,) for one speaker or (frames, speakers); it is not
    changed. Each channel that is not silent is scaled to the requested level; a
    silent channel stays silent. The level refers to each channel's RMS over the
    whole waveform, unless the generator gives `reference_rms`: the RMS the level
    refers to, the same on every channel that is not silent. A tone burst gives its
    tone's RMS, so its level is the tone's while it sounds and its fades do not
    raise it. Returns the checked samples unchanged, with the verdict, when they
    pass; raises `SignalRefused` when they do not. A waveform that is silent on every
    channel or holds a sample that is not a finite number, a level that is not a
    finite number, and a `reference_rms` that is not a positive finite number, are
    ValueErrors.
    """
    if not math.isfinite(level_dbfs):
        raise ValueError(f"the level must be a finite number of dBFS, not {level_dbfs}")
    if reference_rms is not None and not (math.isfinite(reference_rms) and reference_rms > 0):
        raise ValueError(f"the reference RMS must be a positive finite number, not {reference_rms}")
    generated = numpy.asarray(waveform, dtype=numpy.float64)
    if not numpy.all(numpy.isfinite(generated)):
        raise ValueError("the generated waveform holds a sample that is not a finite number")
    channels = generated if generated.ndim == 2 else generated.reshape(-1, 1)
    if generated.ndim not in (1, 2) or channels.shape[0] == 0:
        raise ValueError(
            f"a test signal is (frames,) or (frames, speakers) with frames, not {generated.shape}"
        )
    target_rms = FULL_SCALE * 10 ** (level_dbfs / 20)
    rms = numpy.sqrt(numpy.mean(numpy.square(channels), axis=0))
    if not numpy.any(rms > 0):
        raise ValueError("a silent waveform has no level to set")
    reference = rms if reference_rms is None else numpy.full_like(rms, reference_rms)
    gains = numpy.divide(target_rms, reference, out=numpy.zeros_like(rms), where=rms > 0)
    samples = (channels * gains).reshape(generated.shape)
    samples.flags.writeable = False

    verdict = precheck(samples, sample_rate, limits, history)
    if not verdict.plays:
        raise SignalRefused(samples, level_dbfs, verdict)
    return CheckedTestSignal(samples, level_dbfs, verdict)
