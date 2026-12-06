"""A short tone burst at a fixed level, checked before it plays (D-22, D-24, P-22,
P-27, P-28).

The level check raises the level in small steps until the first sign of limiting
or the ceiling, with short bursts at several frequencies below 2.6 kHz and
music-shaped noise in the tweeter's range above it (measurement.md, Level check and
hearing safety). This makes one step's burst: the caller's level-check procedure
gives the frequency, the burst length and the fixed level (`ToneBurst`), and keeps
the playback history from step to step so each burst is checked from what the
earlier ones left.

A burst is a sine tone switched on briefly (level-limits.md, Tones and bursts). Its
level is the tone's RMS level while it sounds (GLOSSARY.md, RMS level): its peaks
stand 3.01 dB above it, so a burst at -3.01 dBFS is the "full scale" burst of the
level-limits table. A short half-Hann fade at each end, inside the burst's length,
lets it start and end at zero without a click; the fades do not count towards the
level, so a burst's tone is the same height whatever its length. The waveform goes
through `fixed_level.prepare_test_signal`, which sets each named speaker's channel to
the level and runs the pre-check from the playback history: a burst comes back only
as a `CheckedTestSignal`, or is refused with `SignalRefused`.

Only frequencies from 45 Hz up to below the 2.6 kHz crossover are made. Above it the
level check uses music-shaped noise in place of tones (P-28), and below 45 Hz the
woofer's travel, which no limit checks, rises fast (level-limits.md, What the limits
do not cover). Nothing here plays.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy

from speaker_correction.fixed_level import CheckedTestSignal, prepare_test_signal
from speaker_correction.precheck import SustainedLimits
from speaker_correction.sustained import CROSSOVER_HZ, SustainedState

LOWEST_FREQUENCY_HZ = 45.0
"""P-28 and level-limits.md, What the limits do not cover: tones stay at or above 45 Hz."""

HIGHEST_FREQUENCY_HZ = CROSSOVER_HZ
"""Bursts are for the level check below the crossover; frequencies at or above it are
refused (P-28: music-shaped noise there)."""

DEFAULT_FADE_S = 0.002
"""The half-Hann fade at each end: short enough to leave most of a 10 ms burst, the
shortest in the level-limits table, at its full level."""


@dataclass(frozen=True)
class ToneBurst:
    """The settings of one burst: a sine tone at `frequency_hz` lasting `duration_s`
    seconds, fades included, at `level_dbfs` RMS while it sounds, with a half-Hann
    fade of `fade_s` at each end."""

    frequency_hz: float
    duration_s: float
    level_dbfs: float
    fade_s: float = DEFAULT_FADE_S


def tone_burst_waveform(burst: ToneBurst, sample_rate: float) -> numpy.ndarray:
    """The burst's waveform with its tone at an RMS of 1 (amplitude sqrt(2)), before
    its level is set: (frames,), `round(duration_s * sample_rate)` frames, starting at
    phase zero. Settings that cannot make a burst at this rate are ValueErrors."""
    _check(burst, sample_rate)
    frames = round(burst.duration_s * sample_rate)
    t = numpy.arange(frames) / sample_rate
    waveform = math.sqrt(2) * numpy.sin(2 * numpy.pi * burst.frequency_hz * t)
    fade = round(burst.fade_s * sample_rate)
    if fade > 0:
        ramp = 0.5 - 0.5 * numpy.cos(numpy.pi * numpy.arange(fade) / fade)
        waveform[:fade] *= ramp
        waveform[frames - fade :] *= ramp[::-1]
    return waveform


def generate_tone_burst(
    burst: ToneBurst,
    sample_rate: float,
    *,
    limits: SustainedLimits,
    history: Sequence[SustainedState],
    speakers: Sequence[int] | None = None,
) -> CheckedTestSignal:
    """The burst at its fixed level, checked by the pre-check from `history` against
    `limits`.

    The signal has one channel per speaker in `history`: (frames,) for one speaker,
    (frames, 2) for both. The same burst plays on the `speakers` named (all of them
    when omitted), its tone at `level_dbfs` RMS on each; the others stay silent.
    Nothing is added before or after it: the rest between bursts is the caller's
    (`precheck.advance_silence`). Raises `SignalRefused` when the pre-check refuses
    it, and ValueError for settings that cannot make a burst or speakers outside the
    history.
    """
    waveform = tone_burst_waveform(burst, sample_rate)
    count = len(history)
    playing = tuple(range(count)) if speakers is None else tuple(speakers)
    if not playing or any(not 0 <= speaker < count for speaker in playing):
        raise ValueError(
            f"a burst plays on one or more of the history's {count} speaker(s), not {playing}"
        )
    if count == 1:
        signal = waveform
    else:
        signal = numpy.zeros((waveform.size, count))
        signal[:, list(playing)] = waveform[:, None]
    return prepare_test_signal(
        signal,
        burst.level_dbfs,
        sample_rate,
        limits=limits,
        history=history,
        reference_rms=1.0,
    )


def _check(burst: ToneBurst, sample_rate: float) -> None:
    if not (math.isfinite(sample_rate) and sample_rate > 0):
        raise ValueError(f"the sample rate must be a positive number of hertz, not {sample_rate}")
    if not (
        math.isfinite(burst.frequency_hz)
        and LOWEST_FREQUENCY_HZ <= burst.frequency_hz < HIGHEST_FREQUENCY_HZ
    ):
        raise ValueError(
            f"a burst's tone is from {LOWEST_FREQUENCY_HZ} Hz up to below the "
            f"{HIGHEST_FREQUENCY_HZ} Hz crossover (music-shaped noise above it), "
            f"not {burst.frequency_hz} Hz"
        )
    if not burst.frequency_hz < sample_rate / 2:
        raise ValueError(
            f"a burst's tone is below half the sample rate ({sample_rate / 2} Hz), "
            f"not {burst.frequency_hz} Hz"
        )
    if not math.isfinite(burst.level_dbfs):
        raise ValueError(f"the level must be a finite number of dBFS, not {burst.level_dbfs}")
    if not (math.isfinite(burst.fade_s) and burst.fade_s >= 0):
        raise ValueError(f"each fade lasts 0 s or more, not {burst.fade_s} s")
    if not math.isfinite(burst.duration_s):
        raise ValueError(f"a burst lasts a finite time, not {burst.duration_s} s")
    frames = round(burst.duration_s * sample_rate)
    fade = round(burst.fade_s * sample_rate)
    if frames - 2 * fade < 1:
        raise ValueError(
            f"a burst of {burst.duration_s} s leaves nothing at its full level between "
            f"its two fades of {burst.fade_s} s"
        )
