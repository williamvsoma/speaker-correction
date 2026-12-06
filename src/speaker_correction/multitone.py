"""A multitone at a fixed level, checked as the combined waveform before it plays
(D-08, P-22, P-27, P-28).

A multitone is many steady tones at once. The distortion audit (roadmap.md, Stage 4)
plays one because tones that sound together excite intermodulation, which a sweep
never does (measurement.md, Stimuli). The audit supplies the tone set: each
component's frequency and its level relative to the others, the duration and the
fixed total RMS level in dBFS. Nothing here chooses tones or levels.

The level is the whole signal's, not each tone's: the components share the total in
proportion to their relative powers (`component_levels_dbfs`). The combined waveform
goes through `fixed_level.prepare_test_signal`, which sets each named speaker's
channel to the level and runs the pre-check on exactly those samples, from the
playback history. So the sustained averages and the peak are judged on the tones
together. Tones that each pass on their own can be refused together: two held
tweeter tones, each at the level a held tone may have, load the tweeter 3 dB harder
together (level-limits.md, Noise and multitones), and tones that start in phase add
their peaks.

Each component is a cosine at its frequency with its phase. The phases are the
caller's, or by default Schroeder's rule for the components' relative powers in
order of frequency, which keeps the crest factor low (for tones evenly spaced, the
peak stays near that of a single tone). A short half-Hann fade at each end lets the
signal start and end at zero; set `fade_s` to 0 for an exactly periodic signal. Held
tones stay at or above 45 Hz (P-28): a component below is refused. Nothing here plays.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy

from speaker_correction.fixed_level import CheckedTestSignal, prepare_test_signal
from speaker_correction.precheck import SustainedLimits
from speaker_correction.sustained import SustainedState

LOWEST_HELD_TONE_HZ = 45.0
"""P-28: held tones stay at or above 45 Hz, as no limit guards the low bass."""

DEFAULT_FADE_S = 0.01
"""The half-Hann fade at each end, as for the sweeps and the noise."""


@dataclass(frozen=True)
class Multitone:
    """The settings of one multitone: a tone at each of `frequencies_hz`, each at
    its entry of `relative_levels_db` (decibels relative to the others; only the
    differences matter), together `level_dbfs` RMS for `duration_s` seconds, with a
    half-Hann fade of `fade_s` at each end. `phases_rad` gives each component's
    phase (a cosine), or None for Schroeder's low-crest phases."""

    frequencies_hz: tuple[float, ...]
    relative_levels_db: tuple[float, ...]
    duration_s: float
    level_dbfs: float
    fade_s: float = DEFAULT_FADE_S
    phases_rad: tuple[float, ...] | None = None


def component_levels_dbfs(tones: Multitone) -> tuple[float, ...]:
    """Each component's RMS level in dBFS once the multitone is at its level: the
    total shared in proportion to the relative powers, in the order given. Exact for
    a signal without fades that holds a whole number of each tone's periods; the
    fades and an incomplete period move the components' share by a little."""
    _check_components(tones)
    powers = _relative_powers(tones)
    return tuple(tones.level_dbfs + 10 * math.log10(p) for p in powers)


def multitone_waveform(tones: Multitone, sample_rate: float) -> numpy.ndarray:
    """The multitone's waveform at an RMS of 1 (before its level is set), (frames,),
    `round(duration_s * sample_rate)` frames. Settings that cannot make the
    multitone at this rate are ValueErrors."""
    _check(tones, sample_rate)
    frames = round(tones.duration_s * sample_rate)
    powers = _relative_powers(tones)
    phases = _schroeder_phases(tones) if tones.phases_rad is None else tones.phases_rad
    time = numpy.arange(frames) / sample_rate
    waveform = numpy.zeros(frames)
    for frequency, power, phase in zip(tones.frequencies_hz, powers, phases, strict=True):
        waveform += math.sqrt(2 * power) * numpy.cos(2 * numpy.pi * frequency * time + phase)
    fade = round(tones.fade_s * sample_rate)
    if fade > 0:
        ramp = 0.5 - 0.5 * numpy.cos(numpy.pi * numpy.arange(fade) / fade)
        waveform[:fade] *= ramp
        waveform[frames - fade :] *= ramp[::-1]
    rms = math.sqrt(float(numpy.mean(numpy.square(waveform))))
    if rms == 0:
        raise ValueError("the tones cancel to silence at this rate and duration")
    return waveform / rms


def generate_multitone(
    tones: Multitone,
    sample_rate: float,
    *,
    limits: SustainedLimits,
    history: Sequence[SustainedState],
    speakers: Sequence[int] | None = None,
) -> CheckedTestSignal:
    """The multitone at its fixed level, checked as the combined waveform by the
    pre-check from `history` against `limits`.

    The signal has one channel per speaker in `history`: (frames,) for one speaker,
    (frames, 2) for both. The same multitone plays on the `speakers` named (all of
    them when omitted), each at `level_dbfs` RMS in total; the others stay silent.
    Raises `SignalRefused` when the pre-check refuses the combined signal, and
    ValueError for settings that cannot make the multitone or speakers outside the
    history.
    """
    waveform = multitone_waveform(tones, sample_rate)
    count = len(history)
    playing = tuple(range(count)) if speakers is None else tuple(speakers)
    if not playing or any(not 0 <= speaker < count for speaker in playing):
        raise ValueError(
            f"a multitone plays on one or more of the history's {count} speaker(s), not {playing}"
        )
    if count == 1:
        signal = waveform
    else:
        signal = numpy.zeros((waveform.size, count))
        signal[:, list(playing)] = waveform[:, None]
    return prepare_test_signal(
        signal, tones.level_dbfs, sample_rate, limits=limits, history=history
    )


def _relative_powers(tones: Multitone) -> list[float]:
    """Each component's share of the total power, adding up to 1."""
    loudest = max(tones.relative_levels_db)
    powers = [10 ** ((level - loudest) / 10) for level in tones.relative_levels_db]
    total = math.fsum(powers)
    return [p / total for p in powers]


def _schroeder_phases(tones: Multitone) -> tuple[float, ...]:
    """Schroeder's phases for the relative powers p, in order of frequency:
    phi_k = -2 pi sum over l < k of (k - l) p_l. Given back in the order supplied."""
    powers = _relative_powers(tones)
    order = sorted(range(len(powers)), key=lambda i: tones.frequencies_hz[i])
    phases = [0.0] * len(powers)
    for k, index in enumerate(order):
        phases[index] = -2 * math.pi * math.fsum((k - j) * powers[order[j]] for j in range(k))
    return tuple(phases)


def _check_components(tones: Multitone) -> None:
    count = len(tones.frequencies_hz)
    if count == 0:
        raise ValueError("a multitone holds one or more tones, not none")
    if len(tones.relative_levels_db) != count:
        raise ValueError(
            f"each of the {count} tone(s) has one relative level, "
            f"not {len(tones.relative_levels_db)}"
        )
    if not all(math.isfinite(level) for level in tones.relative_levels_db):
        raise ValueError(
            f"relative levels are finite numbers of decibels, not {tones.relative_levels_db}"
        )
    if not math.isfinite(tones.level_dbfs):
        raise ValueError(f"the level must be a finite number of dBFS, not {tones.level_dbfs}")


def _check(tones: Multitone, sample_rate: float) -> None:
    _check_components(tones)
    if not (math.isfinite(sample_rate) and sample_rate > 0):
        raise ValueError(f"the sample rate must be a positive number of hertz, not {sample_rate}")
    for frequency in tones.frequencies_hz:
        if not (math.isfinite(frequency) and LOWEST_HELD_TONE_HZ <= frequency < sample_rate / 2):
            raise ValueError(
                f"each tone is from {LOWEST_HELD_TONE_HZ} Hz (P-28) to below half the "
                f"sample rate ({sample_rate / 2} Hz), not {frequency} Hz"
            )
    if len(set(tones.frequencies_hz)) != len(tones.frequencies_hz):
        raise ValueError(f"each tone has its own frequency, not {tones.frequencies_hz}")
    if tones.phases_rad is not None and (
        len(tones.phases_rad) != len(tones.frequencies_hz)
        or not all(math.isfinite(phase) for phase in tones.phases_rad)
    ):
        raise ValueError(
            f"each of the {len(tones.frequencies_hz)} tone(s) has one finite phase, "
            f"not {tones.phases_rad}"
        )
    if not (math.isfinite(tones.duration_s) and round(tones.duration_s * sample_rate) >= 2):
        raise ValueError(
            f"a multitone lasts a finite time of two samples or more, not {tones.duration_s} s"
        )
    if not (math.isfinite(tones.fade_s) and 0 <= tones.fade_s <= tones.duration_s / 2):
        raise ValueError(
            f"each fade lasts 0 s up to half the multitone ({tones.duration_s / 2} s), "
            f"not {tones.fade_s} s"
        )
