"""Music-shaped noise at a fixed level, checked before it plays (D-22, P-22, P-27,
P-28).

The level check raises the level in small steps until the Rokit's limiter shows or
the ceiling is reached (measurement.md, Level check and hearing safety). Above the
2.6 kHz crossover it uses music-shaped noise in place of held tones: a held tone
puts all its power in the tweeter band, far beyond anything music does there
(level-limits.md, Tones and bursts).

The shape is the average music spectrum the level limits are read from
(level-limits.md, Step 2): Elowsson and Friberg's fit to the long-term average
spectrum of 12,345 popular tracks (AES Convention Paper 9762, equations 5 and 6),
power per hertz in dB on 60 bins per octave from 30 Hz, `x = 1 + 60 log2(f / 30)`,
one quadratic up to bin 100 (94 Hz) and another from there to 15.7 kHz. Equation 5
is used with its first coefficient negative, as level-limits.md explains: printed
positive, it does not meet equation 6 or the paper's Figure 5; negative, it meets
equation 6 at bin 100 within 0.03 dB. Through the check's crossover this spectrum
puts the tweeter band 12.6 dB below the whole (13.6 dB for a sharp cut), the figure
behind the tweeter limits.

The noise is made as pink noise is (`pink_noise.band_limited_noise`): every Fourier
bin in the band gets the fit's magnitude and a seeded random phase, so its spectrum
is the fit whichever the seed. By default it spans the fit's whole range, 30 Hz to
15.7 kHz; `MusicShapedNoise.tweeter_portion` keeps only the part above the
crossover, for the level check's tweeter portion. The band may not reach outside
the fit, which says nothing there. The waveform goes through
`fixed_level.prepare_test_signal`, which sets each named speaker's channel to the
requested RMS level and runs the pre-check from the playback history: the noise
comes back only as a `CheckedTestSignal`, or is refused with `SignalRefused`.
Nothing here plays.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy

from speaker_correction.fixed_level import CheckedTestSignal, prepare_test_signal
from speaker_correction.pink_noise import band_limited_noise, on_speakers
from speaker_correction.precheck import SustainedLimits
from speaker_correction.sustained import CROSSOVER_HZ, SustainedState

FIT_START_HZ = 30.0
FIT_STOP_HZ = 15_700.0
"""The range Elowsson and Friberg fitted: 30 Hz to 15.7 kHz."""

BINS_PER_OCTAVE = 60
JOINING_BIN = 100
"""The fit's log-frequency bins, 60 per octave from 30 Hz (bin 1); the bass
quadratic holds below bin 100 (94 Hz), the other from there up."""

BASS_FIT = (-0.000907, 0.256, -32.942)
"""Equation 5, first coefficient negative (level-limits.md, Step 2)."""

MID_AND_HIGH_FIT = (-0.000183, 0.0213, -16.735)
"""Equation 6."""

DEFAULT_FADE_S = 0.01
"""The half-Hann fade at each end, as for the sweeps and pink noise."""


def music_spectrum_db(frequency_hz: numpy.ndarray) -> numpy.ndarray:
    """The average music spectrum, power per hertz in dB (an arbitrary reference),
    at each frequency: the fit of equations 5 and 6. Meaningful from 30 Hz to
    15.7 kHz only, the range it was fitted on."""
    frequency = numpy.asarray(frequency_hz, dtype=numpy.float64)
    x = 1 + BINS_PER_OCTAVE * numpy.log2(frequency / FIT_START_HZ)
    bass = numpy.polyval(BASS_FIT, x)
    rest = numpy.polyval(MID_AND_HIGH_FIT, x)
    return numpy.where(x < JOINING_BIN, bass, rest)


@dataclass(frozen=True)
class MusicShapedNoise:
    """The settings of one stretch of music-shaped noise: `duration_s` seconds at
    `level_dbfs` RMS, with the average music spectrum from `start_hz` to `stop_hz`
    (within 30 Hz to 15.7 kHz) and nothing outside, a half-Hann fade of `fade_s` at
    each end, and the random phases drawn from `seed`."""

    duration_s: float
    level_dbfs: float
    start_hz: float = FIT_START_HZ
    stop_hz: float = FIT_STOP_HZ
    fade_s: float = DEFAULT_FADE_S
    seed: int = 0

    @classmethod
    def tweeter_portion(
        cls, duration_s: float, level_dbfs: float, *, fade_s: float = DEFAULT_FADE_S, seed: int = 0
    ) -> "MusicShapedNoise":
        """The level check's tweeter portion (D-22, P-28): the music spectrum from the
        2.6 kHz crossover to the top of the fit, 15.7 kHz."""
        return cls(duration_s, level_dbfs, CROSSOVER_HZ, FIT_STOP_HZ, fade_s, seed)


def music_shaped_noise_waveform(noise: MusicShapedNoise, sample_rate: float) -> numpy.ndarray:
    """The noise's waveform at an RMS of 1 (before its level is set), (frames,),
    `round(duration_s * sample_rate)` frames. Settings that cannot make the noise at
    this rate are ValueErrors."""
    _check(noise, sample_rate)
    return band_limited_noise(
        lambda frequency: 10 ** (music_spectrum_db(frequency) / 20),
        noise.duration_s,
        sample_rate,
        start_hz=noise.start_hz,
        stop_hz=noise.stop_hz,
        fade_s=noise.fade_s,
        seed=noise.seed,
    )


def generate_music_shaped_noise(
    noise: MusicShapedNoise,
    sample_rate: float,
    *,
    limits: SustainedLimits,
    history: Sequence[SustainedState],
    speakers: Sequence[int] | None = None,
) -> CheckedTestSignal:
    """The noise at its fixed level, checked by the pre-check from `history` against
    `limits`.

    The signal has one channel per speaker in `history`: (frames,) for one speaker,
    (frames, 2) for both. The same noise plays on the `speakers` named (all of them
    when omitted), each at `level_dbfs` RMS; the others stay silent. Raises
    `SignalRefused` when the pre-check refuses it, and ValueError for settings that
    cannot make the noise or speakers outside the history.
    """
    waveform = music_shaped_noise_waveform(noise, sample_rate)
    signal = on_speakers(waveform, len(history), speakers, "music-shaped noise")
    return prepare_test_signal(
        signal, noise.level_dbfs, sample_rate, limits=limits, history=history
    )


def _check(noise: MusicShapedNoise, sample_rate: float) -> None:
    if not (math.isfinite(sample_rate) and sample_rate > 0):
        raise ValueError(f"the sample rate must be a positive number of hertz, not {sample_rate}")
    if not (math.isfinite(noise.start_hz) and FIT_START_HZ <= noise.start_hz < noise.stop_hz):
        raise ValueError(
            f"music-shaped noise starts at {FIT_START_HZ} Hz or above, where the music "
            f"spectrum is fitted, and below its stop, not at {noise.start_hz} Hz"
        )
    if not (math.isfinite(noise.stop_hz) and noise.stop_hz <= FIT_STOP_HZ):
        raise ValueError(
            f"music-shaped noise stops at {FIT_STOP_HZ} Hz or below, where the music "
            f"spectrum is fitted, not at {noise.stop_hz} Hz"
        )
    if not noise.stop_hz < sample_rate / 2:
        raise ValueError(
            f"music-shaped noise reaches to below half the sample rate ({sample_rate / 2} Hz), "
            f"not to {noise.stop_hz} Hz"
        )
    if not (math.isfinite(noise.duration_s) and round(noise.duration_s * sample_rate) >= 2):
        raise ValueError(
            f"music-shaped noise lasts a finite time of two samples or more, "
            f"not {noise.duration_s} s"
        )
    if not math.isfinite(noise.level_dbfs):
        raise ValueError(f"the level must be a finite number of dBFS, not {noise.level_dbfs}")
    if not (math.isfinite(noise.fade_s) and 0 <= noise.fade_s <= noise.duration_s / 2):
        raise ValueError(
            f"each fade lasts 0 s up to half the noise ({noise.duration_s / 2} s), "
            f"not {noise.fade_s} s"
        )
    if isinstance(noise.seed, bool) or not isinstance(noise.seed, int) or noise.seed < 0:
        raise ValueError(f"the seed is a whole number from 0, not {noise.seed!r}")
