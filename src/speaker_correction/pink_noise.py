"""Band-limited pink noise at a fixed level, checked before it plays (Q-06, D-27,
P-22, P-27, P-28).

The at-home full-scale estimate plays pink noise at -22 dBFS RMS or lower through
one speaker and then both, reads the sound level at the seat with the UMIK-1, and
works out the full-scale level from the difference in digital level
(measurement.md, Estimating the full-scale level). The level-limits table
(level-limits.md, Noise and multitones) lets pink noise from 20 Hz to 20 kHz play at
-22 dBFS: the tweeter's slow average decides.

Pink noise holds equal power in each octave. It is made here in the frequency
domain: every Fourier bin from `start_hz` to `stop_hz` gets a magnitude of
1/sqrt(f) and a seeded random phase, and every bin outside the band is zero. The
power in each octave is therefore exactly the same, whichever the seed, and the
seed only picks the waveform. A short half-Hann fade at each end lets it start
and end at zero, without a click. The waveform goes through
`fixed_level.prepare_test_signal`, which sets each named speaker's channel to the
level and runs the pre-check from the playback history: the noise comes back only
as a `CheckedTestSignal`, whose samples are the final speaker channels for the
caller to look at before playback, or is refused with `SignalRefused`. Nothing
here plays.
"""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy

from speaker_correction.fixed_level import CheckedTestSignal, prepare_test_signal
from speaker_correction.precheck import SustainedLimits
from speaker_correction.sustained import SustainedState

DEFAULT_START_HZ = 20.0
DEFAULT_STOP_HZ = 20_000.0
"""level-limits.md, Noise and multitones: pink noise from 20 Hz to 20 kHz."""

DEFAULT_FADE_S = 0.01
"""The half-Hann fade at each end, as for the sweeps."""


@dataclass(frozen=True)
class PinkNoise:
    """The settings of one stretch of pink noise: `duration_s` seconds at
    `level_dbfs` RMS, with equal power in each octave from `start_hz` to `stop_hz`
    and none outside, a half-Hann fade of `fade_s` at each end, and the random
    phases drawn from `seed`."""

    duration_s: float
    level_dbfs: float
    start_hz: float = DEFAULT_START_HZ
    stop_hz: float = DEFAULT_STOP_HZ
    fade_s: float = DEFAULT_FADE_S
    seed: int = 0


def pink_noise_waveform(noise: PinkNoise, sample_rate: float) -> numpy.ndarray:
    """The noise's waveform at an RMS of 1 (before its level is set), (frames,),
    `round(duration_s * sample_rate)` frames. Settings that cannot make band-limited
    noise at this rate are ValueErrors."""
    _check(noise, sample_rate)
    return band_limited_noise(
        lambda frequency: 1 / numpy.sqrt(frequency),
        noise.duration_s,
        sample_rate,
        start_hz=noise.start_hz,
        stop_hz=noise.stop_hz,
        fade_s=noise.fade_s,
        seed=noise.seed,
    )


def band_limited_noise(
    magnitude: Callable[[numpy.ndarray], numpy.ndarray],
    duration_s: float,
    sample_rate: float,
    *,
    start_hz: float,
    stop_hz: float,
    fade_s: float,
    seed: int,
) -> numpy.ndarray:
    """Noise at an RMS of 1, (frames,), `round(duration_s * sample_rate)` frames,
    made in the frequency domain: every Fourier bin from `start_hz` to `stop_hz` gets
    `magnitude(frequency)` and a random phase drawn from `seed`, every bin outside
    the band is zero, and a half-Hann fade of `fade_s` shapes each end. The spectrum
    is therefore exactly the one asked for, whichever the seed. A band that holds
    no bin is a ValueError."""
    frames = round(duration_s * sample_rate)
    frequency = numpy.fft.rfftfreq(frames, 1 / sample_rate)
    band = (frequency >= start_hz) & (frequency <= stop_hz)
    if not numpy.any(band):
        raise ValueError(
            f"{duration_s} s at {sample_rate} Hz holds no frequency from "
            f"{start_hz} Hz to {stop_hz} Hz"
        )
    phase = numpy.random.default_rng(seed).uniform(0, 2 * numpy.pi, frequency.size)
    spectrum = numpy.zeros(frequency.size, dtype=numpy.complex128)
    spectrum[band] = numpy.exp(1j * phase[band]) * magnitude(frequency[band])
    waveform = numpy.fft.irfft(spectrum, frames)
    fade = round(fade_s * sample_rate)
    if fade > 0:
        ramp = 0.5 - 0.5 * numpy.cos(numpy.pi * numpy.arange(fade) / fade)
        waveform[:fade] *= ramp
        waveform[frames - fade :] *= ramp[::-1]
    return waveform / math.sqrt(float(numpy.mean(numpy.square(waveform))))


def generate_pink_noise(
    noise: PinkNoise,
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
    when omitted), each at `level_dbfs` RMS, so one speaker's channel is the same
    whether it plays alone or with the other; the others stay silent. Raises
    `SignalRefused` when the pre-check refuses it, and ValueError for settings that
    cannot make the noise or speakers outside the history.
    """
    waveform = pink_noise_waveform(noise, sample_rate)
    signal = on_speakers(waveform, len(history), speakers, "pink noise")
    return prepare_test_signal(
        signal, noise.level_dbfs, sample_rate, limits=limits, history=history
    )


def on_speakers(
    waveform: numpy.ndarray, count: int, speakers: Sequence[int] | None, name: str
) -> numpy.ndarray:
    """`waveform` on the `speakers` named of `count` (all of them when omitted), the
    others silent: (frames,) for one speaker, (frames, count) otherwise. Speakers
    outside the count are a ValueError naming the signal."""
    playing = tuple(range(count)) if speakers is None else tuple(speakers)
    if not playing or any(not 0 <= speaker < count for speaker in playing):
        raise ValueError(
            f"{name} plays on one or more of the history's {count} speaker(s), not {playing}"
        )
    if count == 1:
        return waveform
    signal = numpy.zeros((waveform.size, count))
    signal[:, list(playing)] = waveform[:, None]
    return signal


def _check(noise: PinkNoise, sample_rate: float) -> None:
    if not (math.isfinite(sample_rate) and sample_rate > 0):
        raise ValueError(f"the sample rate must be a positive number of hertz, not {sample_rate}")
    if not (math.isfinite(noise.start_hz) and noise.start_hz > 0):
        raise ValueError(f"pink noise starts above 0 Hz, not at {noise.start_hz}")
    if not (math.isfinite(noise.stop_hz) and noise.start_hz < noise.stop_hz < sample_rate / 2):
        raise ValueError(
            f"pink noise reaches from {noise.start_hz} Hz to below half the sample rate "
            f"({sample_rate / 2} Hz), not to {noise.stop_hz} Hz"
        )
    if not (math.isfinite(noise.duration_s) and round(noise.duration_s * sample_rate) >= 2):
        raise ValueError(
            f"pink noise lasts a finite time of two samples or more, not {noise.duration_s} s"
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
