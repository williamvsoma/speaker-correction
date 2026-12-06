"""A logarithmic sweep at a fixed level, checked before it plays (D-08, P-10, P-22, P-27).

One generator serves every sweep the measurement plays: the sweeps for time
alignment and impulse responses, the timing markers (P-34) and the short drift
sweeps every ten minutes of a long take (P-10). The caller says which by the
settings (`LogSweep`): the endpoints, the duration and the fixed RMS level. No
sweep level is planned yet (measurement.md, Stimuli), so there is no default; the
level-limits table (level-limits.md, Sweeps) says what each length may be.

The frequency rises exponentially, `start_hz * (stop_hz / start_hz) ** (t / T)`, so
the sweep spends equal time in each octave. A short half-Hann fade at each end lets
it start and end at zero, without a click. The waveform goes through
`fixed_level.prepare_test_signal`, which sets each named speaker's channel to the
level and runs the pre-check from the playback history: a sweep comes back only as
a `CheckedTestSignal`, or is refused with `SignalRefused`. Nothing here plays.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy

from speaker_correction.fixed_level import CheckedTestSignal, prepare_test_signal
from speaker_correction.precheck import SustainedLimits
from speaker_correction.sustained import SustainedState

DEFAULT_FADE_S = 0.01
"""The half-Hann fade at each end, as in the simulated takes' sweeps."""


@dataclass(frozen=True)
class LogSweep:
    """The settings of one sweep: from `start_hz` up to `stop_hz` over `duration_s`
    seconds, at `level_dbfs` RMS, with a half-Hann fade of `fade_s` at each end."""

    start_hz: float
    stop_hz: float
    duration_s: float
    level_dbfs: float
    fade_s: float = DEFAULT_FADE_S


def log_sweep_waveform(sweep: LogSweep, sample_rate: float) -> numpy.ndarray:
    """The sweep's waveform at amplitude 1 (before its level is set), (frames,),
    `round(duration_s * sample_rate)` frames. Settings that cannot make a sweep at
    this rate are ValueErrors."""
    _check(sweep, sample_rate)
    frames = round(sweep.duration_s * sample_rate)
    t = numpy.arange(frames) / sample_rate
    octaves = math.log(sweep.stop_hz / sweep.start_hz)
    seconds = frames / sample_rate
    phase = 2 * numpy.pi * sweep.start_hz * seconds / octaves * numpy.expm1(t * octaves / seconds)
    waveform = numpy.sin(phase)
    fade = round(sweep.fade_s * sample_rate)
    if fade > 0:
        ramp = 0.5 - 0.5 * numpy.cos(numpy.pi * numpy.arange(fade) / fade)
        waveform[:fade] *= ramp
        waveform[frames - fade :] *= ramp[::-1]
    return waveform


def generate_log_sweep(
    sweep: LogSweep,
    sample_rate: float,
    *,
    limits: SustainedLimits,
    history: Sequence[SustainedState],
    speakers: Sequence[int] | None = None,
) -> CheckedTestSignal:
    """The sweep at its fixed level, checked by the pre-check from `history` against
    `limits`.

    The signal has one channel per speaker in `history`: (frames,) for one speaker,
    (frames, 2) for both. The sweep plays on the `speakers` named (all of them when
    omitted), each at `level_dbfs` RMS; the others stay silent. Raises `SignalRefused`
    when the pre-check refuses it, and ValueError for settings that cannot make a
    sweep or speakers outside the history.
    """
    waveform = log_sweep_waveform(sweep, sample_rate)
    count = len(history)
    playing = tuple(range(count)) if speakers is None else tuple(speakers)
    if not playing or any(not 0 <= speaker < count for speaker in playing):
        raise ValueError(
            f"a sweep plays on one or more of the history's {count} speaker(s), not {playing}"
        )
    if count == 1:
        signal = waveform
    else:
        signal = numpy.zeros((waveform.size, count))
        signal[:, list(playing)] = waveform[:, None]
    return prepare_test_signal(
        signal, sweep.level_dbfs, sample_rate, limits=limits, history=history
    )


def _check(sweep: LogSweep, sample_rate: float) -> None:
    if not (math.isfinite(sample_rate) and sample_rate > 0):
        raise ValueError(f"the sample rate must be a positive number of hertz, not {sample_rate}")
    if not (math.isfinite(sweep.start_hz) and sweep.start_hz > 0):
        raise ValueError(f"a log sweep starts above 0 Hz, not at {sweep.start_hz}")
    if not (math.isfinite(sweep.stop_hz) and sweep.start_hz < sweep.stop_hz < sample_rate / 2):
        raise ValueError(
            f"a sweep rises from {sweep.start_hz} Hz to below half the sample rate "
            f"({sample_rate / 2} Hz), not to {sweep.stop_hz} Hz"
        )
    if not (math.isfinite(sweep.duration_s) and round(sweep.duration_s * sample_rate) >= 2):
        raise ValueError(
            f"a sweep lasts a finite time of two samples or more, not {sweep.duration_s} s"
        )
    if not math.isfinite(sweep.level_dbfs):
        raise ValueError(f"the level must be a finite number of dBFS, not {sweep.level_dbfs}")
    if not (math.isfinite(sweep.fade_s) and 0 <= sweep.fade_s <= sweep.duration_s / 2):
        raise ValueError(
            f"each fade lasts 0 s up to half the sweep ({sweep.duration_s / 2} s), "
            f"not {sweep.fade_s} s"
        )
