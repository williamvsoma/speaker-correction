"""The sustained level measurement (P-28): how hard a signal loads a driver over time.

The same small function does two jobs (level-limits.md, The check). Run on music,
it reads off the limits; run on a test sound, it gives the values the pre-check
compares with them. For one speaker's signal: split it at the Rokit's 2.6 kHz
crossover, square each band's samples, pass that power through a first-order
running average, and note the highest value the average reaches, as an RMS level
in dBFS. A steady tone whose peaks touch full scale reads -3 dBFS.

`measure_sustained_levels` gives the four numbers: the woofer and tweeter bands,
each under the fast (0.8 s) and the slow (20 s) average, from rest.

The averages carry on from one sound to the next and fall during silence, as a coil
cools. `measure_sustained` starts from a `SustainedState`, where one speaker's
measurement stood after the samples before (each band's crossover filter and its
two averages), and gives the levels of the new samples with the state after them.
So a sequence measured in pieces reads as the whole sequence does, and `rest` lets
the averages fall over a stretch of silence. A state is never changed in place:
measuring a sound that is then refused leaves the history it started from as it
was. Nothing here plays or records.
"""

import math
from dataclasses import dataclass, replace

import numpy
from scipy import signal as scipy_signal

CROSSOVER_HZ = 2600.0
"""The Rokit's crossover, where the woofer band ends and the tweeter band begins."""

FAST_TIME_CONSTANT_S = 0.8
"""The fast running average's time constant: Chapman's tweeter voice-coil constant."""

SLOW_TIME_CONSTANT_S = 20.0
"""The slow running average's time constant: rounded from Chapman's 19.2 s gap
constant, a stand-in for everything slower than the voice coil."""

FULL_SCALE = 1.0
"""Full scale for floating-point samples; 0 dBFS is a mean square of FULL_SCALE**2."""

RINGING_S = 1.0
"""How much of a rest `rest` runs through the crossover filters sample by sample.
They ring out within milliseconds; past this the averages fall by their rule alone."""


def woofer_band(samples: numpy.ndarray, sample_rate: float) -> numpy.ndarray:
    """The part of one speaker's signal below the crossover.

    A second-order Butterworth low-pass at 2.6 kHz (12 dB per octave), so that a
    tone just below the crossover is counted partly into the tweeter band too. The
    filter starts from rest, as if silence came before the signal.
    """
    band, _ = _crossover_band(samples, sample_rate, "lowpass", None)
    return band


def tweeter_band(samples: numpy.ndarray, sample_rate: float) -> numpy.ndarray:
    """The part of one speaker's signal above the crossover.

    A second-order Butterworth high-pass at 2.6 kHz (12 dB per octave), the partner
    of `woofer_band`. Its gentle slope counts a tone just below the crossover partly
    into this band, as the real tweeter receives part of it (level-limits.md, Why
    these bands). The filter starts from rest, as if silence came before the signal.
    """
    band, _ = _crossover_band(samples, sample_rate, "highpass", None)
    return band


def _crossover_band(
    samples: numpy.ndarray, sample_rate: float, kind: str, filter_state: tuple[float, ...] | None
) -> tuple[numpy.ndarray, tuple[float, ...]]:
    """One band of `samples`, the crossover filter starting from `filter_state` (at
    rest when None), and the filter's state after the last sample."""
    samples = numpy.asarray(samples, dtype=numpy.float64)
    sections = scipy_signal.butter(2, CROSSOVER_HZ, btype=kind, fs=sample_rate, output="sos")
    initial = numpy.zeros((sections.shape[0], 2))
    if filter_state is not None:
        initial = numpy.asarray(filter_state, dtype=numpy.float64).reshape(initial.shape)
    if samples.size == 0:
        return samples.copy(), tuple(float(value) for value in initial.ravel())
    band, final = scipy_signal.sosfilt(sections, samples, zi=initial)
    return band, tuple(float(value) for value in final.ravel())


def running_average(
    power: numpy.ndarray, sample_rate: float, time_constant_s: float, start: float = 0.0
) -> numpy.ndarray:
    """A first-order running average of `power`, sample by sample.

    At each sample it moves the fraction 1 - exp(-1 / (time constant x sample
    rate)) of the way towards the present value, starting from `start`: zero, a
    cold start, unless the average carries on from earlier samples. After one
    time constant of a steady input it has covered about 63% of the way, and in
    silence it falls by the same rule.
    """
    if not time_constant_s > 0:
        raise ValueError(f"the time constant must be positive, not {time_constant_s}")
    if not sample_rate > 0:
        raise ValueError(f"the sample rate must be positive, not {sample_rate}")
    fraction = -math.expm1(-1 / (time_constant_s * sample_rate))
    power = numpy.asarray(power, dtype=numpy.float64)
    if power.size == 0:
        return power.copy()
    average, _ = scipy_signal.lfilter(
        [fraction], [1.0, fraction - 1.0], power, zi=[(1.0 - fraction) * start]
    )
    return average


def highest_average_dbfs(band: numpy.ndarray, sample_rate: float, time_constant_s: float) -> float:
    """The highest value the running average of a band's squared samples reaches,
    as an RMS level in dBFS. Silence, or no samples, reads minus infinity."""
    band = numpy.asarray(band, dtype=numpy.float64)
    return _highest_dbfs(running_average(numpy.square(band), sample_rate, time_constant_s))


def _highest_dbfs(average: numpy.ndarray) -> float:
    if average.size == 0:
        return -math.inf
    highest = float(numpy.max(average))
    if highest <= 0:
        return -math.inf
    return 10 * math.log10(highest / FULL_SCALE**2)


@dataclass(frozen=True)
class SustainedLevels:
    """The four sustained levels of one speaker's signal (P-28): the highest value
    each band's fast and slow average reaches, as RMS levels in dBFS."""

    woofer_fast: float
    woofer_slow: float
    tweeter_fast: float
    tweeter_slow: float


@dataclass(frozen=True)
class SustainedState:
    """Where one speaker's sustained measurement stands after the samples it has
    played: each band's crossover filter state, and the value of each band's fast
    and slow running average as a mean square with full scale at 1.0 (not dBFS, so
    it carries on exactly). It belongs to one sample rate. Frozen: measuring from
    it never changes it."""

    sample_rate: float
    woofer_filter: tuple[float, ...]
    tweeter_filter: tuple[float, ...]
    woofer_fast: float
    woofer_slow: float
    tweeter_fast: float
    tweeter_slow: float

    @classmethod
    def cold(cls, sample_rate: float) -> "SustainedState":
        """A speaker that has played nothing: filters at rest and every average at
        zero, as at the start of a session."""
        if not sample_rate > 0:
            raise ValueError(f"the sample rate must be positive, not {sample_rate}")
        _, at_rest = _crossover_band(numpy.zeros(0), sample_rate, "lowpass", None)
        return cls(sample_rate, at_rest, at_rest, 0.0, 0.0, 0.0, 0.0)


@dataclass(frozen=True)
class SustainedMeasurement:
    """The four sustained levels of a sound measured from a state, and the state
    after its last sample: the next sound's starting point if this one plays."""

    levels: SustainedLevels
    state: SustainedState


AVERAGES = (
    ("woofer_fast", "lowpass", FAST_TIME_CONSTANT_S),
    ("woofer_slow", "lowpass", SLOW_TIME_CONSTANT_S),
    ("tweeter_fast", "highpass", FAST_TIME_CONSTANT_S),
    ("tweeter_slow", "highpass", SLOW_TIME_CONSTANT_S),
)
"""Each sustained level: its band's crossover filter and its time constant."""


def measure_sustained(
    samples: numpy.ndarray, sample_rate: float, state: SustainedState | None = None
) -> SustainedMeasurement:
    """The sustained levels of one speaker's signal, shape (frames,) with full scale
    at 1.0, carrying on from `state` (a cold start when None), and the state after.

    The levels are the highest value each average reaches over these samples, so a
    sequence measured in pieces has, piece by piece, the levels and end state of the
    whole. `state` is not changed. A state at another sample rate is a ValueError.
    """
    samples = numpy.asarray(samples, dtype=numpy.float64)
    if samples.ndim != 1:
        raise ValueError(f"one speaker's signal is (frames,), not {samples.shape}")
    if state is None:
        state = SustainedState.cold(sample_rate)
    if state.sample_rate != sample_rate:
        raise ValueError(
            f"the state was measured at sample rate {state.sample_rate}, not {sample_rate}"
        )
    woofer, woofer_filter = _crossover_band(samples, sample_rate, "lowpass", state.woofer_filter)
    tweeter, tweeter_filter = _crossover_band(
        samples, sample_rate, "highpass", state.tweeter_filter
    )
    power = {"lowpass": numpy.square(woofer), "highpass": numpy.square(tweeter)}
    highest: dict[str, float] = {}
    last: dict[str, float] = {}
    for name, kind, time_constant_s in AVERAGES:
        start = getattr(state, name)
        average = running_average(power[kind], sample_rate, time_constant_s, start)
        highest[name] = _highest_dbfs(average)
        last[name] = float(average[-1]) if average.size else start
    return SustainedMeasurement(
        levels=SustainedLevels(**highest),
        state=SustainedState(sample_rate, woofer_filter, tweeter_filter, **last),
    )


def rest(state: SustainedState, frames: int) -> SustainedState:
    """The state after `frames` of silence: a rest between sounds counts, as a
    coil cools.

    The first `RINGING_S` runs through the filters as silent samples would; for the
    remaining n frames each average falls by exp(-n / (time constant x sample
    rate)), so an hour's rest costs no more than a second's.
    """
    if frames < 0:
        raise ValueError(f"a rest is a number of frames, 0 or more, not {frames}")
    ringing = min(frames, math.ceil(RINGING_S * state.sample_rate))
    state = measure_sustained(numpy.zeros(ringing), state.sample_rate, state).state
    remaining = frames - ringing
    if remaining == 0:
        return state
    fallen = {
        name: getattr(state, name) * math.exp(-remaining / (time_constant_s * state.sample_rate))
        for name, _, time_constant_s in AVERAGES
    }
    return replace(state, **fallen)


def measure_sustained_levels(samples: numpy.ndarray, sample_rate: float) -> SustainedLevels:
    """The sustained level measurement of level-limits.md, The check, for one
    speaker's signal, shape (frames,), with full scale at 1.0.

    Run on music it reads off the limits; run on a test sound it gives the values
    the pre-check compares with them. Each band and each average starts from rest;
    `measure_sustained` carries on from earlier samples instead.
    """
    return measure_sustained(samples, sample_rate).levels
