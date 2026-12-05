"""Time alignment, done before any filter is fitted (D-05).

Each speaker's first arrival at a mic position is read from its solo take: the
signal played through that speaker alone and what the mic recorded. The
cross-correlation of the two, over the played signal's energy, is the impulse
response from the speaker to the mic when the played signal is white noise or a
sweep whose spectrum is flat (its autocorrelation a single peak). A log sweep's
spectrum falls with frequency, so its recording is divided by the sweep instead
(`sweep_response`). In either response the first arrival (`first_arrival`) is the
earliest lag that comes within `ARRIVAL_THRESHOLD_DB` of the strongest peak, then
up to that lag's own peak, so a later reflection stronger than the direct sound
does not move it.

At the reference position the nearer speaker is delayed to the later arrival
(`align_speakers`), so the four filters are fitted with the speakers' direct
sound arriving together. The stereo target still uses each speaker's own first
arrival at each position (P-33).
"""

from collections.abc import Sequence

import numpy
import scipy.signal

ARRIVAL_THRESHOLD_DB = -20.0
"""How far below the cross-correlation's strongest peak a first arrival may be."""


def estimate_arrival_times(played: Sequence, observed: Sequence) -> tuple[int, ...]:
    """Each speaker's first arrival, in samples, from matched solo takes.

    `played[i]` is the signal sent to speaker i alone and `observed[i]` the mic
    recording of it, the same length and starting at the same sample (P-34).
    Gives one arrival per speaker, in the order given."""
    played = [numpy.asarray(signal, dtype=numpy.float64) for signal in played]
    observed = [numpy.asarray(signal, dtype=numpy.float64) for signal in observed]
    if len(played) != len(observed):
        raise ValueError(
            f"give one recording per played signal: {len(played)} played, "
            f"{len(observed)} recorded"
        )
    return tuple(_first_arrival(p, o) for p, o in zip(played, observed, strict=True))


def _first_arrival(played: numpy.ndarray, observed: numpy.ndarray) -> int:
    if played.ndim != 1 or observed.ndim != 1 or played.size != observed.size:
        raise ValueError(
            f"a solo take's played and recorded signals must be one channel of the "
            f"same length, not shapes {played.shape} and {observed.shape}"
        )
    energy = float(played @ played)
    if not energy > 0:
        raise ValueError("a played signal is silent, so it marks no arrival")
    # Lags 0 and on: the mic cannot hear a sound before it is played.
    response = scipy.signal.correlate(observed, played, mode="full", method="fft")
    return first_arrival(response[played.size - 1 :] / energy)


def first_arrival(impulse_response: Sequence) -> int:
    """The first arrival in an impulse response whose index 0 is the moment the
    sound was played: the earliest lag within `ARRIVAL_THRESHOLD_DB` of its
    strongest peak, then up to that lag's own peak.

    The response is a cross-correlation with a white played signal, or a
    recording divided by the sweep that played (`sweep_response`)."""
    response = numpy.abs(numpy.asarray(impulse_response, dtype=numpy.float64))
    if response.ndim != 1 or response.size == 0:
        raise ValueError(f"an impulse response is one channel, not shape {response.shape}")
    if not numpy.isfinite(response).all():
        raise ValueError("an impulse response holds a NaN or infinity")
    strongest = float(response.max())
    if not strongest > 0:
        raise ValueError("a recording is silent, so it holds no arrival")
    lag = int(numpy.argmax(response >= strongest * 10 ** (ARRIVAL_THRESHOLD_DB / 20)))
    while lag + 1 < response.size and response[lag + 1] > response[lag]:
        lag += 1
    return lag


def align_speakers(arrival_times, reference_position) -> tuple[int, ...]:
    """The delay, in samples, for each speaker's drive that makes its first
    arrival at the reference position match the latest one there.

    `arrival_times[reference_position]` holds one arrival per speaker, as
    `estimate_arrival_times` gives them: `arrival_times` is a list of positions
    or a mapping from a position's name. Equal arrivals need no delay."""
    arrivals = tuple(int(a) for a in arrival_times[reference_position])
    if not arrivals or min(arrivals) < 0:
        raise ValueError(f"the arrival times must be samples from 0 on: {arrivals}")
    latest = max(arrivals)
    return tuple(latest - arrival for arrival in arrivals)
