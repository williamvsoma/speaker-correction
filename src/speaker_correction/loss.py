"""The weighted time-domain error (D-02, D-12): the one objective that both
fitting and scoring use.

The residual `y - d` is passed through a fixed short error filter, then squared
and averaged over samples (and mic positions, on leading axes). With
`weighting="none"` the filter is the identity and the error is the sample MSE,
the baseline every other weighting is compared with (training.md, Error
weighting). A list of taps is one fixed error filter.

The auditory-band weighting (`erb_weighting`, Q-10, P-02) passes the residual
through a bank of band filters instead, one per ERB band (Glasberg and Moore),
and counts the error in each band relative to the target's energy in that band:

    error = mean over active bands b of  sum (h_b * (y - d))²  /  sum (h_b * d)²

with both sums over samples and mic positions. Each active band contributes
equally, however loud the target is there. A band is active when the target's
energy in it is above zero and no more than `floor_db` (60 dB by default) below
the target's loudest band. Inactive bands are left out: error where the target
has (next to) nothing has no level to be relative to, and is not counted. A
target silent in every band has no error to give and is refused.

Boundary and valid samples: every sample of `y` and `d` counts, and nothing
counts outside them. Every error filter is causal and starts from rest: before
the first sample both signals are taken as silence, which they are, since
nothing is sent before it. The filters' tails past the last sample are dropped.
The fit (`simulation.fit_linear`) solves for exactly this error.

Mic positions (D-06) are kept apart by ID: signals and targets given as
mappings from position ID to signal are scored at each position on its own
(`waveform_error_by_position`), and their error is the mean of those position
errors, so each position counts equally whatever its length or level. A band
weighting is relative to each position's own target. Positions on leading axes
of one array are pooled instead, as above.
"""

import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy
import scipy.fft
import scipy.optimize
import scipy.signal

LOWEST_BAND_HZ = 20.0
"""The centre of the lowest auditory band: the bottom of hearing."""

HIGHEST_BAND_HZ = 20_000.0
"""No band is centred above the top of hearing, nor above 0.45 of the sample rate."""

FLOOR_DB = -60.0
"""How far below the target's loudest band a band may be and still count. A
numerical safeguard against dividing by near-zero band energies, not a
perceptual threshold; whether it changes the result is open (Q-10)."""

_TAIL_DB = -60.0
"""Each band filter runs until the lowest band's envelope is this far below its peak."""


@dataclass(frozen=True, eq=False)
class BandWeighting:
    """Error counted per band, relative to the target in that band, with each
    active band weighted equally. `filters` holds one causal FIR filter per band
    (bands, taps); `centres_hz` their centre frequencies."""

    filters: numpy.ndarray
    centres_hz: numpy.ndarray
    sample_rate_hz: float
    floor_db: float = FLOOR_DB

    def __post_init__(self) -> None:
        filters = numpy.array(self.filters, dtype=numpy.float64)
        centres = numpy.array(self.centres_hz, dtype=numpy.float64)
        if filters.ndim != 2 or filters.shape[0] == 0 or filters.shape[1] == 0:
            raise ValueError("band filters must be a non-empty (bands, taps) array")
        if not numpy.all(numpy.isfinite(filters)):
            raise ValueError("band filters must have finite taps")
        if not numpy.all(numpy.any(filters != 0.0, axis=1)):
            raise ValueError("a band filter of all zeros passes nothing")
        if centres.shape != (filters.shape[0],) or not numpy.all(numpy.isfinite(centres)):
            raise ValueError("give one finite centre frequency per band filter")
        if not (math.isfinite(self.sample_rate_hz) and self.sample_rate_hz > 0):
            raise ValueError(f"the bands' sample rate must be positive, not {self.sample_rate_hz}")
        if not (math.isfinite(self.floor_db) and self.floor_db <= 0):
            raise ValueError(f"the band floor must be finite and at most 0 dB, not {self.floor_db}")
        filters.setflags(write=False)
        centres.setflags(write=False)
        object.__setattr__(self, "filters", filters)
        object.__setattr__(self, "centres_hz", centres)


Weighting = str | Sequence[float] | numpy.ndarray | BandWeighting
"""`"none"`, the taps of a fixed short FIR error filter, or a `BandWeighting`."""


def erb_hz(frequency_hz: Any) -> Any:
    """The equivalent rectangular bandwidth of the auditory filter centred at
    `frequency_hz` (Glasberg and Moore, 1990): 24.7 (4.37 f / 1000 + 1)."""
    return 24.7 * (4.37e-3 * numpy.asarray(frequency_hz) + 1.0)


def erb_number(frequency_hz: Any) -> Any:
    """How many ERBs lie below `frequency_hz`: 21.4 log10(4.37 f / 1000 + 1)."""
    return 21.4 * numpy.log10(4.37e-3 * numpy.asarray(frequency_hz) + 1.0)


def erb_number_to_hz(number: Any) -> Any:
    """The frequency `number` ERBs up: the inverse of `erb_number`."""
    return (10.0 ** (numpy.asarray(number) / 21.4) - 1.0) / 4.37e-3


def erb_weighting(sample_rate_hz: float, floor_db: float = FLOOR_DB) -> BandWeighting:
    """The auditory bands of Glasberg and Moore: one band per ERB, centred from
    20 Hz up to 20 kHz or 0.45 of the sample rate, whichever is lower.

    Each band is a 4th-order gammatone FIR filter of bandwidth 1.019 ERB (SciPy's
    `gammatone`). All filters have one length: until the lowest band's envelope
    has fallen 60 dB below its peak (4,096 taps, 85 ms, at 48 kHz).

    A band's target energy is summed over samples and mic positions. A band is
    inactive, and its error does not count, where the target has no energy in it
    or more than `floor_db` (default `FLOOR_DB`, -60 dB) less than in its loudest
    band. The floor is a numerical safeguard against dividing by near-zero band
    energies, not a perceptual threshold (03-architecture/training.md, Q-10).
    """
    rate = float(sample_rate_hz)
    if not (math.isfinite(rate) and 0.45 * rate > LOWEST_BAND_HZ):
        raise ValueError(
            f"a sample rate of {sample_rate_hz} Hz leaves no room for auditory bands "
            f"above {LOWEST_BAND_HZ:g} Hz"
        )
    highest = min(HIGHEST_BAND_HZ, 0.45 * rate)
    first = erb_number(LOWEST_BAND_HZ)
    count = math.floor(erb_number(highest) - first + 1e-9) + 1
    centres = erb_number_to_hz(first + numpy.arange(count))
    length = _gammatone_length(centres[0], rate)
    filters = numpy.stack(
        [scipy.signal.gammatone(centre, "fir", numtaps=length, fs=rate)[0] for centre in centres]
    )
    return BandWeighting(filters, centres, rate, floor_db)


def _gammatone_length(frequency_hz: float, sample_rate_hz: float) -> int:
    """Taps until the envelope t³ exp(-2π b t), b = 1.019 ERB, is `_TAIL_DB` under
    its peak at 2π b t = 3."""
    level = 10.0 ** (_TAIL_DB / 20.0)
    peak = 3.0 * math.log(3.0) - 3.0
    x = scipy.optimize.brentq(lambda x: 3.0 * math.log(x) - x - peak - math.log(level), 3.0, 200.0)
    bandwidth = 1.019 * float(erb_hz(frequency_hz))
    return math.ceil(x / (2.0 * math.pi * bandwidth) * sample_rate_hz) + 1


def error_filter(weighting: Weighting) -> numpy.ndarray:
    """The taps of the one error filter that `weighting` names."""
    if isinstance(weighting, BandWeighting):
        raise ValueError("a band weighting has one filter per band, not one error filter")
    if isinstance(weighting, str):
        if weighting == "none":
            return numpy.ones(1)
        raise ValueError(f'unknown weighting {weighting!r}: give "none" or the taps of a filter')
    taps = numpy.asarray(weighting, dtype=numpy.float64)
    if taps.ndim != 1 or taps.size == 0 or not numpy.all(numpy.isfinite(taps)):
        raise ValueError("a weighting filter must be a non-empty list of finite taps")
    return taps


def weight(signal: numpy.ndarray, weighting: Weighting) -> numpy.ndarray:
    """Pass `signal` through the one error filter along its last axis: causal,
    from rest, cut to the signal's length."""
    return scipy.signal.lfilter(error_filter(weighting), [1.0], signal, axis=-1)


def split_into_bands(signal: numpy.ndarray, filters: numpy.ndarray) -> numpy.ndarray:
    """Pass `signal` (..., frames) through each filter of (bands, taps): causal,
    from rest, cut to the signal's length. Gives (..., bands, frames)."""
    signal = numpy.asarray(signal, dtype=numpy.float64)
    frames = signal.shape[-1]
    shaped = filters.reshape((1,) * (signal.ndim - 1) + filters.shape)
    split = scipy.signal.fftconvolve(signal[..., None, :], shaped, axes=-1)
    return split[..., :frames]


def _band_energies(signal: numpy.ndarray, filters: numpy.ndarray) -> numpy.ndarray:
    """Energy of `signal` in each band, summed over samples and leading axes."""
    split = split_into_bands(signal, filters)
    return numpy.sum(split**2, axis=tuple(i for i in range(split.ndim) if i != split.ndim - 2))


def _active_bands(energies: numpy.ndarray, floor_db: float) -> numpy.ndarray:
    loudest = numpy.max(energies)
    if not loudest > 0.0:
        raise ValueError("the target is silent in every band: no level to count error against")
    return (energies > 0.0) & (energies >= loudest * 10.0 ** (floor_db / 10.0))


def error_bank(weighting: Weighting, target: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray]:
    """The error filters (bands, taps) and their gains for `target`, so that

        waveform_error(y, target, weighting) == sum_b gains[b] * sum (h_b * (y - target))²

    with the inner sum over samples and leading axes. One error filter has the
    gain 1 / (number of samples); a band weighting gives each active band
    1 / (active bands × the target's energy in it), and an inactive band 0.
    """
    target = numpy.asarray(target, dtype=numpy.float64)
    if not isinstance(weighting, BandWeighting):
        return error_filter(weighting)[None, :], numpy.array([1.0 / target.size])
    energies = _band_energies(target, weighting.filters)
    active = _active_bands(energies, weighting.floor_db)
    gains = numpy.zeros(energies.shape)
    gains[active] = 1.0 / (numpy.count_nonzero(active) * energies[active])
    return weighting.filters, gains


def band_errors(y: Any, d: Any, weighting: BandWeighting) -> numpy.ndarray:
    """The error in each band relative to the target's energy there:
    sum (h_b * (y - d))² / sum (h_b * d)², NaN for an inactive band. Their mean
    over the active bands is `waveform_error(y, d, weighting)`."""
    y, d = _check_signals(y, d)
    y = numpy.asarray(y, dtype=numpy.float64)
    d = numpy.asarray(d, dtype=numpy.float64)
    target_energies = _band_energies(d, weighting.filters)
    active = _active_bands(target_energies, weighting.floor_db)
    errors = numpy.full(target_energies.shape, numpy.nan)
    residual_energies = _band_energies(y - d, weighting.filters)
    errors[active] = residual_energies[active] / target_energies[active]
    return errors


def _check_signals(y: Any, d: Any) -> tuple[Any, Any]:
    if tuple(y.shape) != tuple(d.shape):
        raise ValueError(f"y has shape {tuple(y.shape)} and d has shape {tuple(d.shape)}")
    if len(y.shape) == 0 or y.shape[-1] == 0:
        raise ValueError("the signals hold no samples to score")
    return y, d


def waveform_error(y: Any, d: Any, weighting: Weighting = "none") -> Any:
    """The weighted error of `y` against the target `d`, time on the last axis:
    the mean of the squared error-filtered residual, or for a band weighting the
    mean over active bands of each band's error relative to the target there.

    Given mappings from mic position ID to signal, it is the mean over positions
    of each position's error (`waveform_error_by_position`).

    NumPy arrays give a float. Torch tensors give a scalar tensor through which
    the error backpropagates to `y` (and `d`).
    """
    if isinstance(y, Mapping) or isinstance(d, Mapping):
        errors = list(waveform_error_by_position(y, d, weighting).values())
        return sum(errors[1:], errors[0]) / len(errors)
    if not isinstance(weighting, BandWeighting):
        error_filter(weighting)
    _check_signals(y, d)
    torch = _torch_if(y, d)
    if torch is not None:
        if isinstance(weighting, BandWeighting):
            return _torch_band_error(torch, y, d, weighting)
        residual = torch.as_tensor(y) - torch.as_tensor(d)
        return _torch_filtered_mean_square(torch, residual, error_filter(weighting))
    if isinstance(weighting, BandWeighting):
        return float(numpy.nanmean(band_errors(y, d, weighting)))
    residual = numpy.asarray(y, dtype=numpy.float64) - numpy.asarray(d, dtype=numpy.float64)
    return float(numpy.mean(weight(residual, weighting) ** 2))


def waveform_error_by_position(y: Any, d: Any, weighting: Weighting = "none") -> dict[str, Any]:
    """The `waveform_error` at each mic position: `y` and `d` map the same
    position IDs to the mic signal and the target there. Gives the errors by
    position ID, in the order of `y`, each the mean over that position's own
    samples (and relative to its own target's bands, for a band weighting).
    """
    if not (isinstance(y, Mapping) and isinstance(d, Mapping)):
        raise ValueError("give the signals and the targets by position: mappings from position IDs")
    if set(y) != set(d):
        raise ValueError(f"the signals' positions {sorted(y)} and the targets' {sorted(d)} differ")
    if not y:
        raise ValueError("there is no position to score")
    return {position: waveform_error(y[position], d[position], weighting) for position in y}


def effort_penalty(u: Any, effort_lambda: float, effort_filter: Weighting = "none") -> Any:
    """The effort penalty (P-01): `effort_lambda` times the mean of the squared
    drive `u` after the fixed effort filter, time on the last axis, averaged over
    output samples (and speakers, on leading axes).

    This is the second term of the loss, `λ · mean((V * u)²)` in training.md, with
    `u` the signal the corrector sends to the speaker. It charges for drive
    energy, so it caps boost: at one frequency where the room passes a fraction
    `g`, the best corrector gain becomes `g / (g² + λ)`, at most `1 / (2√λ)`.
    `effort_filter` is `V`, named and checked as a weighting is: `"none"` (the
    identity) or its taps. It lets the penalty be stricter in chosen ranges.

    NumPy arrays give a float; torch tensors give a scalar tensor that
    backpropagates to `u`.
    """
    effort_lambda = check_effort_lambda(effort_lambda)
    try:
        taps = error_filter(effort_filter)
    except ValueError as problem:
        raise ValueError(f"effort filter: {problem}") from None
    if len(u.shape) == 0 or u.shape[-1] == 0:
        raise ValueError("the drive holds no samples to charge for")
    torch = _torch_if(u)
    if torch is not None:
        return effort_lambda * _torch_filtered_mean_square(torch, torch.as_tensor(u), taps)
    drive = numpy.asarray(u, dtype=numpy.float64)
    return effort_lambda * float(numpy.mean(weight(drive, taps) ** 2))


def check_effort_lambda(effort_lambda: float) -> float:
    """`effort_lambda` as a float, refused unless finite and not negative."""
    effort_lambda = float(effort_lambda)
    if not 0.0 <= effort_lambda < float("inf"):
        raise ValueError(f"effort_lambda must be finite and not negative, not {effort_lambda}")
    return effort_lambda


def _torch_if(*signals: Any) -> Any:
    """torch, if any of `signals` is a tensor; None otherwise. torch is never
    imported here, so NumPy callers do not load it."""
    torch = sys.modules.get("torch")
    if torch is not None and any(isinstance(s, torch.Tensor) for s in signals):
        return torch
    return None


_DIRECT_TAPS = 64
"""Filters up to this many taps are applied by direct convolution; longer ones
(the ISO 226 filter, the gammatone bank) by FFT, which gives the same samples
to rounding in a fraction of the time on a long signal."""


def _torch_filter(torch: Any, signal: Any, filters: numpy.ndarray) -> Any:
    """Each row of `signal` through each filter, causal from rest: (rows, bands, frames)."""
    kernel = torch.tensor(filters, dtype=signal.dtype, device=signal.device)
    frames = signal.shape[-1]
    rows = signal.reshape(-1, 1, frames)
    if kernel.shape[-1] <= _DIRECT_TAPS:
        padded = torch.nn.functional.pad(rows, (kernel.shape[-1] - 1, 0))
        return torch.nn.functional.conv1d(padded, kernel.flip(-1).unsqueeze(1))
    size = scipy.fft.next_fast_len(frames + kernel.shape[-1] - 1, real=True)
    spectra = torch.fft.rfft(rows, size) * torch.fft.rfft(kernel, size).unsqueeze(0)
    return torch.fft.irfft(spectra, size)[..., :frames]


def _torch_filtered_mean_square(torch: Any, signal: Any, taps: numpy.ndarray) -> Any:
    return torch.mean(_torch_filter(torch, signal, taps[None, :]) ** 2)


def _torch_band_error(torch: Any, y: Any, d: Any, weighting: BandWeighting) -> Any:
    y = torch.as_tensor(y)
    d = torch.as_tensor(d)
    residual = y - d
    target_energies = torch.sum(_torch_filter(torch, d, weighting.filters) ** 2, dim=(0, 2))
    active = _active_bands(target_energies.detach().cpu().numpy(), weighting.floor_db)
    mask = torch.as_tensor(active, device=residual.device)
    residual_bands = _torch_filter(torch, residual, weighting.filters)
    residual_energies = torch.sum(residual_bands**2, dim=(0, 2))
    return torch.mean(residual_energies[mask] / target_energies[mask])
