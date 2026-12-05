"""The weighted time-domain error (D-02, D-12): the one objective that both
fitting and scoring use.

The residual `y - d` is passed through a fixed short error filter, then squared
and averaged over samples (and mic positions, on leading axes). With
`weighting="none"` the filter is the identity and the error is the sample MSE,
the baseline every other weighting is compared with (training.md, Error
weighting). Otherwise `weighting` is the filter's taps, fixed before training.

Boundary and valid samples: every sample of `y` and `d` counts, and nothing
counts outside them. The error filter is causal and starts from rest: before
the first sample both signals are taken as silence, which they are, since
nothing is sent before it. The filter's tail past the last sample is dropped.
The fit (`simulation.fit_linear`) solves for exactly this error.
"""

import sys
from collections.abc import Sequence
from typing import Any

import numpy
import scipy.signal

Weighting = str | Sequence[float] | numpy.ndarray
"""`"none"`, or the taps of a fixed short FIR error filter."""


def error_filter(weighting: Weighting) -> numpy.ndarray:
    """The taps of the error filter that `weighting` names."""
    if isinstance(weighting, str):
        if weighting == "none":
            return numpy.ones(1)
        raise ValueError(f'unknown weighting {weighting!r}: give "none" or the taps of a filter')
    taps = numpy.asarray(weighting, dtype=numpy.float64)
    if taps.ndim != 1 or taps.size == 0 or not numpy.all(numpy.isfinite(taps)):
        raise ValueError("a weighting filter must be a non-empty list of finite taps")
    return taps


def weight(signal: numpy.ndarray, weighting: Weighting) -> numpy.ndarray:
    """Pass `signal` through the error filter along its last axis: causal, from
    rest, cut to the signal's length."""
    return scipy.signal.lfilter(error_filter(weighting), [1.0], signal, axis=-1)


def waveform_error(y: Any, d: Any, weighting: Weighting = "none") -> Any:
    """Mean of the squared error-filtered residual `y - d`, time on the last axis.

    NumPy arrays give a float. Torch tensors give a scalar tensor through which
    the error backpropagates to `y` (and `d`).
    """
    if tuple(y.shape) != tuple(d.shape):
        raise ValueError(f"y has shape {tuple(y.shape)} and d has shape {tuple(d.shape)}")
    taps = error_filter(weighting)
    if len(y.shape) == 0 or y.shape[-1] == 0:
        raise ValueError("the signals hold no samples to score")
    torch = _torch_if(y, d)
    if torch is not None:
        return _torch_filtered_mean_square(torch, torch.as_tensor(y) - torch.as_tensor(d), taps)
    residual = numpy.asarray(y, dtype=numpy.float64) - numpy.asarray(d, dtype=numpy.float64)
    return float(numpy.mean(weight(residual, taps) ** 2))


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


def _torch_filtered_mean_square(torch: Any, signal: Any, taps: numpy.ndarray) -> Any:
    kernel = torch.as_tensor(taps, dtype=signal.dtype, device=signal.device)
    frames = signal.shape[-1]
    rows = signal.reshape(-1, 1, frames)
    padded = torch.nn.functional.pad(rows, (kernel.numel() - 1, 0))
    filtered = torch.nn.functional.conv1d(padded, kernel.flip(0).view(1, 1, -1))
    return torch.mean(filtered**2)
