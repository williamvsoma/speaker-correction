"""The linear-only baseline, its lookback and smoothing chosen on validation
data (P-32).

The baseline is fitted on its own (P-32): every candidate is a fresh
`fit_linear` on the fitting input, never a start from filters another method
holds or has trained. The joint system starts from a linear fit too (P-05) and
can tune the same two settings, but trains a copy of its filters; fitted
filters are read-only, so that training cannot reach back into the baseline.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy

from speaker_correction.loss import Weighting
from speaker_correction.simulation import (
    SAMPLE_RATE,
    LinearCorrector,
    LinearFilters,
    Room,
    fit_linear,
    held_out_error,
)


@dataclass(frozen=True)
class LinearBaseline:
    """The chosen fit, its settings, and the validation error of every candidate,
    keyed by (lookback_ms, linear_smoothing)."""

    corrector: LinearCorrector | LinearFilters
    lookback_ms: float
    linear_smoothing: float
    validation_errors: dict[tuple[float, float], float]


def select_linear_baseline(
    room: Room | Sequence[Room],
    fitting: numpy.ndarray,
    validation: numpy.ndarray,
    *,
    lookbacks_ms: Sequence[float],
    smoothings: Sequence[float],
    lookahead: int | None = None,
    sample_rate_hz: int = SAMPLE_RATE,
    linear_regularization: float = 1e-6,
    weighting: Weighting = "none",
    effort_lambda: float = 0.0,
    effort_filter: Weighting = "none",
) -> LinearBaseline:
    """Fit the linear corrector on `fitting` for every lookback and smoothing in
    the grid, score each with `held_out_error` on `validation` under the same
    `weighting`, and keep the lowest. The lookahead, regularisation and effort
    penalty are shared by every candidate (P-32: the same delay and output
    limits). Ties go to the first candidate in the grid's order."""
    candidates = [(float(b), float(s)) for b in lookbacks_ms for s in smoothings]
    if not candidates:
        raise ValueError("give at least one lookback and one smoothing: there is no candidate")
    errors: dict[tuple[float, float], float] = {}
    best: tuple[float, float, LinearCorrector | LinearFilters] | None = None
    for lookback_ms, smoothing in candidates:
        corrector = fit_linear(
            room,
            fitting,
            lookback_ms=lookback_ms,
            lookahead=lookahead,
            sample_rate_hz=sample_rate_hz,
            linear_smoothing=smoothing,
            linear_regularization=linear_regularization,
            weighting=weighting,
            effort_lambda=effort_lambda,
            effort_filter=effort_filter,
        )
        error = float(held_out_error(room, corrector, validation, weighting=weighting))
        errors[(lookback_ms, smoothing)] = error
        if best is None or error < errors[best[:2]]:
            best = (lookback_ms, smoothing, corrector)
    assert best is not None
    return LinearBaseline(
        corrector=best[2],
        lookback_ms=best[0],
        linear_smoothing=best[1],
        validation_errors=errors,
    )
