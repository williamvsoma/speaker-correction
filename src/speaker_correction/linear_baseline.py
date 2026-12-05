"""The linear-only baseline, its lookback, lookahead and smoothing chosen on
validation data (P-32).

The baseline is fitted on its own (P-32): every candidate is a fresh fit on
the training input, never a start from filters another method holds or has
trained. The joint system starts from a linear fit too (P-05) and can tune the
same settings, but trains a copy of its filters; fitted filters are read-only,
so that training cannot reach back into the baseline.

Two forms:

- `select_linear_baseline` fits with `fit_linear` through the simulator's
  rooms and scores with `held_out_error`: the linear corrector on its own.
- `fit_linear_baseline` and `tune_linear_baseline` are Route A's baseline
  (P-05, P-32): the four linear paths fitted through the frozen, fitted
  forward model (`forward_model`), from the regularised least-squares start,
  with the waveform and effort objective, within the cross-feed cap after
  each update (D-18), and tuned under the joint corrector's delay and output
  limits. They read the training and validation portions only (D-31). The
  neural gain is measured against this baseline.
"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType

import numpy
import scipy.fft
import scipy.signal

from speaker_correction.cross_feed_cap import CrossFeedCap
from speaker_correction.cross_feed_constraint import (
    CROSS_FEED_TOLERANCE,
    constrain_cross_feed,
    cross_feed_excess,
)
from speaker_correction.forward_model import ForwardModel, predict_mics
from speaker_correction.loss import Weighting, effort_penalty, error_bank, waveform_error
from speaker_correction.portions import Portion, Split
from speaker_correction.shared_target import Target, TargetSettings
from speaker_correction.simulation import (
    LOOKAHEAD_MS,
    PATHS,
    SAMPLE_RATE,
    LinearCorrector,
    LinearFilters,
    Room,
    apply_linear,
    fit_linear,
    held_out_error,
    smoothing_profile,
)


@dataclass(frozen=True)
class LinearBaseline:
    """The chosen fit, its settings, and the validation error of every candidate,
    keyed by (lookback_ms, linear_smoothing). `lookahead_ms` is the one
    lookahead every candidate shared; the corrector reports it, and the chosen
    lookback, in samples."""

    corrector: LinearCorrector | LinearFilters
    lookback_ms: float
    linear_smoothing: float
    lookahead_ms: float
    validation_errors: dict[tuple[float, float], float]


def select_linear_baseline(
    room: Room | Sequence[Room],
    fitting: numpy.ndarray,
    validation: numpy.ndarray,
    *,
    lookbacks_ms: Sequence[float],
    smoothings: Sequence[float],
    lookahead_ms: float = LOOKAHEAD_MS,
    sample_rate_hz: int = SAMPLE_RATE,
    linear_regularization: float = 1e-6,
    weighting: Weighting = "none",
    effort_lambda: float = 0.0,
    effort_filter: Weighting = "none",
) -> LinearBaseline:
    """Fit the linear corrector on `fitting` for every lookback and smoothing in
    the grid, score each with `held_out_error` on `validation` under the same
    `weighting`, and keep the lowest. The lookahead (250 ms unless given, D-33),
    regularisation and effort penalty are shared by every candidate (P-32: the
    same delay and output limits); the lookahead is set apart from the
    lookbacks (D-07), so a lookahead sweep (Q-28) calls this once per
    lookahead. Ties go to the first candidate in the grid's order."""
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
            lookahead_ms=lookahead_ms,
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
        lookahead_ms=float(lookahead_ms),
        validation_errors=errors,
    )


# Route A's linear-only baseline: fitted through the frozen forward model.

STEPS = 200
"""How many updates the fit through the forward model makes from its
least-squares start."""

LEARNING_RATE = 1e-3
"""The Adam step of the fit through the forward model: about the most any tap
moves in one update."""


@dataclass(frozen=True)
class BaselineSetting:
    """One setting of the linear-only baseline's search (P-32): how far its
    filters reach after (`lookback_ms`) and ahead of (`lookahead_ms`) the
    target's moment, and how strongly their taps are smoothed."""

    lookback_ms: float
    lookahead_ms: float
    linear_smoothing: float


def search_grid(
    *,
    lookbacks_ms: Sequence[float],
    lookaheads_ms: Sequence[float],
    smoothings: Sequence[float],
) -> tuple[BaselineSetting, ...]:
    """Every combination of the given lookbacks, lookaheads and smoothings, the
    lookback varying slowest and the smoothing fastest."""
    return tuple(
        BaselineSetting(float(b), float(a), float(s))
        for b in lookbacks_ms
        for a in lookaheads_ms
        for s in smoothings
    )


@dataclass(frozen=True)
class TunedLinearBaseline:
    """What `tune_linear_baseline` chose: the `setting`, the validation score of
    every setting in the search (`validation_scores`, read-only, in the
    search's order) and the baseline's own `filters`, fitted at the chosen
    setting."""

    setting: BaselineSetting
    validation_scores: Mapping[BaselineSetting, float]
    filters: LinearFilters


def _portion_takes(takes, portion: Portion, role: str) -> list:
    """The takes of `portion` alone: a `Split`'s training or validation portion
    (its locked test is never read), or takes that each declare `portion`."""
    if isinstance(takes, Split):
        chosen = list(takes.training if portion is Portion.TRAINING else takes.validation)
    else:
        chosen = list(takes)
        for take in chosen:
            declared = getattr(take, "portion", None)
            if declared is None or Portion(declared) is not portion:
                raise ValueError(
                    f"take {take.take_id!r} at {take.position} is declared {declared}, not "
                    f"{portion.value}: the {role} reads {portion.value} takes only (D-31). "
                    "Pass the Split, whose locked test stays closed"
                )
    if not chosen:
        raise ValueError(f"no {portion.value} take: the {role} needs at least one")
    for take in chosen:
        x = numpy.asarray(take.x)
        if x.ndim != 2 or x.shape[0] != 2:
            raise ValueError(
                f"take {take.take_id!r} must hold a stereo source (2, frames), not shape {x.shape}"
            )
    return chosen


def _check_model(forward_model: ForwardModel, positions: Sequence[str] | None) -> tuple:
    """The positions to score at: the forward model's fitted ones by default."""
    if forward_model.speakers != 2:
        raise ValueError("the linear-only baseline drives two speakers: the four linear paths")
    chosen = forward_model.positions if positions is None else tuple(positions)
    missing = [p for p in chosen if p not in forward_model.room_responses]
    if not chosen or missing:
        raise ValueError(
            f"the forward model predicts only at its fitted positions "
            f"{list(forward_model.positions)}, not at {missing or 'no position'}"
        )
    return chosen


def _check_delay_limit(lookahead_ms: float, max_lookahead_ms: float | None) -> None:
    if max_lookahead_ms is not None and float(lookahead_ms) > float(max_lookahead_ms):
        raise ValueError(
            f"a lookahead of {lookahead_ms} ms is beyond the delay limit of "
            f"{max_lookahead_ms} ms (P-32: the baseline keeps the joint corrector's limits)"
        )


def _joined(takes: list, gap: int) -> numpy.ndarray:
    """The takes' sources one after another, each followed by `gap` samples of
    silence, so each plays from rest and its sound dies away before the next."""
    parts = []
    for take in takes:
        parts += [numpy.asarray(take.x, dtype=numpy.float64), numpy.zeros((2, gap))]
    return numpy.concatenate(parts, axis=1)


def _linearised_volume(forward_model: ForwardModel, target: Target, positions) -> dict:
    """The forward model's linear part as rooms by position: each speaker's
    room response, which carries the drive at the driver's linear gain of 1."""
    return {
        position: tuple(
            Room(
                impulse_response=forward_model.room_responses[position][speaker],
                travel_delay=target.arrivals[position][speaker],
                sample_rate=forward_model.sample_rate,
            )
            for speaker in range(2)
        )
        for position in positions
    }


def _path_energy(x, volume, target: Target, positions, weighting: Weighting) -> float:
    """What `fit_linear` scales its regularisation and smoothing by: the mean
    over the four paths of each path's weighted mic energy, averaged over
    positions with the error's own gains."""
    feeds = (0, 1, 0, 1)
    speakers = (0, 1, 1, 0)
    frames = x.shape[-1]
    energies = numpy.zeros(len(PATHS))
    for position in positions:
        filters, gains = error_bank(weighting, target.at(position))
        rooms = volume[position]
        for path, (feed, speaker) in enumerate(zip(feeds, speakers, strict=True)):
            heard = scipy.signal.fftconvolve(x[feed], rooms[speaker].impulse_response)[:frames]
            for band, gain in zip(filters, gains, strict=True):
                if gain > 0:
                    scored = scipy.signal.fftconvolve(heard, band)[:frames]
                    energies[path] += gain * float(scored @ scored) / len(positions)
    return float(numpy.mean(energies))


def _torch_drives(torch, x, taps, alignment: tuple[int, int]):
    """`simulation.apply_linear` for the four filters as one tensor (4, taps)
    in the order of `PATHS`: the left and right drives, each delayed by its
    alignment, keeping the gradient to the taps."""
    frames = x.shape[-1]
    size = scipy.fft.next_fast_len(frames + taps.shape[-1], real=True)
    inputs = torch.fft.rfft(x, size)
    spectra = torch.fft.rfft(taps, size)
    left = torch.fft.irfft(inputs[0] * spectra[0] + inputs[1] * spectra[3], size)[:frames]
    right = torch.fft.irfft(inputs[1] * spectra[1] + inputs[0] * spectra[2], size)[:frames]
    return torch.stack(
        [
            torch.nn.functional.pad(drive, (delay, 0))[:frames]
            for drive, delay in zip((left, right), alignment, strict=True)
        ]
    )


def fit_linear_baseline(
    forward_model: ForwardModel,
    training,
    target: TargetSettings,
    *,
    lookback_ms: float,
    lookahead_ms: float,
    linear_smoothing: float = 0.0,
    linear_regularization: float = 1e-6,
    weighting: Weighting = "none",
    effort_lambda: float = 0.0,
    effort_filter: Weighting = "none",
    cross_feed_cap: CrossFeedCap | None = None,
    cross_feed_tolerance: float = CROSS_FEED_TOLERANCE,
    max_lookahead_ms: float | None = None,
    positions: Sequence[str] | None = None,
    alignment=None,
    steps: int = STEPS,
    learning_rate: float = LEARNING_RATE,
) -> LinearFilters:
    """The linear-only baseline (P-32): the four linear paths fitted on their
    own through the frozen `forward_model`, as read-only filters of its own.

    `training` is a `Split`, of which only the training portion is read, or
    takes that each declare the training portion (D-31). Each take's source
    `x` (2, frames) is an input to the filters. The takes play one after
    another, each followed by silence as long as the filter and the longest
    room response, so each starts from rest, and the joined input is played
    through the forward model at every fitted position in `positions` (all of
    them by default). The model holds no room as a space, so it is played
    only where it was fitted.

    The objective is `fit_linear`'s, through the forward model: the mean over
    positions of `waveform_error` against each position's target (built from
    the joined input by `target`, a `shared_target.TargetSettings`, at this
    lookahead), plus `effort_penalty` of both drives, plus the regularisation
    and `linear_smoothing` on the taps, relative to the four paths' weighted
    mic energy through the model's room responses.

    It starts from the regularised least-squares solution: `fit_linear` on the
    forward model's linear part (its room responses), within `cross_feed_cap`.
    With linear drivers that start is already the objective's minimum. It
    then makes `steps` Adam updates of `learning_rate` through the whole
    forward model, its driver models included, each followed by the shared
    projection `constrain_cross_feed` with the same cap and tolerance, and
    keeps the filters with the lowest objective it met, the start included.
    The filters it returns are checked against the cap on the check grid.

    A `lookahead_ms` beyond `max_lookahead_ms`, the delay limit, is refused.
    """
    import torch

    _check_delay_limit(lookahead_ms, max_lookahead_ms)
    if not (isinstance(steps, int) and not isinstance(steps, bool) and steps >= 0):
        raise ValueError(f"steps must be a whole number from 0, not {steps}")
    if not (numpy.isfinite(learning_rate) and learning_rate > 0):
        raise ValueError(f"the learning rate must be finite and above 0, not {learning_rate}")
    chosen = _check_model(forward_model, positions)
    takes = _portion_takes(training, Portion.TRAINING, "linear-only baseline's fit")
    rate = forward_model.sample_rate
    taps = round(lookahead_ms * rate / 1000) + round(lookback_ms * rate / 1000) + 1
    room_taps = max(r.shape[1] for r in forward_model.room_responses.values())
    x = _joined(takes, taps + room_taps)
    wanted = target.build(x, lookahead_ms=lookahead_ms, positions=chosen)
    if wanted.sample_rate != rate:
        raise ValueError(
            f"the target is at {wanted.sample_rate} Hz and the forward model at {rate} Hz"
        )
    volume = _linearised_volume(forward_model, wanted, chosen)
    start = fit_linear(
        volume,
        x,
        lookback_ms=lookback_ms,
        lookahead_ms=lookahead_ms,
        sample_rate_hz=rate,
        linear_smoothing=linear_smoothing,
        linear_regularization=linear_regularization,
        weighting=weighting,
        effort_lambda=effort_lambda,
        effort_filter=effort_filter,
        positions=chosen,
        alignment=alignment,
        target=wanted,
        cross_feed_cap=cross_feed_cap,
        cross_feed_tolerance=cross_feed_tolerance,
    )
    energy = _path_energy(x, volume, wanted, chosen, weighting)
    penalty = energy * (
        linear_regularization
        + linear_smoothing * smoothing_profile(start.lookahead, start.lookback)
    )

    def filters_of(coefficients: numpy.ndarray) -> LinearFilters:
        return replace(start, **dict(zip(PATHS, coefficients, strict=True)))

    # The baseline's own copy of the start: nothing it trains is shared with it.
    weights = torch.tensor(numpy.stack([getattr(start, p) for p in PATHS]), dtype=torch.float64)
    weights.requires_grad_(True)
    signal = torch.tensor(x, dtype=torch.float64)
    targets = {p: torch.tensor(wanted.at(p), dtype=torch.float64) for p in chosen}
    charge = torch.tensor(penalty, dtype=torch.float64)

    def objective():
        drives = _torch_drives(torch, signal, weights, start.alignment)
        mics = predict_mics(forward_model, drives, chosen)
        return (
            waveform_error(mics, targets, weighting)
            + effort_penalty(drives, effort_lambda, effort_filter)
            + torch.sum(charge * weights**2)
        )

    optimizer = torch.optim.Adam([weights], lr=learning_rate)
    best_loss = numpy.inf
    best = numpy.stack([getattr(start, p) for p in PATHS])
    for step in range(steps + 1):
        optimizer.zero_grad()
        loss = objective()
        if loss.item() < best_loss:
            best_loss = loss.item()
            best = weights.detach().numpy().copy()
        if step == steps:
            break
        loss.backward()
        optimizer.step()
        if cross_feed_cap is not None:
            with torch.no_grad():
                constrained = constrain_cross_feed(
                    filters_of(weights.detach().numpy()), cross_feed_cap, cross_feed_tolerance
                )
                weights.copy_(torch.tensor(numpy.stack([getattr(constrained, p) for p in PATHS])))
    filters = filters_of(best)
    if cross_feed_cap is not None:
        excess = cross_feed_excess(filters, cross_feed_cap, tolerance=cross_feed_tolerance)
        if excess > 0:
            raise RuntimeError(f"the baseline's cross paths exceed the cap by {excess:.3g}")
    return filters


def validation_error(
    forward_model: ForwardModel,
    filters: LinearFilters,
    validation,
    target: TargetSettings,
    *,
    weighting: Weighting = "none",
    positions: Sequence[str] | None = None,
) -> float:
    """The error of `filters` on the validation takes through `forward_model`:
    each take's source through the filters and the model at every fitted
    position in `positions` (all by default), cut to the take's length and
    scored against its own target at the filters' lookahead, as
    `held_out_error` scores; the mean over takes of the mean over positions.

    `validation` is a `Split`, of which only the validation portion is read,
    or takes that each declare the validation portion (D-31)."""
    chosen = _check_model(forward_model, positions)
    takes = _portion_takes(validation, Portion.VALIDATION, "validation score")
    if filters.sample_rate is not None and filters.sample_rate != forward_model.sample_rate:
        raise ValueError(
            f"the filters are at {filters.sample_rate} Hz and the forward model at "
            f"{forward_model.sample_rate} Hz"
        )
    lookahead_ms = filters.lookahead * 1000 / forward_model.sample_rate
    errors = []
    for take in takes:
        x = numpy.asarray(take.x, dtype=numpy.float64)
        wanted = target.build(x, lookahead_ms=lookahead_ms, positions=chosen)
        mics = predict_mics(forward_model, apply_linear(x, filters), chosen)
        errors.append(waveform_error(mics, {p: wanted.at(p) for p in chosen}, weighting))
    return float(numpy.mean(errors))


def tune_linear_baseline(
    forward_model: ForwardModel,
    training,
    validation,
    target: TargetSettings,
    *,
    search: Iterable[BaselineSetting],
    max_lookahead_ms: float,
    weighting: Weighting = "none",
    positions: Sequence[str] | None = None,
    **fit_options,
) -> TunedLinearBaseline:
    """Tune the linear-only baseline on validation data (P-32).

    Every setting in `search` (lookback, lookahead and smoothing; see
    `search_grid`) is fitted afresh by `fit_linear_baseline` on `training` and
    scored by `validation_error` on `validation` alone, with one `weighting`
    and the same delay and output limits for every setting (`fit_options`:
    `effort_lambda`, `effort_filter`, `cross_feed_cap`, `cross_feed_tolerance`,
    `linear_regularization`, `alignment`, `steps`, `learning_rate`). The
    setting with the lowest score is chosen; ties go to the first in the
    search's order. A setting whose lookahead is beyond `max_lookahead_ms` is
    refused before anything is fitted.

    `training` and `validation` may be the same `Split`: the fit reads its
    training portion, the score its validation portion, and neither its
    locked test.
    """
    settings = list(search)
    if not settings:
        raise ValueError("the search holds no setting")
    for setting in settings:
        if not isinstance(setting, BaselineSetting):
            raise ValueError(f"a search holds BaselineSettings, not {setting!r}")
        _check_delay_limit(setting.lookahead_ms, max_lookahead_ms)
    if len(set(settings)) != len(settings):
        raise ValueError("a setting is in the search twice")
    scores: dict[BaselineSetting, float] = {}
    best: tuple[BaselineSetting, LinearFilters] | None = None
    for setting in settings:
        filters = fit_linear_baseline(
            forward_model,
            training,
            target,
            lookback_ms=setting.lookback_ms,
            lookahead_ms=setting.lookahead_ms,
            linear_smoothing=setting.linear_smoothing,
            weighting=weighting,
            max_lookahead_ms=max_lookahead_ms,
            positions=positions,
            **fit_options,
        )
        scores[setting] = validation_error(
            forward_model, filters, validation, target, weighting=weighting, positions=positions
        )
        if best is None or scores[setting] < scores[best[0]]:
            best = (setting, filters)
    assert best is not None
    return TunedLinearBaseline(
        setting=best[0], validation_scores=MappingProxyType(scores), filters=best[1]
    )
