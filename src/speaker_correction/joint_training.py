"""Joint training of the corrector for Route A (P-05, D-04, D-14, D-30).

The corrector is the four linear filters followed by one shared neural
residual (corrector.md, Structure):

    x ──> four linear filters, then each speaker's alignment ──> linear drive
      ──> + residual(linear drive), each speaker on its own ──> drive u

`initialize_corrector` starts it at step 3 of the training procedure: the
filters a regularised least-squares fit returned (`simulation.fit_linear`),
with their alignment, and a residual whose correction is zero for every
input, so the full system starts exactly at the linear fit (P-05). It proves
that on probe signals before anything trains.

The residual is one network with shared weights (D-30): `apply_corrector`
passes each speaker's full linear drive, cross-feed included (D-14), through
the same weights as its own sequence, with its own state, and adds what it
gives to that drive. Errors from both speakers adjust the same weights.
`build_residual` is the factory every neural candidate is built through
(D-13, P-32): a candidate is a `Residual`, so later stages add a kind and
train it here unchanged.

`train_corrector` is step 4: it updates the linear filters and the residual
together (D-04) by gradient descent on the configured `Objective`, the
waveform error of the forward model's predicted mic signals against the
target plus the effort penalty of the drive (P-01, D-02), through the frozen
forward model (`forward_model.predict_mics`), whose fitted values are NumPy
constants that no update reaches. With a cross-feed cap, every update of the
linear filters is followed by the shared projection
(`cross_feed_constraint.constrain_cross_feed`), so the filters stay within
the cap after each one. Training scores nothing on validation or locked test
data: those have their own entry points (D-31).

This module imports torch, so the package does not import it: NumPy callers
such as the pre-check do not load torch.

Nothing here plays or records.
"""

import copy
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy
import scipy.fft
import torch

from speaker_correction.cross_feed_constraint import (
    CROSS_FEED_TOLERANCE,
    check_cross_feed_tolerance,
    constrain_cross_feed,
    cross_feed_excess,
)
from speaker_correction.forward_model import ForwardModel, predict_mics
from speaker_correction.loss import (
    Weighting,
    check_effort_lambda,
    effort_penalty,
    error_filter,
    waveform_error,
)
from speaker_correction.simulation import PATHS, LinearFilters, apply_linear

if TYPE_CHECKING:
    from speaker_correction.cross_feed_cap import CrossFeedCap
    from speaker_correction.shared_target import Target

SPEAKERS = 2
"""The corrector drives two speakers (D-14)."""

PROBE_LEVELS = (1e-3, 0.1, 1.0, 4.0)
"""The RMS levels of the probe noise the zero start is proved on: from far
below the music to well above full scale."""

PROBE_FRAMES = 4_096
"""The length of each probe signal, in samples."""


# The residual candidates (D-13): one interface, built by one factory.


class Residual(torch.nn.Module):
    """A neural candidate for the per-speaker driver correction.

    `forward(drives)` takes the speakers' linear drives (speakers, frames) and
    gives each speaker's correction (speakers, frames), each row on its own:
    one sequence per speaker, with its own state (or context), through the one
    set of weights (D-30). It must be causal and give no correction for
    silence. `zero_correction_()` sets the weights so that the correction is
    exactly zero for every input, and trainable from there: the Route A start
    (P-05). Candidates are float64, as the linear filters are.
    """

    def zero_correction_(self) -> None:  # pragma: no cover - each candidate defines its own
        raise NotImplementedError


class TCNResidual(Residual):
    """A small TCN: causal dilated convolutions with `tanh` between them, the
    dilation doubling each layer, then a 1x1 output layer. No layer has a
    bias, so silence gets no correction. Its correction is zero when the
    output layer is."""

    def __init__(self, channels: int = 8, layers: int = 3, kernel: int = 3):
        super().__init__()
        for name, value in (("channels", channels), ("layers", layers), ("kernel", kernel)):
            if not (isinstance(value, int) and value >= 1):
                raise ValueError(f"the TCN's {name} must be a whole number from 1, not {value}")
        self.paddings = [(kernel - 1) * 2**layer for layer in range(layers)]
        self.hidden = torch.nn.ModuleList(
            torch.nn.Conv1d(
                1 if layer == 0 else channels,
                channels,
                kernel,
                dilation=2**layer,
                bias=False,
            )
            for layer in range(layers)
        )
        self.output = torch.nn.Conv1d(channels, 1, 1, bias=False)
        self.zero_correction_()

    @property
    def context(self) -> int:
        """How many past samples, besides the present one, a correction sees."""
        return sum(self.paddings)

    def forward(self, drives: torch.Tensor) -> torch.Tensor:
        signal = drives.unsqueeze(1)
        for padding, layer in zip(self.paddings, self.hidden, strict=True):
            signal = torch.tanh(layer(torch.nn.functional.pad(signal, (padding, 0))))
        return self.output(signal).squeeze(1)

    def zero_correction_(self) -> None:
        with torch.no_grad():
            self.output.weight.zero_()


class PolynomialResidual(Residual):
    """The simple polynomial stage of P-32: each speaker's correction is
    `a2·u² + a3·u³ + …` of its own linear drive, up to `order`, with no
    memory. Zero coefficients give no correction."""

    def __init__(self, order: int = 3):
        super().__init__()
        if not (isinstance(order, int) and order >= 2):
            raise ValueError(f"the polynomial's order must be a whole number from 2, not {order}")
        self.coefficients = torch.nn.Parameter(torch.zeros(order - 1))

    def forward(self, drives: torch.Tensor) -> torch.Tensor:
        correction = torch.zeros_like(drives)
        for power, coefficient in enumerate(self.coefficients, start=2):
            correction = correction + coefficient * drives**power
        return correction

    def zero_correction_(self) -> None:
        with torch.no_grad():
            self.coefficients.zero_()


RESIDUALS: dict[str, type[Residual]] = {
    "tcn": TCNResidual,
    "polynomial": PolynomialResidual,
}
"""The candidates `build_residual` builds, by kind. A later candidate (a GRU,
a transformer, a physical driver model, D-13) is a `Residual` added here."""


def build_residual(kind: str = "tcn", *, seed: int = 0, **options: Any) -> Residual:
    """A new residual candidate of `kind` (`RESIDUALS`), its weights drawn from
    `seed` and in float64, with `options` passed to its constructor. It starts
    with a zero correction (P-05); `initialize_corrector` makes sure of it."""
    if kind not in RESIDUALS:
        raise ValueError(f"no residual candidate {kind!r}; the candidates are {sorted(RESIDUALS)}")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        residual = RESIDUALS[kind](**options)
    return residual.double()


# The corrector: linear filters, then the shared residual.


class Corrector(torch.nn.Module):
    """The linear filters, trainable (four float64 parameters, one per path
    of `LinearFilters`, `simulation.PATHS`), their lookahead, sample rate and
    alignment, and the shared `residual`. `forward(x)` gives the drives for a
    torch input (2, frames), keeping the gradient to both parts."""

    def __init__(self, linear_filters: LinearFilters, residual: Residual):
        super().__init__()
        if not isinstance(linear_filters, LinearFilters):
            raise ValueError(
                "the corrector starts from the four linear filters of two speakers "
                f"(LinearFilters), not {type(linear_filters).__name__}"
            )
        if not isinstance(residual, Residual):
            raise ValueError(
                f"the residual must be a candidate from build_residual, not "
                f"{type(residual).__name__}"
            )
        self.lookahead = linear_filters.lookahead
        self.sample_rate = linear_filters.sample_rate
        self.alignment = linear_filters.alignment
        self.linear = torch.nn.ParameterDict(
            {
                name: torch.nn.Parameter(
                    torch.tensor(numpy.array(getattr(linear_filters, name)), dtype=torch.float64)
                )
                for name in PATHS
            }
        )
        self.residual = residual

    def linear_filters(self) -> LinearFilters:
        """The linear filters as they stand, as read-only `LinearFilters`."""
        return LinearFilters(
            **{name: self.linear[name].detach().cpu().numpy() for name in PATHS},
            lookahead=self.lookahead,
            sample_rate=self.sample_rate,
            alignment=self.alignment,
        )

    def linear_drives(self, x: torch.Tensor) -> torch.Tensor:
        """`apply_linear` in torch: the four paths summed into each speaker's
        drive, each delayed by its speaker's alignment, cut to the input."""
        frames = x.shape[-1]
        longest = max(self.linear[name].shape[0] for name in PATHS)
        size = scipy.fft.next_fast_len(frames + longest - 1, real=True)
        inputs = torch.fft.rfft(x, size)
        paths = {name: torch.fft.rfft(self.linear[name], size) for name in PATHS}
        drives = torch.fft.irfft(
            torch.stack(
                [
                    inputs[0] * paths["left_to_left"] + inputs[1] * paths["right_to_left"],
                    inputs[1] * paths["right_to_right"] + inputs[0] * paths["left_to_right"],
                ]
            ),
            size,
        )[:, :frames]
        return torch.stack(
            [
                torch.nn.functional.pad(drives[speaker], (delay, 0))[:frames]
                for speaker, delay in enumerate(self.alignment)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        linear = self.linear_drives(x)
        return linear + self.residual(linear)


def initialize_corrector(linear_filters: LinearFilters, *, residual: Residual) -> Corrector:
    """The Route A start (P-05): a `Corrector` holding a trainable copy of the
    regularised least-squares `linear_filters`, their lookahead, sample rate
    and alignment, and a copy of `residual` set to a zero correction. Neither
    the fitted filters nor the given residual are changed, so the linear-only
    baseline keeps its own fit (P-32).

    The zero start is proved before it is returned: on stereo probe noise
    from far below the music to well above full scale, the residual's
    correction of each speaker is exactly 0, so the corrector's drive is
    `apply_linear`'s, sample for sample. A candidate that cannot start at zero
    is refused."""
    residual = copy.deepcopy(residual)
    if isinstance(residual, Residual):
        residual.zero_correction_()
    corrector = Corrector(linear_filters, residual)
    _prove_zero_correction(corrector.residual)
    return corrector


def _prove_zero_correction(residual: Residual) -> None:
    rng = numpy.random.default_rng(0)
    with torch.no_grad():
        for level in PROBE_LEVELS:
            probe = torch.from_numpy(rng.normal(scale=level, size=(SPEAKERS, PROBE_FRAMES)))
            correction = residual(probe)
            if tuple(correction.shape) != tuple(probe.shape):
                raise ValueError(
                    f"the residual must give one correction per speaker and sample, "
                    f"shape {tuple(probe.shape)}, not {tuple(correction.shape)}"
                )
            largest = float(correction.abs().max())
            if largest != 0.0:
                raise ValueError(
                    f"the residual does not start at zero correction: it gives up to "
                    f"{largest:.3g} on probe noise at RMS {level} (P-05)"
                )


def apply_corrector(x: Any, corrector: Corrector) -> Any:
    """The drives (left, right) the corrector sends to the DAC for the input
    `x` (2, frames), cut to its length.

    Each speaker's linear drive is `apply_linear`'s: its direct path plus the
    other input's cross path, then its alignment. That full drive goes through
    the one shared residual on its own, with its own state, and the correction
    is added to it (D-14, D-30). A NumPy input gives a NumPy array, the linear
    part computed by `apply_linear` itself; a torch tensor gives a tensor that
    keeps the gradient to the input, the filters and the shared weights.
    """
    if not isinstance(corrector, Corrector):
        raise ValueError("give a Corrector from initialize_corrector")
    if isinstance(x, torch.Tensor):
        _check_input(tuple(x.shape))
        return corrector(x)
    x = numpy.asarray(x, dtype=numpy.float64)
    _check_input(x.shape)
    linear = apply_linear(x, corrector.linear_filters())
    with torch.no_grad():
        correction = corrector.residual(torch.from_numpy(linear)).numpy()
    return linear + correction


def _check_input(shape: tuple) -> None:
    if len(shape) != 2 or shape[0] != SPEAKERS:
        raise ValueError(f"the input must be two channels (2, frames), not shape {shape}")


# Training through the frozen forward model.


@dataclass(frozen=True)
class Objective:
    """The configured loss (training.md, Loss, P-01): the `waveform_error` of
    the predicted mic signals against the target under `weighting`, averaged
    over positions, plus `effort_penalty(u, effort_lambda, effort_filter)` of
    the drive `u` the corrector sends."""

    weighting: Weighting = "none"
    effort_lambda: float = 0.0
    effort_filter: Weighting = "none"

    def __post_init__(self) -> None:
        object.__setattr__(self, "effort_lambda", check_effort_lambda(self.effort_lambda))
        try:
            error_filter(self.effort_filter)
        except ValueError as problem:
            raise ValueError(f"effort filter: {problem}") from None

    def __call__(self, mics: Any, targets: Any, drives: Any) -> Any:
        """The loss for the mic signals and targets by position and the drives."""
        loss = waveform_error(mics, targets, self.weighting)
        if self.effort_lambda > 0:
            loss = loss + effort_penalty(drives, self.effort_lambda, self.effort_filter)
        return loss


@dataclass(frozen=True)
class TrainingRun:
    """What `train_corrector` gives: the trained `corrector` (a copy; the
    starting one is unchanged), the training `losses` (the first before any
    update, then one after each) and, with a cross-feed cap, the
    `cross_feed_excess` of the linear filters after each update's projection
    (at most 0: within the cap)."""

    corrector: Corrector
    losses: tuple[float, ...]
    cross_feed_excess: tuple[float, ...]


def train_corrector(
    corrector: Corrector,
    forward_model: ForwardModel,
    x: numpy.ndarray,
    target: "Target",
    *,
    steps: int,
    seed: int,
    objective: Objective = Objective(),
    linear_learning_rate: float = 1e-5,
    residual_learning_rate: float = 1e-3,
    cross_feed_cap: "CrossFeedCap | None" = None,
    cross_feed_tolerance: float = CROSS_FEED_TOLERANCE,
) -> TrainingRun:
    """Train a copy of `corrector`, its linear filters and residual together
    (D-04), for `steps` updates through the frozen `forward_model` on the
    training input `x` (2, frames) against `target`.

    `target` is a `shared_target.Target` built from `x` at the corrector's
    lookahead and sample rate, by position: the loss is `objective` over its
    positions, each predicted by `predict_mics` from the corrector's drive.
    Every position must be fitted in the forward model. The forward model is
    not trained: its driver coefficients and room responses enter as
    constants. Each update is one Adam step on the whole input, the linear
    filters at `linear_learning_rate` and the residual at
    `residual_learning_rate`. `seed` fixes torch's random state for the run,
    so a run repeats exactly.

    With `cross_feed_cap`, the starting filters must be within it (fit them
    with the same cap and tolerance), and after each update the shared
    projection brings the cross paths back within it, the direct paths
    untouched, before the next update reads them.

    Training scores only the training input; validation and the locked test
    are scored by their own entry points (D-31).
    """
    if not isinstance(corrector, Corrector):
        raise ValueError("give a Corrector from initialize_corrector")
    if not (isinstance(steps, int) and steps >= 0):
        raise ValueError(f"the number of steps must be a whole number from 0, not {steps}")
    if not isinstance(seed, int):
        raise ValueError(f"the seed must be a whole number, not {seed!r}")
    for name, rate in (
        ("linear_learning_rate", linear_learning_rate),
        ("residual_learning_rate", residual_learning_rate),
    ):
        if not (math.isfinite(rate) and rate >= 0):
            raise ValueError(f"{name} must be finite and not negative, not {rate}")
    x = numpy.asarray(x, dtype=numpy.float64)
    _check_input(x.shape)
    target.check_input(x)
    positions = _training_positions(corrector, forward_model, target)
    if forward_model.speakers != SPEAKERS:
        raise ValueError(f"the forward model must hold two speakers, not {forward_model.speakers}")
    if cross_feed_cap is not None:
        cross_feed_tolerance = check_cross_feed_tolerance(cross_feed_tolerance)
        start = cross_feed_excess(
            corrector.linear_filters(), cross_feed_cap, tolerance=cross_feed_tolerance
        )
        if start > 0:
            raise ValueError(
                f"the starting cross paths exceed the cap by {start:.3g}: fit the start "
                "with the same cross-feed cap and tolerance"
            )
    trained = copy.deepcopy(corrector)
    inputs = torch.from_numpy(x.copy())
    targets = {p: torch.from_numpy(numpy.array(target.at(p))) for p in positions}

    def loss() -> torch.Tensor:
        drives = trained(inputs)
        return objective(predict_mics(forward_model, drives, positions), targets, drives)

    losses: list[float] = []
    excesses: list[float] = []
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        optimiser = torch.optim.Adam(
            [
                {"params": list(trained.linear.values()), "lr": linear_learning_rate},
                {"params": list(trained.residual.parameters()), "lr": residual_learning_rate},
            ]
        )
        for _ in range(steps):
            optimiser.zero_grad()
            value = loss()
            losses.append(float(value.detach()))
            value.backward()
            optimiser.step()
            if cross_feed_cap is not None:
                excesses.append(_project(trained, cross_feed_cap, cross_feed_tolerance))
        with torch.no_grad():
            losses.append(float(loss()))
    return TrainingRun(corrector=trained, losses=tuple(losses), cross_feed_excess=tuple(excesses))


def _training_positions(
    corrector: Corrector, forward_model: ForwardModel, target: "Target"
) -> tuple[str, ...]:
    if not isinstance(target.samples, Mapping):
        raise ValueError(
            "the target must be by position: build it from the listening volume's rooms"
        )
    positions = tuple(target.samples)
    missing = [p for p in positions if p not in forward_model.room_responses]
    if missing:
        raise ValueError(
            f"the forward model has no fitted room response at {missing} "
            f"(fitted: {list(forward_model.positions)}): training uses fitted positions only"
        )
    if target.sample_rate != forward_model.sample_rate or (
        corrector.sample_rate is not None and corrector.sample_rate != target.sample_rate
    ):
        raise ValueError(
            f"the sample rates differ: corrector {corrector.sample_rate} Hz, target "
            f"{target.sample_rate} Hz, forward model {forward_model.sample_rate} Hz"
        )
    if target.lookahead != corrector.lookahead:
        raise ValueError(
            f"the target's lookahead ({target.lookahead} samples) is not the "
            f"corrector's ({corrector.lookahead}): build the target at the fit's lookahead"
        )
    return positions


def _project(corrector: Corrector, cap: "CrossFeedCap", tolerance: float) -> float:
    """Bring the corrector's cross paths within `cap` in place, by the shared
    projection, and give the excess that remains (at most 0)."""
    constrained = constrain_cross_feed(corrector.linear_filters(), cap, tolerance)
    with torch.no_grad():
        for name in ("left_to_right", "right_to_left"):
            corrector.linear[name].copy_(torch.from_numpy(numpy.array(getattr(constrained, name))))
    return cross_feed_excess(constrained, cap, tolerance=tolerance)
