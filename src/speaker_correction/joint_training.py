"""Joint training of the corrector for Route A (P-05, D-04, D-14, D-30).

The corrector is the four linear filters followed by one shared neural
residual (corrector.md, Structure), with one learned gain per speaker around
it (P-30):

    x ──> four linear filters, then each speaker's alignment ──> linear drive v
      ──> + residual(g·v, power(g·v)) / g, each speaker on its own ──> drive u

`g` is the speaker's gain and `power(g·v)` the running average of the
gain-scaled drive's square (corrector.md, Inputs; GLOSSARY.md, Running
average), the stand-in for voice-coil temperature. Each speaker has its own
power history, from silence at the start of the input.

`initialize_corrector` starts it at step 3 of the training procedure: the
filters a regularised least-squares fit returned (`simulation.fit_linear`),
with their alignment, the starting speaker gains and power time constant,
and a residual whose correction is zero for every input, so the full system
starts exactly at the linear fit (P-05), whatever the gains. It proves that
on probe signals before anything trains.

The residual is one network with shared weights (D-30): `apply_corrector`
passes each speaker's full linear drive, cross-feed included (D-14),
multiplied by that speaker's gain, through the same weights as its own
sequence, with its own state and power history, and adds what it gives,
divided by the same gain, to that drive. Errors from both speakers adjust the
same weights; each gain learns from its own speaker, so the one network can
work at each speaker's real drive level when the rear knobs differ (P-30).
`build_residual` is the factory every neural candidate is built through
(D-13, P-32): a candidate is a `Residual`, so later stages add a kind and
train it here unchanged.

`train_corrector` is step 4: it updates the linear filters, the speaker
gains and the residual together (D-04) by gradient descent on the
configured `Objective`, the waveform error of the forward model's predicted
mic signals against the target plus the effort penalty of the drive (P-01, D-02), through the frozen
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
import dataclasses
import math
import os
import statistics
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy
import scipy.fft
import torch

from speaker_correction.baseline_bundle import BaselineBundle, read_baseline_bundle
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
    from speaker_correction.candidate_profile import CandidateProfile
    from speaker_correction.cross_feed_cap import CrossFeedCap
    from speaker_correction.shared_target import Target

SPEAKERS = 2
"""The corrector drives two speakers (D-14)."""

PROBE_LEVELS = (1e-3, 0.1, 1.0, 4.0)
"""The RMS levels of the probe noise the zero start is proved on: from far
below the music to well above full scale."""

PROBE_FRAMES = 4_096
"""The length of each probe signal, in samples."""

POWER_TIME_CONSTANT_S = 0.8
"""The starting time constant of the power history, in seconds: with it the
running average follows power roughly as a tweeter's coil temperature does
(GLOSSARY.md, Running average; the pre-check's fast average)."""


def running_power(drives: torch.Tensor, sample_rate: float, time_constant_s: float) -> torch.Tensor:
    """Each speaker's power history: the first-order running average of the
    square of its row of `drives` (speakers, frames), from silence, moving the
    fraction 1 - exp(-1 / (time constant x sample rate)) of the way towards the
    present square at each sample, as `sustained.running_average` does. Each
    row is averaged on its own. It is computed as the average's impulse
    response convolved with the squares, so the gradient reaches the drives;
    it matches the sample-by-sample average to rounding (about 1e-16 of the
    row's largest square)."""
    frames = drives.shape[-1]
    if frames == 0:
        return drives.clone()
    fraction = -math.expm1(-1 / (time_constant_s * sample_rate))
    decay = torch.arange(frames, dtype=drives.dtype, device=drives.device) * math.log1p(-fraction)
    response = fraction * torch.exp(decay)
    size = scipy.fft.next_fast_len(2 * frames - 1, real=True)
    average = torch.fft.irfft(
        torch.fft.rfft(drives**2, size) * torch.fft.rfft(response, size), size
    )[..., :frames]
    # A mean square is never negative; the transform's rounding can leave
    # values of about -1e-17 where the drive is silent.
    return average.clamp_min(0.0)


# The residual candidates (D-13): one interface, built by one factory.


class Residual(torch.nn.Module):
    """A neural candidate for the per-speaker driver correction.

    `forward(drives, power)` takes the speakers' gain-scaled drives (speakers,
    frames) and each speaker's power history, the running average of its
    drive's square (speakers, frames) (corrector.md, Inputs), and gives each
    speaker's correction (speakers, frames), each row on its own: one sequence
    per speaker, with its own state (or context), through the one set of
    weights (D-30). It must be causal and give no correction for silence.
    `zero_correction_()` sets the weights so that the correction is exactly
    zero for every input, and trainable from there: the Route A start (P-05).
    Candidates are float64, as the linear filters are.

    `architecture` names the candidate and its settings, and `context` is how
    many past samples, besides the present one, its settings let a correction
    see (None for unbounded, as a recurrent network's state is). Both are
    recorded by `candidate_profile.profile_candidate`. `settings` is how
    `build_residual` built it (None for one built otherwise).
    """

    architecture: str = "residual"
    context: int | None = None
    settings: dict | None = None

    def zero_correction_(self) -> None:  # pragma: no cover - each candidate defines its own
        raise NotImplementedError


class TCNResidual(Residual):
    """A TCN: causal dilated convolutions with `tanh` between them, then a 1x1
    output layer. Its first layer takes two channels, the drive and its power
    history. No layer has a bias, so silence gets no correction. Its
    correction is zero when the output layer is.

    Given `context_samples`, its layers are planned to reach exactly that many
    past samples (`tcn_layers`): kernel `kernel`, the dilation doubling each
    layer from 1 while the context allows, and a last layer of kernel 2 for
    what remains. Otherwise it has `layers` layers of kernel `kernel`, the
    dilation doubling from 1. `layers` (as `(kernel, dilation)` pairs) and
    `context` say which it got."""

    def __init__(
        self,
        channels: int = 8,
        layers: int | None = None,
        kernel: int = 3,
        context_samples: int | None = None,
    ):
        super().__init__()
        for name, value in (("channels", channels), ("kernel", kernel)):
            if not _whole(value, 1):
                raise ValueError(f"the TCN's {name} must be a whole number from 1, not {value}")
        if context_samples is not None:
            if layers is not None:
                raise ValueError(
                    "give the TCN its context_samples or its layers, not both: "
                    "the context sets the layers"
                )
            plan = tcn_layers(context_samples, kernel)
        else:
            if layers is None:
                layers = 3
            if not _whole(layers, 1):
                raise ValueError(f"the TCN's layers must be a whole number from 1, not {layers}")
            plan = tuple((kernel, 2**layer) for layer in range(layers))
        self.layers = plan
        self.paddings = [(k - 1) * d for k, d in plan]
        self.architecture = (
            f"tcn channels={channels} context={self.context} "
            f"kernels={','.join(str(k) for k, _ in plan)} "
            f"dilations={','.join(str(d) for _, d in plan)}"
        )
        self.hidden = torch.nn.ModuleList(
            torch.nn.Conv1d(
                2 if layer == 0 else channels,
                channels,
                k,
                dilation=d,
                bias=False,
            )
            for layer, (k, d) in enumerate(plan)
        )
        self.output = torch.nn.Conv1d(channels, 1, 1, bias=False)
        self.zero_correction_()

    @property
    def context(self) -> int:  # type: ignore[override]
        """How many past samples, besides the present one, a correction sees."""
        return sum(self.paddings)

    def forward(self, drives: torch.Tensor, power: torch.Tensor) -> torch.Tensor:
        signal = torch.stack([drives, power], dim=1)
        for padding, layer in zip(self.paddings, self.hidden, strict=True):
            signal = torch.tanh(layer(torch.nn.functional.pad(signal, (padding, 0))))
        return self.output(signal).squeeze(1)

    def zero_correction_(self) -> None:
        with torch.no_grad():
            self.output.weight.zero_()


def tcn_layers(context_samples: int, kernel: int = 3) -> tuple[tuple[int, int], ...]:
    """The `(kernel, dilation)` of each layer of a TCN that sees exactly
    `context_samples` past samples: layers of `kernel` with the dilation
    doubling from 1 for as long as their reach, `(kernel - 1) x dilation`
    each, fits within the context, then one layer of kernel 2 dilated by
    what remains. A context of 0 is one layer of kernel 1."""
    if not _whole(context_samples, 0):
        raise ValueError(
            f"the context must be a whole number of samples from 0, not {context_samples!r}"
        )
    if not _whole(kernel, 2):
        raise ValueError(f"a TCN planned from its context needs a kernel from 2, not {kernel!r}")
    if context_samples == 0:
        return ((1, 1),)
    plan = []
    reach, dilation = 0, 1
    while reach + (kernel - 1) * dilation <= context_samples:
        plan.append((kernel, dilation))
        reach += (kernel - 1) * dilation
        dilation *= 2
    if reach < context_samples:
        plan.append((2, context_samples - reach))
    return tuple(plan)


def _whole(value: Any, least: int) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= least


class PolynomialResidual(Residual):
    """The simple polynomial stage of P-32: each speaker's correction is
    `a2·u² + a3·u³ + …` of its own drive, up to `order`, with no memory; it
    does not use the power history. Zero coefficients give no correction."""

    context = 0

    def __init__(self, order: int = 3, context_samples: int = 0):
        super().__init__()
        if context_samples != 0 or isinstance(context_samples, bool):
            raise ValueError(
                f"the polynomial has no memory: its context is 0 samples, not {context_samples!r}"
            )
        if not (isinstance(order, int) and order >= 2):
            raise ValueError(f"the polynomial's order must be a whole number from 2, not {order}")
        self.architecture = f"polynomial order={order}"
        self.coefficients = torch.nn.Parameter(torch.zeros(order - 1))

    def forward(self, drives: torch.Tensor, power: torch.Tensor) -> torch.Tensor:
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


def build_residual(
    model: str = "tcn",
    *,
    seed: int = 0,
    context_samples: int | None = None,
    model_options: Mapping[str, Any] | None = None,
    **options: Any,
) -> Residual:
    """A new residual candidate of kind `model` (`RESIDUALS`), its weights
    drawn from `seed` and in float64. `context_samples` is how many past
    samples, besides the present one, its correction is to see (the TCN plans
    its layers for it; the polynomial's is 0). `model_options` (and any
    further keyword `options`) go to its constructor, such as the TCN's
    `channels` and `kernel`. It starts with a zero correction (P-05);
    `initialize_corrector` makes sure of it.

    The residual's `settings` keep how it was built (its `kind`,
    `context_samples` and `options`, not the seed), so a freeze bundle can
    build the same network again for its weights (`frozen_corrector`)."""
    if model not in RESIDUALS:
        raise ValueError(f"no residual candidate {model!r}; the candidates are {sorted(RESIDUALS)}")
    if model_options is None:
        model_options = {}
    if not isinstance(model_options, Mapping):
        raise ValueError(
            f"model_options must map option names to values, not {type(model_options).__name__}"
        )
    twice = sorted(set(model_options) & set(options))
    if twice:
        raise ValueError(f"the options {twice} are given twice: in model_options and by keyword")
    settings = {**model_options, **options}
    if context_samples is not None:
        settings["context_samples"] = context_samples
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        residual = RESIDUALS[model](**settings)
    residual = residual.double()
    residual.settings = {
        "kind": model,
        "context_samples": context_samples,
        "options": {**model_options, **options},
    }
    return residual


# The corrector: linear filters, then the shared residual between the gains.


class Corrector(torch.nn.Module):
    """The linear filters, trainable (four float64 parameters, one per path
    of `LinearFilters`, `simulation.PATHS`), their lookahead, sample rate and
    alignment, one trainable gain per speaker (kept as its logarithm,
    `log_gains`, so it stays positive), the power history's time constant, and
    the shared `residual`. `forward(x)` gives the drives for a torch input
    (2, frames), keeping the gradient to every part."""

    def __init__(
        self,
        linear_filters: LinearFilters,
        residual: Residual,
        speaker_gains: tuple[float, float] = (1.0, 1.0),
        power_time_constant_s: float = POWER_TIME_CONSTANT_S,
    ):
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
        if linear_filters.sample_rate is None:
            raise ValueError(
                "the linear filters must carry their sample rate: the power history's "
                "time constant is in seconds"
            )
        gains = tuple(speaker_gains)
        if len(gains) != SPEAKERS or not all(
            isinstance(g, int | float) and math.isfinite(g) and g > 0 for g in gains
        ):
            raise ValueError(
                f"give one finite gain above 0 per speaker (two), not {speaker_gains!r}"
            )
        if not (
            isinstance(power_time_constant_s, int | float)
            and math.isfinite(power_time_constant_s)
            and power_time_constant_s > 0
        ):
            raise ValueError(
                "the power time constant must be a finite number of seconds above 0, "
                f"not {power_time_constant_s!r}"
            )
        self.power_time_constant_s = float(power_time_constant_s)
        self.log_gains = torch.nn.Parameter(torch.log(torch.tensor(gains, dtype=torch.float64)))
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
        self.baseline_sha256: str | None = None
        """The SHA-256 of the frozen baseline's npz the corrector started
        from, when `initialize_corrector` was given a bundle."""

    @property
    def speaker_gains(self) -> tuple[float, ...]:
        """Each speaker's gain (left, right) as it stands."""
        return tuple(float(g) for g in torch.exp(self.log_gains.detach()))

    def correction(self, linear: torch.Tensor) -> torch.Tensor:
        """Each speaker's neural correction of its linear drive `linear`
        (2, frames): the drive times the speaker's gain, with the power history
        of that gain-scaled drive, goes through the shared residual, and what
        it gives is divided by the same gain (P-30)."""
        gains = torch.exp(self.log_gains).unsqueeze(1)
        scaled = gains * linear
        power = running_power(scaled, self.sample_rate, self.power_time_constant_s)
        return self.residual(scaled, power) / gains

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
        return linear + self.correction(linear)


def initialize_corrector(
    linear_filters: "LinearFilters | BaselineBundle | str | os.PathLike",
    *,
    residual: Residual,
    speaker_gains: tuple[float, float] = (1.0, 1.0),
    power_time_constant_s: float = POWER_TIME_CONSTANT_S,
) -> Corrector:
    """The Route A start (P-05): a `Corrector` holding a trainable copy of the
    regularised least-squares `linear_filters`, their lookahead, sample rate
    and alignment, the starting `speaker_gains` (left, right; trainable, P-30),
    the power history's time constant `power_time_constant_s` in seconds, and
    a copy of `residual` set to a zero correction. Neither the fitted filters
    nor the given residual are changed, so the linear-only baseline keeps its
    own fit (P-32).

    The zero start is proved before it is returned: on stereo probe noise
    from far below the music to well above full scale, the residual's
    correction of each speaker is exactly 0, so the corrector's drive is
    `apply_linear`'s, sample for sample. A candidate that cannot start at zero
    is refused.

    `linear_filters` may also be the frozen linear baseline (P-32): a
    `BaselineBundle` from `baseline_bundle.read_baseline_bundle`, or the
    folder holding its `linear-baseline.npz` and `baseline.json` (such as
    `results/stage-3`), which is read and checked here. The bundle's filters
    are held against its record (every path's tap count and checksum, the
    sample rate, lookahead, lookback and alignment) before the start is made,
    and the corrector's `baseline_sha256` names the npz it started from
    (None for filters given directly)."""
    baseline_sha256 = None
    if isinstance(linear_filters, str | os.PathLike):
        linear_filters = read_baseline_bundle(linear_filters)
    if isinstance(linear_filters, BaselineBundle):
        linear_filters.check()
        baseline_sha256 = linear_filters.filters_sha256
        linear_filters = linear_filters.filters
    residual = copy.deepcopy(residual)
    if isinstance(residual, Residual):
        residual.zero_correction_()
    corrector = Corrector(linear_filters, residual, speaker_gains, power_time_constant_s)
    corrector.baseline_sha256 = baseline_sha256
    _prove_zero_correction(corrector)
    return corrector


def _prove_zero_correction(corrector: Corrector) -> None:
    rng = numpy.random.default_rng(0)
    with torch.no_grad():
        for level in PROBE_LEVELS:
            probe = torch.from_numpy(rng.normal(scale=level, size=(SPEAKERS, PROBE_FRAMES)))
            correction = corrector.correction(probe)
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
    the one shared residual on its own, multiplied by the speaker's gain and
    with its own state and power history, and the correction, divided by the
    same gain, is added to it (D-14, D-30, P-30). A NumPy input gives a NumPy
    array, the linear part computed by `apply_linear` itself; a torch tensor
    gives a tensor that keeps the gradient to the input, the filters, the
    gains and the shared weights.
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
        correction = corrector.correction(torch.from_numpy(linear)).numpy()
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
    (at most 0: within the cap), and the trained residual's `profile`
    (`candidate_profile.CandidateProfile`, D-13) on the run's workload: its
    effective context measured on noise as long as the run's input, at the
    corrector's sample rate, on a copy with random weights (the training input
    itself is not read, so a context longer than the input reaches
    `frames - 1`), and the compute measured during the run. The profile is a
    record; nothing is refused on it."""

    corrector: Corrector
    losses: tuple[float, ...]
    cross_feed_excess: tuple[float, ...]
    profile: "CandidateProfile"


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
    gain_learning_rate: float = 1e-3,
    cross_feed_cap: "CrossFeedCap | None" = None,
    cross_feed_tolerance: float = CROSS_FEED_TOLERANCE,
    profile_repeats: int | None = None,
    clock: Callable[[], float] = time.perf_counter,
    device: str | torch.device = "cpu",
) -> TrainingRun:
    """Train a copy of `corrector`, its linear filters, speaker gains and
    residual together (D-04), for `steps` updates through the frozen `forward_model` on the
    training input `x` (2, frames) against `target`.

    `target` is a `shared_target.Target` built from `x` at the corrector's
    lookahead and sample rate, by position: the loss is `objective` over its
    positions, each predicted by `predict_mics` from the corrector's drive.
    Every position must be fitted in the forward model. The forward model is
    not trained: its driver coefficients and room responses enter as
    constants. Each update is one Adam step on the whole input, the linear
    filters at `linear_learning_rate`, the residual at
    `residual_learning_rate` and the logarithm of each speaker's gain at
    `gain_learning_rate`. A gain moves once the residual gives a correction:
    from the zero start, the first update reaches the residual's output layer
    but not the gains. `seed` fixes torch's random state for the run,
    so a run repeats exactly.

    With `cross_feed_cap`, the starting filters must be within it (fit them
    with the same cap and tolerance), and after each update the shared
    projection brings the cross paths back within it, the direct paths
    untouched, before the next update reads them.

    The run is profiled on its own workload (`candidate_profile`, D-13): each
    update is timed by `clock` and the median kept as
    `seconds_per_training_step`, and the trained residual is profiled on the
    training input's length at the corrector's sample rate, with
    `profile_repeats` timed passes (`PROFILE_REPEATS` unless given). Compute
    is recorded, not checked: no run is refused or cut short for it.

    The run, and its profile, are on `device` (`"cpu"` unless given; the job
    runner passes its own): the corrector's copy, the input and the targets
    are moved there, and the trained corrector comes back on the CPU, where
    `apply_corrector` reads it. Everything is in float64, which the CPU and
    CUDA take and Apple's `mps` does not.

    Training scores only the training input; validation and the locked test
    are scored by their own entry points (D-31).
    """
    # Imported here: candidate_profile imports this module.
    from speaker_correction.candidate_profile import PROFILE_REPEATS, profile_candidate

    if not isinstance(corrector, Corrector):
        raise ValueError("give a Corrector from initialize_corrector")
    if not (isinstance(steps, int) and steps >= 0):
        raise ValueError(f"the number of steps must be a whole number from 0, not {steps}")
    if not isinstance(seed, int):
        raise ValueError(f"the seed must be a whole number, not {seed!r}")
    for name, rate in (
        ("linear_learning_rate", linear_learning_rate),
        ("residual_learning_rate", residual_learning_rate),
        ("gain_learning_rate", gain_learning_rate),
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
    device = torch.device(device)
    trained = copy.deepcopy(corrector).to(device)
    inputs = torch.from_numpy(x.copy()).to(device)
    targets = {p: torch.from_numpy(numpy.array(target.at(p))).to(device) for p in positions}

    def loss() -> torch.Tensor:
        drives = trained(inputs)
        return objective(predict_mics(forward_model, drives, positions), targets, drives)

    losses: list[float] = []
    excesses: list[float] = []
    step_seconds: list[float] = []
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        optimiser = torch.optim.Adam(
            [
                {"params": list(trained.linear.values()), "lr": linear_learning_rate},
                {"params": list(trained.residual.parameters()), "lr": residual_learning_rate},
                {"params": [trained.log_gains], "lr": gain_learning_rate},
            ]
        )
        for _ in range(steps):
            started = clock()
            optimiser.zero_grad()
            value = loss()
            losses.append(float(value.detach()))
            value.backward()
            optimiser.step()
            if cross_feed_cap is not None:
                excesses.append(_project(trained, cross_feed_cap, cross_feed_tolerance))
            step_seconds.append(clock() - started)
        with torch.no_grad():
            losses.append(float(loss()))
    profile = profile_candidate(
        trained.residual,
        sample_rate=int(trained.sample_rate),
        frames=x.shape[1],
        repeats=PROFILE_REPEATS if profile_repeats is None else profile_repeats,
        device=str(device),
        clock=clock,
    )
    trained = trained.to("cpu")
    profile = dataclasses.replace(
        profile,
        seconds_per_training_step=statistics.median(step_seconds) if step_seconds else None,
    )
    return TrainingRun(
        corrector=trained,
        losses=tuple(losses),
        cross_feed_excess=tuple(excesses),
        profile=profile,
    )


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
