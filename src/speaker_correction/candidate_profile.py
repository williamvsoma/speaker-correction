"""What every neural candidate records about itself (D-13).

The architecture is chosen by testing every candidate; compute is measured and
recorded for each, and does not restrict the comparison (corrector.md, Model
choice). `profile_candidate` is the one record every `Residual` gets, the TCN
and polynomial now and later candidates on the same contract:

- `architecture`: the candidate and its settings;
- `configured_context`: how many past samples its settings say a correction
  sees (None for unbounded), and `effective_context`: how many it is measured
  to reach on a probe;
- `sample_rate`, which turns both into milliseconds;
- `parameters`: how many trainable values it holds;
- the measured compute, `seconds_per_pass`, with the `workload` it was
  measured on and the `device` it ran on, and, when the profile comes from a
  training run (`joint_training.train_corrector`), `seconds_per_training_step`:
  the median time of that run's updates on the same workload.

A run's profile is measured on the run's workload: noise as long as the run's
input, at the corrector's sample rate, on a copy with random weights; the
training input itself is not read. Its effective context is the receptive
field the candidate has on that workload, so a context longer than the input
reaches `frames - 1`.

The compute is wall-clock time and depends on the machine, so the record
carries the device's description with it; it is a record, not a check.

Nothing here plays or records.
"""

import copy
import platform
import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass

import torch

from speaker_correction.joint_training import SPEAKERS, Residual

PROFILE_SECONDS = 1.0
"""The length of the default workload, in seconds of audio per speaker."""

PROFILE_REPEATS = 5
"""How many timed passes the default workload makes, after one untimed."""


@dataclass(frozen=True)
class Workload:
    """What the compute was measured on: `repeats` timed forward passes, each
    over `speakers` rows of `frames` samples of drive and power history at
    `sample_rate`, in float64, without a gradient, after one untimed pass."""

    speakers: int
    frames: int
    sample_rate: int
    repeats: int

    @property
    def audio_seconds(self) -> float:
        """How many seconds of audio one pass corrects for each speaker."""
        return self.frames / self.sample_rate


@dataclass(frozen=True)
class CandidateProfile:
    """A candidate's record (D-13). Contexts are in samples, past the present
    one; `effective_context` equal to the workload's `frames - 1` means the
    candidate reaches at least as far as the probe does."""

    architecture: str
    configured_context: int | None
    effective_context: int
    sample_rate: int
    parameters: int
    workload: Workload
    device: str
    seconds_per_pass: float
    seconds_per_training_step: float | None = None
    """The median wall-clock time of one training update (forward, backward
    and optimiser step, the linear filters and gains included) on the
    workload, measured during the run; None outside a run or with no update."""

    @property
    def receptive_field(self) -> int:
        """How many samples, the present one included, a correction was
        measured to depend on: `effective_context + 1`."""
        return self.effective_context + 1

    @property
    def configured_context_ms(self) -> float | None:
        if self.configured_context is None:
            return None
        return 1_000 * self.configured_context / self.sample_rate

    @property
    def effective_context_ms(self) -> float:
        return 1_000 * self.effective_context / self.sample_rate

    @property
    def real_time_factor(self) -> float:
        """Seconds of audio corrected per second of compute, both speakers at
        once: above 1 is faster than real time on this device."""
        return self.workload.audio_seconds / self.seconds_per_pass


def profile_candidate(
    residual: Residual,
    *,
    sample_rate: int,
    frames: int | None = None,
    repeats: int = PROFILE_REPEATS,
    device: str = "cpu",
    seed: int = 0,
    clock: Callable[[], float] = time.perf_counter,
) -> CandidateProfile:
    """Profile the candidate `residual` at `sample_rate` on `device`.

    The workload is two speakers' rows of `frames` samples (one second at the
    sample rate by default) of seeded noise and its power history; one untimed
    pass, then `repeats` timed by `clock`, and the median kept. The effective
    context is read on a copy whose weights are drawn at random from `seed`
    (so a candidate at its zero start shows its reach): the furthest past
    sample of either input whose change moves the correction at the last
    sample, by the gradient. The candidate itself is not changed.
    """
    if not isinstance(residual, Residual):
        raise ValueError(f"profile a candidate from build_residual, not {type(residual).__name__}")
    if not (isinstance(sample_rate, int) and sample_rate > 0):
        raise ValueError(f"the sample rate must be a whole number of Hz above 0, not {sample_rate}")
    if frames is None:
        frames = round(PROFILE_SECONDS * sample_rate)
    if not (isinstance(frames, int) and frames >= 1):
        raise ValueError(f"the workload's frames must be a whole number from 1, not {frames}")
    if not (isinstance(repeats, int) and repeats >= 1):
        raise ValueError(f"the repeats must be a whole number from 1, not {repeats}")
    target = torch.device(device)
    workload = Workload(speakers=SPEAKERS, frames=frames, sample_rate=sample_rate, repeats=repeats)
    candidate = copy.deepcopy(residual).to(target)
    generator = torch.Generator().manual_seed(seed)
    drives = torch.randn(SPEAKERS, frames, generator=generator, dtype=torch.float64) * 0.3
    power = torch.cumsum(drives**2, dim=1) / torch.arange(1, frames + 1)
    drives, power = drives.to(target), power.to(target)
    return CandidateProfile(
        architecture=residual.architecture,
        configured_context=residual.context,
        effective_context=_effective_context(candidate, drives, power, generator),
        sample_rate=sample_rate,
        parameters=sum(p.numel() for p in residual.parameters() if p.requires_grad),
        workload=workload,
        device=_describe(target),
        seconds_per_pass=_seconds_per_pass(candidate, drives, power, repeats, clock),
    )


def _effective_context(
    candidate: Residual, drives: torch.Tensor, power: torch.Tensor, generator: torch.Generator
) -> int:
    with torch.no_grad():
        for parameter in candidate.parameters():
            noise = torch.randn(parameter.shape, generator=generator, dtype=parameter.dtype)
            parameter.add_(0.5 * noise.to(parameter.device))
    reached = torch.zeros(drives.shape[1], dtype=torch.bool, device=drives.device)
    with torch.enable_grad():  # also when the caller has turned the gradient off
        drives = drives.clone().requires_grad_(True)
        power = power.clone().requires_grad_(True)
        last = candidate(drives, power)[:, -1].sum()
        if last.requires_grad:
            # An input the candidate does not use (the polynomial's power) has no gradient.
            for gradient in torch.autograd.grad(last, (drives, power), allow_unused=True):
                if gradient is not None:
                    reached |= (gradient != 0).any(dim=0)
    if not bool(reached.any()):
        return 0
    return drives.shape[1] - 1 - int(torch.nonzero(reached)[0])


def _seconds_per_pass(
    candidate: Residual,
    drives: torch.Tensor,
    power: torch.Tensor,
    repeats: int,
    clock: Callable[[], float],
) -> float:
    times = []
    with torch.no_grad():
        candidate(drives, power)
        for _ in range(repeats):
            start = clock()
            candidate(drives, power)
            if drives.device.type == "cuda":  # pragma: no cover - no GPU in the check
                torch.cuda.synchronize()
            times.append(clock() - start)
    seconds = statistics.median(times)
    if not seconds > 0:
        raise ValueError(f"the clock measured {seconds} s for a pass: it must move forward")
    return seconds


def _describe(device: torch.device) -> str:
    if device.type == "cpu":
        processor = platform.processor() or platform.machine() or "unknown processor"
        return f"cpu ({processor}, {torch.get_num_threads()} threads, torch {torch.__version__})"
    return f"{device} (torch {torch.__version__})"  # pragma: no cover - no GPU in the check
