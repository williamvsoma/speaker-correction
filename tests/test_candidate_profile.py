"""Every neural candidate records its architecture, context, sample rate,
parameter count and measured compute with its workload and device (D-13)."""

import itertools

import pytest
import torch

from speaker_correction.candidate_profile import (
    PROFILE_REPEATS,
    CandidateProfile,
    Workload,
    profile_candidate,
)
from speaker_correction.joint_training import Residual, build_residual


class _Stub(Residual):
    """A stand-in candidate: a causal filter of `taps` weights on the drive,
    one weight on the power history, and a zero output gain. It claims a
    context of `claimed` samples."""

    def __init__(self, taps: int = 5, claimed: int | None = 4):
        super().__init__()
        self.architecture = f"stub taps={taps}"
        self.context = claimed
        self.taps = torch.nn.Parameter(torch.ones(taps, dtype=torch.float64))
        self.power_weight = torch.nn.Parameter(torch.ones(1, dtype=torch.float64))
        self.gain = torch.nn.Parameter(torch.zeros(1, dtype=torch.float64))
        self.register_buffer("unused", torch.zeros(3, dtype=torch.float64))

    def forward(self, drives, power):
        padded = torch.nn.functional.pad(drives.unsqueeze(1), (self.taps.numel() - 1, 0))
        filtered = torch.nn.functional.conv1d(padded, self.taps.flip(0).view(1, 1, -1))
        return self.gain * torch.tanh(filtered.squeeze(1) + self.power_weight * power)

    def zero_correction_(self):
        with torch.no_grad():
            self.gain.zero_()


def _clock(step: float):
    ticks = itertools.count()
    return lambda: step * next(ticks)


def test_a_stub_candidate_s_profile_on_cpu():
    stub = _Stub(taps=5, claimed=4)
    before = {name: p.detach().clone() for name, p in stub.named_parameters()}
    profile = profile_candidate(stub, sample_rate=8_000, frames=400, repeats=3, clock=_clock(0.25))
    assert isinstance(profile, CandidateProfile)
    assert profile.architecture == "stub taps=5"
    assert profile.configured_context == 4
    assert profile.effective_context == 4
    assert profile.configured_context_ms == pytest.approx(0.5)
    assert profile.effective_context_ms == pytest.approx(0.5)
    assert profile.sample_rate == 8_000
    assert profile.parameters == 5 + 1 + 1  # the buffer is not a parameter
    assert profile.workload == Workload(speakers=2, frames=400, sample_rate=8_000, repeats=3)
    assert profile.workload.audio_seconds == pytest.approx(0.05)
    assert profile.device.startswith("cpu (")
    assert "threads" in profile.device
    assert profile.seconds_per_pass == pytest.approx(0.25)
    assert profile.real_time_factor == pytest.approx(0.2)
    # Profiling leaves the candidate as it was, at its zero start.
    for name, value in stub.named_parameters():
        torch.testing.assert_close(value, before[name])


def test_the_profile_records_a_claimed_context_and_the_measured_one_apart():
    profile = profile_candidate(
        _Stub(taps=9, claimed=2), sample_rate=48_000, frames=64, repeats=1, clock=_clock(1e-3)
    )
    assert (profile.configured_context, profile.effective_context) == (2, 8)
    unbounded = profile_candidate(
        _Stub(taps=100, claimed=None), sample_rate=8_000, frames=50, repeats=1, clock=_clock(1.0)
    )
    assert unbounded.configured_context is None and unbounded.configured_context_ms is None
    assert unbounded.effective_context == 49  # as far as the probe reaches


def test_the_default_workload_is_one_second_measured_on_this_machine():
    profile = profile_candidate(build_residual("polynomial", order=3), sample_rate=8_000)
    assert profile.workload == Workload(2, 8_000, 8_000, PROFILE_REPEATS)
    assert profile.seconds_per_pass > 0
    assert profile.parameters == 2
    assert (profile.configured_context, profile.effective_context) == (0, 0)
    assert profile.architecture == "polynomial order=3"


def test_the_tcn_reaches_the_context_its_settings_give():
    tcn = build_residual("tcn", seed=0, channels=4, layers=3, kernel=3)
    profile = profile_candidate(tcn, sample_rate=48_000, frames=256, repeats=1)
    assert profile.configured_context == profile.effective_context == 2 + 4 + 8
    assert profile.parameters == 4 * 2 * 3 + 4 * 4 * 3 + 4 * 4 * 3 + 4
    assert profile.architecture == "tcn channels=4 context=14 kernels=3,3,3 dilations=1,2,4"
    assert torch.all(tcn.output.weight == 0)
    with torch.no_grad():  # the context is measured even with the gradient off
        quiet = profile_candidate(tcn, sample_rate=48_000, frames=256, repeats=1)
    assert quiet.effective_context == 14


def test_profile_candidate_refuses_what_it_cannot_profile():
    with pytest.raises(ValueError, match="build_residual"):
        profile_candidate(torch.nn.Identity(), sample_rate=8_000)
    for options in ({"sample_rate": 0}, {"sample_rate": 8_000, "frames": 0}):
        with pytest.raises(ValueError):
            profile_candidate(_Stub(), **options)
    with pytest.raises(ValueError, match="repeats"):
        profile_candidate(_Stub(), sample_rate=8_000, repeats=0)
    with pytest.raises(ValueError, match="clock"):
        profile_candidate(_Stub(), sample_rate=8_000, frames=10, clock=lambda: 0.0)
