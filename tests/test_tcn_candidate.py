"""The TCN is the first D-13 candidate: built for a context in samples, it
trains through `train_corrector` from the zero start, and the run records its
measured compute and its effective context on the run's own workload."""

import itertools

import numpy
import pytest
import torch

from speaker_correction.candidate_profile import PROFILE_REPEATS, CandidateProfile, Workload
from speaker_correction.forward_model import DriverModel, ForwardModel
from speaker_correction.joint_training import (
    TCNResidual,
    apply_corrector,
    build_residual,
    initialize_corrector,
    train_corrector,
)
from speaker_correction.shared_target import stereo_target
from speaker_correction.simulation import Room, apply_linear, fit_linear, generate_stereo_input

SAMPLE_RATE = 8_000
ROOM_TAPS = 16
SHORT_CONTEXTS = (6, 13)
"""Two short context settings, in samples: 0.75 and 1.625 ms at 8 kHz."""


def _randomised(residual: TCNResidual, seed: int = 3) -> TCNResidual:
    """The candidate with every weight drawn at random, the output layer too,
    so that it shows its reach (at its zero start it gives nothing)."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in residual.parameters():
            parameter.copy_(
                torch.randn(parameter.shape, generator=generator, dtype=parameter.dtype)
            )
    return residual


# Building the candidate for a context in samples.


@pytest.mark.parametrize("context", [0, 1, 2, 5, *SHORT_CONTEXTS, 14, 100])
def test_the_tcn_is_built_for_the_context_it_is_given(context):
    tcn = build_residual(model="tcn", context_samples=context, model_options={"channels": 4})
    assert isinstance(tcn, TCNResidual)
    assert tcn.context == context
    assert f"context={context}" in tcn.architecture
    assert "channels=4" in tcn.architecture
    assert all(p.dtype == torch.float64 for p in tcn.parameters())
    assert torch.all(tcn.output.weight == 0)  # the zero start


def test_the_layers_are_dilated_convolutions_doubling_up_to_the_context():
    tcn = build_residual(model="tcn", context_samples=13, model_options={"kernel": 3})
    # (kernel, dilation): 2 + 4 + 8 would pass 13, so a last layer of
    # kernel 2 reaches the remaining 13 - 6 = 7 samples.
    assert tcn.layers == ((3, 1), (3, 2), (2, 7))
    assert [layer.dilation[0] for layer in tcn.hidden] == [1, 2, 7]
    assert [layer.kernel_size[0] for layer in tcn.hidden] == [3, 3, 2]
    wide = build_residual(model="tcn", context_samples=14, model_options={"kernel": 3})
    assert wide.layers == ((3, 1), (3, 2), (3, 4))
    assert build_residual(model="tcn", context_samples=0).layers == ((1, 1),)


def test_the_same_seed_builds_the_same_candidate():
    options = {"channels": 4}
    one, two = (
        _randomised(build_residual(model="tcn", context_samples=6, model_options=options, seed=s))
        for s in (2, 2)
    )
    for a, b in zip(one.parameters(), two.parameters(), strict=True):
        torch.testing.assert_close(a, b)


def test_settings_that_cannot_build_a_tcn_are_refused():
    for context in (-1, 2.5, True):
        with pytest.raises(ValueError, match="context"):
            build_residual(model="tcn", context_samples=context)
    with pytest.raises(ValueError, match="kernel"):
        build_residual(model="tcn", context_samples=4, model_options={"kernel": 1})
    with pytest.raises(ValueError, match="layers"):
        build_residual(model="tcn", context_samples=4, model_options={"layers": 2})
    with pytest.raises(ValueError, match="twice"):
        build_residual("tcn", model_options={"channels": 4}, channels=4)
    with pytest.raises(ValueError, match="model_options"):
        build_residual(model="tcn", model_options=[("channels", 4)])
    with pytest.raises(ValueError, match="context"):
        build_residual(model="polynomial", context_samples=3)
    assert build_residual(model="polynomial", context_samples=0).context == 0


# The impulse test: the declared context, each speaker's own history.


@pytest.mark.parametrize("context", SHORT_CONTEXTS)
@pytest.mark.parametrize("channel", ["drive", "power"])
def test_an_impulse_reaches_exactly_the_declared_context(context, channel):
    tcn = _randomised(build_residual(model="tcn", context_samples=context, seed=1))
    frames, at = 64, 20
    impulse = torch.zeros(2, frames, dtype=torch.float64)
    impulse[0, at] = 0.5
    silence = torch.zeros_like(impulse)
    inputs = (impulse, silence) if channel == "drive" else (silence, impulse)
    with torch.no_grad():
        correction = tcn(*inputs)
    left, right = correction
    # Nothing before the impulse (causal), something at the furthest sample
    # the context reaches, nothing after it.
    assert torch.all(left[:at] == 0)
    assert left[at + context] != 0
    assert torch.all(left[at + context + 1 :] == 0)
    # The right speaker's history holds only silence: no correction.
    assert torch.all(right == 0)


def test_each_speaker_keeps_its_own_history():
    tcn = _randomised(build_residual(model="tcn", context_samples=13, seed=1))
    rng = numpy.random.default_rng(4)
    left = torch.from_numpy(rng.normal(scale=0.3, size=200))
    right = torch.from_numpy(rng.normal(scale=0.3, size=200))
    power = torch.zeros(2, 200, dtype=torch.float64)
    with torch.no_grad():
        both = tcn(torch.stack([left, right]), power)
        louder = tcn(torch.stack([left, 5 * right]), power)
        swapped = tcn(torch.stack([right, left]), power)
    torch.testing.assert_close(both[0], louder[0], rtol=0, atol=0)
    torch.testing.assert_close(both[0], swapped[1], rtol=0, atol=0)
    torch.testing.assert_close(both[1], swapped[0], rtol=0, atol=0)


# A tiny CPU fit through train_corrector, at two short contexts.

DRIVERS = (DriverModel((0.3, -0.2)), DriverModel((-0.2,)))


def _room(delay: int, *reflections: tuple[int, float]) -> Room:
    response = numpy.zeros(ROOM_TAPS)
    response[delay] = 1.0
    for at, reflection in reflections:
        response[at] += reflection
    return Room(impulse_response=response, travel_delay=delay, sample_rate=SAMPLE_RATE)


VOLUME = {"T0": (_room(2, (5, 0.5), (11, 0.2)), _room(4, (7, -0.4)))}
TRAINING_INPUT = generate_stereo_input(11, 1_200, rms=0.3)
FORWARD_MODEL = ForwardModel(
    drivers=DRIVERS,
    room_responses={
        position: numpy.stack([room.impulse_response for room in rooms])
        for position, rooms in VOLUME.items()
    },
    sample_rate=SAMPLE_RATE,
)


def _target():
    return stereo_target(VOLUME, TRAINING_INPUT, lookahead_ms=2.0)


def _start(context: int):
    filters = fit_linear(
        VOLUME,
        TRAINING_INPUT,
        lookback_ms=4.0,
        sample_rate_hz=SAMPLE_RATE,
        linear_regularization=1e-4,
        target=_target(),
    )
    residual = build_residual(
        model="tcn", context_samples=context, model_options={"channels": 4}, seed=0
    )
    return filters, initialize_corrector(filters, residual=residual)


def _clock(step: float):
    ticks = itertools.count()
    return lambda: step * next(ticks)


@pytest.mark.parametrize("context", SHORT_CONTEXTS)
def test_a_tiny_cpu_fit_moves_the_shared_tcn_from_the_zero_start(context):
    filters, start = _start(context)
    # The zero start: the corrector's drive is the linear fit's, sample for sample.
    numpy.testing.assert_array_equal(
        apply_corrector(TRAINING_INPUT, start), apply_linear(TRAINING_INPUT, filters)
    )
    before = {n: p.detach().clone() for n, p in start.residual.named_parameters()}
    run = train_corrector(
        start,
        FORWARD_MODEL,
        TRAINING_INPUT,
        _target(),
        steps=8,
        seed=0,
        residual_learning_rate=1e-2,
    )
    after = dict(run.corrector.residual.named_parameters())
    # Every shared tensor moved: the output layer first, then the hidden layers.
    for name, value in before.items():
        assert not torch.equal(after[name].detach(), value), name
    assert run.losses[-1] < run.losses[0]
    # The starting corrector is still at its zero start.
    numpy.testing.assert_array_equal(
        apply_corrector(TRAINING_INPUT, start), apply_linear(TRAINING_INPUT, filters)
    )
    assert run.corrector.residual.context == context


# The common profile, measured during the run on its workload.


@pytest.mark.parametrize("context", SHORT_CONTEXTS)
def test_the_run_records_its_compute_and_the_tcn_s_receptive_field(context):
    _, start = _start(context)
    run = train_corrector(
        start, FORWARD_MODEL, TRAINING_INPUT, _target(), steps=3, seed=0, clock=_clock(0.5)
    )
    profile = run.profile
    assert isinstance(profile, CandidateProfile)
    assert profile.architecture == start.residual.architecture
    assert profile.configured_context == profile.effective_context == context
    assert profile.receptive_field == context + 1
    assert profile.sample_rate == SAMPLE_RATE
    # The actual workload: the run's input, both speakers, at its rate.
    assert profile.workload == Workload(
        speakers=2, frames=TRAINING_INPUT.shape[1], sample_rate=SAMPLE_RATE, repeats=PROFILE_REPEATS
    )
    assert profile.seconds_per_pass == pytest.approx(0.5)
    assert profile.seconds_per_training_step == pytest.approx(0.5)
    assert profile.parameters == sum(p.numel() for p in start.residual.parameters())


def test_the_effective_context_is_read_on_the_workload_it_ran_on():
    # A context longer than the input reaches only as far as the input does.
    short = TRAINING_INPUT[:, :40]
    filters = fit_linear(
        VOLUME,
        TRAINING_INPUT,
        lookback_ms=4.0,
        sample_rate_hz=SAMPLE_RATE,
        linear_regularization=1e-4,
        target=_target(),
    )
    start = initialize_corrector(filters, residual=build_residual(model="tcn", context_samples=100))
    run = train_corrector(
        start,
        FORWARD_MODEL,
        short,
        stereo_target(VOLUME, short, lookahead_ms=2.0),
        steps=1,
        seed=0,
    )
    assert run.profile.configured_context == 100
    assert run.profile.effective_context == 39
    assert run.profile.workload.frames == 40
    assert run.profile.seconds_per_training_step > 0


def test_compute_does_not_gate_a_candidate():
    # A pass measured a thousand times slower than real time is recorded, and
    # the run trains and returns its candidate all the same.
    _, start = _start(SHORT_CONTEXTS[0])
    run = train_corrector(
        start, FORWARD_MODEL, TRAINING_INPUT, _target(), steps=2, seed=0, clock=_clock(150.0)
    )
    assert run.profile.real_time_factor == pytest.approx(0.15 / 150.0)
    assert len(run.losses) == 3
    assert not torch.equal(run.corrector.residual.output.weight, start.residual.output.weight)


def test_a_run_without_updates_records_no_training_step():
    _, start = _start(SHORT_CONTEXTS[0])
    run = train_corrector(start, FORWARD_MODEL, TRAINING_INPUT, _target(), steps=0, seed=0)
    assert run.profile.seconds_per_training_step is None
    assert run.profile.seconds_per_pass > 0


def test_a_run_trains_on_the_device_it_is_given_and_returns_to_the_cpu():
    # The job runner passes its device on; the CPU is the one every check has.
    _, start = _start(SHORT_CONTEXTS[0])
    default = train_corrector(start, FORWARD_MODEL, TRAINING_INPUT, _target(), steps=2, seed=0)
    on_cpu = train_corrector(
        start, FORWARD_MODEL, TRAINING_INPUT, _target(), steps=2, seed=0, device="cpu"
    )
    assert on_cpu.losses == default.losses
    assert on_cpu.profile.device.startswith("cpu")
    # The trained corrector comes back on the CPU, where apply_corrector reads it.
    assert all(p.device.type == "cpu" for p in on_cpu.corrector.parameters())
    numpy.testing.assert_array_equal(
        apply_corrector(TRAINING_INPUT, on_cpu.corrector),
        apply_corrector(TRAINING_INPUT, default.corrector),
    )
