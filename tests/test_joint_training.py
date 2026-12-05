"""Joint training for Route A (P-05, D-04, D-14, D-30): the corrector starts at
the regularised least-squares fit with a zero neural correction, one shared
residual corrects each speaker's full linear output with its own state, and
both parts train together through the frozen forward model."""

import inspect

import numpy
import pytest
import torch

from speaker_correction.cross_feed_cap import cross_feed_cap
from speaker_correction.cross_feed_constraint import (
    CROSS_FEED_TOLERANCE,
    capped_cross_paths,
    cross_feed_excess,
)
from speaker_correction.forward_model import DriverModel, ForwardModel, predict_mics
from speaker_correction.joint_training import (
    POWER_TIME_CONSTANT_S,
    RESIDUALS,
    Corrector,
    Objective,
    Residual,
    apply_corrector,
    build_residual,
    initialize_corrector,
    running_power,
    train_corrector,
)
from speaker_correction.loss import effort_penalty, waveform_error
from speaker_correction.shared_target import stereo_target
from speaker_correction.simulation import (
    PATHS,
    LinearFilters,
    Room,
    apply_linear,
    fit_linear,
    generate_input,
    generate_stereo_input,
)
from speaker_correction.sustained import running_average

SAMPLE_RATE = 8_000
ROOM_TAPS = 16


def _room(delay: int, *reflections: tuple[int, float]) -> Room:
    response = numpy.zeros(ROOM_TAPS)
    response[delay] = 1.0
    for at, reflection in reflections:
        response[at] += reflection
    return Room(impulse_response=response, travel_delay=delay, sample_rate=SAMPLE_RATE)


def _rooms() -> tuple[Room, Room]:
    return (_room(2, (5, 0.5), (11, 0.2)), _room(4, (7, -0.4)))


@pytest.fixture(scope="module")
def fitted() -> LinearFilters:
    """Least-squares filters with an alignment, as the Route A start takes them."""
    return fit_linear(
        _rooms(),
        generate_stereo_input(1, 2_000),
        lookback_ms=4.0,
        lookahead_ms=2.0,
        sample_rate_hz=SAMPLE_RATE,
        linear_regularization=1e-4,
        alignment=(2, 0),
    )


# The start (P-05): the fitted linear filters and a zero residual.


def test_the_start_carries_the_fit_and_a_zero_residual(fitted):
    corrector = initialize_corrector(fitted, residual=build_residual("tcn", seed=0))
    start = corrector.linear_filters()
    assert start.alignment == fitted.alignment == (2, 0)
    assert start.lookahead == fitted.lookahead
    assert start.sample_rate == fitted.sample_rate
    for path in ("left_to_left", "right_to_right", "left_to_right", "right_to_left"):
        numpy.testing.assert_array_equal(getattr(start, path), getattr(fitted, path))
    x = generate_stereo_input(5, 1_500, rms=0.3)
    numpy.testing.assert_array_equal(apply_corrector(x, corrector), apply_linear(x, fitted))


def test_the_start_copies_the_fit_and_zeroes_a_copy_of_the_residual(fitted):
    given = build_residual("polynomial", order=3)
    with torch.no_grad():
        given.coefficients.fill_(0.5)
    before = {name: numpy.array(getattr(fitted, name)) for name in PATHS}
    corrector = initialize_corrector(fitted, residual=given)
    with torch.no_grad():
        corrector.linear["left_to_left"].add_(1.0)
    assert torch.all(given.coefficients == 0.5)
    assert torch.all(corrector.residual.coefficients == 0.0)
    for name in PATHS:
        numpy.testing.assert_array_equal(getattr(fitted, name), before[name])


class _Biased(Residual):
    """A candidate whose correction of silence is not zero, whatever it does."""

    def __init__(self):
        super().__init__()
        self.offset = torch.nn.Parameter(torch.tensor(1e-9, dtype=torch.float64))

    def forward(self, drives, power):
        return torch.zeros_like(drives) + self.offset

    def zero_correction_(self):
        pass


def test_a_candidate_that_cannot_start_at_zero_correction_is_refused(fitted):
    with pytest.raises(ValueError, match="does not start at zero correction"):
        initialize_corrector(fitted, residual=_Biased())
    mono = fit_linear(
        _rooms()[0],
        generate_input(1, 400),
        lookback_ms=2.0,
        lookahead_ms=1.0,
        sample_rate_hz=SAMPLE_RATE,
    )
    with pytest.raises(ValueError, match="LinearFilters"):
        initialize_corrector(mono, residual=build_residual())
    with pytest.raises(ValueError, match="build_residual"):
        initialize_corrector(fitted, residual=torch.nn.Identity())


def test_the_torch_drive_matches_the_numpy_drive(fitted):
    corrector = initialize_corrector(fitted, residual=build_residual("tcn", seed=1))
    with torch.no_grad():
        corrector.residual.output.weight.normal_(std=0.3)
    x = generate_stereo_input(6, 1_000, rms=0.3)
    numpy.testing.assert_allclose(
        apply_corrector(torch.from_numpy(x), corrector).detach().numpy(),
        apply_corrector(x, corrector),
        rtol=0,
        atol=1e-12,
    )


# The shared residual (D-14, D-30).


def _cross_only(fitted, left_to_right: float) -> LinearFilters:
    """Each input straight to its own speaker, the left input also to the right
    speaker at `left_to_right`, no alignment."""
    through = numpy.zeros(fitted.lookahead + 1)
    through[-1] = 1.0
    return LinearFilters(
        through,
        through,
        left_to_right * through,
        numpy.zeros(1),
        lookahead=fitted.lookahead,
        sample_rate=SAMPLE_RATE,
    )


def _nonzero_polynomial(fitted, left_to_right: float) -> Corrector:
    corrector = initialize_corrector(
        _cross_only(fitted, left_to_right), residual=build_residual("polynomial", order=2)
    )
    with torch.no_grad():
        corrector.residual.coefficients.fill_(0.5)
    return corrector


def test_each_speaker_s_residual_input_holds_its_cross_feed(fitted):
    x = numpy.zeros((2, 800))
    x[0] = generate_stereo_input(7, 800, rms=0.3)[0]  # the left input alone
    corrector = _nonzero_polynomial(fitted, left_to_right=0.4)
    linear = apply_linear(x, corrector.linear_filters())
    drives = apply_corrector(x, corrector)
    assert numpy.max(numpy.abs(linear[1])) > 0.1
    numpy.testing.assert_allclose(drives[1], linear[1] + 0.5 * linear[1] ** 2, atol=1e-15)
    numpy.testing.assert_allclose(drives[0], linear[0] + 0.5 * linear[0] ** 2, atol=1e-15)
    # Without the cross path the right speaker hears nothing and gets no correction.
    silent = apply_corrector(x, _nonzero_polynomial(fitted, left_to_right=0.0))
    numpy.testing.assert_array_equal(silent[1], numpy.zeros(800))


def _random_tcn(fitted, seed: int) -> Corrector:
    corrector = initialize_corrector(
        _cross_only(fitted, 0.0), residual=build_residual("tcn", seed=seed)
    )
    with torch.no_grad():
        corrector.residual.output.weight.normal_(std=0.5)
    return corrector


def test_each_speaker_keeps_its_own_state_through_the_shared_weights(fitted):
    corrector = _random_tcn(fitted, seed=2)
    x = generate_stereo_input(8, 600, rms=0.3)
    louder = x.copy()
    louder[1] *= 5.0
    left_linear = apply_linear(x, corrector.linear_filters())[:1]
    left = torch.from_numpy(left_linear)
    left_power = running_power(left, SAMPLE_RATE, POWER_TIME_CONSTANT_S)
    left_alone = corrector.residual(left, left_power).detach().numpy()[0]
    assert numpy.max(numpy.abs(left_alone)) > 1e-3
    for signal in (x, louder):
        drives = apply_corrector(signal, corrector)
        linear = apply_linear(signal, corrector.linear_filters())
        numpy.testing.assert_allclose(drives[0] - linear[0], left_alone, atol=1e-15)
    swapped = apply_corrector(x[::-1].copy(), corrector)
    numpy.testing.assert_allclose(swapped[1], apply_corrector(x, corrector)[0], atol=1e-15)


def test_errors_from_both_speakers_reach_the_shared_weights(fitted):
    corrector = _random_tcn(fitted, seed=3)
    x = torch.from_numpy(generate_stereo_input(9, 600, rms=0.3))

    def gradients(speakers) -> list[torch.Tensor]:
        corrector.zero_grad()
        drives = apply_corrector(x, corrector)
        (drives[speakers] ** 2).sum().backward()
        return [p.grad.clone() for p in corrector.residual.parameters()]

    left = gradients([0])
    right = gradients([1])
    both = gradients([0, 1])
    assert len(left) == 4  # three hidden layers and the output layer, one set for both
    for from_left, from_right, from_both in zip(left, right, both, strict=True):
        assert from_left.abs().sum() > 0 and from_right.abs().sum() > 0
        assert not torch.allclose(from_left, from_right)
        torch.testing.assert_close(from_both, from_left + from_right)


def test_build_residual_is_the_one_factory_for_every_candidate():
    assert set(RESIDUALS) >= {"tcn", "polynomial"}
    probe = torch.from_numpy(generate_stereo_input(10, 300))
    for kind in RESIDUALS:
        residual = build_residual(kind, seed=4)
        assert isinstance(residual, Residual)
        assert all(p.dtype == torch.float64 for p in residual.parameters())
        assert torch.all(residual(probe, probe**2) == 0)
    same = build_residual("tcn", seed=4, channels=4, layers=2)
    again = build_residual("tcn", seed=4, channels=4, layers=2)
    other = build_residual("tcn", seed=5, channels=4, layers=2)
    for a, b, c in zip(same.parameters(), again.parameters(), other.parameters(), strict=True):
        torch.testing.assert_close(a, b)
        if a.abs().sum() > 0:
            assert not torch.equal(a, c)
    with pytest.raises(ValueError, match="no residual candidate"):
        build_residual("gru")
    with pytest.raises(ValueError, match="order"):
        build_residual("polynomial", order=1)


# Training through the frozen forward model (D-04).

DRIVERS = (DriverModel((0.3, -0.2)), DriverModel((-0.2,)))


def _volume() -> dict[str, tuple[Room, Room]]:
    return {"T0": _rooms(), "T1": (_room(3, (6, -0.5)), _room(2, (9, 0.3)))}


def _forward_model() -> ForwardModel:
    """A fitted forward model, standing in: distorting drivers and the rooms'
    responses at two positions."""
    return ForwardModel(
        drivers=DRIVERS,
        room_responses={
            position: numpy.stack([room.impulse_response for room in rooms])
            for position, rooms in _volume().items()
        },
        sample_rate=SAMPLE_RATE,
    )


TRAINING_INPUT = generate_stereo_input(11, 1_200, rms=0.3)


def _training_target():
    return stereo_target(_volume(), TRAINING_INPUT, lookahead_ms=2.0)


def _start(residual: str = "tcn", lookback_ms: float = 4.0, **fit) -> Corrector:
    filters = fit_linear(
        _volume(),
        TRAINING_INPUT,
        lookback_ms=lookback_ms,
        sample_rate_hz=SAMPLE_RATE,
        linear_regularization=1e-4,
        target=_training_target(),
        **fit,
    )
    return initialize_corrector(filters, residual=build_residual(residual, seed=0))


def _parameters(corrector: Corrector) -> dict[str, numpy.ndarray]:
    return {name: p.detach().numpy().copy() for name, p in corrector.named_parameters()}


def test_training_updates_both_parts_through_the_frozen_forward_model():
    model = _forward_model()
    frozen = {p: numpy.array(r) for p, r in model.room_responses.items()}
    start = _start()
    before = _parameters(start)
    run = train_corrector(
        start,
        model,
        TRAINING_INPUT,
        _training_target(),
        steps=6,
        seed=0,
        linear_learning_rate=1e-4,
        residual_learning_rate=1e-2,
    )
    after = _parameters(run.corrector)
    for name in PATHS:
        assert not numpy.array_equal(after[f"linear.{name}"], before[f"linear.{name}"]), name
    assert not numpy.array_equal(after["residual.output.weight"], before["residual.output.weight"])
    # The starting corrector and the forward model are as they were.
    for name, value in _parameters(start).items():
        numpy.testing.assert_array_equal(value, before[name])
    assert model.drivers == DRIVERS
    for position, response in model.room_responses.items():
        numpy.testing.assert_array_equal(response, frozen[position])
    assert len(run.losses) == 7
    assert run.losses[-1] < run.losses[0]
    assert run.cross_feed_excess == ()


def test_the_first_loss_is_the_linear_fit_s_under_the_configured_objective():
    model = _forward_model()
    start = _start()
    objective = Objective(effort_lambda=0.01, effort_filter=numpy.array([1.0, -0.5]))
    run = train_corrector(
        start, model, TRAINING_INPUT, _training_target(), steps=1, seed=0, objective=objective
    )
    drive = apply_linear(TRAINING_INPUT, start.linear_filters())
    target = _training_target()
    expected = waveform_error(
        predict_mics(model, drive), {p: target.at(p) for p in ("T0", "T1")}
    ) + effort_penalty(drive, 0.01, numpy.array([1.0, -0.5]))
    assert run.losses[0] == pytest.approx(expected, rel=1e-9)
    without_effort = train_corrector(
        start, model, TRAINING_INPUT, _training_target(), steps=0, seed=0
    )
    assert without_effort.losses[0] < run.losses[0]


def test_a_run_repeats_exactly_with_the_same_seed():
    model = _forward_model()
    start = _start()
    first, second = (
        train_corrector(start, model, TRAINING_INPUT, _training_target(), steps=3, seed=7)
        for _ in range(2)
    )
    assert first.losses == second.losses
    for name, value in _parameters(first.corrector).items():
        numpy.testing.assert_array_equal(value, _parameters(second.corrector)[name])


def test_training_refuses_a_target_it_cannot_train_against():
    model = _forward_model()
    start = _start()
    other = generate_stereo_input(12, 1_200, rms=0.3)
    with pytest.raises(ValueError, match="another input"):
        train_corrector(start, model, other, _training_target(), steps=1, seed=0)
    shorter = stereo_target(_volume(), TRAINING_INPUT, lookahead_ms=1.0)
    with pytest.raises(ValueError, match="lookahead"):
        train_corrector(start, model, TRAINING_INPUT, shorter, steps=1, seed=0)
    unfitted = {**_volume(), "H1": _rooms()}
    held_out = stereo_target(unfitted, TRAINING_INPUT, lookahead_ms=2.0)
    with pytest.raises(ValueError, match="no fitted room response"):
        train_corrector(start, model, TRAINING_INPUT, held_out, steps=1, seed=0)


def test_training_leaves_validation_and_the_locked_test_to_their_own_entry_points():
    parameters = inspect.signature(train_corrector).parameters
    assert not [p for p in parameters if "valid" in p or "test" in p or "split" in p]


# The cap holds after every linear update (D-25, D-26).


def test_each_linear_update_stays_within_the_cross_feed_cap():
    cap = cross_feed_cap("loose")
    model = _forward_model()
    # 15 ms of lookback leaves the capped fit cross paths to train (121 taps).
    corrector = _start(lookback_ms=15.0, cross_feed_cap=cap)
    representation = capped_cross_paths(
        cap, corrector.linear["left_to_right"].shape[0], SAMPLE_RATE, CROSS_FEED_TOLERANCE
    )
    settings = dict(seed=0, linear_learning_rate=1e-3, residual_learning_rate=1e-2)
    free = train_corrector(
        corrector, model, TRAINING_INPUT, _training_target(), steps=4, **settings
    )
    assert cross_feed_excess(free.corrector.linear_filters(), cap) > 0
    for _ in range(4):  # one update at a time, each read on a dense grid
        before = corrector.linear_filters()
        run = train_corrector(
            corrector,
            model,
            TRAINING_INPUT,
            _training_target(),
            steps=1,
            cross_feed_cap=cap,
            **settings,
        )
        corrector = run.corrector
        after = corrector.linear_filters()
        assert len(run.cross_feed_excess) == 1 and run.cross_feed_excess[0] <= 0
        assert cross_feed_excess(after, cap, grid=256) <= 0
        for name in ("left_to_right", "right_to_left"):
            cross = getattr(after, name)
            assert numpy.max(numpy.abs(cross)) > 1e-3
            assert not numpy.array_equal(cross, getattr(before, name))
            numpy.testing.assert_allclose(representation.project(cross), cross, atol=1e-12)
        for name in ("left_to_left", "right_to_right"):
            assert not numpy.array_equal(getattr(after, name), getattr(before, name))


def test_a_start_outside_the_cap_is_refused():
    start = _start()
    with pytest.raises(ValueError, match="exceed the cap"):
        train_corrector(
            start,
            _forward_model(),
            TRAINING_INPUT,
            _training_target(),
            steps=1,
            seed=0,
            cross_feed_cap=cross_feed_cap("strict"),
        )


# One learned gain per speaker around the shared network, which also sees each
# speaker's power history (P-30, corrector.md Inputs).


def test_the_power_history_is_each_speaker_s_running_average_of_power():
    drives = generate_stereo_input(20, 3_000, rms=0.3)
    drives[1, 1_000:] = 0.0  # the right speaker falls silent
    power = running_power(torch.from_numpy(drives), SAMPLE_RATE, 0.05).numpy()
    for speaker in range(2):
        numpy.testing.assert_allclose(
            power[speaker],
            running_average(drives[speaker] ** 2, SAMPLE_RATE, 0.05),
            rtol=1e-9,
            atol=1e-15,
        )
    assert power[1, -1] < 1e-2 * power[1, 999]
    assert power[0, -1] > 0.5 * 0.3**2
    one = running_power(torch.from_numpy(drives[:1]), SAMPLE_RATE, 0.05).numpy()
    numpy.testing.assert_allclose(one[0], power[0], rtol=1e-12, atol=1e-18)


class _Recording(Residual):
    """A stand-in candidate: it keeps the drives and power histories it is
    given, and corrects each speaker by `scale · drive²`."""

    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(0.0, dtype=torch.float64))
        self.seen: list[tuple[numpy.ndarray, numpy.ndarray]] = []

    def forward(self, drives, power):
        self.seen.append((drives.detach().numpy().copy(), power.detach().numpy().copy()))
        return self.scale * drives**2

    def zero_correction_(self):
        with torch.no_grad():
            self.scale.zero_()


def test_each_speaker_s_input_is_multiplied_by_its_gain_and_its_correction_divided_by_it(
    fitted,
):
    gains = (0.5, 3.0)
    corrector = initialize_corrector(
        fitted, residual=_Recording(), speaker_gains=gains, power_time_constant_s=0.02
    )
    assert corrector.speaker_gains == pytest.approx(gains, rel=1e-15)
    assert corrector.power_time_constant_s == 0.02
    with torch.no_grad():
        corrector.residual.scale.fill_(0.25)
    corrector.residual.seen.clear()
    x = generate_stereo_input(21, 1_600, rms=0.3)
    x[1, 800:] = 0.0
    linear = apply_linear(x, fitted)
    drives = apply_corrector(x, corrector)
    (seen_drives, seen_power) = corrector.residual.seen[-1]
    for speaker, gain in enumerate(gains):
        scaled = gain * linear[speaker]
        numpy.testing.assert_allclose(seen_drives[speaker], scaled, rtol=1e-12, atol=1e-15)
        numpy.testing.assert_allclose(
            seen_power[speaker],
            running_average(scaled**2, SAMPLE_RATE, 0.02),
            rtol=1e-9,
            atol=1e-15,
        )
        # correction = 0.25 · (g·v)² / g, added to the linear drive v
        numpy.testing.assert_allclose(
            drives[speaker], linear[speaker] + 0.25 * scaled**2 / gain, rtol=1e-12, atol=1e-15
        )
    # The histories are independent: without a cross path, a louder left input
    # leaves the right speaker's history as it was.
    apart = initialize_corrector(
        _cross_only(fitted, 0.0),
        residual=_Recording(),
        speaker_gains=gains,
        power_time_constant_s=0.02,
    )
    louder = x.copy()
    louder[0] *= 5.0
    histories = []
    for signal in (x, louder):
        apply_corrector(signal, apart)
        histories.append(apart.residual.seen[-1][1])
    numpy.testing.assert_array_equal(histories[0][1], histories[1][1])
    numpy.testing.assert_allclose(histories[1][0], 25.0 * histories[0][0], rtol=1e-9, atol=1e-15)
    assert histories[0][1, -1] < 1e-2 * histories[0][1, 799]


def test_gains_and_time_constant_are_checked(fitted):
    for gains in ((1.0,), (1.0, 0.0), (1.0, -2.0), (1.0, float("nan")), (1.0, 1.0, 1.0)):
        with pytest.raises(ValueError, match="gain"):
            initialize_corrector(fitted, residual=build_residual(), speaker_gains=gains)
    for tau in (0.0, -1.0, float("inf")):
        with pytest.raises(ValueError, match="time constant"):
            initialize_corrector(fitted, residual=build_residual(), power_time_constant_s=tau)
    unrated = LinearFilters(*(numpy.array(getattr(fitted, p)) for p in PATHS), lookahead=0)
    with pytest.raises(ValueError, match="sample rate"):
        initialize_corrector(unrated, residual=build_residual())


def test_both_gains_learn_through_the_shared_weights_from_the_linear_start():
    model = _forward_model()
    filters = _start().linear_filters()
    start = initialize_corrector(
        filters, residual=build_residual("tcn", seed=0), speaker_gains=(1.0, 2.0)
    )
    # The zero start is the linear output, whatever the gains.
    numpy.testing.assert_array_equal(
        apply_corrector(TRAINING_INPUT, start), apply_linear(TRAINING_INPUT, filters)
    )
    shared = [name for name, _ in start.residual.named_parameters()]
    run = train_corrector(
        start,
        model,
        TRAINING_INPUT,
        _training_target(),
        steps=4,
        seed=0,
        linear_learning_rate=0.0,
        residual_learning_rate=1e-2,
        gain_learning_rate=1e-2,
    )
    trained = run.corrector
    assert start.speaker_gains == pytest.approx((1.0, 2.0), rel=1e-15)
    for before, after in zip(start.speaker_gains, trained.speaker_gains, strict=True):
        assert after != pytest.approx(before, rel=1e-6)
    assert [name for name, _ in trained.residual.named_parameters()] == shared
    assert run.losses[-1] < run.losses[0]
    # Each speaker's error reaches its own gain and the one set of shared weights.
    x = torch.from_numpy(TRAINING_INPUT)

    def gradients(speaker: int):
        trained.zero_grad()
        (apply_corrector(x, trained)[speaker] ** 2).sum().backward()
        return trained.log_gains.grad.clone(), [
            p.grad.clone() for p in trained.residual.parameters()
        ]

    (left_gain, left_weights), (right_gain, right_weights) = gradients(0), gradients(1)
    assert left_gain[0] != 0 and left_gain[1] == 0
    assert right_gain[1] != 0 and right_gain[0] == 0
    for from_left, from_right in zip(left_weights, right_weights, strict=True):
        assert from_left.abs().sum() > 0 and from_right.abs().sum() > 0
