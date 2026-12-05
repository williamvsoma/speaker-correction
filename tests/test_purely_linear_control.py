"""The purely linear simulation control (P-37, P-09, D-15): the same takes,
fitting, training and scoring as the distorted simulation, with the simulated
speakers' nonlinear terms switched off. Every method is scored on the true
simulator against the common target, and two numbers are kept apart: the
total waveform error and the energy of the known nonlinear contribution at
the mic, so a neural gain on distortion can be told from a rise in total
error (risks.md, 1)."""

import dataclasses

import numpy
import pytest

import speaker_correction
from speaker_correction.forward_model import DriverOptions, fit_forward_model
from speaker_correction.joint_training import (
    apply_corrector,
    build_residual,
    initialize_corrector,
    train_corrector,
)
from speaker_correction.linear_baseline import fit_linear_baseline
from speaker_correction.portions import split_takes
from speaker_correction.shared_target import TargetSettings
from speaker_correction.simulated_scoring import (
    SimulatedScore,
    SimulatedScores,
    score_simulated_corrector,
)
from speaker_correction.simulated_takes import PositionGroups, generate_simulated_takes
from speaker_correction.simulation import (
    LinearFilters,
    Room,
    SpeakerDistortion,
    no_stereo_correction,
    simulate_room,
    simulated_distortion,
)

SAMPLE_RATE = 8_000
LEVELS = {"L-26": 0.05, "L-14": 0.2}
DISTORTION = (SpeakerDistortion((0.3, 0.15)), SpeakerDistortion((-0.2,)))
LOOKAHEAD_MS = 0.5
LOOKAHEAD = 4
"""0.5 ms at 8 kHz."""


def _room(delay: int, *reflections: tuple[int, float]) -> Room:
    response = numpy.zeros(max([delay, *(at for at, _ in reflections)]) + 1)
    response[delay] = 1.0
    for at, reflection in reflections:
        response[at] += reflection
    return Room(impulse_response=response, travel_delay=delay, sample_rate=SAMPLE_RATE)


VOLUME = {
    "T0": (_room(2, (5, 0.3)), _room(4, (7, -0.25))),
    "T1": (_room(2, (6, -0.3)), _room(4, (9, 0.2))),
    "H1": (_room(2, (5, -0.1)), _room(4, (8, 0.15))),
}
GROUPS = PositionGroups(long=("T0",), short=("T1",), held_out={"H1": "validation"})


def _generate(**overrides):
    arguments = dict(
        volume=VOLUME,
        speaker_distortion=DISTORTION,
        sample_rate=SAMPLE_RATE,
        seed=5,
        levels=LEVELS,
        positions=GROUPS,
        long_samples=3_000,
        short_samples=1_500,
    )
    arguments.update(overrides)
    return generate_simulated_takes(**arguments)


def _split(takes):
    return split_takes(takes, portions=GROUPS.reservations())


def _bypass(gain: float = 1.0) -> LinearFilters:
    through = no_stereo_correction(LOOKAHEAD)
    return LinearFilters(
        gain * numpy.asarray(through.left_to_left),
        gain * numpy.asarray(through.right_to_right),
        numpy.zeros(1),
        numpy.zeros(1),
        LOOKAHEAD,
        sample_rate=SAMPLE_RATE,
    )


# Generating the purely linear control.


def test_purely_linear_takes_keep_the_sources_and_rooms_and_drop_the_nonlinear_terms():
    distorted = _generate()
    linear = _generate(purely_linear=True)
    assert [t.take_id for t in linear] == [t.take_id for t in distorted]
    for plain, bent in zip(linear, distorted, strict=True):
        # The same stages: source, position, level, excerpt.
        numpy.testing.assert_array_equal(plain.x, bent.x)
        assert (plain.excerpt, plain.level, plain.position) == (
            bent.excerpt,
            bent.level,
            bent.position,
        )
        # The same impulse responses with linear speakers: the distorted mic
        # less its known nonlinear contribution.
        rooms = VOLUME[plain.position]
        numpy.testing.assert_array_equal(plain.y, simulate_room(plain.x, rooms))
        nonlinear = sum(
            simulated_distortion(drive, room, distortion)
            for drive, room, distortion in zip(bent.x, rooms, DISTORTION, strict=True)
        )
        numpy.testing.assert_allclose(plain.y, bent.y - nonlinear, atol=1e-15)
        # What scores the take is the truth that made it.
        assert plain.speaker_distortion == (None, None)
        assert plain.purely_linear
        assert bent.speaker_distortion == DISTORTION
        assert not bent.purely_linear
    assert any(
        numpy.max(numpy.abs(p.y - b.y)) > 1e-4 for p, b in zip(linear, distorted, strict=True)
    )


def test_linear_speakers_given_as_none_are_recorded_as_such():
    takes = _generate(speaker_distortion=None)
    assert all(t.speaker_distortion == (None, None) and t.purely_linear for t in takes)


# Scoring on the true simulator.


def _validation(takes):
    return list(_split(takes).validation)


def test_each_row_names_the_take_and_holds_both_numbers_from_the_simulator():
    takes = _validation(_generate())
    target = TargetSettings(VOLUME)
    methods = {"bypass": _bypass(), "quiet": _bypass(0.5)}
    scores = score_simulated_corrector(takes, VOLUME, methods, target)
    assert isinstance(scores, SimulatedScores)
    assert scores.lookahead == LOOKAHEAD
    assert len(scores.rows) == len(takes) * len(methods)
    for row in scores.rows:
        assert isinstance(row, SimulatedScore)
        take = next(t for t in takes if t.take_id == row.take_id)
        assert (row.excerpt, row.level, row.position) == (take.excerpt, take.level, take.position)
        # Computed again by hand, on the simulator.
        filters = methods[row.method]
        rooms = VOLUME[take.position]
        drives = speaker_correction.apply_linear(take.x, filters)
        mic = simulate_room(drives, rooms, DISTORTION)
        wanted = target.build(take.x, lookahead_ms=LOOKAHEAD_MS, positions=[take.position])
        assert row.total_error == pytest.approx(
            float(numpy.mean((mic - wanted.at(take.position)) ** 2)), rel=1e-12
        )
        nonlinear = sum(
            simulated_distortion(drive, room, distortion)
            for drive, room, distortion in zip(drives, rooms, DISTORTION, strict=True)
        )
        assert row.nonlinear_energy == pytest.approx(float(numpy.mean(nonlinear**2)), rel=1e-12)
        assert row.nonlinear_energy > 0
    assert [r.method for r in scores.of("quiet")] == ["quiet"] * len(takes)


def test_the_two_scores_are_recovered_when_their_changes_point_in_different_directions():
    takes = _validation(_generate())
    # One calibration gain of 2: the target is twice the input's level.
    target = TargetSettings(VOLUME, calibration_gain=2.0)
    methods = {"bypass": _bypass(), "louder": _bypass(2.0), "quieter": _bypass(0.5)}
    scores = score_simulated_corrector(takes, VOLUME, methods, target)
    total = {m: scores.mean_total_error(m) for m in methods}
    nonlinear = {m: scores.mean_nonlinear_energy(m) for m in methods}
    # Louder: closer to the target, more distortion.
    assert total["louder"] < total["bypass"]
    assert nonlinear["louder"] > nonlinear["bypass"]
    # Quieter: further from the target, less distortion.
    assert total["quieter"] > total["bypass"]
    assert nonlinear["quieter"] < nonlinear["bypass"]
    # Take by take, too.
    for take in takes:
        row = {r.method: r for r in scores.rows if r.take_id == take.take_id}
        assert row["louder"].total_error < row["bypass"].total_error
        assert row["louder"].nonlinear_energy > row["bypass"].nonlinear_energy


def test_on_the_purely_linear_control_the_known_nonlinear_contribution_is_zero():
    takes = _validation(_generate(purely_linear=True))
    scores = score_simulated_corrector(
        takes, VOLUME, {"bypass": _bypass(), "louder": _bypass(2.0)}, TargetSettings(VOLUME)
    )
    assert all(row.nonlinear_energy == 0.0 for row in scores.rows)
    assert all(row.total_error > 0 for row in scores.rows)


def test_methods_at_different_lookaheads_are_refused():
    takes = _validation(_generate())
    with pytest.raises(ValueError, match="lookahead"):
        score_simulated_corrector(
            takes,
            VOLUME,
            {"bypass": _bypass(), "other": no_stereo_correction(LOOKAHEAD + 1)},
            TargetSettings(VOLUME),
        )


def test_a_take_from_another_volume_or_without_its_truth_is_refused():
    takes = _validation(_generate())
    moved = {**VOLUME, "H1": (_room(3, (5, -0.1)), _room(4, (8, 0.15)))}
    with pytest.raises(ValueError, match="not the volume"):
        score_simulated_corrector(takes, moved, {"bypass": _bypass()}, TargetSettings(VOLUME))

    unknown = [dataclasses.replace(takes[0], speaker_distortion=None)]
    with pytest.raises(ValueError, match="distortion"):
        score_simulated_corrector(unknown, VOLUME, {"bypass": _bypass()}, TargetSettings(VOLUME))
    with pytest.raises(ValueError, match="method"):
        score_simulated_corrector(takes, VOLUME, {}, TargetSettings(VOLUME))


# The full CPU path: forward model, linear-only baseline, joint training, scoring.

NO_GAIN_TOLERANCE = 1e-6
"""The fixture's stated tolerance: on the purely linear control the neural
corrector's mean held-out total error may fall below the linear baseline's by
at most this fraction of it (rounding in the fits), and no more."""

STEPS = 40


def _full_path(purely_linear: bool):
    """Generate the takes, split them, fit the forward model on the training
    portion, fit the linear-only baseline through it, start the corrector at
    that fit with a zero TCN, train it through the model on the training
    takes, and score bypass, baseline and corrector on the validation takes
    on the simulator."""
    split = _split(_generate(purely_linear=purely_linear))
    model = fit_forward_model(split, room_taps=12, driver_options=DriverOptions(order=3))
    target = TargetSettings(VOLUME)
    baseline = fit_linear_baseline(
        model, split, target, lookback_ms=2.0, lookahead_ms=LOOKAHEAD_MS, steps=20
    )
    gap = baseline.left_to_left.size + 12
    x = numpy.concatenate(
        [part for take in split.training for part in (take.x, numpy.zeros((2, gap)))], axis=1
    )
    start = initialize_corrector(
        baseline, residual=build_residual("tcn", context_samples=6, channels=4, seed=0)
    )
    run = train_corrector(
        start,
        model,
        x,
        target.build(x, lookahead_ms=LOOKAHEAD_MS, positions=model.positions),
        steps=STEPS,
        seed=0,
        residual_learning_rate=1e-2,
        profile_repeats=1,
    )
    methods = {"bypass": _bypass(), "linear": baseline, "neural": run.corrector}
    scores = score_simulated_corrector(list(split.validation), VOLUME, methods, target)
    return model, run, methods, scores, split


def test_the_full_path_on_the_purely_linear_control_shows_no_distortion_and_no_neural_gain():
    model, run, _, scores, split = _full_path(purely_linear=True)
    # The forward model finds linear drivers.
    assert all(abs(c) < 1e-6 for driver in model.drivers for c in driver.coefficients)
    # The network trained: it moved off its zero start.
    assert len(run.losses) == STEPS + 1
    assert any(p.abs().sum() > 0 for p in run.corrector.residual.output.parameters())
    # Every validation take scored for every method, at the held-out point.
    assert {row.position for row in scores.rows} == {"H1"}
    assert len(scores.rows) == 3 * len(split.validation)
    # No distortion anywhere.
    assert all(row.nonlinear_energy == 0.0 for row in scores.rows)
    assert scores.mean_remaining_energy("linear") == 0.0
    # No held-out gain over the solved linear baseline.
    linear = scores.mean_total_error("linear")
    assert scores.mean_total_error("neural") >= linear * (1 - NO_GAIN_TOLERANCE)


def test_on_the_distorted_case_the_full_path_keeps_the_scores_apart():
    _, run, methods, scores, split = _full_path(purely_linear=False)
    assert scores.mean_nonlinear_energy("bypass") > 0
    for row in scores.of("neural"):
        take = next(t for t in split.validation if t.take_id == row.take_id)
        rooms = VOLUME[take.position]
        drives = apply_corrector(take.x, run.corrector)
        linear_drives = speaker_correction.apply_linear(take.x, run.corrector.linear_filters())
        nonlinear = sum(
            simulated_distortion(drive, room, distortion)
            for drive, room, distortion in zip(drives, rooms, DISTORTION, strict=True)
        )
        remaining = nonlinear + simulate_room(drives - linear_drives, rooms)
        assert row.nonlinear_energy == pytest.approx(float(numpy.mean(nonlinear**2)), rel=1e-9)
        assert row.remaining_energy == pytest.approx(float(numpy.mean(remaining**2)), rel=1e-9)
        assert row.remaining_energy != row.nonlinear_energy
    # A linear method's remaining distortion is the speakers' contribution.
    for row in (*scores.of("bypass"), *scores.of("linear")):
        assert row.remaining_energy == row.nonlinear_energy


def test_the_scorer_is_exported():
    assert speaker_correction.score_simulated_corrector is score_simulated_corrector
