"""Route A's linear-only baseline: the four linear paths fitted on their own
through the frozen forward model, tuned on validation under the joint
corrector's delay and output limits (P-05, P-32, D-31, D-18)."""

import numpy
import pytest

import speaker_correction
import speaker_correction.linear_baseline as linear_baseline
from speaker_correction.cross_feed_cap import cross_feed_cap
from speaker_correction.cross_feed_constraint import cross_feed_excess
from speaker_correction.forward_model import DriverModel, ForwardModel
from speaker_correction.linear_baseline import (
    BaselineSetting,
    fit_linear_baseline,
    search_grid,
    tune_linear_baseline,
    validation_error,
)
from speaker_correction.portions import Reservations, split_takes
from speaker_correction.shared_target import TargetSettings, stereo_target
from speaker_correction.simulated_takes import SimulatedTake
from speaker_correction.simulation import PATHS, Room, fit_linear, no_stereo_correction

RATE = 8_000
ECHO = 20
"""Each room's echo, in samples after its direct sound."""

ROOM_TAPS = 32
DRIVERS = (DriverModel((0.2, 0.1)), DriverModel((-0.1,)))
SETTING = {"lookback_ms": 8.0, "lookahead_ms": 0.5, "linear_smoothing": 0.1}


def _response(delay: int, echo: float) -> numpy.ndarray:
    response = numpy.zeros(ROOM_TAPS)
    response[delay] = 1.0
    response[delay + ECHO] = echo
    return response


# Two fitted positions, each speaker a direct sound and a weak echo: the
# inverse's taps fall by 5 or more each echo, so 8 ms (64 samples, three
# echoes) reaches nearly all of it.
RESPONSES = {
    "T0": numpy.stack([_response(2, 0.2), _response(3, 0.2)]),
    "T1": numpy.stack([_response(3, 0.15), _response(2, 0.25)]),
}
ARRIVALS = {"T0": (2, 3), "T1": (3, 2)}


def _model(drivers=DRIVERS) -> ForwardModel:
    return ForwardModel(drivers=drivers, room_responses=RESPONSES, sample_rate=RATE)


def _target() -> TargetSettings:
    volume = {
        position: tuple(
            Room(RESPONSES[position][s], ARRIVALS[position][s], RATE) for s in range(2)
        )
        for position in RESPONSES
    }
    return TargetSettings(volume)


def _take(seed: int, frames: int, portion: str | None, *, kind="noise", level=1.0):
    x = level * 0.1 * numpy.random.default_rng(seed).standard_normal((2, frames))
    return SimulatedTake(
        take_id=f"take-{seed}",
        source=f"track-{seed}",
        excerpt="whole",
        position="T0",
        level="L-20",
        kind=kind,
        portion=portion,
        passage="stereo",
        x=x,
        y=numpy.zeros(frames),
        sample_rate=RATE,
    )


def _training(frames=4_000, **options):
    return [_take(1, frames, "training", **options)]


def _validation(**options):
    return [_take(2, 4_000, "validation", **options), _take(3, 4_000, "validation", **options)]


def _taps(filters) -> numpy.ndarray:
    return numpy.stack([getattr(filters, path) for path in PATHS])


def _spy_on_the_start(monkeypatch) -> list:
    """Record each least-squares start the baseline fits."""
    starts = []

    def recording(*arguments, **options):
        start = fit_linear(*arguments, **options)
        starts.append((arguments, options, start))
        return start

    monkeypatch.setattr(linear_baseline, "fit_linear", recording)
    return starts


def test_the_fit_starts_from_regularised_least_squares_on_the_models_linear_part(monkeypatch):
    starts = _spy_on_the_start(monkeypatch)
    training = _training()

    filters = fit_linear_baseline(_model(), training, _target(), steps=0, **SETTING)

    [(arguments, options, start)] = starts
    volume, joined = arguments
    # Every fitted position, each speaker's room response as its room, against
    # the shared target of the joined input.
    assert list(volume) == ["T0", "T1"]
    for position, rooms in volume.items():
        for speaker, room in enumerate(rooms):
            numpy.testing.assert_array_equal(
                room.impulse_response, RESPONSES[position][speaker]
            )
    numpy.testing.assert_array_equal(options["target"].input, joined)
    numpy.testing.assert_array_equal(joined[:, :4_000], training[0].x)
    assert not numpy.any(joined[:, 4_000:])
    assert options["linear_smoothing"] == 0.1
    numpy.testing.assert_array_equal(_taps(filters), _taps(start))
    assert (filters.lookahead, filters.lookback, filters.sample_rate) == (4, 64, RATE)


def test_with_linear_drivers_the_least_squares_start_is_already_the_minimum():
    linear = _model(drivers=(DriverModel(), DriverModel()))
    start = fit_linear_baseline(linear, _training(), _target(), steps=0, **SETTING)
    trained = fit_linear_baseline(linear, _training(), _target(), steps=50, **SETTING)
    # No update through the model lowered the objective, so the start is kept.
    numpy.testing.assert_array_equal(_taps(trained), _taps(start))


def test_training_through_the_drivers_lowers_the_error_the_linear_start_leaves():
    # Loud enough that the drivers' distortion is a large part of the error.
    training = _training(level=3.0)
    validation = _validation(level=3.0)
    start = fit_linear_baseline(_model(), training, _target(), steps=0, **SETTING)
    trained = fit_linear_baseline(_model(), training, _target(), **SETTING)

    before = validation_error(_model(), start, validation, _target())
    after = validation_error(_model(), trained, validation, _target())
    assert after < 0.85 * before


def test_the_baseline_owns_its_filters(monkeypatch):
    starts = _spy_on_the_start(monkeypatch)
    baseline = fit_linear_baseline(_model(), _training(), _target(), steps=20, **SETTING)
    kept = _taps(baseline).copy()

    [(_, _, start)] = starts
    for path in PATHS:
        taps = getattr(start, path)
        assert not numpy.shares_memory(taps, getattr(baseline, path))
        taps.flags.writeable = True
        taps[:] = 7.0

    numpy.testing.assert_array_equal(_taps(baseline), kept)
    with pytest.raises(ValueError, match="read-only"):
        baseline.left_to_left[0] = 1.0


def test_each_update_is_brought_within_the_cross_feed_cap(monkeypatch):
    cap = cross_feed_cap("strict")
    calls = []
    project = linear_baseline.constrain_cross_feed

    def counting(filters, given_cap, tolerance):
        calls.append(given_cap)
        return project(filters, given_cap, tolerance)

    monkeypatch.setattr(linear_baseline, "constrain_cross_feed", counting)
    filters = fit_linear_baseline(
        _model(), _training(), _target(), steps=15, cross_feed_cap=cap, **SETTING
    )

    assert calls == [cap] * 15
    assert cross_feed_excess(filters, cap, grid=256) <= 0


def _search():
    return search_grid(
        lookbacks_ms=(1.0, 8.0, 40.0), lookaheads_ms=(0.5,), smoothings=(0.0, 0.1, 10.0)
    )


def test_the_search_chooses_the_planted_lookback_and_smoothing():
    # Training is 300 samples, too short for 40 ms filters (4 x 325 taps)
    # without overfitting; 1 ms cannot reach the echo; at 8 ms a little
    # smoothing tames what the short training leaves, a lot removes the echo's
    # correction.
    training = _training(frames=300)
    validation = _validation()

    tuned = tune_linear_baseline(
        _model(), training, validation, _target(), search=_search(), max_lookahead_ms=1.0
    )

    assert tuned.setting == BaselineSetting(8.0, 0.5, 0.1)
    assert list(tuned.validation_scores) == list(_search())
    assert min(tuned.validation_scores, key=tuned.validation_scores.get) == tuned.setting
    # Each score is the setting fitted afresh and scored on validation.
    for setting in (BaselineSetting(1.0, 0.5, 0.0), tuned.setting):
        fresh = fit_linear_baseline(
            _model(),
            training,
            _target(),
            lookback_ms=setting.lookback_ms,
            lookahead_ms=setting.lookahead_ms,
            linear_smoothing=setting.linear_smoothing,
        )
        assert tuned.validation_scores[setting] == validation_error(
            _model(), fresh, validation, _target()
        )
    numpy.testing.assert_array_equal(_taps(tuned.filters), _taps(fresh))
    bypass = validation_error(_model(), no_stereo_correction(4), validation, _target())
    assert tuned.validation_scores[tuned.setting] < 0.05 * bypass
    with pytest.raises(TypeError):
        tuned.validation_scores[tuned.setting] = 0.0


def test_the_search_tries_lookaheads_too():
    search = search_grid(lookbacks_ms=(8.0,), lookaheads_ms=(0.0, 0.5), smoothings=(0.0,))
    tuned = tune_linear_baseline(
        _model(), _training(), _validation(), _target(), search=search, max_lookahead_ms=0.5
    )
    assert set(tuned.validation_scores) == set(search)
    assert tuned.filters.lookahead == round(tuned.setting.lookahead_ms * RATE / 1000)


def test_a_setting_beyond_the_delay_limit_is_refused_before_anything_is_fitted(monkeypatch):
    starts = _spy_on_the_start(monkeypatch)
    search = search_grid(lookbacks_ms=(8.0,), lookaheads_ms=(0.5, 2.0), smoothings=(0.0,))
    with pytest.raises(ValueError, match="delay limit"):
        tune_linear_baseline(
            _model(), _training(), _validation(), _target(), search=search, max_lookahead_ms=1.0
        )
    with pytest.raises(ValueError, match="delay limit"):
        fit_linear_baseline(
            _model(),
            _training(),
            _target(),
            lookback_ms=8.0,
            lookahead_ms=2.0,
            max_lookahead_ms=1.0,
        )
    assert starts == []


def test_the_chosen_filters_pass_the_cap_check():
    cap = cross_feed_cap("strict")
    search = search_grid(lookbacks_ms=(8.0, 40.0), lookaheads_ms=(0.5,), smoothings=(0.1,))
    tuned = tune_linear_baseline(
        _model(),
        _training(),
        _validation(),
        _target(),
        search=search,
        max_lookahead_ms=1.0,
        cross_feed_cap=cap,
        steps=20,
    )
    assert cross_feed_excess(tuned.filters, cap) <= 0
    assert cross_feed_excess(tuned.filters, cap, grid=1024) <= 0


def test_neither_function_reaches_the_locked_test():
    takes = [
        _take(1, 4_000, None),
        _take(2, 4_000, None, kind="speech"),
        _take(3, 4_000, None, kind="piano"),
    ]
    # The locked take could not be scored: anything that read it would give NaN.
    takes[2].x[:] = numpy.nan
    split = split_takes(
        takes, portions=Reservations(kinds={"speech": "validation", "piano": "locked_test"})
    )
    assert split.locked_test_count == 1

    search = search_grid(lookbacks_ms=(1.0, 8.0), lookaheads_ms=(0.5,), smoothings=(0.0,))
    tuned = tune_linear_baseline(
        _model(), split, split, _target(), search=search, max_lookahead_ms=1.0, steps=5
    )
    assert all(numpy.isfinite(score) for score in tuned.validation_scores.values())
    assert numpy.all(numpy.isfinite(_taps(tuned.filters)))


@pytest.mark.parametrize("portion", [None, "validation", "locked_test"])
def test_the_fit_refuses_takes_not_declared_training(portion):
    with pytest.raises(ValueError, match="D-31"):
        fit_linear_baseline(_model(), [_take(1, 4_000, portion)], _target(), **SETTING)


@pytest.mark.parametrize("portion", [None, "training", "locked_test"])
def test_the_score_refuses_takes_not_declared_validation(portion):
    with pytest.raises(ValueError, match="D-31"):
        validation_error(
            _model(), no_stereo_correction(4), [_take(2, 4_000, portion)], _target()
        )


def test_the_fit_refuses_a_position_the_model_was_not_fitted_at():
    with pytest.raises(ValueError, match="fitted positions"):
        fit_linear_baseline(_model(), _training(), _target(), positions=["H1"], **SETTING)


def test_the_search_refuses_no_setting_and_a_setting_twice():
    with pytest.raises(ValueError, match="no setting"):
        tune_linear_baseline(
            _model(), _training(), _validation(), _target(), search=(), max_lookahead_ms=1.0
        )
    twice = [BaselineSetting(8.0, 0.5, 0.0)] * 2
    with pytest.raises(ValueError, match="twice"):
        tune_linear_baseline(
            _model(), _training(), _validation(), _target(), search=twice, max_lookahead_ms=1.0
        )


def test_the_target_settings_build_the_shared_stereo_target():
    settings = TargetSettings(_target().volume, calibration_gain=0.5)
    x = _take(4, 500, "training").x
    built = settings.build(x, lookahead_ms=0.5, positions=["T1"])
    direct = stereo_target(
        settings.volume, x, lookahead_ms=0.5, calibration_gain=0.5, positions=["T1"]
    )
    numpy.testing.assert_array_equal(built.at("T1"), direct.at("T1"))
    assert built.arrivals == {"T1": (3, 2)}


def test_the_package_exposes_the_route_a_baseline():
    assert speaker_correction.fit_linear_baseline is fit_linear_baseline
    assert speaker_correction.tune_linear_baseline is tune_linear_baseline
