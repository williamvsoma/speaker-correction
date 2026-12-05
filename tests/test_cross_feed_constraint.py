"""The linear filters stay within the cross-feed cap during training (#68,
D-14, D-18, D-25, P-19): the capped representation of the cross paths, the
shared projection `constrain_cross_feed`, and `fit_linear` with a cap.

Feasibility is read here on grids denser than the module's own: the
projection clips on 16 points per tap and checks 64; these tests read 256."""

import numpy
import pytest
import scipy.fft
import scipy.signal

import speaker_correction.simulation as simulation
from speaker_correction.cross_feed_cap import cross_feed_cap
from speaker_correction.cross_feed_constraint import (
    CHECK_GRID,
    CROSS_FEED_TOLERANCE,
    FIT_GRID,
    capped_cross_paths,
    constrain_cross_feed,
    cross_feed_excess,
)
from speaker_correction.simulation import (
    PATHS,
    LinearFilters,
    Room,
    fit_linear,
    generate_stereo_input,
    held_out_error,
)

RATE = 8000
DENSE = 256
"""Points per tap of the tests' own grid: denser than the fit's and the check's."""

INPUTS = (("left_to_left", "left_to_right"), ("right_to_right", "right_to_left"))


def _gains(taps: numpy.ndarray, size: int) -> tuple[numpy.ndarray, numpy.ndarray]:
    return scipy.fft.rfftfreq(size, 1 / RATE), numpy.abs(scipy.fft.rfft(taps, size))


def _worst_excess(filters: LinearFilters, cap, tolerance=CROSS_FEED_TOLERANCE, grid=DENSE):
    """|Hcross| - (C |Hdirect| + tolerance), largest over both inputs, computed
    here apart from the module."""
    worst = -numpy.inf
    for direct_name, cross_name in INPUTS:
        direct, cross = getattr(filters, direct_name), getattr(filters, cross_name)
        size = grid * max(direct.size, cross.size)
        frequencies, direct_gain = _gains(direct, size)
        _, cross_gain = _gains(cross, size)
        ratio = cap.ratio(frequencies)
        limited = numpy.isfinite(ratio)
        bound = ratio[limited] * direct_gain[limited] + tolerance
        worst = max(worst, float(numpy.max(cross_gain[limited] - bound, initial=-numpy.inf)))
    return worst


def _random_filters(seed: int, taps: int = 257, lookahead: int | None = None) -> LinearFilters:
    """Four real finite filters, decaying noise, with cross paths as loud as
    the direct ones at every frequency: far over any cap."""
    rng = numpy.random.default_rng(seed)
    decay = numpy.exp(-numpy.arange(taps) / (taps / 8))
    return LinearFilters(
        *(rng.standard_normal(taps) * decay for _ in PATHS),
        lookahead=taps // 4 if lookahead is None else lookahead,
        sample_rate=RATE,
        alignment=(3, 0),
    )


# The capped representation.


def test_the_capped_representation_has_no_trainable_values_above_the_upper_limit():
    cap = cross_feed_cap("strict")
    representation = capped_cross_paths(cap, 513, RATE)
    shannon = 2 * 513 * cap.limits.upper_limit_hz / RATE
    assert 0.6 * shannon < representation.values < shannon
    basis = representation.basis
    assert basis.shape == (513, representation.values)
    numpy.testing.assert_allclose(basis.T @ basis, numpy.eye(representation.values), atol=1e-10)
    assert 0 < representation.reconstruction_tolerance <= CROSS_FEED_TOLERANCE
    assert not basis.flags.writeable


def test_the_reconstruction_tolerance_holds_on_a_denser_grid_for_every_value():
    """Over all values at once: at each frequency the largest gain a unit cross
    path can have is sqrt(sum_k |B_k(f)|^2), read at 256 points per tap
    against the 16 the representation was chosen on."""
    cap = cross_feed_cap("loose")
    representation = capped_cross_paths(cap, 513, RATE)
    size = DENSE * 513
    frequencies = scipy.fft.rfftfreq(size, 1 / RATE)
    above = frequencies >= cap.limits.upper_limit_hz
    spectra = scipy.fft.rfft(representation.basis, size, axis=0)[above]
    worst = numpy.sqrt(numpy.max(numpy.sum(numpy.abs(spectra) ** 2, axis=1)))
    assert FIT_GRID < DENSE
    assert worst <= CROSS_FEED_TOLERANCE
    assert worst == pytest.approx(representation.reconstruction_tolerance, rel=0.05)


def test_the_reconstruction_tolerance_holds_after_training_updates():
    """Updates to the values, as joint training would make, never move the
    response above the upper limit past the tolerance of its peak."""
    cap = cross_feed_cap("strict")
    representation = capped_cross_paths(cap, 257, RATE)
    rng = numpy.random.default_rng(3)
    values = numpy.zeros(representation.values)
    for step in range(20):
        values = values + 0.1 * rng.standard_normal(values.size) * (step + 1)
        cross = representation.basis @ values
        assert representation.leakage(cross, grid=DENSE) <= CROSS_FEED_TOLERANCE
        numpy.testing.assert_allclose(representation.project(cross), cross, atol=1e-12)


def test_a_tighter_tolerance_keeps_fewer_values():
    cap = cross_feed_cap("strict")
    loose = capped_cross_paths(cap, 513, RATE, tolerance=1e-2)
    tight = capped_cross_paths(cap, 513, RATE, tolerance=1e-6)
    assert tight.values < loose.values
    assert tight.reconstruction_tolerance <= 1e-6


def test_the_none_cap_leaves_every_tap_free():
    representation = capped_cross_paths(cross_feed_cap("none"), 129, RATE)
    assert representation.basis is None
    assert representation.values == 129


def test_a_one_tap_cross_path_cannot_be_band_limited():
    representation = capped_cross_paths(cross_feed_cap("strict"), 1, RATE)
    assert representation.values == 0


# The projection.


@pytest.mark.parametrize("mode", ["strict", "loose"])
def test_the_projection_brings_both_cross_paths_within_the_cap(mode):
    cap = cross_feed_cap(mode)
    filters = _random_filters(0)
    for direct_name, cross_name in INPUTS:
        alone = LinearFilters(
            *(getattr(filters, name) if name in (direct_name, cross_name) else [0.0]
              for name in PATHS),
            lookahead=filters.lookahead,
            sample_rate=RATE,
        )
        assert _worst_excess(alone, cap) > 1.0
    constrained = constrain_cross_feed(filters, cap)
    assert _worst_excess(constrained, cap) <= 0
    assert _worst_excess(constrained, cap, grid=CHECK_GRID) <= 0
    assert cross_feed_excess(constrained, cap) <= 0
    assert cross_feed_excess(constrained, cap, grid=DENSE) <= 0
    for name in ("left_to_left", "right_to_right"):
        numpy.testing.assert_array_equal(getattr(constrained, name), getattr(filters, name))
    for name in ("left_to_right", "right_to_left"):
        assert getattr(constrained, name).size == getattr(filters, name).size
        assert numpy.any(getattr(constrained, name))
    assert constrained.lookahead == filters.lookahead
    assert constrained.alignment == filters.alignment
    assert constrained.sample_rate == RATE


@pytest.mark.parametrize(
    ("seed", "taps", "mode"),
    [
        (17, 1025, "loose"),
        (9, 1025, "loose"),
        (17, 1025, "strict"),
        (19, 300, "strict"),
        (19, 300, "loose"),
    ],
)
def test_the_projection_holds_between_the_check_grid_points(seed, taps, mode):
    """Filters a margin read off the check grid's neighbours alone let through:
    within the bound at 64 points per tap, over it at 1024."""
    cap = cross_feed_cap(mode)
    constrained = constrain_cross_feed(_random_filters(seed, taps, lookahead=0), cap)
    assert _worst_excess(constrained, cap, grid=1024) <= 0


def test_the_projection_leaves_no_cross_path_above_the_upper_limit():
    cap = cross_feed_cap("strict")
    constrained = constrain_cross_feed(_random_filters(1), cap)
    for name in ("left_to_right", "right_to_left"):
        frequencies, gain = _gains(getattr(constrained, name), DENSE * 257)
        assert numpy.max(gain[frequencies >= cap.limits.upper_limit_hz]) <= CROSS_FEED_TOLERANCE


def test_a_zero_in_the_direct_path_holds_the_cross_path_to_the_floor():
    """A direct path with a zero at 160 Hz, inside the capped band: the cross
    path must be no more than the tolerance there, read exactly at the zero."""
    taps = 257
    notch = 2 * numpy.pi * 160 / RATE
    direct = numpy.zeros(taps)
    direct[:3] = [1.0, -2 * numpy.cos(notch), 1.0]
    rng = numpy.random.default_rng(4)
    band = scipy.signal.firwin(taps, 400, fs=RATE)
    cross = scipy.signal.fftconvolve(rng.standard_normal(taps), band)[:taps]
    filters = LinearFilters(direct, direct, cross, cross, lookahead=0, sample_rate=RATE)
    cap = cross_feed_cap("loose")
    _, before = scipy.signal.freqz(cross, worN=[160.0], fs=RATE)
    assert abs(before[0]) > 100 * CROSS_FEED_TOLERANCE
    constrained = constrain_cross_feed(filters, cap)
    for name in ("left_to_right", "right_to_left"):
        _, at_zero = scipy.signal.freqz(getattr(constrained, name), worN=[160.0], fs=RATE)
        assert abs(at_zero[0]) <= CROSS_FEED_TOLERANCE
    assert _worst_excess(constrained, cap) <= 0


def test_a_direct_path_of_zeros_allows_no_cross_path_outside_the_bass():
    cap = cross_feed_cap("strict")
    rng = numpy.random.default_rng(5)
    filters = LinearFilters(
        numpy.zeros(129),
        rng.standard_normal(129),
        rng.standard_normal(129),
        rng.standard_normal(129),
        lookahead=0,
        sample_rate=RATE,
    )
    constrained = constrain_cross_feed(filters, cap)
    frequencies, gain = _gains(constrained.left_to_right, DENSE * 129)
    assert numpy.max(gain[frequencies >= cap.bass_edge_hz]) <= CROSS_FEED_TOLERANCE
    assert _worst_excess(constrained, cap) <= 0


def test_filters_within_the_cap_come_back_unchanged():
    cap = cross_feed_cap("strict")
    filters = _random_filters(6)
    representation = capped_cross_paths(cap, 257, RATE)
    quiet = representation.basis @ numpy.full(representation.values, 1e-7)
    within = LinearFilters(
        filters.left_to_left, filters.right_to_right, quiet, -quiet,
        lookahead=filters.lookahead, sample_rate=RATE,
    )
    assert _worst_excess(within, cap) < 0
    constrained = constrain_cross_feed(within, cap)
    for name in PATHS:
        numpy.testing.assert_allclose(getattr(constrained, name), getattr(within, name), atol=1e-18)


def test_the_none_cap_changes_nothing():
    filters = _random_filters(7)
    constrained = constrain_cross_feed(filters, cross_feed_cap("none"))
    for name in PATHS:
        numpy.testing.assert_array_equal(getattr(constrained, name), getattr(filters, name))


def test_the_projection_keeps_the_constraint_at_each_training_update():
    """A stand-in for joint training: every update moves all four filters,
    and the shared projection follows each one."""
    cap = cross_feed_cap("strict")
    representation = capped_cross_paths(cap, 257, RATE)
    filters = constrain_cross_feed(_random_filters(8), cap)
    rng = numpy.random.default_rng(9)
    for _ in range(10):
        stepped = LinearFilters(
            *(getattr(filters, name) + 0.05 * rng.standard_normal(257) for name in PATHS),
            lookahead=filters.lookahead,
            sample_rate=RATE,
        )
        filters = constrain_cross_feed(stepped, cap)
        assert _worst_excess(filters, cap) <= 0
        for name in ("left_to_right", "right_to_left"):
            cross = getattr(filters, name)
            numpy.testing.assert_allclose(representation.project(cross), cross, atol=1e-12)


def test_the_projection_refuses_what_it_cannot_place():
    cap = cross_feed_cap("strict")
    filters = _random_filters(10)
    for tolerance in (0.0, 1.0, float("nan"), -1e-3):
        with pytest.raises(ValueError, match="tolerance"):
            constrain_cross_feed(filters, cap, tolerance=tolerance)
    by_hand = LinearFilters(*(getattr(filters, name) for name in PATHS), lookahead=0)
    with pytest.raises(ValueError, match="sample_rate_hz"):
        constrain_cross_feed(by_hand, cap)
    assert _worst_excess(constrain_cross_feed(by_hand, cap, sample_rate_hz=RATE), cap) <= 0
    with pytest.raises(ValueError, match="8000 Hz"):
        constrain_cross_feed(filters, cap, sample_rate_hz=48_000)


# The fit.

DELAY = 20
SETTINGS = dict(lookahead_ms=4.0, lookback_ms=30.0, sample_rate_hz=RATE)


@pytest.fixture(scope="module")
def planted():
    """A generated pair of speakers where cross-feed above the upper limit
    pays: the left speaker plays only a twentieth (−26 dB) above about 400 Hz,
    the right one is flat. The left input's treble is best sent through the
    right speaker, 514 Hz and up, where the capped presets build no cross path."""
    low = 0.95 * scipy.signal.firwin(41, 400, fs=RATE)
    low[20] += 0.05
    right = numpy.zeros(DELAY + 1)
    right[DELAY] = 1.0
    rooms = (Room(low, DELAY, RATE), Room(right, DELAY, RATE))
    fitting = generate_stereo_input(1, 2 * RATE)
    held = generate_stereo_input(2, 2 * RATE)
    fits = {
        mode: fit_linear(rooms, fitting, cross_feed_cap=cross_feed_cap(mode), **SETTINGS)
        for mode in ("strict", "loose", "none")
    }
    fits["plain"] = fit_linear(rooms, fitting, **SETTINGS)
    return rooms, held, fits


def _band_gain(taps, low_hz, high_hz):
    frequencies, gain = _gains(taps, DENSE * taps.size)
    return float(numpy.mean(gain[(frequencies >= low_hz) & (frequencies <= high_hz)]))


@pytest.mark.parametrize("mode", ["strict", "loose"])
def test_a_capped_fit_stays_within_the_cap(planted, mode):
    _, _, fits = planted
    cap = cross_feed_cap(mode)
    fit = fits[mode]
    assert _worst_excess(fit, cap) <= 0
    assert _worst_excess(fit, cap, grid=4 * DENSE) <= 0
    assert _band_gain(fit.left_to_right, 1000, 3000) <= CROSS_FEED_TOLERANCE
    representation = capped_cross_paths(cap, fit.left_to_right.size, RATE)
    for name in ("left_to_right", "right_to_left"):
        cross = getattr(fit, name)
        numpy.testing.assert_allclose(representation.project(cross), cross, atol=1e-12)
    assert fit.sample_rate == RATE and fit.lookahead == 32 and fit.lookback == 240


def test_an_uncapped_fit_uses_the_planted_cross_path_above_the_cutoff(planted):
    rooms, held, fits = planted
    upper = cross_feed_cap("strict").limits.upper_limit_hz
    assert upper == pytest.approx(514, abs=1)
    uncapped = fits["none"]
    # Nearly all of the left input's treble goes through the right speaker.
    assert _band_gain(uncapped.left_to_right, 1000, 3000) > 0.9
    assert _band_gain(uncapped.left_to_right, 600, 3000) > 1000 * _band_gain(
        fits["strict"].left_to_right, 600, 3000
    )
    uncapped_error = held_out_error(rooms, uncapped, held)
    for mode in ("strict", "loose"):
        assert uncapped_error < held_out_error(rooms, fits[mode], held) / 1000


def test_the_none_cap_fits_the_same_filters_as_no_cap(planted):
    _, _, fits = planted
    for name in PATHS:
        numpy.testing.assert_array_equal(getattr(fits["none"], name), getattr(fits["plain"], name))


def test_the_capped_fit_refits_the_direct_path_around_the_cap(planted):
    """With the treble cross path left out, the left speaker's own path makes
    up the treble: a twentieth of the level needs about 20 times the gain."""
    _, _, fits = planted
    assert _band_gain(fits["strict"].left_to_left, 1000, 3000) > 15
    assert _band_gain(fits["none"].left_to_left, 1000, 3000) < 1


def test_the_fit_verifies_the_filters_it_returns(monkeypatch):
    """With the projection replaced by one that does nothing, the fit's own
    check on the check grid refuses its filters."""
    low = scipy.signal.firwin(41, 400, fs=RATE)
    right = numpy.zeros(DELAY + 1)
    right[DELAY] = 1.0
    rooms = (Room(low, DELAY, RATE), Room(right, DELAY, RATE))
    signal = generate_stereo_input(1, RATE // 2)
    monkeypatch.setattr(simulation, "constrain_cross_feed", lambda filters, cap, tolerance: filters)
    with pytest.raises(RuntimeError, match="exceed the cap"):
        fit_linear(
            rooms, signal, cross_feed_cap=cross_feed_cap("strict"),
            lookahead_ms=4.0, lookback_ms=10.0, sample_rate_hz=RATE,
        )


def test_the_fit_refuses_a_cap_it_cannot_apply():
    room = Room(numpy.array([0.0, 1.0]), 1, RATE)
    signal = generate_stereo_input(1, RATE // 4)
    with pytest.raises(ValueError, match="one room has no cross path"):
        fit_linear(
            room, signal[0], cross_feed_cap=cross_feed_cap("strict"),
            lookahead_ms=1.0, lookback_ms=1.0, sample_rate_hz=RATE,
        )
    with pytest.raises(ValueError, match="tolerance"):
        fit_linear(
            (room, room), signal, cross_feed_cap=cross_feed_cap("strict"),
            cross_feed_tolerance=0.0, lookahead_ms=1.0, lookback_ms=1.0, sample_rate_hz=RATE,
        )
