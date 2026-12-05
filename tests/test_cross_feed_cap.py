"""The cross-feed cap presets from a synthetic listening geometry (#67, D-18, D-25, D-26)."""

import math

import numpy
import pytest

from speaker_correction.cross_feed_cap import (
    BASS_EDGE_HZ,
    LOOSE_CAP_DB,
    MODES,
    STRICT_CAP_DB,
    cross_feed_cap,
    cross_feed_limits,
)


def db_to_ratio(db):
    return 10.0 ** (db / 20.0)


def test_the_example_geometry_gives_the_257_and_514_hz_limits():
    limits = cross_feed_limits(distance_m=1.2, cube_m=0.3)
    assert limits.path_difference_m == pytest.approx(0.1667, abs=1e-4)
    assert limits.upper_limit_hz == pytest.approx(514, abs=1)
    assert limits.taper_start_hz == pytest.approx(257, abs=0.5)
    assert limits.taper_start_hz == limits.upper_limit_hz / 2


def test_the_defaults_are_the_example_geometry():
    assert cross_feed_limits() == cross_feed_limits(distance_m=1.2, cube_m=0.3)
    cap = cross_feed_cap("strict")
    assert cap.limits == cross_feed_limits()


@pytest.mark.parametrize(
    ("distance_m", "upper_hz"), [(1.0, 504), (1.2, 514), (1.5, 525), (2.0, 536)]
)
def test_the_upper_limit_hardly_depends_on_distance(distance_m, upper_hz):
    limits = cross_feed_limits(distance_m=distance_m, cube_m=0.3)
    assert limits.upper_limit_hz == pytest.approx(upper_hz, abs=1)
    assert limits.taper_start_hz == pytest.approx(upper_hz / 2, abs=0.5)


def test_other_synthetic_dimensions_recalculate_both_limits():
    far = cross_feed_limits(distance_m=1000.0, cube_m=0.3)
    assert far.upper_limit_hz == pytest.approx(343 / (4 * 0.15), rel=1e-3)  # 572 Hz
    wide = cross_feed_limits(distance_m=1000.0, cube_m=0.6)
    assert wide.upper_limit_hz == pytest.approx(far.upper_limit_hz / 2, rel=1e-3)
    small = cross_feed_limits(distance_m=1.2, cube_m=0.2)
    assert small.upper_limit_hz > 700
    assert small.taper_start_hz == small.upper_limit_hz / 2
    cap = cross_feed_cap("strict", distance_m=1.2, cube_m=0.2)
    assert cap.limits == small


def test_the_upper_limit_is_a_quarter_wavelength_of_the_largest_path_change():
    # Worked geometry of cross-feed-cap.md: speakers at (±R/2, √3R/2, 0), the
    # largest change at the front corners (±h, h, 0).
    distance, h = 1.2, 0.15
    near = math.hypot(distance / 2 - h, math.sqrt(3) * distance / 2 - h)
    far = math.hypot(distance / 2 + h, math.sqrt(3) * distance / 2 - h)
    limits = cross_feed_limits(distance_m=distance, cube_m=2 * h)
    assert limits.path_difference_m == pytest.approx(far - near, rel=1e-12)
    assert limits.upper_limit_hz == pytest.approx(343 / (4 * (far - near)), rel=1e-12)


def test_the_starting_cap_levels():
    assert STRICT_CAP_DB == -33.0
    assert LOOSE_CAP_DB == -20.0
    assert BASS_EDGE_HZ == 80.0
    assert MODES == ("strict", "loose", "none")
    assert cross_feed_cap("strict").cap_db == -33.0
    assert cross_feed_cap("loose").cap_db == -20.0
    assert cross_feed_cap("none").cap_db is None


@pytest.mark.parametrize(("mode", "cap_db"), [("strict", -33.0), ("loose", -20.0)])
def test_the_boundaries_of_a_capped_preset(mode, cap_db):
    cap = cross_feed_cap(mode)
    start, upper = cap.limits.taper_start_hz, cap.limits.upper_limit_hz
    level = db_to_ratio(cap_db)
    below = numpy.nextafter(BASS_EDGE_HZ, 0.0)
    frequencies = numpy.array([0.0, 20.0, below, 80.0, 150.0, start, upper, 1000.0, 20000.0])
    ratio = cap.ratio(frequencies)
    # Exempt bass: no limit below 80 Hz (D-18).
    assert numpy.all(numpy.isinf(ratio[:3]))
    # The cap from 80 Hz to the taper start, as an amplitude ratio.
    assert ratio[3] == pytest.approx(level, rel=1e-12)
    assert ratio[4] == pytest.approx(level, rel=1e-12)
    assert ratio[5] == pytest.approx(level, rel=1e-12)
    # No cross path from the upper limit up (D-25).
    assert numpy.all(ratio[6:] == 0.0)
    assert list(cap.cross_path_built(frequencies)) == [True] * 6 + [False] * 3
    assert cap.ratio_db(numpy.array([100.0]))[0] == pytest.approx(cap_db, rel=1e-12)


@pytest.mark.parametrize("mode", ["strict", "loose"])
def test_the_taper_is_cos_squared_from_the_start_to_the_upper_limit(mode):
    cap = cross_feed_cap(mode)
    start, upper = cap.limits.taper_start_hz, cap.limits.upper_limit_hz
    level = db_to_ratio(cap.cap_db)
    frequencies = numpy.linspace(start, upper, 101)[:-1]
    expected = level * numpy.cos(numpy.pi / 2 * (frequencies - start) / (upper - start)) ** 2
    assert cap.ratio(frequencies) == pytest.approx(expected, rel=1e-12, abs=1e-15)
    middle = cap.ratio(numpy.array([(start + upper) / 2]))[0]
    assert middle == pytest.approx(level / 2, rel=1e-12)  # cos²(π/4) = 1/2, −6 dB
    assert numpy.all(numpy.diff(cap.ratio(frequencies)) < 0)
    assert cap.ratio(numpy.array([numpy.nextafter(upper, 0.0)]))[0] < 1e-20


def test_none_leaves_the_cross_paths_available_above_the_usual_cutoff():
    cap = cross_feed_cap("none")
    upper = cap.limits.upper_limit_hz
    frequencies = numpy.array([20.0, 80.0, 200.0, upper, 1000.0, 20000.0])
    assert numpy.all(numpy.isinf(cap.ratio(frequencies)))
    assert numpy.all(cap.cross_path_built(frequencies))
    # The geometry's limit is kept for reporting where the optimiser puts
    # cross-feed above it (D-26).
    assert upper == pytest.approx(514, abs=1)


@pytest.mark.parametrize("mode", MODES)
def test_a_bass_cap_limits_the_band_below_80_hz(mode):
    without = cross_feed_cap(mode)
    assert without.bass_cap_db is None
    cap = cross_feed_cap(mode, bass_cap_db=-20.0)
    assert cap.bass_cap_db == -20.0
    bass = numpy.array([0.0, 30.0, numpy.nextafter(BASS_EDGE_HZ, 0.0)])
    assert cap.ratio(bass) == pytest.approx(numpy.full(3, db_to_ratio(-20.0)), rel=1e-12)
    above = numpy.array([80.0, 200.0, 400.0, 600.0, 5000.0])
    assert numpy.array_equal(cap.ratio(above), without.ratio(above))


def test_the_bass_edge_can_be_moved():
    cap = cross_feed_cap("strict", bass_edge_hz=150.0)
    ratio = cap.ratio(numpy.array([100.0, 149.0, 150.0]))
    assert numpy.isinf(ratio[0]) and numpy.isinf(ratio[1])
    assert ratio[2] == pytest.approx(db_to_ratio(-33.0))


def test_bad_presets_and_geometry_are_refused():
    with pytest.raises(ValueError, match="mode"):
        cross_feed_cap("medium")
    with pytest.raises(ValueError, match="bass_cap_db"):
        cross_feed_cap("strict", bass_cap_db=float("nan"))
    for bad in (0.0, -1.0, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            cross_feed_limits(distance_m=bad)
        with pytest.raises(ValueError):
            cross_feed_limits(cube_m=bad)
    with pytest.raises(ValueError, match="angle"):
        cross_feed_limits(speaker_angle_deg=0.0)
    with pytest.raises(ValueError, match="bass_edge_hz"):
        cross_feed_cap("strict", bass_edge_hz=-1.0)
    # A cube so wide that the taper would start below the bass edge.
    with pytest.raises(ValueError, match="taper"):
        cross_feed_cap("strict", cube_m=1.5)
    with pytest.raises(ValueError, match="frequencies"):
        cross_feed_cap("strict").ratio(numpy.array([-1.0]))
