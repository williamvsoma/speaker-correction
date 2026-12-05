"""Boost by frequency (P-40, Q-09): the fitted corrector's gain from the input to
each speaker's drive, beside the simulated room response at each position, so
the large-boost run can see where the fit spends boost."""

import numpy
import pytest
import scipy.signal

import speaker_correction
from speaker_correction.boost import BoostResponse, boost_response
from speaker_correction.simulation import (
    LinearCorrector,
    LinearFilters,
    Room,
    fit_linear,
    generate_stereo_input,
    no_correction,
    no_stereo_correction,
)

SAMPLE_RATE = 8_000


def _delta(at: int, length: int, gain: float = 1.0) -> numpy.ndarray:
    taps = numpy.zeros(length)
    taps[at] = gain
    return taps


def _room(*arrivals: tuple[int, float]) -> Room:
    response = numpy.zeros(max(at for at, _ in arrivals) + 1)
    for at, gain in arrivals:
        response[at] += gain
    return Room(response, travel_delay=arrivals[0][0], sample_rate=SAMPLE_RATE)


def test_the_package_exposes_the_boost_response():
    assert speaker_correction.boost_response is boost_response


def test_a_mono_corrector_gives_its_own_gain_by_frequency():
    # Taps [1, 0.5] at lag 0 and 1: |1 + 0.5 e^{-jw}| is 1.5 at 0 Hz and 0.5 at
    # half the sample rate. A lookahead delays but does not change the gain.
    corrector = LinearCorrector(taps=[0.0, 0.0, 1.0, 0.5], lookahead=2)
    room = _room((3, 1.0), (5, -0.5))

    response = boost_response(corrector, room, frequencies_hz=[0.0, SAMPLE_RATE / 2])

    numpy.testing.assert_allclose(response.frequencies_hz, [0.0, SAMPLE_RATE / 2])
    numpy.testing.assert_allclose(response.drive_gain, [[1.5, 0.5]])
    # Room [1 at 3, -0.5 at 5]: 0.5 at 0 Hz; at fs/2, e^{-j pi 2} = 1 so 0.5 too.
    numpy.testing.assert_allclose(response.room_gain, [[0.5, 0.5]])


def test_each_speakers_drive_counts_both_input_paths():
    # Left drive: left_to_left 2 and right_to_left 1 (one sample later). With
    # the two inputs uncorrelated at the same level, the drive's power by
    # frequency is the sum of the two paths' powers: sqrt(4 + 1) everywhere.
    filters = LinearFilters(
        left_to_left=_delta(0, 3, 2.0),
        right_to_right=_delta(0, 3, 0.5),
        left_to_right=_delta(2, 3, 0.0),
        right_to_left=_delta(1, 3, 1.0),
        lookahead=0,
    )
    rooms = (_room((1, 1.0)), _room((2, 0.25)))

    response = boost_response(filters, rooms, frequencies_hz=[0.0, 100.0, 3_000.0])

    numpy.testing.assert_allclose(response.drive_gain[0], numpy.sqrt(5.0))
    numpy.testing.assert_allclose(response.drive_gain[1], 0.5)
    numpy.testing.assert_allclose(response.path_gain["left_to_left"], 2.0)
    numpy.testing.assert_allclose(response.path_gain["right_to_left"], 1.0)
    numpy.testing.assert_allclose(response.path_gain["left_to_right"], 0.0, atol=1e-15)
    numpy.testing.assert_allclose(response.room_gain, [[1.0] * 3, [0.25] * 3])


def test_no_correction_is_the_reference_gain_of_one():
    rooms = (_room((1, 1.0)), _room((2, 1.0)))
    grid = [20.0, 1_000.0, 3_999.0]

    mono = boost_response(no_correction(4), rooms[0], frequencies_hz=grid)
    stereo = boost_response(no_stereo_correction(4), rooms, frequencies_hz=grid)

    numpy.testing.assert_allclose(mono.drive_gain, 1.0)
    numpy.testing.assert_allclose(stereo.drive_gain, 1.0)
    numpy.testing.assert_allclose(stereo.drive_gain_db, 0.0, atol=1e-12)
    assert "linear amplitude" in stereo.units
    assert "input" in stereo.reference and "0 dB" in stereo.reference


def test_a_listening_volume_gives_the_room_response_by_position():
    volume = {
        "T0": (_room((1, 1.0)), _room((1, 0.5))),
        "T1": (_room((2, 0.25)), _room((2, 2.0))),
        "H1": (_room((2, 1.0)), _room((2, 1.0))),
    }

    response = boost_response(
        no_stereo_correction(0), volume, frequencies_hz=[50.0, 500.0], positions=["T1", "T0"]
    )

    assert list(response.room_gain) == ["T1", "T0"]
    numpy.testing.assert_allclose(response.room_gain["T0"], [[1.0, 1.0], [0.5, 0.5]])
    numpy.testing.assert_allclose(response.room_gain["T1"], [[0.25, 0.25], [2.0, 2.0]])
    numpy.testing.assert_allclose(response.room_gain_db["T1"][0], 20 * numpy.log10(0.25))


def test_the_default_grid_runs_from_20_hz_to_half_the_sample_rate_in_log_steps():
    response = boost_response(no_correction(0), _room((0, 1.0)))

    grid = response.frequencies_hz
    assert grid[0] == pytest.approx(20.0)
    assert grid[-1] == pytest.approx(SAMPLE_RATE / 2)
    ratios = grid[1:] / grid[:-1]
    numpy.testing.assert_allclose(ratios, ratios[0])
    assert ratios[0] <= 2 ** (1 / 24) + 1e-12


@pytest.mark.parametrize(
    "frequencies_hz", [[], [-1.0], [SAMPLE_RATE / 2 + 1], [float("nan")], [[100.0]]]
)
def test_a_grid_outside_zero_to_half_the_sample_rate_is_refused(frequencies_hz):
    with pytest.raises(ValueError, match="frequenc"):
        boost_response(no_correction(0), _room((0, 1.0)), frequencies_hz=frequencies_hz)


def test_filters_that_do_not_match_the_rooms_are_refused():
    with pytest.raises(ValueError, match="LinearCorrector"):
        boost_response(no_stereo_correction(0), _room((0, 1.0)), frequencies_hz=[100.0])
    with pytest.raises(ValueError, match="LinearFilters"):
        boost_response(
            no_correction(0), (_room((0, 1.0)), _room((0, 1.0))), frequencies_hz=[100.0]
        )


def test_two_fits_compare_on_the_same_grid_only():
    room = _room((0, 1.0))
    grid = [100.0, 1_000.0]
    large = boost_response(LinearCorrector(taps=[10.0], lookahead=0), room, frequencies_hz=grid)
    penalised = boost_response(
        LinearCorrector(taps=[2.0], lookahead=0), room, frequencies_hz=grid
    )

    numpy.testing.assert_allclose(large.gain_over_db(penalised), [[20 * numpy.log10(5.0)] * 2])
    other_grid = boost_response(no_correction(0), room, frequencies_hz=[100.0, 2_000.0])
    with pytest.raises(ValueError, match="grid"):
        large.gain_over_db(other_grid)
    assert isinstance(large, BoostResponse)


FIXTURE_RATE = 2_000
"""A low sample rate keeps the fitted fixture small: 1 kHz of bandwidth."""

LOW_BASS_HZ = 80.0
"""Below this every room of the fixture passes about a fifth of the drive."""


def _shelved_room_with_dip(dip_hz: float, extra_delay: int = 0, gain: float = 1.0) -> Room:
    """A linear-phase room, 511 taps at 2 kHz: 0.2 in the low bass, rising to 1
    above about 100 Hz, with a narrow dip (to about 0.08) at `dip_hz`."""
    grid = numpy.linspace(0.0, FIXTURE_RATE / 2, 513)
    shelf = 0.2 + 0.8 / (1 + (LOW_BASS_HZ / numpy.maximum(grid, 1e-9)) ** 4)
    dip = 1 - 0.95 * numpy.exp(-0.5 * ((grid - dip_hz) / 10.0) ** 2)
    taps = scipy.signal.firwin2(511, grid, gain * shelf * dip, fs=FIXTURE_RATE)
    response = numpy.concatenate([numpy.zeros(extra_delay), taps])
    return Room(response, travel_delay=255 + extra_delay, sample_rate=FIXTURE_RATE)


def _moving_dip_volume() -> dict[str, tuple[Room, Room]]:
    """Two positions sharing the low-bass region, each with its own dip: at 400
    Hz at A, at 600 Hz at B. The right speaker is 3 samples farther and a little
    quieter."""
    return {
        position: (
            _shelved_room_with_dip(dip_hz),
            _shelved_room_with_dip(dip_hz, extra_delay=3, gain=0.9),
        )
        for position, dip_hz in (("A", 400.0), ("B", 600.0))
    }


def _fit(volume, effort_lambda: float) -> LinearFilters:
    return fit_linear(
        volume,
        generate_stereo_input(seed=1, frames=20_000),
        lookback_ms=200.0,
        lookahead_ms=200 * 1000 / FIXTURE_RATE,
        sample_rate_hz=FIXTURE_RATE,
        effort_lambda=effort_lambda,
    )


GRID = numpy.arange(20.0, 1_000.0, 5.0)


def _at(hz: float) -> int:
    return int(numpy.flatnonzero(GRID == hz)[0])


@pytest.fixture(scope="module")
def moving_dip_fits():
    volume = _moving_dip_volume()
    large = boost_response(_fit(volume, effort_lambda=1e-4), volume, frequencies_hz=GRID)
    penalised = boost_response(_fit(volume, effort_lambda=0.0625), volume, frequencies_hz=GRID)
    return large, penalised


def test_a_large_boost_fit_drives_hardest_in_the_shared_low_bass(moving_dip_fits):
    large, _ = moving_dip_fits

    for speaker in large.drive_gain:
        assert GRID[speaker.argmax()] < LOW_BASS_HZ
        assert speaker[_at(30.0)] > 3 * speaker[_at(800.0)]


def test_a_dip_that_moves_between_positions_draws_no_boost(moving_dip_fits):
    large, _ = moving_dip_fits
    rooms = large.room_gain

    # Each dip is deeper at its own position than the shared low bass ...
    assert rooms["A"][:, _at(400.0)].max() < 0.5 * rooms["A"][:, _at(30.0)].min()
    assert rooms["B"][:, _at(600.0)].max() < 0.5 * rooms["B"][:, _at(30.0)].min()
    # ... and the other position does not share it.
    assert rooms["B"][:, _at(400.0)].min() > 0.8
    assert rooms["A"][:, _at(600.0)].min() > 0.8
    # So the fit leaves each dip near the drive it gives where no room dips,
    # far below what it gives the low bass.
    for speaker in large.drive_gain:
        clear = speaker[_at(800.0)]
        for dip_hz in (400.0, 600.0):
            assert speaker[_at(dip_hz)] == pytest.approx(clear, rel=0.25)
            assert speaker[_at(dip_hz)] < speaker[_at(30.0)] / 3


def test_the_large_boost_fit_outdrives_the_penalised_one_in_the_low_bass(moving_dip_fits):
    large, penalised = moving_dip_fits

    over = large.gain_over_db(penalised)

    assert over.shape == (2, GRID.size)
    assert numpy.all(over[:, _at(30.0)] > 1.0)
    assert numpy.all(numpy.abs(over[:, _at(400.0)]) < 1.0)
    assert large.units == penalised.units and large.reference == penalised.reference
