"""The equal-loudness candidate (Q-10, P-02): a fixed short error filter from the
ISO 226 contour at a supplied simulated listening level (D-12)."""

import numpy
import pytest
import scipy.signal

import speaker_correction
from speaker_correction.loss import waveform_error
from speaker_correction.simulation import (
    fit_linear,
    generate_input,
    generate_room,
    held_out_error,
    no_correction,
)
from speaker_correction.weighting import iso226_contour, iso226_weighting

# Equal-loudness contours of ISO 226:2003 (formula (1) with the parameters of
# Table 1), in dB SPL, as the standard's formula gives them to 0.01 dB.
PUBLISHED_CONTOURS = {
    40: {
        20: 99.85,
        31.5: 88.17,
        100: 64.37,
        1000: 40.01,
        3150: 35.61,
        8000: 51.80,
        12500: 51.49,
    },
    80: {
        20: 118.99,
        31.5: 109.65,
        100: 92.48,
        1000: 80.01,
        3150: 77.07,
        8000: 91.41,
        12500: 85.41,
    },
}


def _response_db(taps: numpy.ndarray, frequencies, sample_rate_hz: int) -> numpy.ndarray:
    _, response = scipy.signal.freqz(
        taps, worN=numpy.asarray(frequencies, float), fs=sample_rate_hz
    )
    return 20 * numpy.log10(numpy.abs(response))


@pytest.mark.parametrize("level", sorted(PUBLISHED_CONTOURS))
def test_the_contour_is_the_published_one(level):
    frequencies, spl = iso226_contour(level)
    for frequency, published in PUBLISHED_CONTOURS[level].items():
        assert spl[list(frequencies).index(frequency)] == pytest.approx(published, abs=0.005)


@pytest.mark.parametrize("level", sorted(PUBLISHED_CONTOURS))
@pytest.mark.parametrize("sample_rate_hz", [44_100, 48_000, 96_000])
def test_the_response_is_the_published_sensitivity_ratio(level, sample_rate_hz):
    # The sensitivity at f relative to 1 kHz is the SPL the contour needs at
    # 1 kHz over the SPL it needs at f: the filter's gain, 0 dB at 1 kHz.
    contour = PUBLISHED_CONTOURS[level]
    frequencies = sorted(contour)
    wanted = numpy.array([contour[1000] - contour[f] for f in frequencies])

    response = _response_db(iso226_weighting(sample_rate_hz, level), frequencies, sample_rate_hz)

    above_20_hz = numpy.array(frequencies) > 20
    numpy.testing.assert_allclose(response[above_20_hz], wanted[above_20_hz], atol=0.25)
    # At the lowest contour frequency the short filter rounds the bend into the
    # held value below it.
    assert response[0] == pytest.approx(wanted[0], abs=1.0)


@pytest.mark.parametrize("level", [20, 40, 80, 90])
@pytest.mark.parametrize("sample_rate_hz", [22_050, 44_100, 48_000, 96_000])
def test_the_response_follows_the_contour_at_every_contour_frequency(level, sample_rate_hz):
    # The module's stated bounds: within 0.25 dB of the contour above 20 Hz and
    # within 1.1 dB at 20 Hz, at every contour frequency below the Nyquist
    # frequency and at both ends of the accepted range of levels.
    frequencies, spl = iso226_contour(level)
    wanted = spl[list(frequencies).index(1000)] - spl
    below_nyquist = frequencies < sample_rate_hz / 2

    response = _response_db(
        iso226_weighting(sample_rate_hz, level), frequencies[below_nyquist], sample_rate_hz
    )

    error = numpy.abs(response - wanted[below_nyquist])
    assert error[0] <= 1.1
    assert numpy.max(error[1:]) <= 0.25


def test_changing_the_simulated_level_changes_the_curve():
    sample_rate_hz = 48_000
    quiet = _response_db(iso226_weighting(sample_rate_hz, 40), [100, 1000], sample_rate_hz)
    loud = _response_db(iso226_weighting(sample_rate_hz, 80), [100, 1000], sample_rate_hz)

    # 100 Hz is 24.36 dB below 1 kHz at 40 phon and 12.47 dB below at 80 phon.
    assert quiet[0] - quiet[1] == pytest.approx(-24.36, abs=0.25)
    assert loud[0] - loud[1] == pytest.approx(-12.47, abs=0.25)


def test_beyond_the_contour_the_end_values_are_held():
    sample_rate_hz = 48_000
    taps = iso226_weighting(sample_rate_hz, 60)
    edges = _response_db(taps, [20, 12_500], sample_rate_hz)
    beyond = _response_db(taps, [5, 10, 16_000, 20_000, 23_000], sample_rate_hz)

    numpy.testing.assert_allclose(beyond[:2], edges[0], atol=1.0)
    numpy.testing.assert_allclose(beyond[2:], edges[1], atol=0.25)


def test_the_filter_is_short_and_scales_with_the_sample_rate():
    assert iso226_weighting(48_000, 60).size == 2064
    assert iso226_weighting(96_000, 60).size == 4128
    assert 2 * iso226_weighting(48_000, 60).size < 24_000


@pytest.mark.parametrize("level", [19.9, 90.1, float("nan")])
def test_a_level_outside_the_contours_is_refused(level):
    with pytest.raises(ValueError, match="phon"):
        iso226_weighting(48_000, level)


@pytest.mark.parametrize("sample_rate_hz", [0, 2_000, float("inf")])
def test_a_sample_rate_without_1_khz_is_refused(sample_rate_hz):
    with pytest.raises(ValueError, match="sample rate"):
        iso226_weighting(sample_rate_hz, 60)


def test_a_tiny_fit_and_its_held_out_score_accept_the_filter():
    simulated_listening_level_phon = 75
    room = generate_room(seed=0, length_s=0.01)
    weighting = iso226_weighting(room.sample_rate, simulated_listening_level_phon)
    fitting = generate_input(seed=1, frames=4_000)
    held_out = generate_input(seed=2, frames=4_000)

    weighted = fit_linear(
        room, fitting, lookback_ms=127 / 48, lookahead_ms=128 / 48, weighting=weighting
    )
    flat = fit_linear(room, fitting, lookback_ms=127 / 48, lookahead_ms=128 / 48, weighting="none")

    weighted_score = held_out_error(room, weighted, held_out, weighting=weighting)
    uncorrected = held_out_error(room, no_correction(128), held_out, weighting=weighting)
    assert weighted_score < 0.1 * uncorrected
    # Each fit does best under its own weighting on held-out input.
    assert weighted_score < held_out_error(room, flat, held_out, weighting=weighting)
    assert held_out_error(room, flat, held_out) < held_out_error(room, weighted, held_out)
    assert waveform_error(held_out, held_out, weighting=weighting) == 0.0


def test_the_package_exposes_the_iso226_weighting():
    assert speaker_correction.iso226_weighting is iso226_weighting
