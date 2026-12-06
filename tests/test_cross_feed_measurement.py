"""Solo inputs report cross-feed at both digital outputs (#69, D-14, D-18,
D-25, D-26, Q-05).

Every signal here is generated: left-only and right-only noise through
hand-built linear filters (`apply_linear`), and for the final outputs the
Route A corrector (`apply_corrector`) with a polynomial residual on each
speaker's own drive, cross-feed included (D-14). The expected responses are
read from the filters' own taps, apart from the module."""

import numpy
import pytest
import scipy.signal
import torch

from speaker_correction.cross_feed_cap import cross_feed_cap
from speaker_correction.cross_feed_constraint import CROSS_FEED_TOLERANCE
from speaker_correction.cross_feed_measurement import measure_cross_feed
from speaker_correction.joint_training import (
    apply_corrector,
    build_residual,
    initialize_corrector,
)
from speaker_correction.simulation import LinearFilters, apply_linear

RATE = 8000
FRAMES = 2**18
SILENT_END = 8192
"""Every solo input ends in this much digital silence, longer than twice any
path's reach here."""


def _solo(seed: int, channel: int, *, bass_rms: float = 0.0, rms: float = 0.1) -> numpy.ndarray:
    """Noise on one input channel, digital silence on the other. With
    `bass_rms`, noise low-passed at 40 Hz is added under the white noise."""
    rng = numpy.random.default_rng(seed)
    signal = rng.normal(scale=rms, size=FRAMES)
    if bass_rms:
        bass = scipy.signal.sosfiltfilt(
            scipy.signal.butter(8, 40, fs=RATE, output="sos"), rng.standard_normal(FRAMES)
        )
        signal = signal + bass * bass_rms / numpy.std(bass)
    x = numpy.zeros((2, FRAMES))
    signal[-SILENT_END:] = 0.0
    x[channel] = signal
    return x


def _lowpass(cutoff_hz: float, taps: int) -> numpy.ndarray:
    return scipy.signal.firwin(taps, cutoff_hz, fs=RATE, window=("kaiser", 12.3))


def _bandpass(low_hz: float, high_hz: float, taps: int = 255) -> numpy.ndarray:
    return scipy.signal.firwin(
        taps, [low_hz, high_hz], pass_zero=False, fs=RATE, window=("kaiser", 12.3)
    )


def _gain_at(taps: numpy.ndarray, frequencies_hz: numpy.ndarray) -> numpy.ndarray:
    _, response = scipy.signal.freqz(taps, worN=frequencies_hz, fs=RATE)
    return numpy.abs(response)


def _measure(filters: LinearFilters, cap, **options):
    left, right = _solo(1, 0), _solo(2, 1)
    return measure_cross_feed(
        left,
        right,
        linear=(apply_linear(left, filters), apply_linear(right, filters)),
        sample_rate=RATE,
        cap=cap,
        **options,
    )


def _band(direction, low_hz: float, high_hz: float) -> numpy.ndarray:
    f = direction.frequencies_hz
    return (f >= low_hz) & (f <= high_hz)


# The linear paths.


def test_a_planted_cross_path_ratio_is_read_in_both_directions():
    """Each cross path is a fixed fraction of its input's direct path, so the
    opposite/direct ratio is that fraction at every frequency, whatever the
    direct path's shape and the speakers' alignment."""
    direct = numpy.zeros(64)
    direct[[0, 37]] = (1.0, 0.5)
    other = numpy.zeros(64)
    other[[0, 11, 50]] = (0.8, -0.3, 0.2)
    left_ratio, right_ratio = 10 ** (-40 / 20), 10 ** (-27 / 20)
    filters = LinearFilters(
        left_to_left=direct,
        right_to_right=other,
        left_to_right=left_ratio * direct,
        right_to_left=right_ratio * other,
        lookahead=0,
        sample_rate=RATE,
        alignment=(3, 0),
    )
    result = _measure(filters, cross_feed_cap("strict"))
    assert result.left.input == "left"
    assert (result.left.direct_speaker, result.left.opposite_speaker) == ("left", "right")
    assert (result.right.direct_speaker, result.right.opposite_speaker) == ("right", "left")
    for direction, planted_db, taps in ((result.left, -40, direct), (result.right, -27, other)):
        f = direction.frequencies_hz
        assert f[0] == 0 and f[-1] == RATE / 2
        numpy.testing.assert_allclose(direction.ratio_db[1:-1], planted_db, atol=1e-9)
        # The direct response itself is the filter's, read through the input.
        inside = (f > 20) & (f < RATE / 2 - 20)
        numpy.testing.assert_allclose(
            numpy.abs(direction.direct[inside]), _gain_at(taps, f[inside]), rtol=1e-9
        )
    # -40 dB is within the strict cap from 80 to 257 Hz, but a cross path
    # that follows its direct path above the upper limit (514 Hz) is not.
    left_excess = result.left.excess
    assert numpy.all(left_excess[_band(result.left, 85, 250)] < 0)
    assert numpy.all(left_excess[_band(result.left, 520, 3990)] > 0)
    assert numpy.all(numpy.isneginf(left_excess[_band(result.left, 1, 79)]))
    assert result.left.leakage_above_cutoff == pytest.approx(left_ratio * 1.5, rel=1e-9)
    assert not result.within
    assert result.upper_limit_hz == pytest.approx(cross_feed_cap("strict").limits.upper_limit_hz)


def test_a_vanishing_direct_response_holds_the_cross_path_to_the_tolerance():
    """The right input's direct path is all zeros: its ratio is infinite
    wherever its cross path carries anything, and the bound falls to the
    leakage floor outside the exempt bass."""
    through = numpy.array([1.0])
    nothing = numpy.zeros(1)
    quiet = LinearFilters(through, nothing, nothing, 0.5 * CROSS_FEED_TOLERANCE * through, 0, RATE)
    result = _measure(quiet, cross_feed_cap("strict"))
    right = result.right
    assert numpy.all(numpy.abs(right.direct) == 0)
    assert numpy.all(numpy.isposinf(right.ratio_db[1:]))
    capped = _band(right, 81, 4000)
    numpy.testing.assert_allclose(right.excess[capped], -0.5 * CROSS_FEED_TOLERANCE, rtol=1e-6)
    assert numpy.all(numpy.isneginf(right.excess[_band(right, 0, 79)]))
    assert result.within

    loud = LinearFilters(through, nothing, nothing, 3 * CROSS_FEED_TOLERANCE * through, 0, RATE)
    result = _measure(loud, cross_feed_cap("strict"))
    numpy.testing.assert_allclose(result.right.excess[capped], 2 * CROSS_FEED_TOLERANCE, rtol=1e-6)
    assert not result.within
    # The left input sends nothing across: ratio 0, -inf dB.
    assert numpy.all(numpy.isneginf(result.left.ratio_db))


def test_leakage_above_the_cutoff_is_judged_against_the_supplied_tolerance():
    """A bass cross path within the strict cap, plus a planted 1e-5 of a
    1.2-1.8 kHz band: within a -80 dB tolerance, outside a -120 dB one."""
    through = numpy.array([1.0])
    leak = 1e-5
    bass = 0.01 * _lowpass(120, 255)
    cross = bass + leak * _bandpass(1200, 1800)
    filters = LinearFilters(through, through, cross, numpy.zeros(1), 0, RATE)
    cap = cross_feed_cap("strict")
    loose = _measure(filters, cap, tolerance=1e-4)
    tight = _measure(filters, cap, tolerance=1e-6)
    left = loose.left
    f = left.frequencies_hz
    above = f >= cap.limits.upper_limit_hz
    expected = _gain_at(cross, f[above])
    numpy.testing.assert_allclose(numpy.abs(left.opposite[above]), expected, rtol=1e-6, atol=1e-15)
    assert left.leakage_above_cutoff == pytest.approx(expected.max(), rel=1e-9)
    assert 0.9 * leak < left.leakage_above_cutoff < 1.1 * leak
    assert loose.within
    assert loose.tolerance == 1e-4
    assert not tight.within
    assert tight.left.excess[above].max() == pytest.approx(expected.max() - 1e-6, rel=1e-9)
    # Below the cutoff the bass is read as planted.
    bass_band = _band(left, 1, 250)
    numpy.testing.assert_allclose(
        numpy.abs(left.opposite[bass_band]), _gain_at(cross, f[bass_band]), rtol=1e-9, atol=1e-15
    )


def test_the_measurement_needs_solo_inputs_and_matching_outputs():
    left, right = _solo(1, 0), _solo(2, 1)
    filters = LinearFilters([1.0], [1.0], [0.0], [0.0], 0, RATE)
    linear = (apply_linear(left, filters), apply_linear(right, filters))
    cap = cross_feed_cap("strict")

    def measure(left=left, right=right, linear=linear, **options):
        settings = {"sample_rate": RATE, "cap": cap, **options}
        return measure_cross_feed(left, right, linear=linear, **settings)

    both = left + right
    with pytest.raises(ValueError, match="left-only"):
        measure(left=both)
    with pytest.raises(ValueError, match="right-only"):
        measure(right=left)
    with pytest.raises(ValueError, match="two channels"):
        measure(left=left[0])
    with pytest.raises(ValueError, match="frames"):
        measure(linear=(linear[0][:, :-1], linear[1]))
    with pytest.raises(ValueError, match="finite"):
        bad = linear[0].copy()
        bad[0, 5] = numpy.nan
        measure(linear=(bad, linear[1]))
    with pytest.raises(ValueError, match="rung out"):
        sounding = left.copy()
        sounding[0, -1] = 0.1
        measure(left=sounding, linear=(apply_linear(sounding, filters), linear[1]))
    with pytest.raises(ValueError, match="rung out"):
        long = LinearFilters([1.0], [1.0], numpy.r_[numpy.zeros(SILENT_END), 0.1], [0.0], 0, RATE)
        measure(linear=(apply_linear(left, long), linear[1]))
    with pytest.raises(ValueError, match="sample rate"):
        measure(sample_rate=0)
    with pytest.raises(ValueError, match="tolerance"):
        measure(tolerance=0)
    with pytest.raises(ValueError, match="final"):
        measure(final=(linear[0],))
    silent = numpy.zeros_like(left)
    with pytest.raises(ValueError, match="silent"):
        measure(left=silent)


# The final outputs: nonlinear products kept apart from linear leakage.


def test_products_of_cross_fed_bass_are_reported_apart_from_linear_leakage():
    """The left input sends bass below 40 Hz (exempt) and, uncapped, a
    1.2-1.8 kHz band to the right speaker. That speaker's polynomial stage
    turns the cross-fed bass into products up to three times its frequency,
    above the bass edge where the strict cap applies. The products are
    reported as products; the linear cross path is read from the linear
    outputs alone, and its uncapped response above the cutoff is kept."""
    through = numpy.array([1.0])
    bass = 0.5 * _lowpass(40, 1023)
    band = 0.03 * _bandpass(1200, 1800)
    cross = bass.copy()
    middle = (cross.size - band.size) // 2
    cross[middle : middle + band.size] += band
    filters = LinearFilters(through, through, cross, numpy.zeros(1), 0, RATE, alignment=(2, 0))
    corrector = initialize_corrector(filters, residual=build_residual("polynomial", order=3))
    with torch.no_grad():
        corrector.residual.coefficients.copy_(torch.tensor([0.5, 2.0]))

    left = _solo(5, 0, bass_rms=0.2, rms=0.01)
    right = _solo(6, 1, bass_rms=0.2, rms=0.01)
    linear = (apply_linear(left, filters), apply_linear(right, filters))
    final = (apply_corrector(left, corrector), apply_corrector(right, corrector))
    cap = cross_feed_cap("strict")
    result = measure_cross_feed(left, right, linear=linear, final=final, sample_rate=RATE, cap=cap)
    linear_only = measure_cross_feed(left, right, linear=linear, sample_rate=RATE, cap=cap)
    measured = result.left
    f = measured.frequencies_hz

    # The linear cross path is the same with or without the final outputs.
    numpy.testing.assert_array_equal(measured.opposite, linear_only.left.opposite)
    assert linear_only.left.products_ratio_db is None
    assert linear_only.left.final_opposite is None

    # Between the bass edge and 120 Hz the linear cross path is under -120 dB,
    # within the cap, while the products stand above the strict -33 dB.
    products_band = _band(measured, 85, 110)
    assert numpy.all(measured.ratio_db[products_band] < -120)
    assert numpy.all(measured.excess[_band(measured, 85, 514)] < 0)
    delivered = numpy.abs(measured.direct) ** 2 * measured.input_power
    band_db = 10 * numpy.log10(
        measured.products[products_band].sum() / delivered[products_band].sum()
    )
    assert band_db > -20 > cap.cap_db
    # Bin by bin the periodogram scatters, but most bins stand above the cap.
    assert numpy.mean(measured.products_ratio_db[products_band] > cap.cap_db) > 0.95

    # The uncapped band above the cutoff is kept for inspection, read as planted.
    upper = cap.limits.upper_limit_hz
    inside = _band(measured, 1300, 1700)
    numpy.testing.assert_allclose(
        numpy.abs(measured.opposite[inside]), _gain_at(cross, f[inside]), rtol=1e-9
    )
    assert measured.leakage_above_cutoff == pytest.approx(
        _gain_at(cross, f[f >= upper]).max(), rel=1e-9
    )
    assert numpy.all(measured.excess[inside] > 0)
    assert not result.within

    # The products are the final outputs less the linear ones: the right
    # speaker's correction of its cross-fed drive, by frequency.
    power = numpy.abs(numpy.fft.rfft(final[0][1] - linear[0][1])) ** 2 / (RATE * FRAMES)
    power[1:-1] *= 2
    numpy.testing.assert_allclose(measured.products, power, rtol=1e-9, atol=1e-12 * power.max())

    # The right input sends nothing across, so its left output has no products.
    assert numpy.all(result.right.products == 0)
    assert numpy.all(numpy.isneginf(result.right.products_ratio_db))
    # The final responses are read too, through the input like the linear ones.
    assert numpy.all(numpy.isfinite(result.left.final_direct[1:]))
    assert numpy.all(numpy.isfinite(result.left.final_opposite[1:]))


def test_a_none_cap_keeps_every_response_and_judges_nothing():
    """The uncapped run of the sensitivity check (D-26): nothing is exempted
    from the report, no bound is applied, and the upper limit is still given
    so the response above it can be read."""
    through = numpy.array([1.0])
    band = 0.03 * _bandpass(1200, 1800)
    filters = LinearFilters(through, through, band, band, 0, RATE)
    result = _measure(filters, cross_feed_cap("none"))
    assert result.within
    assert numpy.all(numpy.isneginf(result.left.excess))
    f = result.left.frequencies_hz
    above = f >= result.upper_limit_hz
    assert result.left.leakage_above_cutoff == pytest.approx(
        _gain_at(band, f[above]).max(), rel=1e-9
    )
    assert result.upper_limit_hz == pytest.approx(514, abs=1)


def test_the_measurement_is_exported_from_the_package():
    import speaker_correction

    assert speaker_correction.measure_cross_feed is measure_cross_feed
