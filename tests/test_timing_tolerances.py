"""A phase allowance becomes a timing tolerance for each band (P-34, D-23).

The policy is set before measuring: band edges and the phase error each band
may carry. A timing error of t seconds shifts the phase at frequency f by
360 f t degrees, most at the band's upper edge, so a band's tolerance is the
allowance over 360 times its upper edge.
"""

import inspect
import math
import tomllib

import numpy
import pytest
import scipy.signal

from speaker_correction.timing_tolerances import (
    TimingBand,
    TimingTolerances,
    timing_tolerances,
)

RATE = 48000

POLICY_BANDS = {
    "bass": (20.0, 250.0),
    "mid": (250.0, 2000.0),
    "treble": (2000.0, 10000.0),
}


def _fractional_delay(signal: numpy.ndarray, delay_samples: float) -> numpy.ndarray:
    """`signal` delayed by a fraction of a sample, exactly, by a linear phase."""
    spectrum = numpy.fft.rfft(signal)
    bins = numpy.fft.rfftfreq(signal.size)
    return numpy.fft.irfft(spectrum * numpy.exp(-2j * numpy.pi * bins * delay_samples), signal.size)


def _pilot_marker_take(delay_samples: float) -> tuple[numpy.ndarray, numpy.ndarray]:
    """A pilot marker take: a short sweep played, and what a mic on another
    clock records of it, left `delay_samples` late after start alignment."""
    duration = 0.25
    t = numpy.arange(int(duration * RATE)) / RATE
    sweep = scipy.signal.chirp(t, 20, duration, 20000, method="logarithmic")
    sweep *= scipy.signal.windows.tukey(t.size, 0.1)
    played = numpy.concatenate([numpy.zeros(4096), sweep, numpy.zeros(4096)])
    return played, _fractional_delay(played, delay_samples)


def _phase_error_deg(played, recorded, frequency_hz) -> float:
    """The phase by which the recorded marker lags the played one at a frequency."""
    kernel = numpy.exp(-2j * numpy.pi * frequency_hz * numpy.arange(played.size) / RATE)
    cross = (played @ kernel) * numpy.conj(recorded @ kernel)
    return math.degrees(numpy.angle(cross))


def test_a_band_tolerance_is_the_allowance_at_its_upper_edge():
    tolerances = timing_tolerances({"treble": (2000.0, 10000.0)}, 7.5)
    (band,) = tolerances.bands
    assert band.name == "treble"
    assert band.tolerance_s == pytest.approx(7.5 / 360 / 10000)
    assert band.tolerance_samples == pytest.approx(0.1)
    assert tolerances.sample_rate == RATE


def test_the_policy_values_come_back_with_the_result():
    tolerances = timing_tolerances(POLICY_BANDS, {"bass": 30.0, "mid": 15.0, "treble": 7.5})
    assert [b.name for b in tolerances.bands] == ["bass", "mid", "treble"]
    for band in tolerances.bands:
        assert (band.low_hz, band.high_hz) == POLICY_BANDS[band.name]
    assert [b.phase_allowance_deg for b in tolerances.bands] == [30.0, 15.0, 7.5]
    bass = tolerances.band("bass")
    assert bass.tolerance_samples == pytest.approx(30 / 360 * RATE / 250)
    assert bass.tolerance_s == pytest.approx(bass.tolerance_samples / RATE)


def test_on_a_pilot_marker_take_7_5_degrees_at_10_khz_is_a_tenth_of_a_sample():
    tolerances = timing_tolerances(POLICY_BANDS, 7.5)
    treble = tolerances.band("treble")
    assert treble.tolerance_samples == pytest.approx(0.1)

    # A marker recorded exactly the treble band's tolerance late carries the
    # band's whole allowance at its upper edge, and less below it.
    played, recorded = _pilot_marker_take(treble.tolerance_samples)
    assert _phase_error_deg(played, recorded, 10000) == pytest.approx(7.5, abs=0.01)
    assert _phase_error_deg(played, recorded, 2000) == pytest.approx(1.5, abs=0.01)

    # The same allowance gives the lower bands a wider tolerance, and a marker
    # that late fills each lower band's allowance at its own upper edge.
    widths = [b.tolerance_samples for b in tolerances.bands]
    assert widths[0] > widths[1] > widths[2]
    for band in tolerances.bands:
        played, recorded = _pilot_marker_take(band.tolerance_samples)
        assert _phase_error_deg(played, recorded, band.high_hz) == pytest.approx(7.5, abs=0.01)


def test_a_marker_residual_is_checked_against_each_band():
    tolerances = timing_tolerances(POLICY_BANDS, 7.5)
    assert tolerances.within(0.05) == {"bass": True, "mid": True, "treble": True}
    assert tolerances.within(-0.15) == {"bass": True, "mid": True, "treble": False}
    assert tolerances.within(1.0) == {"bass": True, "mid": False, "treble": False}


def test_the_policy_is_independent_of_the_observed_take():
    # No argument takes a recording: the policy is fixed before measuring.
    assert list(inspect.signature(timing_tolerances).parameters) == [
        "bands",
        "phase_allowance_deg",
        "sample_rate",
    ]
    before = timing_tolerances(POLICY_BANDS, 7.5)
    for residual in (0.0, 0.3, 5.0):
        _pilot_marker_take(residual)
        before.within(residual)
        assert timing_tolerances(POLICY_BANDS, 7.5) == before
    # A residual's verdict is the policy's alone: a large one does not widen it.
    assert before.band("treble").tolerance_samples == pytest.approx(0.1)


def test_rows_for_the_measured_file_are_keyed_by_band():
    tolerances = timing_tolerances(POLICY_BANDS, {"bass": 30.0, "mid": 15.0, "treble": 7.5})
    rows = tolerances.rows()
    assert list(rows) == ["bass", "mid", "treble"]
    assert rows["treble"] == {
        "low_hz": 2000.0,
        "high_hz": 10000.0,
        "phase_allowance_deg": 7.5,
        "tolerance_samples": pytest.approx(0.1),
        "tolerance_s": pytest.approx(7.5 / 360 / 10000),
    }
    parsed = tomllib.loads(tolerances.toml())
    assert parsed["alignment"]["timing_bands"] == rows
    assert parsed["alignment"]["timing_bands_sample_rate"] == RATE


@pytest.mark.parametrize(
    "bands, allowance, message",
    [
        ({}, 7.5, "at least one band"),
        (None, 7.5, "at least one band"),
        ({"a": (0.0, 100.0)}, 7.5, "above 0 Hz"),
        ({"a": (-10.0, 100.0)}, 7.5, "above 0 Hz"),
        ({"a": (200.0, 100.0)}, 7.5, "below its upper"),
        ({"a": (100.0, 100.0)}, 7.5, "below its upper"),
        ({"a": (100.0, 30000.0)}, 7.5, "Nyquist"),
        ({"a": (100.0, math.inf)}, 7.5, "finite"),
        ({"a": (math.nan, 100.0)}, 7.5, "finite"),
        ({"a": (100.0,)}, 7.5, "two edges"),
        ({"a": None}, 7.5, "two edges"),
        ({"": (100.0, 200.0)}, 7.5, "name"),
        ({"a": (100.0, 200.0)}, 0.0, "above 0"),
        ({"a": (100.0, 200.0)}, -7.5, "above 0"),
        ({"a": (100.0, 200.0)}, None, "phase allowance"),
        ({"a": (100.0, 200.0)}, math.nan, "finite"),
        ({"a": (100.0, 200.0)}, 180.0, "below 180"),
        ({"a": (100.0, 200.0)}, {"b": 7.5}, "no phase allowance for band 'a'"),
        ({"a": (100.0, 200.0)}, {"a": 7.5, "b": 7.5}, "not a band: 'b'"),
        ({"a": (100.0, 200.0)}, True, "phase allowance"),
    ],
)
def test_missing_nonpositive_or_unsupported_policy_values_are_refused(bands, allowance, message):
    with pytest.raises(ValueError, match=message):
        timing_tolerances(bands, allowance)


@pytest.mark.parametrize("rate", [0, -48000, 44100.5, math.nan])
def test_an_unsupported_sample_rate_is_refused(rate):
    with pytest.raises(ValueError, match="sample rate"):
        timing_tolerances(POLICY_BANDS, 7.5, sample_rate=rate)


def test_a_residual_must_be_a_finite_number_of_samples():
    tolerances = timing_tolerances(POLICY_BANDS, 7.5)
    with pytest.raises(ValueError, match="finite"):
        tolerances.within(math.nan)


def test_the_result_is_read_only():
    tolerances = timing_tolerances(POLICY_BANDS, 7.5)
    assert isinstance(tolerances, TimingTolerances)
    assert isinstance(tolerances.bands, tuple)
    assert all(isinstance(b, TimingBand) for b in tolerances.bands)
    with pytest.raises(AttributeError):
        tolerances.bands[0].tolerance_samples = 1.0  # type: ignore[misc]
