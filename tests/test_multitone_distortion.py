"""Harmonics and intermodulation of a multitone, read from its exact drive and an
aligned mic signal (#264).

Every signal is generated: a drive of cosines, a speaker that is a memoryless
polynomial y = g (x + c2 x^2 + c3 x^3) delayed by whole frames, a room that is an
impulse response, and white noise standing in for the mic's. For two tones of peak
amplitude A1, A2 the polynomial gives, as peak amplitudes times g:
H2(f) c2 A^2 / 2, f1 +- f2 c2 A1 A2, H3(f) c3 A^3 / 4, 2 f1 +- f2 3/4 c3 A1^2 A2.
Nothing here plays or records."""

import json
import math
import subprocess
import sys

import numpy as np
import pytest

from speaker_correction.multitone_distortion import (
    AMBIGUOUS,
    BELOW_FLOOR,
    DRIVE_UNITS,
    LEVEL_UNITS,
    RELATIVE_UNITS,
    RESOLVED,
    measure_multitone_distortion,
    propagation_difference,
)

RATE = 48000
TWO = (1000.0, 1370.0)
"""Two tones none of whose products up to the fifth harmonic fall together."""
WINDOW = (4800, 4800 + 48000)
"""One second, starting 0.1 s in."""
DELAY = 10
"""The speaker-to-mic delay, in frames."""


def drive(frequencies, level_dbfs, *, seconds=1.5, phases=None):
    """Equal cosines at a total RMS of `level_dbfs`."""
    n = np.arange(round(seconds * RATE))
    amplitude = math.sqrt(2) * 10 ** (level_dbfs / 20) / math.sqrt(len(frequencies))
    if phases is None:
        phases = [0.1 + 0.7 * k for k in range(len(frequencies))]
    return sum(
        amplitude * np.cos(2 * np.pi * f * n / RATE + p)
        for f, p in zip(frequencies, phases, strict=True)
    )


def speaker(x, *, c2=0.0, c3=0.0, gain=0.5, delay=DELAY, noise_dbfs=-120.0, seed=0):
    y = gain * (x + c2 * x**2 + c3 * x**3)
    y = np.concatenate([np.zeros(delay), y[: len(y) - delay]])
    if noise_dbfs is not None:
        y = y + 10 ** (noise_dbfs / 20) * np.random.default_rng(seed).standard_normal(len(y))
    return y


def rms_db(peak):
    return 20 * math.log10(peak / math.sqrt(2))


def test_known_harmonics_and_intermodulation_are_recovered_with_their_levels_and_timing():
    x = drive(TWO, -20.0)
    a = 0.1  # each tone's peak amplitude: two tones at -20 dBFS total
    c2, c3, g = 0.01, 0.01, 0.5
    found = measure_multitone_distortion(x, speaker(x, c2=c2, c3=c3, gain=g), RATE, TWO, WINDOW)

    assert found.usable
    expected = {
        2000.0: g * c2 * a**2 / 2,  # H2(1000)
        2740.0: g * c2 * a**2 / 2,  # H2(1370)
        2370.0: g * c2 * a * a,  # 1000 + 1370
        370.0: g * c2 * a * a,  # 1370 - 1000
        3000.0: g * c3 * a**3 / 4,  # H3(1000)
        4110.0: g * c3 * a**3 / 4,  # H3(1370)
        630.0: g * 0.75 * c3 * a**3,  # 2 x 1000 - 1370
        1740.0: g * 0.75 * c3 * a**3,  # 2 x 1370 - 1000
        3370.0: g * 0.75 * c3 * a**3,  # 2 x 1000 + 1370
        3740.0: g * 0.75 * c3 * a**3,  # 2 x 1370 + 1000
    }
    for frequency, peak in expected.items():
        product = found.product_at(frequency)
        assert product.status == RESOLVED, (frequency, product)
        assert product.level_dbfs == pytest.approx(rms_db(peak), abs=0.1)
        assert product.relative_db == pytest.approx(product.level_dbfs - found.driven_dbfs)
        # Made at the speaker, so it arrives DELAY frames after its sources' phases.
        assert product.phase_delay_s * RATE == pytest.approx(DELAY, abs=0.1)
    assert found.product_at(2000.0).sources == ("H2(1000 Hz)",)
    assert found.product_at(630.0).kinds == ("intermodulation",)
    assert found.product_at(630.0).order == 3
    # Nothing else stands out: the fourth and fifth harmonics are not made.
    assert {p.frequency_hz for p in found.products_with(RESOLVED)} == set(expected)
    assert found.drive_dbfs == pytest.approx(-20.0, abs=0.01)
    for line in found.driven:
        assert line.phase_delay_s * RATE == pytest.approx(DELAY, abs=1e-3)


def test_each_order_changes_with_drive_level_as_its_order_says():
    def relative(level):
        x = drive(TWO, level)
        found = measure_multitone_distortion(
            x, speaker(x, c2=0.01, c3=0.05, noise_dbfs=-135.0), RATE, TWO, WINDOW
        )
        return found

    loud, quiet = relative(-20.0), relative(-30.0)
    assert loud.drive_dbfs - quiet.drive_dbfs == pytest.approx(10.0, abs=0.01)
    for frequency in (2000.0, 2370.0, 370.0):  # second order: 10 dB relative per 10 dB
        a, b = loud.product_at(frequency), quiet.product_at(frequency)
        assert a.status == b.status == RESOLVED
        assert a.relative_db - b.relative_db == pytest.approx(10.0, abs=0.2)
    for frequency in (630.0, 1740.0, 3000.0):  # third order: 20 dB relative per 10 dB
        a, b = loud.product_at(frequency), quiet.product_at(frequency)
        assert a.status == b.status == RESOLVED
        assert a.relative_db - b.relative_db == pytest.approx(20.0, abs=0.5)


def test_a_linear_room_changes_the_driven_lines_and_resolves_no_product():
    tones = (100.0, 315.0, 1000.0, 3150.0, 8000.0)
    x = drive(tones, -20.0)
    room = np.zeros(2000)
    room[50], room[400], room[1300] = 1.0, -0.4, 0.2
    mic = np.convolve(x, room)[: len(x)]
    mic += 1e-6 * np.random.default_rng(1).standard_normal(len(mic))
    found = measure_multitone_distortion(x, mic, RATE, tones, WINDOW)

    assert found.usable
    assert found.products_with(RESOLVED) == ()
    assert len(found.products_with(BELOW_FLOOR)) > 30
    gains = [line.gain_db for line in found.driven]
    for line, frequency in zip(found.driven, tones, strict=True):
        response = sum(
            room[k] * np.exp(-2j * np.pi * frequency * k / RATE) for k in (50, 400, 1300)
        )
        assert line.gain_db == pytest.approx(20 * math.log10(abs(response)), abs=0.01)
        assert line.clear_of_floor
    assert max(gains) - min(gains) > 3.0


def test_overlapping_products_are_kept_and_named_ambiguous():
    tones = (1000.0, 2000.0, 3000.0)
    x = drive(tones, -20.0)
    found = measure_multitone_distortion(x, speaker(x, c2=0.01), RATE, tones, WINDOW)

    on_driven = found.product_at(2000.0)
    assert on_driven.status == AMBIGUOUS
    assert "H2(1000 Hz)" in on_driven.sources
    assert on_driven.reason == "it falls on driven tone 2000 Hz"
    assert on_driven.level_dbfs is None
    # H5(1000), 2000 + 3000, 2 x 1000 + 3000, ... all land on 5000 Hz: readable, not attributable.
    shared = found.product_at(5000.0)
    assert shared.status == AMBIGUOUS
    assert len(shared.sources) > 1 and "sources make it" in shared.reason
    assert shared.level_dbfs is not None
    assert shared.phase_rad is None

    near = (1000.0, 1503.0)
    x = drive(near, -20.0)
    found = measure_multitone_distortion(x, speaker(x, c2=0.01), RATE, near, WINDOW)
    # H2(1503) = 3006 is 3 Hz from H3(1000) = 3000, inside the 6.4 Hz resolution.
    for frequency in (3000.0, 3006.0):
        product = found.product_at(frequency)
        assert product.status == AMBIGUOUS
        assert "of the product at" in product.reason
        assert product.level_dbfs is None


def test_tones_the_window_cannot_read_apart_make_the_window_unusable():
    tones = (1000.0, 1004.0)
    x = drive(tones, -20.0)
    found = measure_multitone_distortion(x, speaker(x), RATE, tones, WINDOW)
    assert not found.usable
    assert "cannot be read apart" in found.problems[0]
    assert found.products == ()


def test_leakage_from_driven_tones_does_not_pass_for_distortion():
    # Off-bin tones (not whole cycles in the window), no noise, a linear speaker.
    tones = (997.3, 1411.7)
    x = drive(tones, -6.0)
    mic = speaker(x, noise_dbfs=None)
    found = measure_multitone_distortion(x, mic, RATE, tones, WINDOW)
    assert found.products_with(RESOLVED) == ()
    # Under a plain rectangular window the same products would read leakage of the
    # tones far above any distortion this measures; under the Kaiser window they
    # read 150 dB and more below the driven signal.
    first, last = WINDOW
    segment = mic[first:last]
    rectangular = np.abs(np.fft.rfft(segment)) / len(segment) * 2 / math.sqrt(2)
    bins = np.fft.rfftfreq(len(segment), 1 / RATE)
    for frequency in (414.4, 1826.1, 2409.0):
        product = found.product_at(frequency)
        plain = 20 * math.log10(rectangular[np.argmin(np.abs(bins - frequency))])
        assert plain - found.driven_dbfs > -80
        assert product.relative_db < -150

    # Tones 1.2 resolutions apart: 2 f1 - f2 sits as close to f1 as f2 does, where
    # f1's own leakage reads above the floor. It is named, not resolved.
    resolution = found.resolution_hz
    close = (1000.0, 1000.0 + 1.2 * resolution)
    x = drive(close, -6.0)
    found = measure_multitone_distortion(x, speaker(x, noise_dbfs=None), RATE, close, WINDOW)
    product = found.product_at(2 * close[0] - close[1])
    assert product.status == AMBIGUOUS
    assert "leakage from the driven tones" in product.reason
    assert product.leakage_dbfs > found.bands[product_band(found, product)].floor_dbfs
    assert found.products_with(RESOLVED) == ()

    # With a real product there, well above the leakage, it is resolved.
    x = drive(close, -6.0)
    found = measure_multitone_distortion(
        x, speaker(x, c3=0.01, noise_dbfs=None), RATE, close, WINDOW
    )
    product = found.product_at(2 * close[0] - close[1])
    assert product.status == RESOLVED
    assert product.level_dbfs > product.leakage_dbfs + 10


def product_band(found, product):
    return [(b.low_hz, b.high_hz) for b in found.bands].index(product.band_hz)


def test_an_incomplete_window_is_not_analysed():
    x = drive(TWO, -20.0)
    mic = speaker(x, c2=0.01)
    short = mic[: WINDOW[1] - 100]
    found = measure_multitone_distortion(x, short, RATE, TWO, WINDOW)
    assert not found.usable
    assert found.missing_frames == 100
    assert "mic signal lacks 100 of the window's 48000 frames" in found.problems[0]
    assert "incomplete" in found.problems[0]
    assert found.products == () and found.driven == ()
    assert found.result()["usable"] is False
    assert "products" not in found.result()

    gap = mic.copy()
    gap[WINDOW[0] + 10 : WINDOW[0] + 15] = np.nan
    found = measure_multitone_distortion(x, gap, RATE, TWO, WINDOW)
    assert not found.usable and found.missing_frames == 5

    found = measure_multitone_distortion(x[: WINDOW[1] - 1], mic, RATE, TWO, WINDOW)
    assert not found.usable and "the drive lacks 1 of" in found.problems[0]

    found = measure_multitone_distortion(x, mic, RATE, TWO, (100, 120))
    assert not found.usable and "20 frames" in found.problems[0]

    loud = mic.copy()
    loud[WINDOW[0] + 7] = 1.0
    found = measure_multitone_distortion(x, loud, RATE, TWO, WINDOW)
    assert not found.usable and found.clipped_frames == 1
    # The same window, wholly present, is read.
    assert measure_multitone_distortion(x, mic, RATE, TWO, WINDOW).usable


def test_propagation_of_resolved_products_compares_across_positions():
    x = drive(TWO, -20.0)
    near = measure_multitone_distortion(
        x, speaker(x, c2=0.01, c3=0.01, delay=5, gain=0.5), RATE, TWO, WINDOW
    )
    far = measure_multitone_distortion(
        x, speaker(x, c2=0.01, c3=0.01, delay=9, gain=0.25, seed=1), RATE, TWO, WINDOW
    )
    # 4 frames later at `far`: within half the period of every resolved product
    # (4110 Hz: 11.7 frames), so the phase gives the shift itself, not modulo a period.
    moved = propagation_difference(near, far)
    assert {p.frequency_hz for p in moved} == {p.frequency_hz for p in near.products_with(RESOLVED)}
    assert len(moved) >= 8
    for p in moved:
        assert p.delay_difference_s * RATE == pytest.approx(4.0, abs=0.1)
        assert p.level_difference_db == pytest.approx(20 * math.log10(0.5), abs=0.2)
    with pytest.raises(ValueError):
        propagation_difference(near, measure_multitone_distortion(x, x, RATE, (1000.0,), WINDOW))


def test_the_result_names_its_units_and_bandwidth():
    x = drive(TWO, -20.0)
    found = measure_multitone_distortion(x, speaker(x, c2=0.01), RATE, TWO, WINDOW)
    result = json.loads(json.dumps(found.result(), allow_nan=False))
    assert result["units"]["level"] == LEVEL_UNITS
    assert result["units"]["drive"] == DRIVE_UNITS
    assert result["units"]["relative"] == RELATIVE_UNITS
    # Kaiser beta 20 over one second at 48 kHz: first null 6.44 Hz, noise bandwidth 2.56 Hz.
    assert result["analysis"]["resolution_hz"] == pytest.approx(6.444, abs=1e-3)
    assert result["analysis"]["noise_bandwidth_hz"] == pytest.approx(2.564, abs=1e-3)
    h2 = next(p for p in result["products"] if p["frequency_hz"] == 2000.0)
    assert h2["status"] == RESOLVED and "phase_delay_s" in h2
    assert len(result["driven"]) == 2 and len(result["bands"]) == 10


def test_bad_settings_are_refused():
    x = drive(TWO, -20.0)
    with pytest.raises(ValueError):
        measure_multitone_distortion(x, x, RATE, (), WINDOW)
    with pytest.raises(ValueError):
        measure_multitone_distortion(x, x, RATE, (1000.0, 1000.0), WINDOW)
    with pytest.raises(ValueError):
        measure_multitone_distortion(x, x, RATE, (30000.0,), WINDOW)
    with pytest.raises(ValueError):
        measure_multitone_distortion(x, x, RATE, TWO, (100, 50))
    with pytest.raises(ValueError):
        measure_multitone_distortion(x, x, RATE, TWO, WINDOW, max_harmonic=1)
    with pytest.raises(ValueError):
        measure_multitone_distortion(np.stack([x, x], axis=1), x, RATE, TWO, WINDOW)


def test_the_analysis_loads_no_audio_device():
    probe = (
        "import sys, speaker_correction; "
        "print(callable(speaker_correction.measure_multitone_distortion), "
        "'speaker_correction.audio_device' in sys.modules, 'sounddevice' in sys.modules)"
    )
    loaded = subprocess.run(
        [sys.executable, "-c", probe], check=True, capture_output=True, text=True
    ).stdout.split()
    assert loaded == ["True", "False", "False"]
