"""The UMIK-1's minimum-phase estimate and its inverse, from its 90° calibration
curve (P-16, A-05).

Every take and calibration file here is generated. The main fixture is a file
whose curve is a known minimum-phase high-pass response, a second-order
Butterworth 3 dB down at 10 Hz (the file's lowest point), sampled at 614
log-spaced points from 10 Hz to 20016.8 Hz as miniDSP does. Its phase is known,
so the estimate's phase can be checked against it.

Stated tolerance: over the supported interior band (100 Hz to 10 kHz) the
estimated phase is within 2.5° of the high-pass's (8.1° at 100 Hz), and within
0.25° from 1 kHz up; the estimated level is within 0.01 dB. What remains there
comes from the level below 10 Hz, which the file does not give: the default
continuation follows the fitted high-pass down only as far as 20 dB below the
file's lowest point, and the phase of the roll-off beyond is missing.
"""

import numpy as np
import pytest

from speaker_correction import estimate_umik_phase
from speaker_correction.takes import MicInput, write_take
from speaker_correction.umik_calibration import read_umik_90_calibration
from speaker_correction.umik_phase import UMIK_SAMPLE_RATE, UmikPhaseEstimate

SERIAL = "7012345"
LOW_HZ, HIGH_HZ = 10.0, 20016.8
FILE_HZ = np.geomspace(LOW_HZ, HIGH_HZ, 614)
CORNER_HZ = 10.0

SUPPORTED_HZ = (100.0, 10000.0)
PHASE_TOLERANCE_DEG = 2.5
UPPER_PHASE_TOLERANCE_DEG = 0.25
LEVEL_TOLERANCE_DB = 0.01


def high_pass(frequencies_hz):
    """A second-order Butterworth high-pass, 3 dB down at CORNER_HZ: minimum
    phase, leading by 90° at the corner and by less above it."""
    s = 1j * np.asarray(frequencies_hz, dtype=float) / CORNER_HZ
    return s**2 / (s**2 + np.sqrt(2) * s + 1)


def high_pass_curve():
    return list(zip(FILE_HZ, 20 * np.log10(np.abs(high_pass(FILE_HZ))), strict=True))


@pytest.fixture
def rig_root(tmp_path):
    """A stand-in repository with its own manifest and measured values."""
    (tmp_path / "rig" / "umik-1").mkdir(parents=True)
    (tmp_path / "rig" / "takes.toml").write_text("# test manifest\n", encoding="utf-8")
    (tmp_path / "rig" / "measured.toml").write_text("# test values\n", encoding="utf-8")
    record_take(tmp_path)
    return tmp_path


def record_take(root, take_id="t0001"):
    rng = np.random.default_rng(0)
    write_take(
        take_id,
        position="T0",
        level="listening",
        day="2026-12-05",
        stimulus="sweep-20s-48k",
        portion="training",
        capture={"session": "s1", "umik_angle_deg": 90},
        inputs=[
            MicInput(
                role="measurement",
                mic=f"UMIK-1 serial {SERIAL}",
                samples=rng.integers(-(2**23), 2**23, size=(480, 1), dtype=np.int32),
                sample_rate=48000,
            )
        ],
        manifest=root / "rig" / "takes.toml",
        data_folder=root / "data",
    )


def calibration(root, curve=None, sens="-1.378", name=f"{SERIAL}_90deg.txt"):
    """Writes a calibration file with `curve` and reads it for the take."""
    curve = high_pass_curve() if curve is None else curve
    sens_part = f"Sens Factor ={sens}dB, " if sens is not None else ""
    lines = [f'"{sens_part}AGain =18dB, SERNO: {SERIAL}"']
    lines += [f"{f:.4f}\t{db:.6f}" for f, db in curve]
    path = root / "rig" / "umik-1" / name
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return read_umik_90_calibration(
        "t0001",
        path=path,
        manifest=root / "rig" / "takes.toml",
        measured=root / "rig" / "measured.toml",
    )


def band(estimate, low, high):
    f = estimate.frequencies_hz
    return (f >= low) & (f <= high)


def phase_error_deg(a, b):
    return np.degrees(np.abs(np.angle(a / b)))


def test_the_estimate_is_for_48_khz_and_names_its_calibration(rig_root):
    cal = calibration(rig_root)
    estimate = estimate_umik_phase(cal)

    assert isinstance(estimate, UmikPhaseEstimate)
    assert estimate.sample_rate == UMIK_SAMPLE_RATE == 48000
    assert estimate.calibration is cal
    assert estimate.frequencies_hz[0] == 0.0
    assert estimate.frequencies_hz[-1] == pytest.approx(24000.0)
    assert estimate.response.shape == estimate.inverse.shape == estimate.frequencies_hz.shape
    assert estimate.impulse_response.shape == (estimate.fft_size,)
    assert estimate.inverse_impulse_response.shape == (estimate.fft_size,)
    with pytest.raises(ValueError):
        estimate.response[0] = 0


def test_the_measured_range_and_the_assumptions_beyond_it_are_reported(rig_root):
    estimate = estimate_umik_phase(calibration(rig_root))

    assert estimate.measured_hz == pytest.approx((LOW_HZ, HIGH_HZ))
    assert estimate.supported_hz == pytest.approx(SUPPORTED_HZ, rel=1e-3)
    below, above = estimate.assumptions
    assert "below 10.0 Hz" in below and "order-2 high-pass" in below and "20 dB" in below
    assert "above 20016.8 Hz" in above and "24000.0 Hz" in above
    assert "dB per octave" in above
    # The bottom octave is fitted with the high-pass it was sampled from; its
    # top octave is flat.
    assert estimate.continuation == "high-pass"
    assert estimate.high_pass_order == 2
    assert estimate.high_pass_corner_hz == pytest.approx(CORNER_HZ, rel=1e-3)
    assert estimate.low_slope_db_per_octave is None
    assert estimate.high_slope_db_per_octave == pytest.approx(0.0, abs=1e-3)


def test_the_slope_of_the_outermost_octaves_is_an_option(rig_root):
    cal = calibration(rig_root)
    estimate = estimate_umik_phase(cal, continuation="slope")
    level_db = 20 * np.log10(np.abs(estimate.response))
    f = estimate.frequencies_hz

    # The bottom octave of the high-pass falls by about 2.7 dB toward 10 Hz.
    assert estimate.low_slope_db_per_octave == pytest.approx(2.66, abs=0.01)
    assert estimate.high_pass_order is None and estimate.high_pass_corner_hz is None
    at_5 = np.argmin(np.abs(f - 5.0))
    expected = cal.response_db[0] + 2.66 * np.log2(f[at_5] / LOW_HZ)
    assert level_db[at_5] == pytest.approx(expected, abs=0.02)
    assert "dB per octave" in estimate.assumptions[0]


def test_a_known_minimum_phase_high_pass_is_recovered_over_the_supported_band(rig_root):
    estimate = estimate_umik_phase(calibration(rig_root))
    f = estimate.frequencies_hz
    true = high_pass(f)

    supported = band(estimate, *SUPPORTED_HZ)
    upper = band(estimate, 1000.0, SUPPORTED_HZ[1])
    assert phase_error_deg(estimate.response[supported], true[supported]).max() < (
        PHASE_TOLERANCE_DEG
    )
    assert phase_error_deg(estimate.response[upper], true[upper]).max() < (
        UPPER_PHASE_TOLERANCE_DEG
    )
    level_error = 20 * np.log10(np.abs(estimate.response[supported] / true[supported]))
    assert np.abs(level_error).max() < LEVEL_TOLERANCE_DB

    # Undoing the high-pass with the inverse leaves 1 within the same tolerance.
    undone = estimate.inverse[supported] * true[supported]
    assert np.abs(20 * np.log10(np.abs(undone))).max() < LEVEL_TOLERANCE_DB
    assert np.degrees(np.abs(np.angle(undone))).max() < PHASE_TOLERANCE_DEG


def test_the_inverse_has_the_opposite_phase_sign(rig_root):
    estimate = estimate_umik_phase(calibration(rig_root))
    lows = band(estimate, 20.0, 1000.0)

    # A high-pass leads; the estimate leads and its inverse lags.
    assert (estimate.phase_deg[lows] > 0).all()
    assert (np.degrees(np.angle(estimate.inverse[lows])) < 0).all()
    np.testing.assert_allclose(estimate.inverse_phase_deg, -estimate.phase_deg, atol=1e-9)
    # At 100 Hz the high-pass leads by 8.1°; the estimate is within tolerance.
    at_100 = np.argmin(np.abs(estimate.frequencies_hz - 100.0))
    assert estimate.phase_deg[at_100] == pytest.approx(
        np.degrees(np.angle(high_pass(estimate.frequencies_hz[at_100]))), abs=PHASE_TOLERANCE_DEG
    )


def test_the_inverse_undoes_the_estimated_response(rig_root):
    estimate = estimate_umik_phase(calibration(rig_root))

    np.testing.assert_allclose(estimate.inverse * estimate.response, 1.0, atol=1e-12)

    rng = np.random.default_rng(1)
    clean = rng.standard_normal(48000)
    recorded = np.convolve(clean, estimate.impulse_response)[: clean.size]
    restored = estimate.apply_inverse(recorded)
    assert restored.shape == clean.shape
    # The filters are one period of fft_size taps, so the slow bass tails that
    # wrap round are left: under -60 dB of the signal.
    assert np.sqrt(np.mean((restored - clean) ** 2)) < 1e-3


def test_the_sensitivity_stays_outside_the_estimate(rig_root):
    one = estimate_umik_phase(calibration(rig_root, sens="-1.378"))
    other = estimate_umik_phase(calibration(rig_root, sens="+6.000"))
    none = estimate_umik_phase(calibration(rig_root, sens=None))

    np.testing.assert_array_equal(one.response, other.response)
    np.testing.assert_array_equal(one.response, none.response)
    assert one.calibration.sensitivity_db == pytest.approx(-1.378)


def test_no_fixed_delay_is_put_into_the_estimate(rig_root):
    flat = estimate_umik_phase(calibration(rig_root, curve=[(LOW_HZ, 0.0), (HIGH_HZ, 0.0)]))
    impulse = np.zeros(flat.fft_size)
    impulse[0] = 1.0
    np.testing.assert_allclose(flat.impulse_response, impulse, atol=1e-12)
    np.testing.assert_allclose(flat.inverse_impulse_response, impulse, atol=1e-12)
    np.testing.assert_allclose(flat.phase_deg, 0.0, atol=1e-9)

    # A minimum-phase response starts at once: its peak is the first sample,
    # and next to nothing lies in the second half of the period (which would
    # be a response before sample 0): only the slow bass tail wrapping round.
    estimate = estimate_umik_phase(calibration(rig_root))
    h = estimate.impulse_response
    assert np.argmax(np.abs(h)) == 0
    assert np.abs(h[h.size // 2 :]).max() < 1e-5 * np.abs(h).max()


def test_the_level_beyond_the_file_moves_at_most_the_stated_amount(rig_root):
    cal = calibration(rig_root)
    estimate = estimate_umik_phase(cal, max_extension_db=12.0)
    level_db = 20 * np.log10(np.abs(estimate.response))
    edge_db = cal.response_db[0]
    below = estimate.frequencies_hz < LOW_HZ

    assert level_db[below].min() == pytest.approx(edge_db - 12.0, abs=1e-6)
    # The inverse therefore boosts below the file by at most 12 dB more than at 10 Hz.
    assert 20 * np.log10(np.abs(estimate.inverse)).max() <= -edge_db + 12.0 + 1e-6


def test_holding_the_edge_levels_is_an_option(rig_root):
    cal = calibration(rig_root)
    estimate = estimate_umik_phase(cal, continuation="hold")
    level_db = 20 * np.log10(np.abs(estimate.response))
    f = estimate.frequencies_hz

    np.testing.assert_allclose(level_db[f < LOW_HZ], cal.response_db[0], atol=1e-6)
    np.testing.assert_allclose(level_db[f > HIGH_HZ], cal.response_db[-1], atol=1e-6)
    assert "held at" in estimate.assumptions[0]
    assert estimate.low_slope_db_per_octave == 0.0
    assert estimate.high_slope_db_per_octave == 0.0


def test_a_flat_bottom_octave_is_continued_flat(rig_root):
    flat_bottom = [(f, 0.0) for f in FILE_HZ]
    estimate = estimate_umik_phase(calibration(rig_root, curve=flat_bottom))
    level_db = 20 * np.log10(np.abs(estimate.response))

    assert np.abs(level_db[estimate.frequencies_hz < LOW_HZ]).max() < 0.01
    assert np.abs(estimate.phase_deg).max() < 0.01
    assert estimate.high_pass_order is None
    assert "held at" in estimate.assumptions[0]


def test_inside_the_file_the_level_is_the_curve(rig_root):
    cal = calibration(rig_root)
    estimate = estimate_umik_phase(cal)
    inside = band(estimate, LOW_HZ, HIGH_HZ)

    np.testing.assert_allclose(
        20 * np.log10(np.abs(estimate.response[inside])),
        -cal.correction_db(estimate.frequencies_hz[inside]),
        atol=1e-6,
    )


@pytest.mark.parametrize(
    "options, match",
    [
        ({"sample_rate": 32000}, "Nyquist"),
        ({"fft_size": 1001}, "power of two"),
        ({"fft_size": 1024}, "spacing"),
        ({"continuation": "mirror"}, "continuation"),
        ({"max_extension_db": -1.0}, "max_extension_db"),
        ({"max_extension_db": float("inf")}, "max_extension_db"),
    ],
)
def test_bad_options_are_refused(rig_root, options, match):
    with pytest.raises(ValueError, match=match):
        estimate_umik_phase(calibration(rig_root), **options)
