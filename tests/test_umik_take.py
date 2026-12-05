"""Calibrated UMIK-1 takes keep their time origin, polarity and relative level
(P-16, P-12, A-05, D-21).

Every take, recording and calibration file here is generated. The mic is a
known minimum-phase response, a second-order Butterworth high-pass 3 dB down at
10 Hz, with a sensitivity factor of -1.378 dB; its 90° file samples that
high-pass at 614 points from 10 Hz to 20016.8 Hz, as in test_umik_phase.

Two takes record the same band-limited pressure pulse at two pressures, 12 dB
apart, through that mic. The pulse is zero phase, its energy inside the
supported band (flat 200 Hz to 8 kHz, tapered to nothing at 100 Hz and 10 kHz)
and its peak at a known sample. Stated tolerance, over the usable span: the
calibrated pressure is within 0.5% (RMS, relative to the pulse's RMS) of the
pressure that reached the mic (uncorrected, 1.2%); the peak pressure within 0.5%; the level
difference between the takes within 0.01 dB; the peak at the pulse's own
sample, positive.
"""

import numpy as np
import pytest

from speaker_correction import calibrate_umik_take, estimate_umik_phase
from speaker_correction.takes import MicInput, write_take
from speaker_correction.umik_calibration import MissingSensitivity, read_umik_90_calibration
from speaker_correction.umik_take import (
    NOMINAL_DBFS_AT_94_DB_SPL,
    PA_AT_94_DB_SPL,
    CalibratedUmikTake,
    pa_per_full_scale,
)

SERIAL = "7012345"
SENS_DB = -1.378
FILE_HZ = np.geomspace(10.0, 20016.8, 614)
CORNER_HZ = 10.0
RATE = 48000
FRAMES = 2 * RATE
PULSE_AT = 72000
PEAKS_PA = {"t0001": 0.5, "t0002": 2.0}

PRESSURE_TOLERANCE = 0.005
LEVEL_TOLERANCE_DB = 0.01


def high_pass(frequencies_hz):
    s = 1j * np.asarray(frequencies_hz, dtype=float) / CORNER_HZ
    return s**2 / (s**2 + np.sqrt(2) * s + 1)


def pulse(peak_pa, at=PULSE_AT, frames=FRAMES):
    """A zero-phase pressure pulse peaking at `peak_pa` at sample `at`: flat
    from 200 Hz to 8 kHz, raised-cosine tapers to nothing at 100 Hz and 10 kHz."""
    f = np.fft.rfftfreq(frames, 1 / RATE)
    shape = np.zeros_like(f)
    shape[(f >= 200) & (f <= 8000)] = 1.0
    low = (f > 100) & (f < 200)
    shape[low] = 0.5 - 0.5 * np.cos(np.pi * (f[low] - 100) / 100)
    high = (f > 8000) & (f < 10000)
    shape[high] = 0.5 + 0.5 * np.cos(np.pi * (f[high] - 8000) / 2000)
    centred = np.fft.irfft(shape * np.exp(-2j * np.pi * f * at / RATE), frames)
    return centred * (peak_pa / centred[at])


def through_mic(pressure_pa):
    """What the mic records of `pressure_pa`, in full-scale units: the high-pass,
    applied as a causal filter, then the sensitivity."""
    size = 2 ** int(np.ceil(np.log2(4 * pressure_pa.size)))
    f = np.fft.rfftfreq(size, 1 / RATE)
    heard = np.fft.irfft(np.fft.rfft(pressure_pa, size) * high_pass(f), size)
    return heard[: pressure_pa.size] / pa_per_full_scale(SENS_DB)


def to_24_bit(full_scale):
    return np.round(np.asarray(full_scale) * 2**23).astype(np.int32).reshape(-1, 1)


@pytest.fixture
def rig_root(tmp_path):
    (tmp_path / "rig" / "umik-1").mkdir(parents=True)
    (tmp_path / "rig" / "takes.toml").write_text("# test manifest\n", encoding="utf-8")
    (tmp_path / "rig" / "measured.toml").write_text("# test values\n", encoding="utf-8")
    write_calibration(tmp_path)
    for take_id, peak in PEAKS_PA.items():
        record_take(tmp_path, take_id, to_24_bit(through_mic(pulse(peak))))
    return tmp_path


def record_take(root, take_id, samples, mic=f"UMIK-1 serial {SERIAL}", angle=90, rate=RATE):
    write_take(
        take_id,
        position="T0",
        level="listening",
        day="2026-12-05",
        stimulus="pulse",
        portion="training",
        capture={"session": "s1", "umik_angle_deg": angle},
        inputs=[
            MicInput(role="measurement", mic=mic, samples=samples, sample_rate=rate),
            MicInput(
                role="timing",
                mic="condenser",
                samples=np.zeros((samples.shape[0], 1), dtype=np.int16),
                sample_rate=rate,
            ),
        ],
        manifest=root / "rig" / "takes.toml",
        data_folder=root / "data",
    )


def write_calibration(root, sens=SENS_DB, gain="18", name=f"{SERIAL}_90deg.txt"):
    level = 20 * np.log10(np.abs(high_pass(FILE_HZ)))
    parts = []
    if sens is not None:
        parts.append(f"Sens Factor ={sens}dB")
    if gain is not None:
        parts.append(f"AGain ={gain}dB")
    lines = [f'"{", ".join(parts + [f"SERNO: {SERIAL}"])}"']
    lines += [f"{f:.4f}\t{db:.6f}" for f, db in zip(FILE_HZ, level, strict=True)]
    path = root / "rig" / "umik-1" / name
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def calibrate(root, take_id="t0001", **options):
    return calibrate_umik_take(
        take_id,
        path=root / "rig" / "umik-1" / f"{SERIAL}_90deg.txt",
        manifest=root / "rig" / "takes.toml",
        measured=root / "rig" / "measured.toml",
        data_folder=root / "data",
        **options,
    )


def usable(result, signal):
    start, stop = result.usable_span
    return np.asarray(signal)[start:stop]


def relative_error(got, want):
    return float(np.sqrt(np.mean((got - want) ** 2)) / np.sqrt(np.mean(want**2)))


def test_two_takes_give_back_their_pressures_level_difference_and_timing(rig_root):
    results = {take_id: calibrate(rig_root, take_id, units="Pa") for take_id in PEAKS_PA}

    for take_id, result in results.items():
        assert isinstance(result, CalibratedUmikTake)
        assert result.units == "Pa"
        assert result.samples.shape == (FRAMES, 1)
        want = pulse(PEAKS_PA[take_id])
        got = result.samples[:, 0]
        assert relative_error(usable(result, got), usable(result, want)) < PRESSURE_TOLERANCE
        peak = int(np.argmax(np.abs(got)))
        assert peak == PULSE_AT
        assert got[peak] > 0
        assert got[peak] == pytest.approx(PEAKS_PA[take_id], rel=PRESSURE_TOLERANCE)

    def level_db(result):
        return 10 * np.log10(np.mean(usable(result, result.samples[:, 0]) ** 2))

    difference = level_db(results["t0002"]) - level_db(results["t0001"])
    assert difference == pytest.approx(20 * np.log10(2.0 / 0.5), abs=LEVEL_TOLERANCE_DB)


def test_relative_units_keep_the_level_difference_and_differ_from_pa_by_one_constant(rig_root):
    quiet = calibrate(rig_root, "t0001")
    loud = calibrate(rig_root, "t0002")
    absolute = calibrate(rig_root, "t0002", units="Pa")

    assert quiet.units == loud.units == "relative"
    assert quiet.pa_per_full_scale is None
    assert loud.samples[PULSE_AT, 0] / quiet.samples[PULSE_AT, 0] == pytest.approx(4.0, rel=1e-4)
    assert absolute.pa_per_full_scale == pytest.approx(pa_per_full_scale(SENS_DB))
    np.testing.assert_allclose(
        absolute.samples, loud.samples * absolute.pa_per_full_scale, rtol=1e-12, atol=1e-15
    )
    # In relative units the samples are full scale with the mic curve removed:
    # the pulse is 2 Pa over the mic's full-scale pressure.
    assert loud.samples[PULSE_AT, 0] == pytest.approx(
        2.0 / pa_per_full_scale(SENS_DB), rel=PRESSURE_TOLERANCE
    )


def test_the_sensitivity_reads_as_the_level_above_the_nominal_at_94_db_spl():
    # A 94 dB SPL sine at 1 kHz reads -18 dBFS moved by the file's factor, with
    # dBFS read as REW reads it: a full-scale sine is 0 dBFS (3 dB above this
    # project's RMS dBFS).
    assert NOMINAL_DBFS_AT_94_DB_SPL == -18.0
    assert PA_AT_94_DB_SPL == pytest.approx(1.0024, abs=1e-4)
    full_scale_sine_rms = 1 / np.sqrt(2)
    sine_rms = full_scale_sine_rms * 10 ** ((-18.0 + SENS_DB) / 20)
    expected = PA_AT_94_DB_SPL / sine_rms
    assert pa_per_full_scale(SENS_DB) == pytest.approx(expected)
    # A mic that reads 1 dB hotter needs 1 dB less pressure for full scale.
    assert pa_per_full_scale(SENS_DB + 1) == pytest.approx(
        pa_per_full_scale(SENS_DB) / 10 ** (1 / 20)
    )


def test_the_result_states_its_band_span_units_and_grid(rig_root):
    result = calibrate(rig_root)
    estimate = result.estimate

    assert result.take_id == "t0001"
    assert result.role == "measurement"
    assert result.sample_rate == RATE
    assert result.grid == "recording"
    assert result.correction_band_hz == estimate.supported_hz
    assert result.correction_band_hz == pytest.approx((100.0, 10008.4), rel=1e-4)
    start, stop = result.usable_span
    # The inverse is causal: only the start, where the filter has no history,
    # is not usable; it lasts until the inverse's tail is 60 dB down.
    assert stop == FRAMES
    h = estimate.inverse_impulse_response
    assert np.sum(h[start:] ** 2) <= 1e-6 * np.sum(h**2) < np.sum(h[start - 1 :] ** 2)
    assert 0.5 * RATE < start < PULSE_AT
    assert result.sensitivity_db == SENS_DB
    assert result.samples.dtype == np.float64
    with pytest.raises(ValueError):
        result.samples[0, 0] = 1.0
    assert "relative" in result.describe() and "100.0 Hz" in result.describe()


def test_the_take_without_its_recordings_takes_playback_grid_samples(rig_root):
    from_take = calibrate(rig_root, "t0002")
    recorded = through_mic(pulse(PEAKS_PA["t0002"]))
    (rig_root / "data" / "takes" / "t0002" / "measurement.flac").unlink()

    given = calibrate(rig_root, "t0002", samples=recorded)

    assert given.grid == "playback"
    assert given.samples.shape == (FRAMES, 1)
    np.testing.assert_allclose(given.samples, from_take.samples, atol=1e-6)
    stereo = calibrate(rig_root, "t0002", samples=np.stack([recorded, -recorded], axis=1))
    np.testing.assert_allclose(stereo.samples[:, 1], -stereo.samples[:, 0])


def test_one_estimate_serves_every_take_of_the_same_mic(rig_root):
    estimate = estimate_umik_phase(
        read_umik_90_calibration(
            "t0001",
            path=rig_root / "rig" / "umik-1" / f"{SERIAL}_90deg.txt",
            manifest=rig_root / "rig" / "takes.toml",
            measured=rig_root / "rig" / "measured.toml",
        )
    )

    result = calibrate(rig_root, "t0002", estimate=estimate)

    assert result.estimate is estimate
    np.testing.assert_array_equal(result.samples, calibrate(rig_root, "t0002").samples)


def test_an_estimate_from_another_calibration_file_is_refused(rig_root):
    other = write_calibration(rig_root, sens=-0.5, name=f"{SERIAL}_90deg_other.txt")
    estimate = estimate_umik_phase(
        read_umik_90_calibration(
            "t0001",
            path=other,
            manifest=rig_root / "rig" / "takes.toml",
            measured=rig_root / "rig" / "measured.toml",
        )
    )
    with pytest.raises(ValueError, match="calibration file"):
        calibrate(rig_root, "t0002", estimate=estimate)


def test_absent_sensitivity_is_flagged_for_absolute_pressure(rig_root):
    write_calibration(rig_root, sens=None)

    relative = calibrate(rig_root)
    assert relative.units == "relative"
    assert relative.sensitivity_db is None
    assert "no sensitivity" in relative.describe()
    with pytest.raises(MissingSensitivity, match="absolute SPL"):
        calibrate(rig_root, units="Pa")


def test_a_gain_other_than_the_nominal_is_refused_for_absolute_pressure(rig_root):
    write_calibration(rig_root, gain="0")

    assert calibrate(rig_root).units == "relative"
    with pytest.raises(ValueError, match="18 dB"):
        calibrate(rig_root, units="Pa")


@pytest.mark.parametrize(
    ("options", "match"),
    [
        ({"units": "dB SPL"}, "units"),
        ({"samples": np.zeros(0)}, "sample"),
        ({"samples": np.full(10, np.nan)}, "finite"),
        ({"samples": np.zeros((4, 2, 2))}, "channels"),
        ({"samples": np.zeros(10, dtype=np.int32)}, "full scale"),
    ],
)
def test_bad_requests_are_refused(rig_root, options, match):
    with pytest.raises(ValueError, match=match):
        calibrate(rig_root, **options)


def test_a_take_at_another_rate_is_refused(rig_root):
    record_take(rig_root, "t0003", np.zeros((480, 1), dtype=np.int32), rate=44100)
    with pytest.raises(ValueError, match="44100"):
        calibrate(rig_root, "t0003")


def test_16_bit_recordings_read_on_the_same_full_scale(rig_root):
    full_scale = through_mic(pulse(PEAKS_PA["t0002"]))
    record_take(
        rig_root,
        "t0016",
        np.round(full_scale * 2**15).astype(np.int16).reshape(-1, 1),
    )
    sixteen = calibrate(rig_root, "t0016", units="Pa")
    assert sixteen.samples[PULSE_AT, 0] == pytest.approx(PEAKS_PA["t0002"], rel=PRESSURE_TOLERANCE)
