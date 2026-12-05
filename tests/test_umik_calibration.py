"""The upright UMIK-1's level is corrected with its own 90° calibration file (P-16).

Every take and calibration file here is generated: the manifest's UMIK-1 input
names its serial, the take's capture its angle, and each file has known dB
offsets, so the correction's direction and coverage can be checked.
"""

import hashlib

import numpy as np
import pytest

from speaker_correction.rig import MissingMeasurement
from speaker_correction.takes import MicInput, write_take
from speaker_correction.umik_calibration import (
    UMIK_1_ANGLE_DEG,
    CalibrationError,
    MissingSensitivity,
    read_umik_90_calibration,
)

SERIAL = "7012345"

# A level curve with known offsets: the mic reads 2 dB low at 10 Hz, flat at
# 1 kHz and 3 dB high at 10 kHz.
CURVE = [(10.0, -2.0), (100.0, -0.5), (1000.0, 0.0), (10000.0, 3.0), (20016.8, 1.0)]


def calibration_text(serial=SERIAL, sens="-1.378", curve=CURVE, header=None):
    if header is None:
        sens_part = f"Sens Factor ={sens}dB, " if sens is not None else ""
        header = f'"{sens_part}AGain =18dB, SERNO: {serial}"'
    lines = [header] + [f"{f:.3f}\t{db:.4f}" for f, db in curve]
    return "\n".join(lines) + "\n"


@pytest.fixture
def rig_root(tmp_path):
    """A stand-in repository: `rig/takes.toml`, `rig/measured.toml`, `rig/umik-1/`,
    and a data folder beside it, never the real ones."""
    (tmp_path / "rig" / "umik-1").mkdir(parents=True)
    (tmp_path / "rig" / "takes.toml").write_text("# test manifest\n", encoding="utf-8")
    (tmp_path / "rig" / "measured.toml").write_text("# test values\n", encoding="utf-8")
    return tmp_path


def manifest(root):
    return root / "rig" / "takes.toml"


def measured(root):
    return root / "rig" / "measured.toml"


def write_file(root, name=f"{SERIAL}_90deg.txt", **kwargs):
    path = root / "rig" / "umik-1" / name
    path.write_text(calibration_text(**kwargs), encoding="utf-8")
    return path


def record_take(root, take_id="t0001", mic=f"UMIK-1 serial {SERIAL}", angle=90, role="measurement"):
    capture = {"session": "s1"}
    if angle is not None:
        capture["umik_angle_deg"] = angle
    rng = np.random.default_rng(0)
    write_take(
        take_id,
        position="T0",
        level="listening",
        day="2026-12-05",
        stimulus="sweep-20s-48k",
        portion="training",
        capture=capture,
        inputs=[
            MicInput(
                role=role,
                mic=mic,
                samples=rng.integers(-(2**23), 2**23, size=(480, 1), dtype=np.int32),
                sample_rate=48000,
            )
        ],
        manifest=manifest(root),
        data_folder=root / "data",
    )
    return take_id


def read(root, take_id="t0001", **kwargs):
    kwargs.setdefault("manifest", manifest(root))
    kwargs.setdefault("measured", measured(root))
    return read_umik_90_calibration(take_id, **kwargs)


def test_the_90_degree_file_for_the_takes_serial_is_read(rig_root):
    path = write_file(rig_root)
    record_take(rig_root)

    calibration = read(rig_root, path=path)

    assert calibration.take_id == "t0001"
    assert calibration.serial == SERIAL
    assert calibration.angle_deg == UMIK_1_ANGLE_DEG == 90
    np.testing.assert_allclose(calibration.frequencies_hz, [f for f, _ in CURVE], atol=1e-3)
    np.testing.assert_allclose(calibration.response_db, [db for _, db in CURVE])
    assert calibration.coverage_hz == pytest.approx((10.0, 20016.8))
    assert calibration.sensitivity_db == pytest.approx(-1.378)
    assert calibration.analog_gain_db == pytest.approx(18.0)
    assert calibration.sha256 == hashlib.sha256(path.read_bytes()).hexdigest()


def test_the_correction_undoes_what_the_mic_adds(rig_root):
    record_take(rig_root)
    calibration = read(rig_root, path=write_file(rig_root))

    # A mic that reads 3 dB high at 10 kHz is corrected by -3 dB there.
    correction = calibration.correction_db([10.0, 1000.0, 10000.0])
    np.testing.assert_allclose(correction, [2.0, 0.0, -3.0])

    # A flat sound recorded through the mic comes back flat.
    recorded_db = 80.0 + np.asarray([db for _, db in CURVE])
    corrected = recorded_db + calibration.correction_db(calibration.frequencies_hz)
    np.testing.assert_allclose(corrected, 80.0)


def test_the_correction_interpolates_on_a_log_frequency_axis(rig_root):
    record_take(rig_root)
    calibration = read(rig_root, path=write_file(rig_root))

    # Halfway between 1 kHz and 10 kHz on a log axis is 3162 Hz: -1.5 dB.
    assert calibration.correction_db([np.sqrt(1000.0 * 10000.0)])[0] == pytest.approx(-1.5)


def test_the_correction_refuses_frequencies_outside_the_files_coverage(rig_root):
    record_take(rig_root)
    calibration = read(rig_root, path=write_file(rig_root))

    calibration.correction_db([10.0, 20016.8])
    with pytest.raises(CalibrationError, match="9.0 Hz.*10.0 Hz to 20016.8 Hz"):
        calibration.correction_db([9.0])
    with pytest.raises(CalibrationError, match="outside"):
        calibration.correction_db([24000.0])


def test_the_curve_is_read_only(rig_root):
    record_take(rig_root)
    calibration = read(rig_root, path=write_file(rig_root))

    with pytest.raises(ValueError):
        calibration.response_db[0] = 0.0
    with pytest.raises(ValueError):
        calibration.frequencies_hz[0] = 0.0


def test_a_missing_sensitivity_is_explicit(rig_root):
    record_take(rig_root)
    path = write_file(rig_root, header=f'"SERNO: {SERIAL}"')

    calibration = read(rig_root, path=path)

    assert calibration.sensitivity_db is None
    np.testing.assert_allclose(calibration.correction_db([10000.0]), [-3.0])
    with pytest.raises(MissingSensitivity, match="absolute SPL"):
        calibration.require_sensitivity()


def test_a_present_sensitivity_is_kept_apart_from_the_curve(rig_root):
    record_take(rig_root)
    calibration = read(rig_root, path=write_file(rig_root, sens="-0.6"))

    assert calibration.require_sensitivity() == pytest.approx(-0.6)
    # The sensitivity does not move the frequency correction.
    assert calibration.correction_db([1000.0])[0] == 0.0


def test_a_file_for_another_serial_is_refused(rig_root):
    record_take(rig_root)
    path = write_file(rig_root, name="7099999_90deg.txt", serial="7099999")

    with pytest.raises(CalibrationError, match="7099999.*7012345|7012345.*7099999"):
        read(rig_root, path=path)


def test_a_file_whose_name_and_header_disagree_on_the_serial_is_refused(rig_root):
    record_take(rig_root)
    path = write_file(rig_root, serial="7099999")

    with pytest.raises(CalibrationError, match="serial"):
        read(rig_root, path=path)


def test_the_0_degree_file_is_refused(rig_root):
    record_take(rig_root)
    # miniDSP names the 0° file by the serial alone and marks only the 90° one.
    with pytest.raises(CalibrationError, match="0°"):
        read(rig_root, path=write_file(rig_root, name=f"{SERIAL}.txt"))
    with pytest.raises(CalibrationError, match="0°"):
        read(rig_root, path=write_file(rig_root, name=f"{SERIAL}_0deg.txt"))


def test_a_take_not_recorded_upright_is_refused(rig_root):
    record_take(rig_root, angle=0)

    with pytest.raises(CalibrationError, match="0°.*90°"):
        read(rig_root, path=write_file(rig_root))


def test_a_take_without_its_angle_or_serial_is_refused(rig_root):
    record_take(rig_root, "t0001", angle=None)
    record_take(rig_root, "t0002", mic="UMIK-1")
    record_take(rig_root, "t0003", mic="PreSonus M7")
    path = write_file(rig_root)

    with pytest.raises(CalibrationError, match="umik_angle_deg"):
        read(rig_root, "t0001", path=path)
    with pytest.raises(CalibrationError, match="serial"):
        read(rig_root, "t0002", path=path)
    with pytest.raises(CalibrationError, match="no UMIK-1"):
        read(rig_root, "t0003", path=path)


def test_the_measured_values_must_agree_with_the_file(rig_root):
    record_take(rig_root)
    path = write_file(rig_root)

    measured(rig_root).write_text(
        '[calibration]\numik_serial = "7012345"\numik_angle_deg = 90\n', encoding="utf-8"
    )
    assert read(rig_root, path=path).serial == SERIAL

    measured(rig_root).write_text('[calibration]\numik_serial = "7000001"\n', encoding="utf-8")
    with pytest.raises(CalibrationError, match="calibration.umik_serial"):
        read(rig_root, path=path)

    measured(rig_root).write_text("[calibration]\numik_angle_deg = 0\n", encoding="utf-8")
    with pytest.raises(CalibrationError, match="calibration.umik_angle_deg"):
        read(rig_root, path=path)


def test_the_files_path_comes_from_the_measured_values_when_configured(rig_root):
    record_take(rig_root)
    path = write_file(rig_root)
    measured(rig_root).write_text(
        f'[calibration]\numik_file = "rig/umik-1/{path.name}"\n', encoding="utf-8"
    )

    calibration = read(rig_root)

    assert calibration.file == path.resolve()
    assert calibration.serial == SERIAL


def test_without_a_path_or_a_configured_file_the_key_is_named(rig_root):
    record_take(rig_root)

    with pytest.raises(MissingMeasurement, match="calibration.umik_file"):
        read(rig_root)


def test_the_verified_identity_is_returned_for_the_measured_values(rig_root):
    record_take(rig_root)
    path = write_file(rig_root)

    calibration = read(rig_root, path=path)

    assert calibration.measured_entries() == {
        "calibration.umik_file": f"rig/umik-1/{path.name}",
        "calibration.umik_serial": SERIAL,
        "calibration.umik_angle_deg": 90,
    }


@pytest.mark.parametrize(
    ("curve", "match"),
    [
        ([(1000.0, 0.0)], "at least two"),
        ([(100.0, 0.0), (100.0, 1.0)], "increasing"),
        ([(1000.0, 0.0), (100.0, 1.0)], "increasing"),
        ([(0.0, 0.0), (100.0, 1.0)], "positive"),
        ([(10.0, float("nan")), (100.0, 1.0)], "finite"),
        ([(10.0, 0.0), (100.0, 45.0)], "45.0 dB"),
    ],
)
def test_an_invalid_curve_is_refused(rig_root, curve, match):
    record_take(rig_root)

    with pytest.raises(CalibrationError, match=match):
        read(rig_root, path=write_file(rig_root, curve=curve))


def test_a_line_that_is_not_two_numbers_is_refused(rig_root):
    record_take(rig_root)
    path = write_file(rig_root)
    path.write_text(path.read_text() + "1000 0.0 12.5\n", encoding="utf-8")

    with pytest.raises(CalibrationError, match="line 7"):
        read(rig_root, path=path)


def test_a_file_without_a_serial_in_its_header_is_refused(rig_root):
    record_take(rig_root)
    path = write_file(rig_root, header='"Sens Factor =-1.0dB"')

    with pytest.raises(CalibrationError, match="SERNO"):
        read(rig_root, path=path)


def test_a_missing_file_is_refused(rig_root):
    record_take(rig_root)

    with pytest.raises(CalibrationError, match="no calibration file"):
        read(rig_root, path=rig_root / "rig" / "umik-1" / f"{SERIAL}_90deg.txt")


def test_the_reader_needs_only_the_manifest_not_the_recordings(rig_root):
    record_take(rig_root)
    path = write_file(rig_root)
    for flac in (rig_root / "data").rglob("*.flac"):
        flac.unlink()

    assert read(rig_root, path=path).serial == SERIAL
