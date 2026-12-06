"""Matched repeats give the pressure difference by frequency band and drive
level: the repeatability floor (measurement.md, P-34, Q-15, A-03, A-10).

Every take here is generated. The calibrated pressure is built directly in the
representation `calibrate_umik_take` returns (a `CalibratedUmikTake` on the
playback grid, in pascals), without the UMIK-1 reader, as a calibrated XLR take
would be.

The reference take is three sines whole-cycle over the common usable interval
(125 Hz at 0.3 Pa, 1 kHz at 0.2 Pa and 4 kHz at 0.1 Pa peak). The repeat adds
a known residual: noise limited to 800-1200 Hz, inside the 1 kHz octave band,
at 2 mPa RMS over that interval. Outside the interval the repeat carries a
large disturbance, which the difference must not see.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from speaker_correction import measure_repeat_difference
from speaker_correction.repeat_difference import octave_bands
from speaker_correction.takes import MicInput, write_take
from speaker_correction.umik_take import CalibratedUmikTake

RATE = 48000
FRAMES = 2 * RATE
PA_PER_FULL_SCALE = 13.2
REFERENCE_SPAN = (4800, FRAMES)
REPEAT_SPAN = (12000, 60000)
INTERVAL = (12000, 60000)
SINES = {125.0: 0.3, 1000.0: 0.2, 4000.0: 0.1}
RESIDUAL_RMS = 0.002
RESIDUAL_BAND = (800.0, 1200.0)


def record(root, take_id, *, level="L-26", gain="18 dB", mount="mount 1", day="2026-12-05",
           stimulus="multitone", position="T0"):
    write_take(
        take_id,
        position=position,
        level=level,
        day=day,
        stimulus=stimulus,
        portion="training",
        capture={"session": "s1", "gain": gain, "mount": mount},
        inputs=[
            MicInput(
                role="measurement",
                mic="UMIK-1 serial 7012345",
                samples=np.zeros((16, 1), dtype=np.int16),
                sample_rate=RATE,
                timing={"clock": "usb", "first_marker_sample": 1203},
            )
        ],
        manifest=root / "rig" / "takes.toml",
        data_folder=root / "data",
    )


@pytest.fixture
def manifest(tmp_path):
    (tmp_path / "rig").mkdir()
    (tmp_path / "rig" / "takes.toml").write_text("# test manifest\n", encoding="utf-8")
    record(tmp_path, "r1", mount="mount 1", day="2026-12-05")
    record(tmp_path, "r2", mount="mount 2", day="2026-12-06")
    record(tmp_path, "r3", level="L-14")
    record(tmp_path, "r4", gain="24 dB")
    record(tmp_path, "r5", stimulus="sweep")
    record(tmp_path, "r6", position="T1")
    return tmp_path / "rig" / "takes.toml"


def reference_pressure():
    n = np.arange(FRAMES) - INTERVAL[0]
    return sum(a * np.sin(2 * np.pi * f * n / RATE + 0.3) for f, a in SINES.items())


def band_limited_residual():
    """Noise from 800 to 1200 Hz at RESIDUAL_RMS, periodic over the interval,
    with a large disturbance outside it."""
    start, stop = INTERVAL
    size = stop - start
    rng = np.random.default_rng(7)
    spectrum = np.fft.rfft(rng.standard_normal(size))
    f = np.fft.rfftfreq(size, 1 / RATE)
    spectrum[(f < RESIDUAL_BAND[0]) | (f >= RESIDUAL_BAND[1])] = 0
    inside = np.fft.irfft(spectrum, size)
    inside *= RESIDUAL_RMS / np.sqrt(np.mean(inside**2))
    residual = np.full(FRAMES, 5.0)
    residual[start:stop] = inside
    return residual


def pressure(take_id, samples, span, **changes):
    fields = dict(
        take_id=take_id,
        role="measurement",
        samples=np.asarray(samples, dtype=float).reshape(FRAMES, -1),
        sample_rate=RATE,
        units="Pa",
        pa_per_full_scale=PA_PER_FULL_SCALE,
        grid="playback",
        usable_span=span,
        correction_band_hz=(100.0, 10008.4),
        sensitivity_db=-1.378,
        estimate=None,
    )
    fields.update(changes)
    return CalibratedUmikTake(**fields)


def pair(repeat_id="r2", **changes):
    reference = pressure("r1", reference_pressure(), REFERENCE_SPAN)
    repeat = pressure(
        repeat_id, reference_pressure() + band_limited_residual(), REPEAT_SPAN, **changes
    )
    return reference, repeat


def band_at(result, hz):
    [band] = [b for b in result.bands if b.low_hz <= hz < b.high_hz]
    return band


def test_the_known_residual_comes_back_in_its_band_in_pascals(manifest):
    result = measure_repeat_difference(*pair(), manifest=manifest)

    assert result.usable
    assert result.interval == INTERVAL
    assert result.units == "Pa"
    one_k = band_at(result, 1000)
    assert one_k.residual_rms == pytest.approx([RESIDUAL_RMS], rel=1e-9)
    for band in result.bands:
        if band is not one_k:
            assert np.all(band.residual_rms < 1e-12)
    assert result.residual_rms == pytest.approx([RESIDUAL_RMS], rel=1e-9)


def test_the_relative_difference_states_the_reference_rms_it_used(manifest):
    result = measure_repeat_difference(*pair(), manifest=manifest)

    for hz, amplitude in SINES.items():
        assert band_at(result, hz).reference_rms == pytest.approx(
            [amplitude / np.sqrt(2)], rel=1e-9
        )
    one_k = band_at(result, 1000)
    expected_db = 20 * np.log10(RESIDUAL_RMS / (0.2 / np.sqrt(2)))
    assert one_k.relative_db == pytest.approx([expected_db], abs=1e-9)
    assert expected_db == pytest.approx(-37.0, abs=0.1)
    assert band_at(result, 4000).relative_db[0] < -200
    total = np.sqrt(sum(a**2 / 2 for a in SINES.values()))
    assert result.reference_rms == pytest.approx([total], rel=1e-9)


def test_the_bands_are_octaves_and_say_where_the_correction_is_supported(manifest):
    result = measure_repeat_difference(*pair(), manifest=manifest)

    assert [(b.low_hz, b.high_hz) for b in result.bands] == list(octave_bands())
    assert band_at(result, 1000).low_hz == pytest.approx(1000 / np.sqrt(2))
    assert band_at(result, 1000).supported
    assert not band_at(result, 63).supported
    assert not band_at(result, 16000).supported
    assert all(b.resolved for b in result.bands)


def test_bands_can_be_chosen(manifest):
    result = measure_repeat_difference(*pair(), bands=[(800, 1200), (2000, 3000)],
                                       manifest=manifest)

    assert [(b.low_hz, b.high_hz) for b in result.bands] == [(800, 1200), (2000, 3000)]
    assert result.bands[0].residual_rms == pytest.approx([RESIDUAL_RMS], rel=1e-9)
    with pytest.raises(ValueError, match="band"):
        measure_repeat_difference(*pair(), bands=[(1200, 800)], manifest=manifest)
    with pytest.raises(ValueError, match="band"):
        measure_repeat_difference(*pair(), bands=[], manifest=manifest)


def test_timing_level_and_mounting_identifiers_are_kept(manifest):
    result = measure_repeat_difference(*pair(), manifest=manifest)

    assert result.reference.take_id == "r1"
    assert result.repeat.take_id == "r2"
    assert (result.reference.mount, result.repeat.mount) == ("mount 1", "mount 2")
    assert (result.reference.day, result.repeat.day) == ("2026-12-05", "2026-12-06")
    assert result.reference.level == result.repeat.level == "L-26"
    assert result.reference.gain == "18 dB"
    assert result.reference.stimulus == "multitone"
    assert result.reference.position == "T0"
    assert dict(result.repeat.timing) == {"clock": "usb", "first_marker_sample": 1203}
    text = result.describe()
    assert "r1" in text and "r2" in text and "remount" in text


def test_a_changed_drive_level_is_rejected_as_a_mismatched_repeat(manifest):
    result = measure_repeat_difference(*pair("r3"), manifest=manifest)

    assert not result.usable
    assert result.bands == ()
    assert result.residual_rms is None
    assert any("level" in reason for reason in result.mismatches)
    assert (result.reference.level, result.repeat.level) == ("L-26", "L-14")
    assert "mismatched" in result.describe()


@pytest.mark.parametrize(("take_id", "what"), [("r4", "gain"), ("r5", "stimulus"),
                                               ("r6", "position")])
def test_another_gain_stimulus_or_position_is_a_mismatch(manifest, take_id, what):
    result = measure_repeat_difference(*pair(take_id), manifest=manifest)

    assert not result.usable
    assert any(what in reason for reason in result.mismatches)


def test_a_take_without_a_recorded_gain_is_a_mismatch(manifest):
    root = manifest.parent.parent
    write_take(
        "r7", position="T0", level="L-26", day="2026-12-05", stimulus="multitone",
        portion="training", capture={"mount": "mount 1"},
        inputs=[MicInput(role="measurement", mic="m", samples=np.zeros((4, 1), np.int16),
                         sample_rate=RATE)],
        manifest=manifest, data_folder=root / "data",
    )
    result = measure_repeat_difference(*pair("r7"), manifest=manifest)

    assert any("gain" in reason for reason in result.mismatches)


@pytest.mark.parametrize(
    ("changes", "what"),
    [
        ({"grid": "recording"}, "playback grid"),
        ({"pa_per_full_scale": 12.0}, "calibration"),
        ({"units": "relative", "pa_per_full_scale": None}, "units"),
        ({"sample_rate": 44100}, "rate"),
        ({"usable_span": (0, 4000)}, "usable"),
        ({"role": "timing"}, "role"),
    ],
)
def test_unusable_comparisons_are_flagged(manifest, changes, what):
    result = measure_repeat_difference(*pair(**changes), manifest=manifest)

    assert not result.usable
    assert result.mismatches == ()
    assert any(what in reason for reason in result.unusable)
    assert result.bands == ()


def test_another_channel_count_is_unusable(manifest):
    reference, _ = pair()
    stereo = np.column_stack([reference_pressure(), reference_pressure()])
    repeat = pressure("r2", stereo, REPEAT_SPAN)
    result = measure_repeat_difference(reference, repeat, manifest=manifest)

    assert any("channel" in reason for reason in result.unusable)


def test_a_take_compared_with_itself_is_unusable(manifest):
    reference, _ = pair()
    result = measure_repeat_difference(reference, reference, manifest=manifest)

    assert any("itself" in reason for reason in result.unusable)


def test_a_band_with_no_frequency_bin_in_the_interval_is_not_resolved(manifest):
    reference, repeat = pair(usable_span=(12000, 12100))
    result = measure_repeat_difference(reference, repeat, bands=[(30, 40), (800, 1200)],
                                       manifest=manifest)

    assert result.interval == (12000, 12100)
    assert not result.bands[0].resolved
    assert np.isnan(result.bands[0].residual_rms[0])
    assert result.bands[1].resolved


def test_the_inputs_are_left_unchanged(manifest):
    reference, repeat = pair()
    before = repeat.samples.copy()
    measure_repeat_difference(reference, repeat, manifest=manifest)

    assert np.array_equal(repeat.samples, before)


def calibration_file(serial="7012345", sha256="a" * 64):
    """A stand-in for the estimate a calibrated take carries: only the
    calibration file's serial and checksum are read."""
    return SimpleNamespace(calibration=SimpleNamespace(serial=serial, sha256=sha256))


@pytest.mark.parametrize(
    ("reference_estimate", "repeat_estimate"),
    [
        (calibration_file(), calibration_file(sha256="b" * 64)),
        (calibration_file(), calibration_file(serial="7099999")),
        (calibration_file(), None),
        (None, calibration_file()),
    ],
)
def test_takes_from_different_calibration_files_are_unusable(
    manifest, reference_estimate, repeat_estimate
):
    _, repeat = pair(estimate=repeat_estimate)
    reference = pressure("r1", reference_pressure(), REFERENCE_SPAN, estimate=reference_estimate)
    result = measure_repeat_difference(reference, repeat, manifest=manifest)

    assert not result.usable
    assert result.mismatches == ()
    assert any("calibration" in reason for reason in result.unusable)
    assert result.bands == ()


def test_takes_from_the_same_calibration_file_compare(manifest):
    _, repeat = pair(estimate=calibration_file())
    reference = pressure("r1", reference_pressure(), REFERENCE_SPAN, estimate=calibration_file())
    result = measure_repeat_difference(reference, repeat, manifest=manifest)

    assert result.usable
    assert band_at(result, 1000).residual_rms == pytest.approx([RESIDUAL_RMS], rel=1e-9)


def test_a_sample_that_is_not_finite_counts_only_inside_the_compared_interval(manifest):
    reference, _ = pair()
    outside = reference_pressure() + band_limited_residual()
    outside[:100] = np.nan
    outside[-100:] = np.inf
    result = measure_repeat_difference(
        reference, pressure("r2", outside, REPEAT_SPAN), manifest=manifest
    )

    assert result.usable
    assert result.interval == INTERVAL
    assert band_at(result, 1000).residual_rms == pytest.approx([RESIDUAL_RMS], rel=1e-9)

    inside = reference_pressure() + band_limited_residual()
    inside[INTERVAL[0] + 10] = np.nan
    result = measure_repeat_difference(
        reference, pressure("r2", inside, REPEAT_SPAN), manifest=manifest
    )

    assert not result.usable
    assert any("'r2'" in reason and "not finite" in reason for reason in result.unusable)
    assert result.bands == ()

    reference_samples = reference_pressure()
    reference_samples[INTERVAL[1] - 1] = np.nan
    _, repeat = pair()
    result = measure_repeat_difference(
        pressure("r1", reference_samples, REFERENCE_SPAN), repeat, manifest=manifest
    )

    assert not result.usable
    assert any("'r1'" in reason and "not finite" in reason for reason in result.unusable)
