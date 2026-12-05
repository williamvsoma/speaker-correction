"""The UMIK-1 alone is scored against the same timing tolerance (#144, P-11, P-34,
D-19).

Nothing here plays or records. Each take is a generated UMIK-1-only long take: the
timeline is built by `long_take` on a schedule scaled down to seconds, and the
UMIK-1's stream is made from it on its own clock, which runs at a known rate off
the playback clock. Every marker sweep reaches it through one fixed room path and
is placed where that clock puts it, over low noise; the capture opens before
playback starts, by a gap its timing does not record.

The clock is fitted from the fit sweeps alone, and every held-out sweep (the
start, the end and one between) is predicted from that fit and scored, band by
band, against tolerances set before the take was made."""

import json

import numpy as np
import pytest

from speaker_correction.audio_device import MEASUREMENT
from speaker_correction.log_sweep import LogSweep, log_sweep_waveform
from speaker_correction.long_take import MarkerSchedule, long_take
from speaker_correction.precheck import STARTING_SUSTAINED_LIMITS, cold_state
from speaker_correction.sweep_markers import SEARCH_S
from speaker_correction.takes import MicInput, write_take
from speaker_correction.timing_tolerances import timing_tolerances
from speaker_correction.umik_only_timing import (
    FAIL,
    INCOMPLETE,
    PASS,
    check_umik_only_timing,
    default_fit,
)

RATE = 48000
FULL_SCALE = 2**23
MARKER = LogSweep(start_hz=100.0, stop_hz=16_000.0, duration_s=0.5, level_dbfs=-24.0)
SECONDS = MarkerSchedule("test-two-second", 2.0)
ROOM = {0: 1.0, 13: -0.45, 61: 0.3, 280: 0.2}
"""The one fixed path from the speakers to the UMIK-1: the direct sound, the
strongest, then reflections."""

TOLERANCES = timing_tolerances(
    {"bass": (20.0, 250.0), "mid": (250.0, 2000.0), "treble": (2000.0, 10000.0)}, 7.5
)
"""Set before the take: 7.5 degrees in every band, 0.1 sample at 10 kHz."""

DRIFT_PPM = 37.0
START = round(0.3 * RATE)
"""The UMIK-1's capture opens 0.3 s before playback starts."""


@pytest.fixture(scope="module")
def built():
    rng = np.random.default_rng(7)
    noise = rng.standard_normal((round(5 * RATE), 2)) * 10 ** (-30 / 20)
    return long_take(
        noise,
        "generated noise -30 dBFS seed 7",
        MARKER,
        SECONDS,
        RATE,
        limits=STARTING_SUSTAINED_LIMITS,
        history=cold_state(RATE),
        lead_s=0.1,
        tail_s=0.4,
    )


def place(stream: np.ndarray, signal: np.ndarray, position: float, pad: int = 512) -> None:
    """Add `signal` to `stream` starting at the fractional `position`
    (band-limited)."""
    whole = int(np.floor(position))
    padded = np.concatenate([np.zeros(pad), signal, np.zeros(pad)])
    spectrum = np.fft.rfft(padded)
    spectrum *= np.exp(-2j * np.pi * np.fft.rfftfreq(len(padded)) * (position - whole))
    piece = np.fft.irfft(spectrum, len(padded))
    stream[whole - pad : whole - pad + len(piece)] += piece


def heard() -> np.ndarray:
    response = np.zeros(max(ROOM) + 1)
    for tap, gain in ROOM.items():
        response[tap] = gain
    return np.convolve(log_sweep_waveform(MARKER, RATE) * 0.05, response)


def umik_stream(plan, *, errors=None, end_at=None, seed=1):
    """The UMIK-1's 24-bit samples: marker `k` at START + frames[k] on a clock
    DRIFT_PPM fast, plus 140.3 samples of travel, plus `errors[id]` samples."""
    errors = errors or {}
    frames = plan.drive_frames + START + RATE
    rng = np.random.default_rng(seed)
    out = rng.standard_normal(frames) * 10 ** (-80 / 20)
    sweep = heard()
    known = {}
    for marker, frame in zip(plan.ids, plan.frames, strict=True):
        position = START + frame * (1 + DRIFT_PPM * 1e-6) + 140.3 + errors.get(marker, 0.0)
        known[marker] = position
        place(out, sweep, position)
    if end_at is not None:
        out = out[:end_at]
    samples = np.clip(np.round(out * FULL_SCALE), -FULL_SCALE, FULL_SCALE - 1)
    return samples.astype(np.int32), known


def write(tmp_path, take_id, built, samples, *, sample_rate=RATE, timing=None):
    manifest, data = tmp_path / "takes.toml", tmp_path / "data"
    write_take(
        take_id,
        position="T0",
        level="listening",
        day="2026-12-05",
        stimulus=built.stimulus,
        portion="training",
        inputs=[
            MicInput(
                role=MEASUREMENT,
                mic="UMIK-1",
                samples=samples,
                sample_rate=sample_rate,
                timing=timing or {"start_frame": 912, "end_frame": 912 + len(samples)},
            )
        ],
        markers=built.plan.table(),
        manifest=manifest,
        data_folder=data,
    )
    return manifest, data


def test_the_default_fit_leaves_the_start_the_end_and_markers_between_held_out(built):
    plan = built.plan
    assert plan.ids == tuple(f"marker{k:02d}" for k in range(6))
    assert default_fit(plan) == ("marker01", "marker03")


def test_a_drifting_umik_only_take_recovers_its_clock_and_passes(tmp_path, built):
    samples, _ = umik_stream(built.plan)
    manifest, data = write(tmp_path, "umik0001", built, samples)

    result = check_umik_only_timing("umik0001", TOLERANCES, manifest=manifest, data_folder=data)

    assert result.verdict == PASS, result.reasons
    assert result.reasons == ()
    assert result.fit == ("marker01", "marker03")
    assert result.held_out == ("marker00", "marker02", "marker04", "marker05")
    assert abs(result.clock.drift_ppm - DRIFT_PPM) < 0.05
    for band in TOLERANCES.bands:
        assert abs(result.band_fits[band.name].drift_ppm - DRIFT_PPM) < 0.05
    assert {r.marker: r.part for r in result.residuals} == {
        "marker00": "start",
        "marker02": "interior",
        "marker04": "interior",
        "marker05": "end",
    }
    for residual in result.residuals:
        assert set(residual.residual_samples) == {"bass", "mid", "treble"}
        assert all(residual.within.values()), residual
        assert max(abs(v) for v in residual.residual_samples.values()) < 0.02, residual
    assert result.coverage == {"start": True, "interior": True, "end": True}
    assert result.flagged == ()
    assert "clock error" in result.caveat.lower() and "travel time" in result.caveat


def test_a_held_out_timing_error_is_detected_in_the_bands_it_exceeds(tmp_path, built):
    samples, _ = umik_stream(built.plan, errors={"marker02": 0.3})
    manifest, data = write(tmp_path, "umik0002", built, samples)

    result = check_umik_only_timing("umik0002", TOLERANCES, manifest=manifest, data_folder=data)

    assert result.verdict == FAIL
    assert abs(result.clock.drift_ppm - DRIFT_PPM) < 0.05
    by_marker = {r.marker: r for r in result.residuals}
    shifted = by_marker["marker02"]
    for band in ("bass", "mid", "treble"):
        assert abs(shifted.residual_samples[band] - 0.3) < 0.02, shifted
    # 0.3 sample is within bass's 4 samples and mid's 0.5, outside treble's 0.1.
    assert shifted.within == {"bass": True, "mid": True, "treble": False}
    assert all(all(by_marker[m].within.values()) for m in ("marker00", "marker04", "marker05"))
    assert any("marker02" in reason and "treble" in reason for reason in result.reasons)


def test_a_capture_that_ends_early_is_incomplete(tmp_path, built):
    plan = built.plan
    samples, _ = umik_stream(plan, end_at=START + plan.frames[-1] - RATE // 4)
    manifest, data = write(tmp_path, "umik0003", built, samples)

    result = check_umik_only_timing("umik0003", TOLERANCES, manifest=manifest, data_folder=data)

    assert result.verdict == INCOMPLETE
    assert [m.marker for m in result.flagged] == ["marker05"]
    assert result.coverage == {"start": True, "interior": True, "end": False}
    assert any("end" in reason for reason in result.reasons)
    end = {r.marker: r for r in result.residuals}["marker05"]
    assert end.status == "missing" and end.residual_samples == {} and end.within == {}


def test_the_report_is_the_json_result_for_the_rig_umik_only_trial(tmp_path, built):
    samples, _ = umik_stream(built.plan)
    manifest, data = write(tmp_path, "umik0004", built, samples)
    result = check_umik_only_timing("umik0004", TOLERANCES, manifest=manifest, data_folder=data)

    report = json.loads(json.dumps(result.report()))

    assert report["name"] == "rig-umik-only"
    assert report["metrics"]["verdict"] == PASS
    assert abs(report["metrics"]["drift_ppm"] - DRIFT_PPM) < 0.05
    assert set(report["metrics"]["worst_residual_samples"]) == {"bass", "mid", "treble"}
    assert report["take_id"] == "umik0004"
    assert report["mic"] == "UMIK-1"
    assert report["fit"] == ["marker01", "marker03"]
    assert report["bands"] == TOLERANCES.rows()
    assert set(report["residuals"]) == {"marker00", "marker02", "marker04", "marker05"}
    assert report["residuals"]["marker02"]["part"] == "interior"
    assert set(report["residuals"]["marker02"]["bands"]["treble"]) == {
        "residual_samples",
        "tolerance_samples",
        "within",
    }
    assert report["coverage"] == {"start": True, "interior": True, "end": True}
    assert report["flagged"] == {}
    assert "travel time" in report["caveat"]
    assert "#143" in report["leaves"]


def test_a_fit_that_leaves_no_independent_marker_is_refused(tmp_path, built):
    samples, _ = umik_stream(built.plan)
    manifest, data = write(tmp_path, "umik0005", built, samples)

    def check(fit):
        return check_umik_only_timing(
            "umik0005", TOLERANCES, fit=fit, manifest=manifest, data_folder=data
        )

    with pytest.raises(ValueError, match="two"):
        check(("marker01",))
    with pytest.raises(ValueError, match="start"):
        check(("marker00", "marker03"))
    with pytest.raises(ValueError, match="end"):
        check(("marker01", "marker05"))
    with pytest.raises(ValueError, match="between"):
        check(("marker01", "marker02", "marker03", "marker04"))
    with pytest.raises(ValueError, match="not a marker"):
        check(("marker01", "marker09"))
    assert check(("marker02", "marker04")).verdict == PASS


def silence(samples: np.ndarray, position: float) -> None:
    """Digital silence over the search window of the marker at `position`."""
    first = round(position - (SEARCH_S + 0.1) * RATE)
    samples[first : round(position + (SEARCH_S + 1.0) * RATE)] = 0


def test_an_input_on_the_playback_clock_or_not_one_channel_at_the_plan_rate_is_refused(
    tmp_path, built
):
    samples, _ = umik_stream(built.plan)
    on_playback = {"start_frame": 912, "end_frame": 912 + len(samples), "playback_starts_at": 0}
    cases = {
        "umik0006": (samples, RATE, on_playback, "playback clock"),
        "umik0007": (samples, 44100, None, "44100 Hz"),
        "umik0008": (np.stack([samples, samples], axis=1), RATE, None, "one channel"),
    }
    for take_id, (stream, rate, timing, match) in cases.items():
        manifest, data = write(
            tmp_path / take_id, take_id, built, stream, sample_rate=rate, timing=timing
        )
        with pytest.raises(ValueError, match=match):
            check_umik_only_timing(take_id, TOLERANCES, manifest=manifest, data_folder=data)


def test_fewer_than_two_fit_sweeps_found_leaves_no_clock_and_is_incomplete(tmp_path, built):
    samples, known = umik_stream(built.plan)
    silence(samples, known["marker01"])
    manifest, data = write(tmp_path, "umik0009", built, samples)

    result = check_umik_only_timing(
        "umik0009", TOLERANCES, fit=("marker01", "marker03"), manifest=manifest, data_folder=data
    )

    assert result.verdict == INCOMPLETE
    assert [m.marker for m in result.flagged] == ["marker01"]
    assert result.clock is None
    assert result.band_fits == {}
    assert any("only 1 fit sweeps found" in reason for reason in result.reasons)
    assert all(r.residual_samples == {} for r in result.residuals)
    report = json.loads(json.dumps(result.report()))
    assert report["metrics"]["drift_ppm"] is None
    assert report["clock"] is None
    assert report["flagged"] == {"marker01": "missing"}


def test_a_band_outside_the_markers_sweep_is_incomplete_and_unscored(tmp_path, built):
    tolerances = timing_tolerances({"mid": (250.0, 2000.0), "air": (18000.0, 20000.0)}, 7.5)
    samples, _ = umik_stream(built.plan)
    manifest, data = write(tmp_path, "umik0010", built, samples)

    result = check_umik_only_timing("umik0010", tolerances, manifest=manifest, data_folder=data)

    assert result.verdict == INCOMPLETE
    assert result.reasons == ("band air holds none of the marker's sweep",)
    assert set(result.band_fits) == {"mid"}
    for residual in result.residuals:
        assert set(residual.residual_samples) == {"mid"} and residual.within == {"mid": True}
    assert result.report()["metrics"]["worst_residual_samples"]["air"] is None


def test_a_missing_held_out_interior_marker_is_flagged_and_incomplete(tmp_path, built):
    samples, known = umik_stream(built.plan)
    silence(samples, known["marker02"])
    manifest, data = write(tmp_path, "umik0011", built, samples)

    result = check_umik_only_timing("umik0011", TOLERANCES, manifest=manifest, data_folder=data)

    assert result.verdict == INCOMPLETE
    assert [(m.marker, m.status) for m in result.flagged] == [("marker02", "missing")]
    assert result.reasons == ("marker02 is missing",)
    assert result.coverage == {"start": True, "interior": True, "end": True}
    by_marker = {r.marker: r for r in result.residuals}
    assert by_marker["marker02"].residual_samples == {}
    assert all(by_marker["marker04"].within.values())
