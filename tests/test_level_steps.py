"""How much the acoustic level rises for each step of drive in the level check (#162,
D-22, P-28).

The takes are generated: each step of a burst series (500 Hz, below the crossover)
and of a music-shaped noise series (the tweeter portion, above it) is recorded
through the in-memory fake with a measurement mic on the AudioBox (the playback
clock), whose samples are the left speaker's drive at a known playback gain, a
known delay and a little noise. Where a test asks for it the speaker turns its gain
down by 2 dB from a given step on, as a limiter would. The calibrated pressure is
built from the recording directly, in the representation `calibrate_umik_take`
returns: no calibration file is read. Nothing here plays or records."""

import dataclasses
import math

import numpy as np
import pytest

from speaker_correction.audio_device import (
    AUDIOBOX,
    MEASUREMENT,
    FakeAudioDevice,
    InputIdentity,
    ScriptedInput,
)
from speaker_correction.burst_stimulus import (
    BurstTrain,
    burst_train_stimulus,
    record_burst_train_take,
)
from speaker_correction.level_check_noise import (
    level_check_noise,
    record_level_check_take,
    tweeter_level_check_steps,
)
from speaker_correction.level_steps import (
    BURST,
    CLIPPED,
    MEASURED,
    MISSING,
    NOISE,
    UNUSABLE,
    LevelStepTake,
    measure_level_steps,
)
from speaker_correction.measurement import xlr_setup
from speaker_correction.playback import PlaybackSession
from speaker_correction.playback_grid import prepare_playback_grid_take
from speaker_correction.precheck import STARTING_SUSTAINED_LIMITS, cold_state
from speaker_correction.repeat_difference import GAIN_KEY
from speaker_correction.takes import load_take, write_take
from speaker_correction.tone_burst import ToneBurst
from speaker_correction.umik_take import CalibratedUmikTake

RATE = 48000
LIMITS = STARTING_SUSTAINED_LIMITS
FULL = 2**23
PLAYBACK_FRAME = 300
"""The recording's frame at which playback began."""
DELAY = 150
"""Frames from a drive frame leaving to its sound at the mic, on the playback grid."""
MIC_GAIN = 0.1
"""The mic's full scale per drive full scale: -20 dB."""
PA_PER_FULL_SCALE = 10.0
NOISE_DBFS = -110.0
BURST_LEVELS = (-30.0, -27.0, -24.0, -21.0)
SHORTFALL_DB = 2.0


@pytest.fixture
def folders(tmp_path):
    data = tmp_path / "data"
    manifest = tmp_path / "rig" / "takes.toml"
    manifest.parent.mkdir()
    manifest.write_text("# The take manifest, for a test.\n", encoding="utf-8")
    return data, manifest


def mic_samples(drive, *, gain_db=0.0, seed=0):
    """The mic's recording as 24-bit integers, as long as the drive (its silent tail
    covers the delay): the left speaker's drive DELAY frames after playback began at
    PLAYBACK_FRAME, at MIC_GAIN and `gain_db` more, with
    white noise at NOISE_DBFS."""
    frames = len(drive)
    out = np.zeros(frames)
    start = PLAYBACK_FRAME + DELAY
    out[start:] = MIC_GAIN * 10 ** (gain_db / 20) * drive[: frames - start, 0]
    rng = np.random.default_rng(seed)
    out += 10 ** (NOISE_DBFS / 20) * rng.standard_normal(frames)
    return np.clip(np.rint(out * FULL), -FULL, FULL - 1).astype(np.int32)


def session_for(drive, **mic):
    box = InputIdentity(role=MEASUREMENT, device=AUDIOBOX, channel=0, mic="", clock=AUDIOBOX)
    device = FakeAudioDevice(
        [ScriptedInput(box, mic_samples(drive, **mic))],
        output_channels=2,
        playback_frame=PLAYBACK_FRAME,
    )
    return PlaybackSession(device, limits=LIMITS, clock=lambda: 0.0)


def burst_take(folders, take_id, step, level_dbfs, *, frequency=500.0, series=None, **mic):
    data, manifest = folders
    train = BurstTrain(
        burst=ToneBurst(frequency_hz=frequency, duration_s=0.1, level_dbfs=level_dbfs),
        count=2,
        rest_s=0.3,
    )
    made = burst_train_stimulus(
        train,
        RATE,
        series=series or "lc-500hz-left",
        step=step,
        limits=LIMITS,
        history=cold_state(RATE),
        speakers=("left",),
        lead_s=0.02,
        tail_s=0.05,
    )
    return record_burst_train_take(
        made,
        take_id=take_id,
        session=session_for(made.drive, **mic),
        setup=xlr_setup(channel=0),
        position="T0",
        level=f"{level_dbfs:g} dBFS",
        day="2026-12-06",
        portion="training",
        manifest=manifest,
        data_folder=data,
    )


NOISE_STEPS = tweeter_level_check_steps(
    "lc-tweeter-left", start_dbfs=-36.0, stop_dbfs=-27.0, step_db=3.0, duration_s=0.6
)


def noise_take(folders, take_id, step, **mic):
    data, manifest = folders
    made = level_check_noise(
        step,
        RATE,
        limits=LIMITS,
        history=cold_state(RATE),
        speakers=("left",),
        lead_s=0.02,
        tail_s=0.05,
    )
    return record_level_check_take(
        made,
        take_id=take_id,
        session=session_for(made.drive, **mic),
        setup=xlr_setup(channel=0),
        position="T0",
        level=f"{step.noise.level_dbfs:g} dBFS",
        day="2026-12-06",
        portion="training",
        manifest=manifest,
        data_folder=data,
    )


def calibrated(folders, take_id, *, scale=PA_PER_FULL_SCALE, units="Pa", usable=None):
    """The take's measurement input on the playback grid and its pressure over the
    grid's whole valid span, as `calibrate_umik_take` gives it."""
    data, manifest = folders
    grid = prepare_playback_grid_take(take_id, manifest=manifest, data_folder=data)
    first, end = grid.valid
    counts = grid.segment(first, end)
    samples = (counts / FULL * scale).reshape(-1, 1)
    samples.flags.writeable = False
    pressure = CalibratedUmikTake(
        take_id=take_id,
        role=MEASUREMENT,
        samples=samples,
        sample_rate=RATE,
        units=units,
        pa_per_full_scale=scale if units == "Pa" else None,
        grid="playback",
        usable_span=usable or (0, len(samples)),
        correction_band_hz=(20.0, 20_000.0),
        sensitivity_db=None,
        estimate=None,
    )
    return LevelStepTake(grid=grid, pressure=pressure)


def measure(folders, take_ids, **kwargs):
    data, manifest = folders
    takes = [calibrated(folders, t) for t in take_ids]
    return measure_level_steps(
        takes, delay_frames=DELAY, manifest=manifest, data_folder=data, **kwargs
    )


def burst_series(folders, *, shortfall_from=None, prefix="b"):
    ids = []
    for n, level in enumerate(BURST_LEVELS, start=1):
        gain = -SHORTFALL_DB if shortfall_from is not None and n >= shortfall_from else 0.0
        ids.append(burst_take(folders, f"{prefix}{n}", n, level, gain_db=gain))
    return ids


def noise_series(folders, *, shortfall_from=None, prefix="n"):
    ids = []
    for step in NOISE_STEPS:
        gain = -SHORTFALL_DB if shortfall_from is not None and step.step >= shortfall_from else 0.0
        ids.append(noise_take(folders, f"{prefix}{step.step}", step, gain_db=gain))
    return ids


def spl(rms_pa):
    return 20 * math.log10(rms_pa / 20e-6)


def test_a_one_for_one_burst_series_rises_as_much_at_the_mic_as_in_the_drive(folders):
    ids = burst_series(folders)

    report = measure(folders, ids)

    [series] = report.series
    assert (series.kind, series.series, series.route) == (BURST, "lc-500hz-left", "left")
    assert series.frequency_hz == 500.0
    assert [s.take_id for s in series.steps] == ids
    assert series.missing_steps == ()
    assert series.first_shortfall is None
    first, *rest = series.steps
    assert first.status == MEASURED
    assert first.drive_rms_dbfs == pytest.approx(-30.0, abs=0.01)
    expected = spl(MIC_GAIN * 10 ** (-30 / 20) * PA_PER_FULL_SCALE)
    assert first.spl_rms_db == pytest.approx(expected, abs=0.01)
    assert first.spl_peak_db == pytest.approx(expected + 3.01, abs=0.05)
    assert first.playback_gain_db == pytest.approx(expected + 30.0, abs=0.01)
    assert first.input_change_db is None and first.against is None
    for previous, step in zip(series.steps, rest, strict=False):
        assert step.status == MEASURED
        assert step.against == previous.take_id
        assert step.input_change_db == pytest.approx(3.0, abs=0.01)
        assert step.output_change_db == pytest.approx(3.0, abs=0.01)
        assert abs(step.shortfall_db) < 0.01
        assert step.in_step


def test_a_one_for_one_noise_series_rises_as_much_at_the_mic_as_in_the_drive(folders):
    ids = noise_series(folders)

    report = measure(folders, ids)

    [series] = report.series
    assert (series.kind, series.series, series.route) == (NOISE, "lc-tweeter-left", "left")
    assert series.band_hz == (2600.0, 15700.0)
    assert [s.step for s in series.steps] == [1, 2, 3, 4]
    for step in series.steps[1:]:
        assert step.status == MEASURED
        assert step.input_change_db == pytest.approx(3.0, abs=0.01)
        assert step.output_change_db == pytest.approx(3.0, abs=0.01)
        assert step.in_step
    assert series.first_shortfall is None


@pytest.mark.parametrize("kind", [BURST, NOISE])
def test_an_injected_2_db_gain_reduction_is_recovered_at_its_step(folders, kind):
    ids = (burst_series if kind == BURST else noise_series)(folders, shortfall_from=3)

    report = measure(folders, ids)

    [series] = report.series
    by_step = {s.step: s for s in series.steps}
    assert by_step[2].shortfall_db == pytest.approx(0.0, abs=0.02)
    assert by_step[3].status == MEASURED
    assert by_step[3].input_change_db == pytest.approx(3.0, abs=0.01)
    assert by_step[3].output_change_db == pytest.approx(1.0, abs=0.02)
    assert by_step[3].shortfall_db == pytest.approx(SHORTFALL_DB, abs=0.02)
    assert not by_step[3].in_step
    assert by_step[4].shortfall_db == pytest.approx(0.0, abs=0.02)
    assert series.first_shortfall is by_step[3]


def clipped_copy(folders, source, take_id):
    """Take `source` written again as `take_id` with its loudest sample on the rail,
    as the live capture guard would have stopped it."""
    data, manifest = folders
    take = load_take(source, manifest=manifest, data_folder=data)
    item = take.input(MEASUREMENT)
    counts = np.array(item.samples)
    counts[int(np.argmax(np.abs(counts)))] = FULL - 1
    write_take(
        take_id,
        position=take.position,
        level=take.level,
        day=take.day,
        stimulus=take.stimulus,
        portion=take.portion.value,
        capture=dict(take.capture),
        inputs=[dataclasses.replace(item, samples=counts, file=None, sha256=None)],
        drive=take.drive,
        manifest=manifest,
        data_folder=data,
    )
    return take_id


def test_a_clipped_step_is_unusable_not_a_shortfall_and_the_next_compares_with_the_last_usable(
    folders,
):
    ids = [
        burst_take(folders, "b1", 1, -30.0),
        clipped_copy(folders, burst_take(folders, "b2-clean", 2, -27.0), "b2"),
        burst_take(folders, "b3", 3, -24.0),
    ]

    report = measure(folders, ids)

    [series] = report.series
    one, two, three = series.steps
    assert two.status == CLIPPED
    assert two.clipped_frames == 1
    assert two.output_change_db is None and two.shortfall_db is None
    assert two.in_step is None
    assert "clipped" in two.problems[0]
    assert three.against == "b1"
    assert three.input_change_db == pytest.approx(6.0, abs=0.01)
    assert three.output_change_db == pytest.approx(6.0, abs=0.01)
    assert series.first_shortfall is None
    assert series.unusable_steps == (two,)


def test_frames_missing_from_the_pressure_make_the_step_missing(folders):
    data, manifest = folders
    ids = [burst_take(folders, f"b{n}", n, lv) for n, lv in ((1, -30.0), (2, -27.0))]
    takes = [calibrated(folders, ids[0]), calibrated(folders, ids[1], usable=(0, 2000))]

    report = measure_level_steps(takes, delay_frames=DELAY, manifest=manifest, data_folder=data)

    [_, two] = report.series[0].steps
    assert two.status == MISSING
    assert two.missing_frames > 0
    assert two.input_change_db is None


def test_a_step_never_recorded_is_reported_missing_and_playback_order_is_kept(folders):
    ids = [
        burst_take(folders, "b4", 4, -21.0),
        burst_take(folders, "b1", 1, -30.0),
        burst_take(folders, "b2", 2, -27.0),
    ]

    report = measure(folders, ids)

    [series] = report.series
    assert [s.take_id for s in series.steps] == ["b4", "b1", "b2"]
    assert series.missing_steps == (3,)
    assert any("step 1 played after step 4" in p for p in series.problems)
    assert series.steps[1].against == "b4"
    assert series.steps[1].input_change_db == pytest.approx(-9.0, abs=0.01)
    assert series.steps[1].output_change_db == pytest.approx(-9.0, abs=0.01)


def test_series_are_kept_apart_by_speaker_series_and_stimulus(folders):
    bursts = burst_series(folders)
    noise = noise_series(folders)
    other = [
        burst_take(folders, "c1", 1, -30.0, frequency=1000.0, series="lc-1khz-left"),
        burst_take(folders, "c2", 2, -27.0, frequency=1000.0, series="lc-1khz-left"),
    ]
    order = [bursts[0], noise[0], other[0], bursts[1], noise[1], other[1]]

    report = measure(folders, order)

    assert [s.take_id for s in report.steps] == order
    assert [(s.series, s.kind) for s in report.series] == [
        ("lc-500hz-left", BURST),
        ("lc-tweeter-left", NOISE),
        ("lc-1khz-left", BURST),
    ]
    assert report.series[2].frequency_hz == 1000.0
    for series in report.series:
        assert series.steps[1].against == series.steps[0].take_id
        assert series.steps[1].input_change_db == pytest.approx(3.0, abs=0.01)


def test_a_step_with_another_burst_frequency_in_the_series_is_not_like_for_like(folders):
    ids = [
        burst_take(folders, "b1", 1, -30.0),
        burst_take(folders, "b2", 2, -27.0, frequency=1000.0),
        burst_take(folders, "b3", 3, -24.0),
    ]

    report = measure(folders, ids)

    [series] = report.series
    two = series.steps[1]
    assert two.status == UNUSABLE
    assert "like for like" in two.problems[0]
    assert series.steps[2].against == "b1"


def test_a_changed_calibration_constant_is_not_fixed_gain(folders):
    data, manifest = folders
    ids = burst_series(folders)
    takes = [calibrated(folders, t) for t in ids]
    takes[2] = calibrated(folders, ids[2], scale=12.0)

    report = measure_level_steps(takes, delay_frames=DELAY, manifest=manifest, data_folder=data)

    three = report.series[0].steps[2]
    assert three.status == UNUSABLE
    assert "pascals of full scale" in three.problems[0]
    assert report.series[0].steps[3].against == ids[1]


def test_pressure_not_in_pascals_or_of_another_take_is_unusable(folders):
    data, manifest = folders
    ids = burst_series(folders)[:3]
    takes = [
        calibrated(folders, ids[0]),
        calibrated(folders, ids[1], units="relative"),
        dataclasses.replace(calibrated(folders, ids[2]), grid=calibrated(folders, ids[0]).grid),
    ]

    report = measure_level_steps(takes, delay_frames=DELAY, manifest=manifest, data_folder=data)

    _, two, three = report.steps
    assert two.status == UNUSABLE and "pascals" in two.problems[0]
    assert three.status == UNUSABLE and "b1" in three.problems[0]


def test_a_take_whose_stimulus_is_not_a_level_check_step_is_unusable_outside_any_series(
    folders,
):
    data, manifest = folders
    [b1] = [burst_take(folders, "b1", 1, -30.0)]
    take = load_take(b1, manifest=manifest, data_folder=data)
    write_take(
        "x1",
        position=take.position,
        level=take.level,
        day=take.day,
        stimulus="log-sweep 20 20000",
        portion=take.portion.value,
        capture=dict(take.capture),
        inputs=list(take.inputs),
        drive=take.drive,
        manifest=manifest,
        data_folder=data,
    )

    report = measure(folders, [b1, "x1"])

    x1 = report.steps[1]
    assert x1.status == UNUSABLE and x1.series is None
    assert "not a level-check step" in x1.problems[0]
    assert [len(s.steps) for s in report.series] == [1]


def test_the_report_describes_each_series_and_gives_a_result(folders):
    ids = burst_series(folders, shortfall_from=3)

    report = measure(folders, ids)

    text = report.describe()
    assert "lc-500hz-left" in text and "b3" in text and "short by 2.00 dB" in text
    result = report.result()
    assert result["units"]["spl_rms_db"] == "dB SPL"
    [series] = result["series"]
    assert series["first_shortfall"] == "b3"
    assert series["steps"][2]["shortfall_db"] == pytest.approx(2.0, abs=0.02)


def gained_copy(folders, source, take_id, gain):
    """Take `source` written again as `take_id` with a capture entry naming the
    mic's gain, as a manifest records it (`repeat_difference.GAIN_KEY`)."""
    data, manifest = folders
    take = load_take(source, manifest=manifest, data_folder=data)
    write_take(
        take_id,
        position=take.position,
        level=take.level,
        day=take.day,
        stimulus=take.stimulus,
        portion=take.portion.value,
        capture={**take.capture, GAIN_KEY: gain},
        inputs=list(take.inputs),
        drive=take.drive,
        manifest=manifest,
        data_folder=data,
    )
    return take_id


def test_an_unusable_first_step_is_never_the_reference_for_like_for_like_or_fixed_gain(
    folders,
):
    data, manifest = folders
    ids = [
        gained_copy(folders, source, f"g{n}", "18 dB")
        for n, source in enumerate(burst_series(folders), start=1)
    ]
    takes = [calibrated(folders, ids[0], units="relative")]
    takes += [calibrated(folders, t) for t in ids[1:]]

    report = measure_level_steps(takes, delay_frames=DELAY, manifest=manifest, data_folder=data)

    [series] = report.series
    one, two, three, four = series.steps
    assert one.status == UNUSABLE and "pascals" in one.problems[0]
    assert two.status == MEASURED and two.against is None
    for previous, step in ((two, three), (three, four)):
        assert step.status == MEASURED, step.problems
        assert step.against == previous.take_id
        assert step.input_change_db == pytest.approx(3.0, abs=0.01)
        assert step.in_step
    assert series.in_step_through is four
    assert series.in_step_throughout
    assert series.describe().endswith("  in step throughout")


def test_a_gain_changed_after_an_unusable_first_step_is_still_not_fixed_gain(folders):
    data, manifest = folders
    sources = burst_series(folders)
    gains = ("18 dB", "18 dB", "18 dB", "24 dB")
    ids = [
        gained_copy(folders, source, f"g{n}", gain)
        for n, (source, gain) in enumerate(zip(sources, gains, strict=True), start=1)
    ]
    takes = [calibrated(folders, ids[0], units="relative")]
    takes += [calibrated(folders, t) for t in ids[1:]]

    report = measure_level_steps(takes, delay_frames=DELAY, manifest=manifest, data_folder=data)

    four = report.series[0].steps[3]
    assert four.status == UNUSABLE
    assert "capture gain '24 dB', step 3's '18 dB'" in four.problems[0]


def test_a_series_whose_last_step_is_clipped_is_in_step_only_up_to_the_step_before(folders):
    ids = [
        burst_take(folders, "b1", 1, -30.0),
        burst_take(folders, "b2", 2, -27.0),
        clipped_copy(folders, burst_take(folders, "b3-clean", 3, -24.0), "b3"),
    ]

    report = measure(folders, ids)

    [series] = report.series
    assert series.first_shortfall is None
    assert series.in_step_through is series.steps[1]
    assert not series.in_step_throughout
    text = series.describe()
    assert "in step throughout" not in text
    assert text.endswith("  in step up to step 2 (b2); step 3 not read")
    [result] = report.result()["series"]
    assert result["in_step_through"] == "b2"
    assert result["in_step_throughout"] is False


def test_a_series_that_skips_a_step_number_is_not_in_step_throughout(folders):
    ids = [
        burst_take(folders, "b1", 1, -30.0),
        burst_take(folders, "b2", 2, -27.0),
        burst_take(folders, "b4", 4, -21.0),
    ]

    report = measure(folders, ids)

    [series] = report.series
    assert series.missing_steps == (3,)
    assert series.first_shortfall is None
    assert series.in_step_through is series.steps[2]
    assert not series.in_step_throughout
    text = series.describe()
    assert "in step throughout" not in text
    assert text.endswith("  in step up to step 4 (b4); step 3 not read")
    [result] = report.result()["series"]
    assert result["in_step_throughout"] is False
    assert result["not_read"] == []
    assert result["not_recorded"] == [3]


def test_a_series_with_no_usable_step_compares_no_step(folders):
    data, manifest = folders
    ids = burst_series(folders)[:3]
    takes = [calibrated(folders, t, units="relative") for t in ids]

    report = measure_level_steps(takes, delay_frames=DELAY, manifest=manifest, data_folder=data)

    [series] = report.series
    assert all(s.status == UNUSABLE for s in series.steps)
    assert series.first_shortfall is None
    assert series.in_step_through is None
    assert not series.in_step_throughout
    assert series.describe().endswith("  no step compared")
    [result] = report.result()["series"]
    assert result["in_step_through"] is None
    assert result["in_step_throughout"] is False


def test_a_series_of_one_usable_step_compares_no_step(folders):
    report = measure(folders, [burst_take(folders, "b1", 1, -30.0)])

    [series] = report.series
    assert series.in_step_through is None
    assert not series.in_step_throughout
    assert series.describe().endswith("  no step compared")
