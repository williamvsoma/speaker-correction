"""Both speakers receive a checked wake signal before each take (P-25, P-27, D-29).

The wake step plays in front of the take's own drive: the commissioned wake signal on
both speakers, the wait, and an awake check on each speaker alone, read off the
UMIK-1 against `wake.awake_threshold_db_spl`. Capture runs and the level and capture
guards are armed from its first sample, and the take's analysis span starts after it.

Every capture here is generated from the drive: each speaker's sound (a known
pressure per unit of drive, or none for a speaker in standby) delayed by the device
latency, over a 35 dB SPL noise floor, as 24-bit codes. Nothing plays or records:
the device is the in-memory fake on a fake clock.
"""

import math

import numpy as np
import pytest

from speaker_correction.audio_device import (
    AUDIOBOX,
    MEASUREMENT,
    UMIK_1,
    Captured,
    FakeAudioDevice,
    FakeClock,
    InputIdentity,
    Opened,
    Played,
    ScriptedInput,
    Stopped,
)
from speaker_correction.fixed_level import SignalRefused, rms_level_dbfs
from speaker_correction.level_guard import ExpectedRange, LevelGuard, Sensitivity, WakeRange
from speaker_correction.measurement import TakeFailed, quantize_drive, record_take, two_mic_setup
from speaker_correction.playback import PlaybackSession
from speaker_correction.precheck import STARTING_SUSTAINED_LIMITS, cold_state, played, precheck
from speaker_correction.stop_latch import StopLatch
from speaker_correction.takes import DRIVE_FULL_SCALE, manifest_entry
from speaker_correction.wake import (
    AWAKE_LEFT,
    AWAKE_RIGHT,
    CHECK_GAP_S,
    KEYS,
    SETTLE,
    WAKE,
    WakeRefused,
    WakeSettings,
    read_wake,
    wake_section,
)

FS = 48000
REFERENCE_PA = 20e-6
K_PA_PER_FS = REFERENCE_PA * 10 ** (115 / 20)
PA_PER_UNIT = 0.25
"""Pascals at the mic per unit of drive: a playback gain of 81.94 dB."""
LATENCY = 1440
FLOOR_DB_SPL = 35.0
CEILING = 100.0
LOW, HIGH, CREST = 79.0, 85.0, 15.0
WAKE_HIGH = 96.5
WAKE_SOLO_HIGH = 86.0
WAKE_CREST = 10.0
"""The wake bounds commissioning would read off this fixture: each part's highest
playback gain plus 3 dB. On both speakers, over the wake signal and the wait, 93.2 dB
(in windows holding little of the wake signal); on one speaker, over its awake check
and the gap after it, 82.5 dB (with a 1 s wake signal; with 0.5 s a check and its
gap are one window long and no window lies wholly inside them)."""
THRESHOLD = 45.0
BLOCK = 2400

WAKE_SWEEP = "log-sweep start_hz=200.0 stop_hz=2000.0 duration_s=0.5 fade_s=0.05"
SETTINGS = WakeSettings(
    stimulus=WAKE_SWEEP, level_dbfs_rms=-36.0, wait_s=1.5, awake_threshold_db_spl=THRESHOLD
)
"""A quiet wake: each speaker's check reads about 46 dB SPL above the 35 dB floor."""

UMIK = InputIdentity(role="umik", device=UMIK_1, channel=0, mic="", clock=UMIK_1)
BOX = InputIdentity(role="box", device=AUDIOBOX, channel=0, mic="", clock=AUDIOBOX)


def measured_text(**values):
    lines = ["[wake]"]
    for key, value in values.items():
        lines.append(f"{key} = {value!r}" if not isinstance(value, str) else f'{key} = "{value}"')
    return "\n".join(lines) + "\n"


ALL = {
    "stimulus": WAKE_SWEEP,
    "level_dbfs_rms": -36.0,
    "wait_s": 1.5,
    "awake_threshold_db_spl": THRESHOLD,
}


def take_drive(level_dbfs=-30.0, seconds=3.0, seed=1):
    """White noise on the left speaker, the right silent, on the 24-bit grid."""
    frames = round(seconds * FS)
    noise = np.random.default_rng(seed).normal(size=frames)
    left = 10 ** (level_dbfs / 20) * noise / np.sqrt(np.mean(noise**2))
    return quantize_drive(np.stack([left, np.zeros(frames)], axis=1)) / DRIVE_FULL_SCALE


def section(settings=SETTINGS, history=None):
    return wake_section(
        settings,
        FS,
        limits=STARTING_SUSTAINED_LIMITS,
        history=cold_state(FS, 2) if history is None else history,
    )


def capture(full, *, left=1.0, right=1.0, wake_gain=None, extra=None, seed=7, latency=LATENCY):
    """The UMIK-1's codes for `full` played: each speaker's sound times its factor
    (0 for a speaker in standby), `wake_gain` on both during the frames before it
    names, plus `extra` pascals, delayed by the latency, over the noise floor."""
    sound = PA_PER_UNIT * (left * full[:, 0] + right * full[:, 1])
    if wake_gain is not None:
        frames, gain = wake_gain
        sound[:frames] *= gain
    if extra is not None:
        sound = sound + extra
    sound = np.concatenate([np.zeros(latency), sound])[: len(full)]
    floor = REFERENCE_PA * 10 ** (FLOOR_DB_SPL / 20)
    pa = sound + floor * np.random.default_rng(seed).normal(size=len(full))
    top = 2**23 - 1
    return np.clip(np.rint(pa / K_PA_PER_FS * 2**23), -top - 1, top).astype(np.int32)


def box_noise(frames, seed=11):
    return np.rint(4 * np.random.default_rng(seed).normal(size=frames)).astype(np.int32)


def fake(codes, clock, interrupt_at=None):
    return FakeAudioDevice(
        [
            ScriptedInput(UMIK, codes, interrupt_at=interrupt_at, reason="unplugged"),
            ScriptedInput(BOX, box_noise(len(codes))),
        ],
        output_channels=2,
        clock=clock,
    )


def guard(*, wake=True, speakers="left", latency=LATENCY):
    sensitivity = Sensitivity(
        k_pa_per_fs=K_PA_PER_FS,
        source="calibration.k_pa_per_fs",
        serial="7012345",
        calibration_sha256="0" * 64,
        sensitivity_db=-1.378,
    )
    return LevelGuard(
        mode="unattended",
        ceiling_db_spl_peak=CEILING,
        expected=ExpectedRange("noise", speakers, ("T0",), LOW, HIGH, CREST, ("c1", "c2")),
        sensitivity=sensitivity,
        latency_frames=latency,
        wake=(
            {
                "both": WakeRange("both", ("T0",), WAKE_HIGH, WAKE_CREST, ("w1",)),
                "left": WakeRange("left", ("T0",), WAKE_SOLO_HIGH, WAKE_CREST, ("w2",)),
                "right": WakeRange("right", ("T0",), WAKE_SOLO_HIGH, WAKE_CREST, ("w3",)),
            }
            if wake
            else None
        ),
        stimulus="noise",
        speakers=speakers,
        position="T0",
    )


def record(tmp_path, device, clock, drive, wake, armed, take_id="t0001", latch=None):
    return record_take(
        drive,
        take_id=take_id,
        session=PlaybackSession(device, limits=STARTING_SUSTAINED_LIMITS, clock=clock),
        setup=two_mic_setup(),
        position="T0",
        level="quiet",
        day="2026-12-05",
        stimulus="noise-left-seed1",
        portion="training",
        block_frames=BLOCK,
        guard=armed,
        wake=wake,
        stop_latch=latch or StopLatch(tmp_path / "data" / "stop.json"),
        manifest=tmp_path / "takes.toml",
        data_folder=tmp_path / "data",
    )


@pytest.fixture
def manifest(tmp_path):
    path = tmp_path / "takes.toml"
    path.write_text("# test manifest\n", encoding="utf-8")
    return path


# --- The settings come from commissioning -----------------------------------


def test_the_four_settings_are_read_from_the_measured_values(tmp_path):
    measured = tmp_path / "measured.toml"
    measured.write_text(measured_text(**ALL), encoding="utf-8")
    assert read_wake(measured) == SETTINGS


@pytest.mark.parametrize("missing", list(ALL))
def test_a_missing_setting_refuses_the_wake_and_names_the_key(tmp_path, missing):
    measured = tmp_path / "measured.toml"
    measured.write_text(
        measured_text(**{k: v for k, v in ALL.items() if k != missing}), encoding="utf-8"
    )
    with pytest.raises(WakeRefused, match=f"wake.{missing}"):
        read_wake(measured)


def test_the_rig_has_not_committed_the_wake_settings_yet():
    with pytest.raises(WakeRefused) as refused:
        read_wake()
    for key in KEYS:
        assert key in str(refused.value)


@pytest.mark.parametrize(
    "stimulus",
    [
        "pink-noise duration_s=0.5",
        "log-sweep start_hz=200 stop_hz=2000 duration_s=0.5",
        "log-sweep start_hz=200 stop_hz=2000 duration_s=0.5 fade_s=0.05 level_dbfs=-30",
        "log-sweep start_hz=x stop_hz=2000 duration_s=0.5 fade_s=0.05",
        "",
        "   ",
    ],
)
def test_a_wake_stimulus_that_is_not_a_sweep_shape_is_refused(tmp_path, stimulus):
    measured = tmp_path / "measured.toml"
    measured.write_text(measured_text(**{**ALL, "stimulus": stimulus}), encoding="utf-8")
    with pytest.raises(WakeRefused):
        read_wake(measured)


def test_a_negative_wait_or_a_threshold_that_is_no_number_is_refused(tmp_path):
    measured = tmp_path / "measured.toml"
    measured.write_text(measured_text(**{**ALL, "wait_s": -1.0}), encoding="utf-8")
    with pytest.raises(WakeRefused, match="wait_s"):
        read_wake(measured)
    measured.write_text(measured_text(**{**ALL, "awake_threshold_db_spl": "loud"}), "utf-8")
    with pytest.raises(WakeRefused, match="awake_threshold_db_spl"):
        read_wake(measured)


# --- The wake section: wake, wait, a check on each speaker -------------------


def test_the_section_wakes_both_speakers_waits_then_checks_each_alone():
    made = section()
    drive = made.drive
    length = round(0.5 * FS)
    wait = round(1.5 * FS)
    gap = round(CHECK_GAP_S * FS)
    assert made.parts == {
        WAKE: (0, length),
        SETTLE: (length, length + wait),
        AWAKE_LEFT: (length + wait, 2 * length + wait),
        AWAKE_RIGHT: (2 * length + wait + gap, 3 * length + wait + gap),
    }
    assert drive.shape == (3 * length + wait + 2 * gap, 2)
    assert not drive.flags.writeable
    np.testing.assert_array_equal(quantize_drive(drive) / DRIVE_FULL_SCALE, drive)
    wake = drive[:length]
    for channel in (0, 1):  # the configured signal at its fixed level on both speakers
        assert rms_level_dbfs(wake[:, channel]) == pytest.approx(-36.0, abs=1e-3)
    np.testing.assert_array_equal(wake[:, 0], wake[:, 1])
    assert not np.any(drive[length : length + wait])  # the wait is silent
    left = drive[slice(*made.parts[AWAKE_LEFT])]
    right = drive[slice(*made.parts[AWAKE_RIGHT])]
    np.testing.assert_array_equal(left[:, 0], wake[:, 0])
    assert not np.any(left[:, 1])
    np.testing.assert_array_equal(right[:, 1], wake[:, 1])
    assert not np.any(right[:, 0])
    assert not np.any(drive[made.parts[AWAKE_LEFT][1] : made.parts[AWAKE_RIGHT][0]])
    assert not np.any(drive[made.parts[AWAKE_RIGHT][1] :])


def test_the_section_passes_the_pre_check_and_carries_the_history_on():
    history = cold_state(FS, 2)
    made = section(history=history)
    assert precheck(made.drive, FS, STARTING_SUSTAINED_LIMITS, history).plays
    assert made.verdict.projected == played(history, made.drive, FS)


def test_a_wake_signal_above_the_limits_is_refused_before_it_can_play():
    with pytest.raises(SignalRefused):
        section(WakeSettings(WAKE_SWEEP, 0.0, 1.5, THRESHOLD))


def test_the_wake_needs_both_speakers():
    with pytest.raises(WakeRefused, match="both speakers"):
        section(history=cold_state(FS, 1))


# --- A take with its wake step ----------------------------------------------


def test_an_awake_pair_starts_the_take_after_the_wake_and_records_the_evidence(tmp_path, manifest):
    made = section()
    drive = take_drive()
    full = np.concatenate([made.drive, drive])
    clock = FakeClock(0.0)
    device = fake(capture(full), clock)

    assert record(tmp_path, device, clock, drive, made, guard()) == "t0001"

    # Capture runs before the first wake sample: the inputs open, then one drive
    # plays, the wake step first and the take right after it.
    kinds = [type(entry) for entry in device.log]
    assert kinds.index(Opened) < kinds.index(Played)
    assert kinds.count(Played) == 1
    np.testing.assert_array_equal(device.played[0], full)
    entry = manifest_entry("t0001", manifest=manifest)
    playback = entry["drive"]["playback"]
    start = playback["start_frame"]
    for name, (first, end) in made.parts.items():
        assert playback[f"{name}_start_frame"] == start + first
        assert playback[f"{name}_end_frame"] == start + end
    assert playback["analysis_start_frame"] == start + made.frames
    assert playback["analysis_end_frame"] == start + len(full)
    # The wake and settling frames fall before the analysis span.
    assert playback["settle_end_frame"] < playback["analysis_start_frame"]
    assert playback["awake_right_end_frame"] < playback["analysis_start_frame"]
    capture_table = entry["capture"]
    assert capture_table["wake_stimulus"] == WAKE_SWEEP
    assert capture_table["wake_level_dbfs_rms"] == -36.0
    assert capture_table["wake_wait_s"] == 1.5
    assert capture_table["wake_awake_threshold_db_spl"] == THRESHOLD
    expected = 20 * math.log10(PA_PER_UNIT / REFERENCE_PA) - 36.0
    for speaker in ("left", "right"):
        assert capture_table[f"wake_{speaker}_db_spl"] == pytest.approx(expected, abs=0.5)
    assert capture_table["level_guard_wake_both_gain_high_db"] == WAKE_HIGH
    assert capture_table["level_guard_wake_left_gain_high_db"] == WAKE_SOLO_HIGH
    assert capture_table["level_guard_wake_right_gain_high_db"] == WAKE_SOLO_HIGH
    assert capture_table["frames"] == len(full)


@pytest.mark.parametrize(
    ("left", "right", "asleep"),
    [(1.0, 0.0, ("right",)), (0.0, 1.0, ("left",)), (0.0, 0.0, ("left", "right"))],
)
def test_a_speaker_that_stays_asleep_holds_the_take_and_is_named(
    tmp_path, manifest, left, right, asleep
):
    made = section()
    drive = take_drive()
    full = np.concatenate([made.drive, drive])
    clock = FakeClock(0.0)
    device = fake(capture(full, left=left, right=right), clock)
    latch = StopLatch(tmp_path / "data" / "stop.json")

    with pytest.raises(TakeFailed) as failed:
        record(tmp_path, device, clock, drive, made, guard(), latch=latch)

    assert failed.value.stage == "asleep"
    fault = failed.value.fault
    assert fault.asleep == asleep
    assert set(fault.readings) == {"left", "right"}
    for speaker in asleep:
        assert fault.readings[speaker] < THRESHOLD
        assert f"the {speaker} speaker" in str(failed.value)
    # Playback stopped before the take's first frame went out.
    stopped = next(entry for entry in device.log if isinstance(entry, Stopped))
    assert stopped.at < made.frames / FS
    assert latch.latched
    assert device.opened == ()
    assert manifest.read_text(encoding="utf-8") == "# test manifest\n"


def test_speakers_still_waking_during_the_wake_do_not_stop_the_take(tmp_path, manifest):
    # Both speakers are silent through the wake signal and come up during the wait:
    # the take's range is not held against the wake, only the ceiling and the
    # wake's high bound are.
    made = section()
    drive = take_drive()
    full = np.concatenate([made.drive, drive])
    clock = FakeClock(0.0)
    device = fake(capture(full, wake_gain=(made.parts[WAKE][1], 0.0)), clock)

    assert record(tmp_path, device, clock, drive, made, guard()) == "t0001"


def test_a_speaker_too_loud_during_the_wake_stops_above_the_wake_range(tmp_path, manifest):
    made = section()
    drive = take_drive()
    full = np.concatenate([made.drive, drive])
    clock = FakeClock(0.0)
    device = fake(capture(full, wake_gain=(made.parts[AWAKE_LEFT][0], 100.0)), clock)

    with pytest.raises(TakeFailed) as failed:
        record(tmp_path, device, clock, drive, made, guard())

    assert failed.value.stage == "stopped"
    assert failed.value.fault.check == "above the expected range"
    assert failed.value.fault.bound_db == WAKE_HIGH
    assert failed.value.fault.frame < made.frames


LONG_WAKE = WakeSettings(
    stimulus=WAKE_SWEEP.replace("duration_s=0.5", "duration_s=1.0"),
    level_dbfs_rms=-36.0,
    wait_s=1.5,
    awake_threshold_db_spl=THRESHOLD,
)
"""A 1 s wake signal: each awake check and its gap last 1.5 s, so the guard scores
windows wholly inside them."""


@pytest.mark.parametrize(("speakers", "channel"), [("left", 0), ("right", 1)])
def test_a_solo_check_is_held_to_its_own_speakers_wake_bound(
    tmp_path, manifest, speakers, channel
):
    # 6 dB louder over one speaker's check: above that speaker's wake bound but under
    # the bound for both, which would let it through.
    made = section(LONG_WAKE)
    drive = take_drive()
    full = np.concatenate([made.drive, drive])
    (start, end) = dict(made.guard_parts)[speakers]
    extra = np.zeros(len(full))
    extra[start:end] = PA_PER_UNIT * full[start:end, channel]  # twice the pressure
    clock = FakeClock(0.0)
    device = fake(capture(full, extra=extra), clock)

    with pytest.raises(TakeFailed) as failed:
        record(tmp_path, device, clock, drive, made, guard())

    assert failed.value.stage == "stopped"
    fault = failed.value.fault
    assert fault.check == "above the expected range"
    assert fault.bound_db == WAKE_SOLO_HIGH
    assert WAKE_SOLO_HIGH < fault.reading_db < WAKE_HIGH
    assert start + LATENCY < fault.frame < end + LATENCY + BLOCK


def test_the_same_long_wake_on_awake_speakers_passes_its_solo_bounds(tmp_path, manifest):
    made = section(LONG_WAKE)
    drive = take_drive()
    clock = FakeClock(0.0)
    device = fake(capture(np.concatenate([made.drive, drive])), clock)
    assert record(tmp_path, device, clock, drive, made, guard()) == "t0001"


def test_a_level_fault_during_the_wait_stops_playback_there(tmp_path, manifest):
    made = section()
    drive = take_drive()
    full = np.concatenate([made.drive, drive])
    burst_at = made.parts[SETTLE][0] + FS // 2
    extra = np.zeros(len(full))
    n = 480
    t = np.arange(n) / FS
    extra[burst_at : burst_at + n] = REFERENCE_PA * 10 ** (105 / 20) * np.sin(2 * np.pi * 1000 * t)
    clock = FakeClock(0.0)
    device = fake(capture(full, extra=extra), clock)

    with pytest.raises(TakeFailed) as failed:
        record(tmp_path, device, clock, drive, made, guard())

    assert failed.value.stage == "stopped"
    assert failed.value.fault.check == "above the ceiling"
    assert burst_at <= failed.value.fault.frame < made.parts[SETTLE][1]
    log = [entry for entry in device.log if isinstance(entry, Captured | Stopped)]
    first_stop = next(i for i, entry in enumerate(log) if isinstance(entry, Stopped))
    assert not any(isinstance(entry, Captured) for entry in log[first_stop:])
    assert log[first_stop].at < made.parts[SETTLE][1] / FS


def test_a_capture_fault_during_the_wake_stops_playback_there(tmp_path, manifest):
    made = section()
    drive = take_drive()
    full = np.concatenate([made.drive, drive])
    clock = FakeClock(0.0)
    cut = made.parts[WAKE][0] + FS // 4
    device = fake(capture(full), clock, interrupt_at=cut)

    with pytest.raises(TakeFailed) as failed:
        record(tmp_path, device, clock, drive, made, guard())

    assert failed.value.stage == "missing"
    assert failed.value.fault.identity.role == MEASUREMENT
    stopped = next(entry for entry in device.log if isinstance(entry, Stopped))
    assert stopped.at <= made.parts[WAKE][1] / FS


def test_a_wake_without_the_level_guard_is_refused_before_anything_opens(tmp_path, manifest):
    made = section()
    drive = take_drive()
    clock = FakeClock(0.0)
    device = fake(capture(np.concatenate([made.drive, drive])), clock)

    with pytest.raises(TakeFailed) as failed:
        record(tmp_path, device, clock, drive, made, None)

    assert failed.value.stage == "guard"
    assert device.log == []


def test_a_latency_too_long_for_the_check_gap_is_refused_before_anything_opens(tmp_path, manifest):
    # 0.6 s of latency and a 50 ms block outlast the 0.5 s gap after the right
    # speaker's check: the asleep verdict would land after the take's drive began.
    latency = 28800
    made = section()
    drive = take_drive()
    full = np.concatenate([made.drive, drive])
    clock = FakeClock(0.0)
    device = fake(capture(full, right=0.0, latency=latency), clock)

    with pytest.raises(TakeFailed) as failed:
        record(tmp_path, device, clock, drive, made, guard(latency=latency))

    assert failed.value.stage == "wake"
    message = str(failed.value)
    assert f"{latency} frames" in message
    assert f"{BLOCK} frames" in message
    assert f"{round(CHECK_GAP_S * FS)} frames" in message
    assert device.log == []
    assert manifest.read_text(encoding="utf-8") == "# test manifest\n"


def test_at_the_longest_latency_the_gap_allows_asleep_still_stops_before_the_take(
    tmp_path, manifest
):
    latency = round(CHECK_GAP_S * FS) - BLOCK
    made = section()
    drive = take_drive()
    full = np.concatenate([made.drive, drive])
    clock = FakeClock(0.0)
    device = fake(capture(full, right=0.0, latency=latency), clock)

    with pytest.raises(TakeFailed) as failed:
        record(tmp_path, device, clock, drive, made, guard(latency=latency))

    assert failed.value.stage == "asleep"
    assert failed.value.fault.asleep == ("right",)
    stopped = next(entry for entry in device.log if isinstance(entry, Stopped))
    assert stopped.at <= made.frames / FS


def test_the_guard_admits_the_take_by_its_own_speakers_not_the_wakes(tmp_path, manifest):
    # The wake plays on both speakers; the guard was armed for the left-only take.
    made = section()
    drive = take_drive()
    clock = FakeClock(0.0)
    device = fake(capture(np.concatenate([made.drive, drive])), clock)
    assert record(tmp_path, device, clock, drive, made, guard(speakers="left")) == "t0001"
