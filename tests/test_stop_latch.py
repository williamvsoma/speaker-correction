"""A stopped measurement stays stopped until it is explicitly cleared (D-29, P-35,
rig/stop-rule.md § The hold and who clears it).

A take stopped by the capture guard (missing or clipped capture) is latched: the
stop is written beside the takes, where the next start reads it, and every take
asked for afterwards is refused before anything opens, whatever has happened
since: the capture restored, a new take, a new session, hours gone by. Only William
or the collection agent clears it, with a reason, and the clear plays nothing: the
next take is a separate request that goes through the pre-check as every take
does. The level guard's stops latch the same way (tests/test_level_guard.py).

Nothing here plays or records: the device is the in-memory fake, on a fake clock.
"""

import json

import numpy as np
import pytest

from speaker_correction.audio_device import (
    AUDIOBOX,
    UMIK_1,
    FakeAudioDevice,
    FakeClock,
    InputIdentity,
    Opened,
    Played,
    ScriptedInput,
)
from speaker_correction.cli import main
from speaker_correction.measurement import TakeFailed, record_take, two_mic_setup
from speaker_correction.playback import PlaybackSession
from speaker_correction.precheck import STARTING_SUSTAINED_LIMITS
from speaker_correction.stop_latch import (
    CLEARERS,
    STOP_FILE,
    ClearRefused,
    StopLatch,
    StopLatched,
)
from speaker_correction.takes import manifest_entry, take_listed

RATE = 48000
BLOCK = 2400
UMIK = InputIdentity(role="umik", device=UMIK_1, channel=0, mic="", clock=UMIK_1)
BOX_1 = InputIdentity(role="box-1", device=AUDIOBOX, channel=0, mic="", clock=AUDIOBOX)
HIGH = 2**23 - 1


def mic_noise(frames, seed, rms=2000.0):
    rng = np.random.default_rng(seed)
    return np.rint(rng.standard_normal(frames) * rms).astype(np.int32)


def clipped_umik(frames):
    samples = mic_noise(frames, 1)
    samples[4000] = HIGH
    return samples


def frozen_box(frames):
    samples = mic_noise(frames, 2)
    samples[3000:3480] = 17
    return samples


FAULTS = {
    "interrupted": ({"box_script": {"interrupt_at": 3000}}, "missing", "timing"),
    "overdue": ({"umik_script": {"stall_at": 2 * BLOCK}}, "missing", "measurement"),
    "frames lost": ({"box_script": {"gap_at": 2 * BLOCK, "gap_frames": 10}}, "missing", "timing"),
    "frozen": ({"box": frozen_box}, "missing", "timing"),
    "clipped": ({"umik": clipped_umik}, "clipped", "measurement"),
}


def rig(clock, *, umik=None, box=None, umik_script=None, box_script=None, frames=20 * BLOCK):
    return FakeAudioDevice(
        [
            ScriptedInput(
                UMIK, (umik or (lambda n: mic_noise(n, 1)))(frames), **(umik_script or {})
            ),
            ScriptedInput(
                BOX_1, (box or (lambda n: mic_noise(n, 2)))(frames), **(box_script or {})
            ),
        ],
        output_channels=2,
        clock=clock,
    )


def drive(frames=10 * BLOCK, amplitude=0.05):
    t = np.arange(frames) / RATE
    return np.stack(
        [amplitude * np.sin(2 * np.pi * 440 * t), amplitude * np.sin(2 * np.pi * 660 * t)], 1
    )


@pytest.fixture
def folders(tmp_path):
    data = tmp_path / "data"
    manifest = tmp_path / "rig" / "takes.toml"
    manifest.parent.mkdir()
    manifest.write_text("# The take manifest, for a test.\n", encoding="utf-8")
    return data, manifest


def record(folders, device, clock, take_id="t0001", signal=None):
    data, manifest = folders
    return record_take(
        drive() if signal is None else signal,
        take_id=take_id,
        session=PlaybackSession(device, limits=STARTING_SUSTAINED_LIMITS, clock=clock),
        setup=two_mic_setup(),
        position="T0",
        level="L-26",
        day="2026-12-05",
        stimulus="tones",
        portion="training",
        block_frames=BLOCK,
        manifest=manifest,
        data_folder=data,
    )


def stop_a_take(folders, cause="clipped"):
    """Record a take that the capture guard stops for `cause`; return the clock."""
    clock = FakeClock(0.0)
    scripts, _, _ = FAULTS[cause]
    with pytest.raises(TakeFailed):
        record(folders, rig(clock, **scripts), clock)
    return clock


def nothing_opened_or_played(device):
    assert device.played == ()
    assert not any(isinstance(entry, Opened | Played) for entry in device.log)


# --- Each stop latches ------------------------------------------------------


@pytest.mark.parametrize("cause", list(FAULTS))
def test_each_capture_stop_latches_and_refuses_the_next_take(folders, cause):
    clock = FakeClock(0.0)
    scripts, stage, role = FAULTS[cause]
    device = rig(clock, **scripts)

    with pytest.raises(TakeFailed) as failed:
        record(folders, device, clock)

    assert failed.value.stage == stage
    assert failed.value.fault.cause == cause
    assert not device.playing
    data, manifest = folders
    stop = StopLatch(data / STOP_FILE).stop()
    assert (stop.take_id, stop.stage, stop.cause, stop.input) == ("t0001", stage, cause, role)
    assert cause in stop.detail

    healthy = rig(clock)
    with pytest.raises(TakeFailed) as refused:
        record(folders, healthy, clock, take_id="t0002")

    assert refused.value.stage == "latched"
    assert "t0001" in str(refused.value) and cause in str(refused.value)
    assert isinstance(refused.value.__cause__, StopLatched)
    nothing_opened_or_played(healthy)
    assert not take_listed("t0002", manifest=manifest)


def test_a_take_that_completes_latches_nothing(folders):
    clock = FakeClock(0.0)
    assert record(folders, rig(clock), clock) == "t0001"
    data, _ = folders
    assert StopLatch(data / STOP_FILE).stop() is None
    assert record(folders, rig(clock), clock, take_id="t0002") == "t0002"


def test_a_take_the_pre_check_refuses_latches_nothing(folders):
    clock = FakeClock(0.0)
    with pytest.raises(TakeFailed) as refused:
        record(folders, rig(clock), clock, signal=drive(amplitude=1.2))
    assert refused.value.stage == "drive"  # off the 24-bit grid, so nothing opened
    data, _ = folders
    assert StopLatch(data / STOP_FILE).stop() is None


# --- The hold ---------------------------------------------------------------


def test_restored_capture_new_requests_and_a_restart_leave_the_latch_set(folders):
    clock = stop_a_take(folders)
    data, _ = folders

    for n in range(2, 5):  # the mic is back, asked again and again
        healthy = rig(clock)
        with pytest.raises(TakeFailed, match="latched"):
            record(folders, healthy, clock, take_id=f"t000{n}")
        nothing_opened_or_played(healthy)

    restarted = StopLatch(data / STOP_FILE)  # what a restarted program reads
    assert restarted.latched
    with pytest.raises(StopLatched):
        restarted.refuse_start("t0005")


def test_elapsed_time_leaves_the_latch_set(folders):
    clock = stop_a_take(folders)
    clock.advance(3 * 24 * 3600.0)  # three days on the session's clock

    healthy = rig(clock)
    with pytest.raises(TakeFailed) as refused:
        record(folders, healthy, clock, take_id="t0002")

    assert refused.value.stage == "latched"
    nothing_opened_or_played(healthy)


def test_a_second_stop_cannot_overwrite_the_first(folders):
    stop_a_take(folders, "clipped")
    data, _ = folders
    latch = StopLatch(data / STOP_FILE)
    first = latch.stop()
    with pytest.raises(StopLatched):
        latch.latch("t0009", "missing", None)
    assert latch.stop() == first


def test_an_unreadable_stop_file_refuses_the_take(folders):
    data, _ = folders
    data.mkdir()
    (data / STOP_FILE).write_text("{ not json", encoding="utf-8")
    clock = FakeClock(0.0)
    healthy = rig(clock)

    with pytest.raises(TakeFailed) as refused:
        record(folders, healthy, clock)

    assert refused.value.stage == "latched"
    nothing_opened_or_played(healthy)


# --- The clear --------------------------------------------------------------


@pytest.mark.parametrize("by", CLEARERS)
def test_a_clear_by_william_or_the_agent_only_clears_the_fault(folders, by):
    clock = stop_a_take(folders)
    data, manifest = folders
    latch = StopLatch(data / STOP_FILE)
    stop = latch.stop()

    clearance = latch.clear(by=by, reason="UMIK-1 gain reset; mic back on its stand")

    assert (clearance.by, clearance.stop) == (by, stop)
    assert not latch.latched
    # Clearing played nothing and opened nothing: there is no device in it at all.
    # The next take is a separate request, through the pre-check like every take.
    device = rig(clock)
    with pytest.raises(TakeFailed) as refused:
        record(folders, device, clock, take_id="t0002", signal=drive(amplitude=0.9))
    assert refused.value.stage == "refused"
    assert device.played == ()

    device = rig(clock)
    assert record(folders, device, clock, take_id="t0003") == "t0003"
    assert len(device.played) == 1

    capture = manifest_entry("t0003", manifest=manifest)["capture"]
    assert capture["stop_cleared_by"] == by
    assert capture["stop_cleared_reason"] == "UMIK-1 gain reset; mic back on its stand"
    assert capture["stop_cleared_take"] == "t0001"
    assert capture["stop_cleared_cause"] == "clipped"
    assert latch.clearance() is None  # recorded once, by the first take that completed
    assert record(folders, rig(clock), clock, take_id="t0004") == "t0004"
    assert "stop_cleared_by" not in manifest_entry("t0004", manifest=manifest)["capture"]


def test_a_clear_and_each_stop_go_into_the_log(folders):
    stop_a_take(folders)
    data, _ = folders
    latch = StopLatch(data / STOP_FILE)
    latch.clear(by="William", reason="checked the cable")

    events = [json.loads(line) for line in latch.log_path.read_text().splitlines()]
    assert [event["event"] for event in events] == ["stopped", "cleared"]
    assert events[0]["take_id"] == "t0001" and events[0]["cause"] == "clipped"
    assert events[1]["by"] == "William" and events[1]["reason"] == "checked the cable"


@pytest.mark.parametrize(
    "by, reason, match",
    [
        ("Claude", "fine now", "William or the agent"),
        ("", "fine now", "William or the agent"),
        ("William", "", "reason"),
        ("agent", "   ", "reason"),
    ],
)
def test_a_clear_needs_william_or_the_agent_and_a_reason(folders, by, reason, match):
    stop_a_take(folders)
    data, _ = folders
    latch = StopLatch(data / STOP_FILE)

    with pytest.raises(ClearRefused, match=match):
        latch.clear(by=by, reason=reason)

    assert latch.latched


def test_there_is_nothing_to_clear_without_a_stop(tmp_path):
    with pytest.raises(ClearRefused, match="no stop"):
        StopLatch(tmp_path / STOP_FILE).clear(by="William", reason="just in case")


# --- The command ------------------------------------------------------------


def test_the_command_shows_and_clears_the_stop(folders, capsys):
    stop_a_take(folders)
    data, _ = folders

    assert main(["stop", "show", "--data-root", str(data)]) == 1
    shown = capsys.readouterr().out
    assert "t0001" in shown and "clipped" in shown

    with pytest.raises(SystemExit):
        main(["stop", "clear", "--by", "William", "--data-root", str(data)])
    assert StopLatch(data / STOP_FILE).latched  # no reason, nothing cleared
    capsys.readouterr()

    assert (
        main(["stop", "clear", "--by", "agent", "--reason", "cable", "--data-root", str(data)]) == 0
    )
    assert "cleared" in capsys.readouterr().out
    assert not StopLatch(data / STOP_FILE).latched
    assert main(["stop", "show", "--data-root", str(data)]) == 0
    assert main(["stop", "clear", "--by", "agent", "--reason", "x", "--data-root", str(data)]) == 1
