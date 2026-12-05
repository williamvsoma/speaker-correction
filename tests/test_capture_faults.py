"""Missing or clipped capture stops the active take (D-29, P-35, rig/stop-rule.md
§ Missing and clipped capture).

Every block of every input is checked as it arrives. A missing recording (an
interruption, lost frames, a block 0.1 s overdue on the computer's clock, or one
sample value held for 10 ms) or a clipped one (a sample on the input's largest or
smallest code) stops playback before the next block is read, names the input and
the cause, and the take is not saved.

Nothing here plays or records: the device is the in-memory fake, on a fake clock."""

import numpy as np
import pytest

from speaker_correction.audio_device import (
    AUDIOBOX,
    MEASUREMENT,
    TIMING,
    UMIK_1,
    Captured,
    FakeAudioDevice,
    FakeClock,
    InputIdentity,
    ScriptedInput,
    Stopped,
)
from speaker_correction.capture_faults import (
    CLIPPED,
    MISSING,
    STOP_RULE,
    CaptureGuard,
    StopRule,
    rails,
)
from speaker_correction.measurement import TakeFailed, play_and_capture, record_take, two_mic_setup
from speaker_correction.playback import PlaybackSession
from speaker_correction.precheck import STARTING_SUSTAINED_LIMITS
from speaker_correction.takes import take_listed

RATE = 48000
BLOCK = 2400  # 50 ms, the stop rule's block
UMIK = InputIdentity(role="umik", device=UMIK_1, channel=0, mic="", clock=UMIK_1)
BOX_1 = InputIdentity(role="box-1", device=AUDIOBOX, channel=0, mic="", clock=AUDIOBOX)
LOW, HIGH = -(2**23), 2**23 - 1


def mic_noise(frames: int, seed: int, rms: float = 2000.0) -> np.ndarray:
    """A present mic: noise in 24-bit codes, well clear of the rails, never held."""
    rng = np.random.default_rng(seed)
    return np.rint(rng.standard_normal(frames) * rms).astype(np.int32)


def quiet_mic(frames: int, seed: int) -> np.ndarray:
    """A quiet but present mic: a noise floor a few codes wide (about -126 dBFS)."""
    return mic_noise(frames, seed, rms=3.0)


def rig(clock, *, umik=None, box=None, umik_script=None, box_script=None, frames=20 * BLOCK):
    umik_samples = mic_noise(frames, 1) if umik is None else umik
    box_samples = mic_noise(frames, 2) if box is None else box
    return FakeAudioDevice(
        [
            ScriptedInput(UMIK, umik_samples, **(umik_script or {})),
            ScriptedInput(BOX_1, box_samples, **(box_script or {})),
        ],
        output_channels=2,
        clock=clock,
    )


def drive(frames=10 * BLOCK):
    t = np.arange(frames) / RATE
    return np.stack([0.05 * np.sin(2 * np.pi * 440 * t), 0.05 * np.sin(2 * np.pi * 660 * t)], 1)


def run(device, clock, signal=None):
    session = PlaybackSession(device, limits=STARTING_SUSTAINED_LIMITS, clock=clock)
    return play_and_capture(
        drive() if signal is None else signal,
        session=session,
        setup=two_mic_setup(),
        block_frames=BLOCK,
    )


def stopped_at(device) -> float:
    [stop] = [entry for entry in device.log if isinstance(entry, Stopped)]
    return stop.at


def captured_after_fault(device, role, block_index):
    """The blocks captured after the `block_index`-th block of `role`."""
    entries = [e for e in device.log if isinstance(e, (Captured, Stopped))]
    seen = 0
    for position, entry in enumerate(entries):
        if isinstance(entry, Captured) and entry.role == role:
            if seen == block_index:
                return entries[position + 1 :]
            seen += 1
    raise AssertionError("no such block")


# --- The rule ---------------------------------------------------------------


def test_the_rule_is_the_proposal_in_rig_stop_rule_md():
    assert STOP_RULE == StopRule(overdue_s=0.1, frozen_frames=480, reaction_s=0.25)
    assert STOP_RULE.block_frames == BLOCK


def test_the_rails_are_the_largest_and_smallest_codes():
    assert rails(np.zeros(1, np.int32)) == (LOW, HIGH)
    assert rails(np.zeros(1, np.int16)) == (-32768, 32767)
    assert rails(np.zeros(1, np.float32)) == (-1.0, 1.0)


# --- A good take ------------------------------------------------------------


def test_present_capture_on_both_mics_plays_to_the_end():
    clock = FakeClock(1000.0)
    device = rig(clock)

    capture = run(device, clock)

    assert capture.fault is None
    assert len(capture.recording(MEASUREMENT).samples) == 10 * BLOCK
    # Blocks arrive as they are captured: the take took its 0.5 s.
    assert stopped_at(device) == pytest.approx(1000.5)


def test_a_quiet_but_present_input_is_neither_missing_nor_clipped():
    clock = FakeClock(0.0)
    device = rig(clock, umik=quiet_mic(20 * BLOCK, 1), box=quiet_mic(20 * BLOCK, 2))

    capture = run(device, clock)

    assert capture.fault is None


# --- Missing ----------------------------------------------------------------


@pytest.mark.parametrize("faulty, other", [("box", MEASUREMENT), ("umik", TIMING)])
def test_an_interruption_on_one_mic_stops_the_take_while_the_other_is_still_valid(faulty, other):
    clock = FakeClock(0.0)
    device = rig(
        clock, **{f"{faulty}_script": {"interrupt_at": 3 * BLOCK + 100, "reason": "unplugged"}}
    )

    capture = run(device, clock)

    fault = capture.fault
    role = TIMING if faulty == "box" else MEASUREMENT
    assert (fault.identity.role, fault.kind, fault.cause) == (role, MISSING, "interrupted")
    assert fault.frame == 3 * BLOCK + 100
    assert "unplugged" in str(fault) and role in str(fault)
    # The other mic was still delivering good samples, and that did not keep it going.
    assert capture.recording(other).status.interrupted is False
    assert device.log[-1] == Stopped(was_playing=True)
    assert stopped_at(device) - (3 * BLOCK + 100) / RATE <= STOP_RULE.reaction_s


@pytest.mark.parametrize("faulty, role", [("box", TIMING), ("umik", MEASUREMENT)])
def test_an_input_that_stops_delivering_stops_the_take_at_0_1_s_overdue(faulty, role):
    clock = FakeClock(500.0)
    device = rig(clock, **{f"{faulty}_script": {"stall_at": 4 * BLOCK}})

    capture = run(device, clock)

    fault = capture.fault
    assert (fault.identity.role, fault.kind, fault.cause) == (role, MISSING, "overdue")
    # The fifth block was due when its last frame was captured, 0.25 s in; the
    # take stops 0.1 s after that, by the deadline in rig/stop-rule.md.
    due = 500.0 + 5 * BLOCK / RATE
    assert fault.detected_at == pytest.approx(due + 0.1)
    assert stopped_at(device) == pytest.approx(due + 0.1)
    assert fault.frame == 4 * BLOCK


def test_a_block_that_arrives_after_its_deadline_is_overdue():
    clock = FakeClock(0.0)
    device = rig(clock, umik_script={"late": {2 * BLOCK: 0.15}})

    capture = run(device, clock)

    assert (capture.fault.identity.role, capture.fault.cause) == (MEASUREMENT, "overdue")
    assert capture.fault.detected_at == pytest.approx(3 * BLOCK / RATE + 0.15)


def test_a_block_a_little_late_but_within_the_deadline_is_not_a_fault():
    clock = FakeClock(0.0)
    device = rig(clock, umik_script={"late": {2 * BLOCK: 0.09}})

    assert run(device, clock).fault is None


def test_lost_frames_stop_the_take_at_the_block_after_the_gap():
    clock = FakeClock(0.0)
    device = rig(clock, box_script={"gap_at": 3 * BLOCK, "gap_frames": 480})

    capture = run(device, clock)

    fault = capture.fault
    assert (fault.identity.role, fault.cause) == (TIMING, "frames lost")
    assert fault.frame == 3 * BLOCK + 480
    assert "480 frames" in str(fault)
    assert captured_after_fault(device, TIMING, 3) == [Stopped(was_playing=True)]


@pytest.mark.parametrize("faulty, role", [("box", TIMING), ("umik", MEASUREMENT)])
def test_one_value_held_for_10_ms_is_a_frozen_input_across_blocks(faulty, role):
    clock = FakeClock(0.0)
    samples = mic_noise(20 * BLOCK, 3)
    start = 3 * BLOCK - 200  # the run spans the third and fourth blocks
    samples[start : start + 480] = 1234
    device = rig(clock, **{faulty: samples})

    capture = run(device, clock)

    fault = capture.fault
    assert (fault.identity.role, fault.kind, fault.cause) == (role, MISSING, "frozen")
    assert fault.frame == start + 479
    assert captured_after_fault(device, role, 3) == [Stopped(was_playing=True)]


def test_one_value_held_for_479_frames_is_not_frozen():
    clock = FakeClock(0.0)
    samples = mic_noise(20 * BLOCK, 3)
    samples[1000:1479] = 0
    device = rig(clock, box=samples)

    assert run(device, clock).fault is None


# --- Clipped ----------------------------------------------------------------


@pytest.mark.parametrize("faulty, role, code", [("umik", MEASUREMENT, HIGH), ("box", TIMING, LOW)])
def test_one_sample_on_a_rail_stops_the_take_within_the_reaction_budget(faulty, role, code):
    clock = FakeClock(0.0)
    samples = quiet_mic(20 * BLOCK, 4)
    at = 5 * BLOCK + 1234
    samples[at] = code
    device = rig(clock, **{faulty: samples})

    capture = run(device, clock)

    fault = capture.fault
    assert (fault.identity.role, fault.kind, fault.cause) == (role, CLIPPED, "clipped")
    assert fault.frame == at
    assert f"{code}" in str(fault)
    # Silence follows the clipped sample within the budget, and no later block
    # is read.
    assert stopped_at(device) - (at + 1) / RATE <= STOP_RULE.reaction_s
    assert captured_after_fault(device, role, 5) == [Stopped(was_playing=True)]


def test_one_code_short_of_the_rail_is_not_clipped():
    clock = FakeClock(0.0)
    samples = quiet_mic(20 * BLOCK, 4)
    samples[1000] = HIGH - 1
    samples[2000] = LOW + 1
    device = rig(clock, box=samples)

    assert run(device, clock).fault is None


def test_floating_point_capture_is_clipped_at_full_scale():
    guard = CaptureGuard(clock=FakeClock(0.0))
    guard.start([MEASUREMENT])
    from speaker_correction.audio_device import CaptureBlock, CaptureStatus

    identity = InputIdentity(MEASUREMENT, UMIK_1, 0, "UMIK-1", UMIK_1)
    fine = np.full(10, 0.999, np.float32) * np.array([1, -1] * 5, np.float32)
    clipped = fine.copy()
    clipped[7] = -1.0
    assert guard.check(CaptureBlock(identity, 0, fine, CaptureStatus())) is None
    fault = guard.check(CaptureBlock(identity, 10, clipped, CaptureStatus()))
    assert (fault.cause, fault.frame) == ("clipped", 17)


# --- The take ---------------------------------------------------------------


@pytest.fixture
def folders(tmp_path):
    data = tmp_path / "data"
    manifest = tmp_path / "rig" / "takes.toml"
    manifest.parent.mkdir()
    manifest.write_text("# The take manifest, for a test.\n", encoding="utf-8")
    return data, manifest


def record(folders, device, clock):
    data, manifest = folders
    return record_take(
        drive(),
        take_id="t0001",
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


@pytest.mark.parametrize(
    "scripts, stage, cause, role",
    [
        ({"box_script": {"interrupt_at": 3000}}, MISSING, "interrupted", TIMING),
        ({"umik_script": {"stall_at": 2 * BLOCK}}, MISSING, "overdue", MEASUREMENT),
        ({"box_script": {"gap_at": 2 * BLOCK, "gap_frames": 10}}, MISSING, "frames lost", TIMING),
        ({"umik_clip": True}, CLIPPED, "clipped", MEASUREMENT),
    ],
)
def test_a_faulty_take_names_the_input_and_cause_stops_and_is_not_saved(
    folders, scripts, stage, cause, role
):
    clock = FakeClock(0.0)
    umik = None
    if scripts.pop("umik_clip", False):
        umik = mic_noise(20 * BLOCK, 1)
        umik[4000] = HIGH
    device = rig(clock, umik=umik, **scripts)

    with pytest.raises(TakeFailed) as failed:
        record(folders, device, clock)

    assert failed.value.stage == stage
    assert failed.value.fault.cause == cause
    assert failed.value.fault.identity.role == role
    assert role in str(failed.value) and cause in str(failed.value)
    assert not device.playing and device.opened == ()
    data, manifest = folders
    assert not take_listed("t0001", manifest=manifest)
    assert not (data / "takes" / "t0001").exists()
