"""The measurement program reaches the audio device only through its interface,
and the Linux check drives it with the in-memory fake. Nothing here plays or
records: the fake keeps what it is sent and gives back what its inputs were
scripted with (ADR 0001, ADR 0003)."""

import importlib
import pkgutil
import sys

import numpy as np
import pytest

import speaker_correction
from speaker_correction.audio_device import (
    AudioDevice,
    Captured,
    CaptureStatus,
    CaptureTimeout,
    DeviceError,
    FakeAudioDevice,
    FakeClock,
    InputIdentity,
    Opened,
    Played,
    ScriptedInput,
    Stopped,
)
from speaker_correction.measurement import play_and_capture, two_mic_setup
from speaker_correction.playback import PlaybackSession

SAMPLE_RATE = 48000

MEASUREMENT = InputIdentity(
    role="measurement", device="UMIK-1", channel=0, mic="UMIK-1", clock="UMIK-1"
)
TIMING = InputIdentity(
    role="timing", device="AudioBox iTwo", channel=0, mic="PreSonus M7", clock="AudioBox iTwo"
)


def generated(frames: int, seed: int = 0) -> np.ndarray:
    """Two speaker channels of quiet generated noise, (frames, 2)."""
    return 0.01 * np.random.default_rng(seed).standard_normal((frames, 2))


def scripted(identity: InputIdentity, frames: int, seed: int, **kwargs) -> ScriptedInput:
    """24-bit native integers, as the mic delivers them, different for each input."""
    rng = np.random.default_rng(seed)
    samples = rng.integers(-(2**23), 2**23, size=frames, dtype=np.int32)
    return ScriptedInput(identity, samples, **kwargs)


def fake(frames: int = 9600, **timing_kwargs) -> FakeAudioDevice:
    return FakeAudioDevice(
        inputs=[
            scripted(MEASUREMENT, frames, seed=1),
            scripted(TIMING, frames, seed=2, **timing_kwargs),
        ],
        output_channels=2,
        sample_rate=SAMPLE_RATE,
    )


def opened(frames: int = 9600, **timing_kwargs) -> FakeAudioDevice:
    """The fake with both inputs opened as the two-mic setup asks, and its log cleared."""
    device = fake(frames, **timing_kwargs)
    device.open_inputs(
        two_mic_setup().inputs,
        sample_rate=SAMPLE_RATE,
        drift_correction=False,
        software_monitoring=False,
    )
    device.log.clear()
    return device


def test_the_fake_is_an_audio_device():
    assert isinstance(fake(), AudioDevice)


def test_the_fake_keeps_the_samples_it_is_sent_unchanged():
    device = fake()
    signal = generated(4800)

    device.play(signal)
    signal[:] = 0  # the caller's array changing afterwards changes nothing kept

    assert device.played[0].dtype == np.float64
    np.testing.assert_array_equal(device.played[0], generated(4800))
    assert device.log == [Played(frames=4800, channels=2)]


def test_inputs_are_named_by_identity():
    assert fake().inputs == (MEASUREMENT, TIMING)


def test_blocks_read_back_each_scripted_input_independently():
    device = opened()
    measurement = device.script("measurement").samples
    timing = device.script("timing").samples

    first = device.read_block("measurement", 1000)
    second = device.read_block("measurement", 1000)
    timing_block = device.read_block("timing", 300)

    assert first.identity == MEASUREMENT
    assert first.start_frame == 0 and second.start_frame == 1000
    assert first.samples.dtype == np.int32
    np.testing.assert_array_equal(first.samples, measurement[:1000])
    np.testing.assert_array_equal(second.samples, measurement[1000:2000])
    # The timing input runs on its own clock: reading the measurement input did
    # not move it on.
    assert timing_block.identity == TIMING
    assert timing_block.start_frame == 0
    np.testing.assert_array_equal(timing_block.samples, timing[:300])
    assert first.status == second.status == timing_block.status == CaptureStatus()
    assert not first.status.interrupted


def test_an_interrupted_capture_gives_the_frames_before_it_and_then_nothing():
    device = opened(interrupt_at=1500, reason="the AudioBox was unplugged")
    timing = device.script("timing").samples

    whole = device.read_block("timing", 1000)
    cut = device.read_block("timing", 1000)
    after = device.read_block("timing", 1000)

    assert not whole.status.interrupted
    assert cut.status == CaptureStatus(interrupted=True, reason="the AudioBox was unplugged")
    assert cut.start_frame == 1000
    np.testing.assert_array_equal(cut.samples, timing[1000:1500])
    assert after.status == cut.status
    assert after.start_frame == 1500 and after.samples.shape == (0,)
    # The other input goes on.
    assert not device.read_block("measurement", 2000).status.interrupted


def test_a_block_ending_where_capture_breaks_is_whole_and_the_next_one_is_interrupted():
    device = opened(interrupt_at=1000)

    whole = device.read_block("timing", 1000)
    after = device.read_block("timing", 1)

    assert not whole.status.interrupted and whole.samples.shape == (1000,)
    assert after.status.interrupted and after.samples.shape == (0,)


def test_a_stalled_input_waits_out_the_timeout_on_the_clock_and_gives_nothing():
    clock = FakeClock(10.0)
    device = FakeAudioDevice(
        [scripted(MEASUREMENT, 9600, 1), scripted(TIMING, 9600, 2, stall_at=1000)],
        output_channels=2,
        clock=clock,
    )
    device.open_inputs(
        two_mic_setup().inputs,
        sample_rate=SAMPLE_RATE,
        drift_correction=False,
        software_monitoring=False,
    )
    device.play(generated(9600))

    assert device.read_block("timing", 1000, timeout=1.0).start_frame == 0
    assert clock() == pytest.approx(10.0 + 1000 / SAMPLE_RATE)  # arrived when captured
    with pytest.raises(CaptureTimeout):
        device.read_block("timing", 1000, timeout=0.3)
    assert clock() == pytest.approx(10.0 + 1000 / SAMPLE_RATE + 0.3)
    with pytest.raises(DeviceError, match="no timeout"):
        device.read_block("timing", 1000)
    # The other input goes on.
    assert device.read_block("measurement", 2000).samples.shape == (2000,)


def test_lost_frames_move_the_inputs_clock_past_its_samples():
    device = opened(gap_at=1000, gap_frames=480)
    timing = device.script("timing").samples

    first = device.read_block("timing", 1000)
    second = device.read_block("timing", 1000)

    assert (first.start_frame, second.start_frame) == (0, 1480)
    np.testing.assert_array_equal(second.samples, timing[1000:2000])


def test_an_interruption_outside_the_script_is_refused():
    with pytest.raises(DeviceError, match="interrupted outside"):
        fake(frames=100, interrupt_at=101)


def test_the_fake_records_when_playback_is_stopped():
    device = opened()
    device.play(generated(4800))
    device.read_block("measurement", 480)

    device.stop()
    device.stop()  # stopping again is harmless and recorded too

    assert device.log == [
        Played(frames=4800, channels=2),
        Captured(role="measurement", frames=480, status=CaptureStatus()),
        Stopped(was_playing=True),
        Stopped(was_playing=False),
    ]


def test_the_fake_refuses_what_a_device_could_not_play():
    device = opened()
    with pytest.raises(DeviceError, match="channels"):
        device.play(generated(480)[:, :1])
    with pytest.raises(DeviceError, match="frames, channels"):
        device.play(np.zeros(480))
    device.play(generated(480))
    with pytest.raises(DeviceError, match="already playing"):
        device.play(generated(480))
    with pytest.raises(DeviceError, match="no opened input with role"):
        device.read_block("loopback", 480)
    with pytest.raises(DeviceError, match="no more scripted samples"):
        device.read_block("measurement", 10**6)
    assert device.played == (device.played[0],)


def test_two_inputs_with_one_role_are_refused():
    with pytest.raises(DeviceError, match="two inputs with role"):
        FakeAudioDevice(
            inputs=[scripted(MEASUREMENT, 10, 1), scripted(MEASUREMENT, 10, 2)],
            output_channels=2,
        )


def test_a_take_plays_captures_both_inputs_and_then_stops():
    device = fake()
    signal = generated(4800)

    capture = play_and_capture(
        signal, session=PlaybackSession(device), setup=two_mic_setup(), block_frames=1000
    )

    np.testing.assert_array_equal(device.played[0], signal)
    assert not capture.interrupted
    for identity in (MEASUREMENT, TIMING):
        recording = capture.recording(identity.role)
        assert recording.identity == identity
        np.testing.assert_array_equal(
            recording.samples, device.script(identity.role).samples[:4800]
        )
        assert recording.status == CaptureStatus()
    assert isinstance(device.log[0], Opened)
    assert device.log[1] == Played(frames=4800, channels=2)
    assert device.log[-1] == Stopped(was_playing=True)
    assert device.log.count(Stopped(was_playing=True)) == 1
    # Five blocks of each input, the last one short, read in turn.
    captured = [entry for entry in device.log if isinstance(entry, Captured)]
    assert [(c.role, c.frames) for c in captured] == [
        (role, frames)
        for frames in (1000, 1000, 1000, 1000, 800)
        for role in ("measurement", "timing")
    ]


def test_an_interrupted_capture_stops_playback_at_once():
    device = fake(interrupt_at=2500, reason="the AudioBox stopped delivering")

    capture = play_and_capture(
        generated(4800), session=PlaybackSession(device), setup=two_mic_setup(), block_frames=1000
    )

    assert capture.interrupted
    timing = capture.recording("timing")
    assert timing.status == CaptureStatus(
        interrupted=True, reason="the AudioBox stopped delivering"
    )
    np.testing.assert_array_equal(timing.samples, device.script("timing").samples[:2500])
    # Playback stopped straight after the block that reported the interruption,
    # and nothing was read after it.
    interrupted_at = device.log.index(Captured(role="timing", frames=500, status=timing.status))
    assert device.log[interrupted_at + 1 :] == [Stopped(was_playing=True)]
    assert capture.recording("measurement").samples.shape == (3000,)


def test_playback_stops_when_the_device_fails_mid_take():
    device = fake(frames=1500)

    with pytest.raises(DeviceError, match="no more scripted samples"):
        play_and_capture(
            generated(4800),
            session=PlaybackSession(device),
            setup=two_mic_setup(),
            block_frames=1000,
        )

    assert device.log[-1] == Stopped(was_playing=True)


def test_the_device_is_always_supplied_by_the_caller():
    with pytest.raises(TypeError):
        play_and_capture(generated(480))  # type: ignore[call-arg]


def test_the_package_loads_no_audio_library():
    """The Linux check reaches no real device: no module of the package pulls in
    a library that opens one."""
    for module in pkgutil.walk_packages(speaker_correction.__path__, "speaker_correction."):
        importlib.import_module(module.name)
    for library in ("sounddevice", "pyaudio", "simpleaudio", "coreaudio", "alsaaudio"):
        assert library not in sys.modules
