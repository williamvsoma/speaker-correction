"""The measurement program opens the mics it is set up for, at 48 kHz with the
operating system's drift correction and software monitoring off, and keeps each
input's samples, identity and capture status apart (D-19, D-23, P-11, P-34).

Nothing here plays or records: the device is the in-memory fake."""

import numpy as np
import pytest

from speaker_correction.audio_device import (
    AUDIOBOX,
    LEVEL_GUARD,
    LOOPBACK,
    MEASUREMENT,
    TIMING,
    UMIK_1,
    Captured,
    CaptureStatus,
    DeviceError,
    FakeAudioDevice,
    InputIdentity,
    InputRequest,
    InputSettings,
    Opened,
    Played,
    ScriptedInput,
    Stopped,
)
from speaker_correction.measurement import (
    CaptureSetup,
    CaptureSetupError,
    loopback_setup,
    open_capture,
    play_and_capture,
    two_mic_setup,
    umik_only_setup,
    xlr_setup,
    xlr_with_level_guard_setup,
)
from speaker_correction.playback import PlaybackSession

# The inputs as the rig has them, before a take gives them roles.
UMIK = InputIdentity(role="umik", device=UMIK_1, channel=0, mic="", clock=UMIK_1)
BOX_1 = InputIdentity(role="box-1", device=AUDIOBOX, channel=0, mic="", clock=AUDIOBOX)
BOX_2 = InputIdentity(role="box-2", device=AUDIOBOX, channel=1, mic="", clock=AUDIOBOX)


def native(frames: int, seed: int) -> np.ndarray:
    """24-bit native integers, as a mic delivers them, different for each input."""
    rng = np.random.default_rng(seed)
    return rng.integers(-(2**23), 2**23, size=frames, dtype=np.int32)


def rig(*identities: InputIdentity, frames: int = 4800, playback_frame: int = 0, **settings):
    """A fake device with these inputs. `settings` script what the AudioBox's
    first input reads back."""
    scripts = [
        ScriptedInput(
            identity,
            native(frames, seed),
            **(settings if identity == BOX_1 else {}),
        )
        for seed, identity in enumerate(identities, start=1)
    ]
    return FakeAudioDevice(scripts, output_channels=2, playback_frame=playback_frame)


def signal(frames: int = 2400) -> np.ndarray:
    return 0.01 * np.random.default_rng(0).standard_normal((frames, 2))


def test_two_mics_are_requested_in_one_take_at_48_khz_with_drift_correction_and_monitoring_off():
    device = rig(UMIK, BOX_1, BOX_2)

    play_and_capture(signal(), session=PlaybackSession(device), setup=two_mic_setup())

    assert device.log[0] == Opened(
        requests=(
            InputRequest(role=MEASUREMENT, device=UMIK_1, channel=0, mic="UMIK-1"),
            InputRequest(role=TIMING, device=AUDIOBOX, channel=0, mic="PreSonus M7"),
        ),
        sample_rate=48000,
        drift_correction=False,
        software_monitoring=False,
    )
    assert device.log.count(device.log[0]) == 1
    assert device.log[1] == Played(frames=2400, channels=2)


def test_two_mic_capture_keeps_each_identity_native_samples_status_and_playback_start():
    device = rig(UMIK, BOX_1, BOX_2, playback_frame=37)

    capture = play_and_capture(
        signal(), session=PlaybackSession(device), setup=two_mic_setup(), block_frames=1000
    )

    measurement = capture.recording(MEASUREMENT)
    timing = capture.recording(TIMING)
    assert measurement.identity == InputIdentity(
        role=MEASUREMENT, device=UMIK_1, channel=0, mic="UMIK-1", clock=UMIK_1
    )
    assert timing.identity == InputIdentity(
        role=TIMING, device=AUDIOBOX, channel=0, mic="PreSonus M7", clock=AUDIOBOX
    )
    assert measurement.samples.dtype == timing.samples.dtype == np.int32
    np.testing.assert_array_equal(measurement.samples, native(4800, 1)[:2400])
    np.testing.assert_array_equal(timing.samples, native(4800, 2)[:2400])
    assert measurement.status == timing.status == CaptureStatus()
    # Capture on the AudioBox clock began 37 frames before playback; the UMIK-1
    # counts on its own clock, so where playback began there is left to the
    # alignment step (P-34).
    assert timing.playback_starts_at == 37
    assert measurement.playback_starts_at is None
    assert capture.setup == two_mic_setup()
    # The second AudioBox input was not opened, so not captured.
    assert [r.identity.role for r in capture.recordings] == [MEASUREMENT, TIMING]


def test_capture_on_the_playback_clock_that_began_after_playback_says_so():
    device = rig(UMIK, BOX_1, playback_frame=0)
    device.open_inputs(
        two_mic_setup().inputs, sample_rate=48000, drift_correction=False, software_monitoring=False
    )
    device.read_block(TIMING, 100)  # the AudioBox clock moves on before this take

    capture = play_and_capture(signal(), session=PlaybackSession(device), setup=two_mic_setup())

    timing = capture.recording(TIMING)
    assert timing.start_frame == 100
    assert timing.playback_starts_at == -100


def test_an_interrupted_input_keeps_its_status_apart_from_the_other():
    device = FakeAudioDevice(
        [
            ScriptedInput(UMIK, native(4800, 1)),
            ScriptedInput(BOX_1, native(4800, 2), interrupt_at=1500, reason="unplugged"),
        ],
        output_channels=2,
    )

    capture = play_and_capture(
        signal(), session=PlaybackSession(device), setup=two_mic_setup(), block_frames=1000
    )

    assert capture.interrupted
    assert capture.recording(TIMING).status == CaptureStatus(interrupted=True, reason="unplugged")
    assert capture.recording(MEASUREMENT).status == CaptureStatus()
    assert device.log[-1] == Stopped(was_playing=True)


def test_a_missing_timing_mic_fails_the_two_mic_setup_and_nothing_plays():
    device = rig(UMIK)

    with pytest.raises(CaptureSetupError, match="two-mic.*timing"):
        play_and_capture(signal(), session=PlaybackSession(device), setup=two_mic_setup())

    assert device.played == ()
    assert not any(isinstance(entry, (Played, Captured)) for entry in device.log)


def test_a_missing_umik_fails_the_two_mic_setup():
    with pytest.raises(CaptureSetupError, match="measurement"):
        open_capture(rig(BOX_1), two_mic_setup())


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"sample_rate": 44100}, "timing.*44100 Hz, not 48000"),
        ({"sample_rate": None}, "timing.*sample rate could not be verified"),
        ({"drift_correction": True}, "timing.*drift correction is on"),
        ({"drift_correction": None}, "timing.*drift correction could not be verified"),
        ({"software_monitoring": True}, "timing.*software monitoring is on"),
        ({"software_monitoring": None}, "timing.*software monitoring could not be verified"),
    ],
)
def test_an_unverified_or_wrong_setting_fails_setup_and_nothing_plays(settings, message):
    device = rig(UMIK, BOX_1, **settings)

    with pytest.raises(CaptureSetupError, match=message):
        play_and_capture(signal(), session=PlaybackSession(device), setup=two_mic_setup())

    assert device.played == ()


def test_a_device_not_at_48_khz_fails_setup():
    device = FakeAudioDevice(
        [ScriptedInput(UMIK, native(10, 1))], output_channels=2, sample_rate=44100
    )
    with pytest.raises(CaptureSetupError, match="44100 Hz"):
        open_capture(device, umik_only_setup())


class ForgetfulDevice(FakeAudioDevice):
    """Opens the inputs but reports one fewer, or one under another identity."""

    def __init__(self, *args, change, **kwargs):
        super().__init__(*args, **kwargs)
        self._change = change

    def open_inputs(self, requests, **kwargs) -> tuple[InputSettings, ...]:
        return self._change(super().open_inputs(requests, **kwargs))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda settings: settings[:1], "timing.*not opened"),
        (
            lambda settings: (
                settings[0],
                InputSettings(
                    identity=InputIdentity(TIMING, AUDIOBOX, 1, "PreSonus M7", AUDIOBOX),
                    sample_rate=48000,
                    drift_correction=False,
                    software_monitoring=False,
                ),
            ),
            "timing.*input 1",
        ),
        (lambda settings: settings + settings[:1], "measurement.*twice"),
    ],
)
def test_an_input_the_device_does_not_open_as_asked_fails_setup(change, message):
    device = ForgetfulDevice(
        [ScriptedInput(UMIK, native(10, 1)), ScriptedInput(BOX_1, native(10, 2))],
        output_channels=2,
        change=change,
    )
    with pytest.raises(CaptureSetupError, match=message):
        open_capture(device, two_mic_setup())


def test_the_umik_only_setup_captures_the_umik_alone():
    device = rig(UMIK, BOX_1)

    capture = play_and_capture(signal(), session=PlaybackSession(device), setup=umik_only_setup())

    assert device.log[0] == Opened(
        requests=(InputRequest(role=MEASUREMENT, device=UMIK_1, channel=0, mic="UMIK-1"),),
        sample_rate=48000,
        drift_correction=False,
        software_monitoring=False,
    )
    (recording,) = capture.recordings
    assert recording.identity.clock == UMIK_1
    assert recording.playback_starts_at is None
    np.testing.assert_array_equal(recording.samples, native(4800, 1)[:2400])


def test_the_umik_only_setup_does_not_need_the_audiobox_inputs():
    open_capture(rig(UMIK), umik_only_setup())


@pytest.mark.parametrize(
    ("setup", "role", "mic"),
    [
        (loopback_setup(channel=1), LOOPBACK, "electrical loopback"),
        (xlr_setup(channel=1), MEASUREMENT, "XLR measurement mic"),
    ],
)
def test_interface_only_setups_capture_one_audiobox_input_on_the_playback_clock(setup, role, mic):
    device = rig(BOX_1, BOX_2, playback_frame=12)

    capture = play_and_capture(signal(), session=PlaybackSession(device), setup=setup)

    (recording,) = capture.recordings
    assert recording.identity == InputIdentity(role, AUDIOBOX, 1, mic, AUDIOBOX)
    assert recording.playback_starts_at == 12
    np.testing.assert_array_equal(recording.samples, native(4800, 2)[:2400])
    assert device.log[0].requests == (InputRequest(role, AUDIOBOX, 1, mic),)


def test_the_xlr_fallback_with_level_guard_keeps_both_roles_apart():
    device = rig(UMIK, BOX_1, BOX_2, playback_frame=5)
    setup = xlr_with_level_guard_setup(channel=1)

    capture = play_and_capture(
        signal(), session=PlaybackSession(device), setup=setup, block_frames=700
    )

    assert device.log[0] == Opened(
        requests=(
            InputRequest(role=MEASUREMENT, device=AUDIOBOX, channel=1, mic="XLR measurement mic"),
            InputRequest(role=LEVEL_GUARD, device=UMIK_1, channel=0, mic="UMIK-1"),
        ),
        sample_rate=48000,
        drift_correction=False,
        software_monitoring=False,
    )
    measurement = capture.recording(MEASUREMENT)
    guard = capture.recording(LEVEL_GUARD)
    assert measurement.identity == InputIdentity(
        MEASUREMENT, AUDIOBOX, 1, "XLR measurement mic", AUDIOBOX
    )
    assert guard.identity == InputIdentity(LEVEL_GUARD, UMIK_1, 0, "UMIK-1", UMIK_1)
    np.testing.assert_array_equal(measurement.samples, native(4800, 3)[:2400])
    np.testing.assert_array_equal(guard.samples, native(4800, 1)[:2400])
    # Only the AudioBox input is placed against playback.
    assert measurement.playback_starts_at == 5
    assert guard.playback_starts_at is None
    with pytest.raises(KeyError):
        capture.recording(TIMING)


def test_a_setup_cannot_name_one_role_or_one_input_twice():
    with pytest.raises(ValueError, match="role"):
        CaptureSetup(
            "twice",
            (
                InputRequest(MEASUREMENT, UMIK_1, 0, "UMIK-1"),
                InputRequest(MEASUREMENT, AUDIOBOX, 0, "PreSonus M7"),
            ),
        )
    with pytest.raises(ValueError, match="input"):
        CaptureSetup(
            "twice",
            (
                InputRequest(MEASUREMENT, AUDIOBOX, 0, "XLR measurement mic"),
                InputRequest(TIMING, AUDIOBOX, 0, "PreSonus M7"),
            ),
        )
    with pytest.raises(ValueError, match="role"):
        CaptureSetup("unknown", (InputRequest("room", UMIK_1, 0, "UMIK-1"),))
    with pytest.raises(ValueError, match="no input"):
        CaptureSetup("empty", ())


def test_a_device_that_cannot_open_an_input_fails_setup_naming_the_setup():
    class Refusing(FakeAudioDevice):
        def open_inputs(self, requests, **kwargs):
            raise DeviceError("the UMIK-1 is held by another program")

    device = Refusing([ScriptedInput(UMIK, native(10, 1))], output_channels=2)
    with pytest.raises(CaptureSetupError, match="UMIK-1 only.*held by another program"):
        open_capture(device, umik_only_setup())
