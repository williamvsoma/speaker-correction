"""`record_take` plays one checked drive, captures the two mic inputs while it
plays, and saves both inputs and the exact drive through the take writer
(ADR 0004, D-19, D-23, P-11, P-27, P-34, P-35).

Nothing here plays or records: the device is the in-memory fake."""

import hashlib
import shutil
import tomllib

import numpy as np
import pytest

import speaker_correction.takes as takes
from speaker_correction.audio_device import (
    AUDIOBOX,
    MEASUREMENT,
    TIMING,
    UMIK_1,
    Captured,
    Closed,
    FakeAudioDevice,
    InputIdentity,
    Opened,
    Played,
    ScriptedInput,
    Stopped,
)
from speaker_correction.measurement import (
    TakeFailed,
    quantize_drive,
    record_take,
    two_mic_setup,
)
from speaker_correction.playback import PlaybackSession
from speaker_correction.precheck import STARTING_SUSTAINED_LIMITS, cold_state, precheck
from speaker_correction.takes import load_take, manifest_entry

UMIK = InputIdentity(role="umik", device=UMIK_1, channel=0, mic="", clock=UMIK_1)
BOX_1 = InputIdentity(role="box-1", device=AUDIOBOX, channel=0, mic="", clock=AUDIOBOX)

FRAMES = 4800


def native(frames: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(-(2**23), 2**23, size=frames, dtype=np.int32)


def rig(*, frames=2 * FRAMES, playback_frame=37, interrupt_at=None):
    return FakeAudioDevice(
        [
            ScriptedInput(UMIK, native(frames, 1)),
            ScriptedInput(BOX_1, native(frames, 2), interrupt_at=interrupt_at),
        ],
        output_channels=2,
        playback_frame=playback_frame,
    )


def session(device):
    return PlaybackSession(device, limits=STARTING_SUSTAINED_LIMITS, clock=lambda: 0.0)


def drive(frames=FRAMES):
    """A 1 kHz tone on the left and a quieter 3 kHz one on the right, as floats
    that are not on the 24-bit grid."""
    t = np.arange(frames) / 48000
    return np.stack(
        [0.1 * np.sin(2 * np.pi * 1000 * t), 0.03 * np.sin(2 * np.pi * 3000 * t + 0.3)],
        axis=1,
    )


@pytest.fixture
def folders(tmp_path):
    data = tmp_path / "data"
    manifest = tmp_path / "rig" / "takes.toml"
    manifest.parent.mkdir()
    manifest.write_text("# The take manifest, for a test.\n", encoding="utf-8")
    return data, manifest


def record(folders, device, signal=None, take_id="t0001", **overrides):
    data, manifest = folders
    fields = dict(
        take_id=take_id,
        session=session(device),
        setup=two_mic_setup(),
        position="T0",
        level="L-26",
        day="2026-12-05",
        stimulus="tones-1k-3k",
        portion="training",
        block_frames=1000,
        manifest=manifest,
        data_folder=data,
    )
    fields.update(overrides)
    return record_take(drive() if signal is None else signal, **fields)


def test_capture_runs_while_the_checked_drive_plays(folders):
    device = rig()

    take_id = record(folders, device)

    assert take_id == "t0001"
    [sent] = device.played
    # What went to the device is the drive on the 24-bit grid, and it passes the
    # pre-check exactly as sent.
    np.testing.assert_array_equal(sent, quantize_drive(drive()) / 2**23)
    assert np.max(np.abs(sent - drive())) <= 2**-24
    assert precheck(sent, 48000, STARTING_SUSTAINED_LIMITS, cold_state(48000)).plays
    kinds = [type(entry) for entry in device.log]
    assert kinds[:2] == [Opened, Played]
    assert kinds[-2:] == [Stopped, Closed]
    captured = [e for e in device.log if isinstance(e, Captured)]
    assert sum(e.frames for e in captured if e.role == MEASUREMENT) == FRAMES
    assert sum(e.frames for e in captured if e.role == TIMING) == FRAMES
    assert not device.playing


def test_a_completed_take_loads_back_with_both_inputs_and_the_played_drive(folders):
    data, manifest = folders
    device = rig(playback_frame=37)

    take = load_take(record(folders, device), manifest=manifest, data_folder=data)

    assert (take.position, take.level, take.day, take.stimulus, take.portion) == (
        "T0",
        "L-26",
        "2026-12-05",
        "tones-1k-3k",
        "training",
    )
    assert take.capture == {
        "setup": "two-mic",
        "sample_rate": 48000,
        "block_frames": 1000,
        "frames": FRAMES,
    }
    measurement, timing = take.input(MEASUREMENT), take.input(TIMING)
    np.testing.assert_array_equal(measurement.samples[:, 0], native(2 * FRAMES, 1)[:FRAMES])
    np.testing.assert_array_equal(timing.samples[:, 0], native(2 * FRAMES, 2)[:FRAMES])
    assert measurement.samples.dtype == np.int32
    assert (measurement.mic, timing.mic) == ("UMIK-1", "PreSonus M7")
    assert measurement.settings == {
        "device": UMIK_1,
        "channel": 0,
        "clock": UMIK_1,
        "sample_rate": 48000,
        "drift_correction": False,
        "software_monitoring": False,
    }
    assert timing.settings == {
        "device": AUDIOBOX,
        "channel": 0,
        "clock": AUDIOBOX,
        "sample_rate": 48000,
        "drift_correction": False,
        "software_monitoring": False,
    }
    # The AudioBox input counts on the playback clock: capture began 37 frames
    # before playback's first frame. The UMIK-1 is placed later from the sweeps.
    assert timing.timing == {"start_frame": 0, "end_frame": FRAMES, "playback_starts_at": 37}
    assert measurement.timing == {"start_frame": 0, "end_frame": FRAMES}

    played = take.drive
    assert played is not None
    np.testing.assert_array_equal(played.as_played(), device.played[0])
    assert played.routing == {"left": 0, "right": 1}
    assert played.playback == {
        "clock": AUDIOBOX,
        "start_frame": 37,
        "end_frame": 37 + FRAMES,
        "frames": FRAMES,
        "frames_played": FRAMES,
    }
    level = played.level
    assert level["precheck"] == "plays"
    assert level["left_rms_dbfs"] == pytest.approx(20 * np.log10(0.1 / np.sqrt(2)), abs=1e-3)
    assert level["right_rms_dbfs"] == pytest.approx(20 * np.log10(0.03 / np.sqrt(2)), abs=1e-3)
    assert level["left_peak_dbfs"] == pytest.approx(-20, abs=1e-3)
    assert level["left_true_peak_dbfs"] >= level["left_peak_dbfs"]
    assert level["tweeter_slow_limit_dbfs"] == STARTING_SUSTAINED_LIMITS.tweeter_slow
    assert level["woofer_fast_limit_dbfs"] == STARTING_SUSTAINED_LIMITS.woofer_fast


def test_the_manifest_holds_the_drive_as_a_checksummed_flac_inside_the_data_root(folders):
    data, manifest = folders

    take_id = record(folders, rig())

    entry = manifest_entry(take_id, manifest=manifest)
    file = entry["drive"]["file"]
    assert file == f"takes/{take_id}/drive.flac"
    path = data / file
    assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["drive"]["sha256"]
    assert entry["drive"]["bits"] == 24
    assert entry["drive"]["frames"] == FRAMES
    assert entry["drive"]["channels"] == 2
    text = manifest.read_text(encoding="utf-8")
    assert str(data) not in text
    assert str(data.parent) not in text
    for item in [entry["drive"], *entry["input"]]:
        assert not item["file"].startswith("/")


def test_the_drive_replays_sample_for_sample_from_a_copied_data_root(folders, tmp_path):
    data, manifest = folders
    device = rig()
    take_id = record(folders, device)

    second = tmp_path / "second machine" / "speaker-correction"
    shutil.copytree(data, second)
    shutil.rmtree(data)

    take = load_take(take_id, manifest=manifest, data_folder=second)
    replay = take.drive.as_played()
    assert replay.dtype == device.played[0].dtype
    np.testing.assert_array_equal(replay, device.played[0])
    np.testing.assert_array_equal(
        take.input(TIMING).samples[:, 0], native(2 * FRAMES, 2)[:FRAMES]
    )


def assert_nothing_listed(folders, take_id="t0001"):
    data, manifest = folders
    assert manifest.read_text(encoding="utf-8") == "# The take manifest, for a test.\n"
    assert not (data / "takes" / take_id).exists()
    leftovers = list((data / "takes").glob("*")) if (data / "takes").exists() else []
    assert leftovers == []


def assert_released(device):
    assert not device.playing
    assert isinstance(device.log[-1], Closed)
    assert device.opened == ()


def test_a_refused_drive_plays_nothing_and_lists_nothing(folders):
    device = rig()
    loud = drive()
    # Every sample within full scale, but the waveform between them peaks above it.
    loud[100:132, 1] = 0.95 * np.tile([1, 1, -1, -1], 8)

    with pytest.raises(TakeFailed, match="nothing played.*refused.*speaker 1.*true peak") as failed:
        record(folders, device, loud)

    assert failed.value.stage == "refused"
    assert device.played == ()
    assert not any(isinstance(e, Played) for e in device.log)
    assert_nothing_listed(folders)
    assert_released(device)


def test_a_drive_beyond_the_24_bit_grid_is_refused_before_anything_opens(folders):
    device = rig()
    signal = drive()
    signal[0, 0] = 1.0  # full scale itself rounds to 2**23, one past 24 bits

    with pytest.raises(TakeFailed, match="24-bit") as failed:
        record(folders, device, signal)

    assert failed.value.stage == "drive"
    assert device.log == []
    assert_nothing_listed(folders)


@pytest.mark.parametrize(
    "signal, block_frames, capture_frames",
    [
        (drive()[:, 0], 1000, None),  # 1-D: no speaker channels
        (np.zeros((FRAMES, 3)), 1000, None),  # a channel more than the device plays
        (np.zeros((0, 2)), 1000, None),  # no frames
        (drive(), 0, None),  # no block size
        (drive(), 1000, 0),  # nothing to capture
        (drive(), 1000, -5),  # a negative capture length
    ],
    ids=["1-D", "3 channels", "no frames", "no block", "no capture", "negative capture"],
)
def test_a_drive_not_shaped_for_the_device_is_refused_before_anything_opens(
    folders, signal, block_frames, capture_frames
):
    device = rig()

    with pytest.raises(TakeFailed) as failed:
        record(
            folders, device, signal, block_frames=block_frames, capture_frames=capture_frames
        )

    assert failed.value.stage == "drive"
    assert device.log == []
    assert_nothing_listed(folders)


@pytest.mark.parametrize(
    "parts",
    [
        {"sweep": (100, 100)},  # empty
        {"sweep": (-1, 100)},  # before the drive
        {"sweep": (0, FRAMES + 1)},  # past its end
        {"sweep": (0.5, 100)},  # not whole frames
        {"sweep": (0,)},  # not a pair
        {"sweep start": (0, 100)},  # not a plain word
    ],
    ids=["empty", "before", "past the end", "fraction", "not a pair", "bad name"],
)
def test_a_stimulus_part_outside_the_drive_is_refused_before_anything_opens(folders, parts):
    device = rig()

    with pytest.raises(TakeFailed, match="stimulus part") as failed:
        record(folders, device, stimulus_frames=parts)

    assert failed.value.stage == "drive"
    assert device.log == []
    assert_nothing_listed(folders)


def test_stimulus_parts_are_kept_on_the_playback_clock(folders):
    data, manifest = folders

    take_id = record(folders, rig(playback_frame=37), stimulus_frames={"sweep": (100, 4000)})

    playback = load_take(take_id, manifest=manifest, data_folder=data).drive.playback
    assert (playback["sweep_start_frame"], playback["sweep_end_frame"]) == (137, 4037)


def test_an_interrupted_capture_stops_playback_and_lists_nothing(folders):
    device = rig(interrupt_at=2500)

    with pytest.raises(TakeFailed, match="missing capture on the timing input") as failed:
        record(folders, device)

    assert failed.value.stage == "missing"
    assert failed.value.fault.cause == "interrupted"
    assert len(device.played) == 1
    assert_nothing_listed(folders)
    assert_released(device)


def test_a_device_error_during_capture_is_reported_and_releases_the_streams(folders):
    device = rig(frames=3000)  # scripted for less than the take reads

    with pytest.raises(TakeFailed, match="no more scripted samples") as failed:
        record(folders, device)

    assert failed.value.stage == "capture"
    assert_nothing_listed(folders)
    assert_released(device)


def test_a_failed_save_is_reported_and_lists_nothing(folders, monkeypatch):
    device = rig()

    def full_disk(*args, **kwargs):
        raise OSError("No space left on device")

    monkeypatch.setattr(takes.soundfile, "write", full_disk)

    with pytest.raises(TakeFailed, match="not saved.*No space left") as failed:
        record(folders, device)

    assert failed.value.stage == "save"
    assert_nothing_listed(folders)
    assert_released(device)


def test_a_take_id_already_listed_is_refused_before_anything_plays(folders):
    data, manifest = folders
    record(folders, rig())
    text = manifest.read_text(encoding="utf-8")
    device = rig()

    with pytest.raises(TakeFailed, match="already lists") as failed:
        record(folders, device)

    assert failed.value.stage == "save"
    assert device.log == []
    assert manifest.read_text(encoding="utf-8") == text


def test_a_bad_portion_is_refused_before_anything_plays(folders):
    device = rig()
    with pytest.raises(ValueError):
        record(folders, device, portion="test")
    assert device.log == []


def test_the_session_carries_the_take_into_its_playback_history(folders):
    device = rig()
    playback = session(device)

    record(folders, device, session=playback)

    expected = precheck(
        quantize_drive(drive()) / 2**23, 48000, STARTING_SUSTAINED_LIMITS, cold_state(48000)
    ).projected
    assert playback.history == expected


def test_a_manifest_entry_reads_as_toml_with_the_drive_tables(folders):
    data, manifest = folders
    record(folders, rig())
    with manifest.open("rb") as file:
        [entry] = tomllib.load(file)["take"]
    assert set(entry["drive"]) >= {"file", "sha256", "routing", "playback", "level"}


def test_a_changed_drive_file_is_refused_on_loading(folders):
    data, manifest = folders
    take_id = record(folders, rig())
    path = data / "takes" / take_id / "drive.flac"
    path.write_bytes(path.read_bytes()[:-1] + b"\x00")

    with pytest.raises(takes.ChangedRecording, match="drive"):
        load_take(take_id, manifest=manifest, data_folder=data)
