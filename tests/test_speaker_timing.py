"""The two reference sweeps at the reference position give each speaker's first
arrival on the playback clock and the D-05 delay (#222, D-05, P-33, P-34).

Each reference sweep is a take recorded on the in-memory fake from a
`sweep_stimulus`: one speaker plays the sweep, and the mic on the playback clock
hears it through a room with a known direct sound and a stronger reflection. The
takes start playback at different frames of their recordings, so an arrival read
against the recording's start instead of the playback clock would come out wrong.
Nothing here plays or records."""

import json

import numpy as np
import pytest

from speaker_correction.audio_device import (
    AUDIOBOX,
    TIMING,
    UMIK_1,
    FakeAudioDevice,
    InputIdentity,
    ScriptedInput,
)
from speaker_correction.cli import main
from speaker_correction.log_sweep import LogSweep
from speaker_correction.measurement import two_mic_setup, xlr_setup
from speaker_correction.playback import PlaybackSession
from speaker_correction.precheck import STARTING_SUSTAINED_LIMITS, cold_state
from speaker_correction.speaker_timing import (
    RESULT_FOLDER,
    UnusableReference,
    measure_speaker_timing,
    write_speaker_timing,
)
from speaker_correction.sweep_stimulus import record_sweep_take, sweep_stimulus

RATE = 48000
LIMITS = STARTING_SUSTAINED_LIMITS
SWEEP = LogSweep(start_hz=100.0, stop_hz=16_000.0, duration_s=1.0, level_dbfs=-24.0)
LEAD_S, TAIL_S = 0.1, 0.4


def room(direct: int, gain: float = 0.3) -> np.ndarray:
    """A direct sound at `direct` frames and, 90 frames later, a reflection
    stronger than it: the first arrival is the direct sound."""
    h = np.zeros(direct + 200)
    h[direct] = gain
    h[direct + 90] = 1.4 * gain
    return h


def to_24_bits(signal: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(signal * 2**23), -(2**23), 2**23 - 1).astype(np.int32)


@pytest.fixture
def folders(tmp_path):
    data = tmp_path / "data"
    manifest = tmp_path / "rig" / "takes.toml"
    manifest.parent.mkdir()
    manifest.write_text("# The take manifest, for a test.\n", encoding="utf-8")
    return data, manifest


def record(
    folders,
    take_id,
    speaker,
    direct,
    *,
    playback_frame,
    position="T0",
    setup="xlr",
    gain=0.3,
    sweep=SWEEP,
):
    """A reference sweep take: `speaker` plays `sweep`, and the mic on the playback
    clock (the XLR mic, or the timing mic beside the UMIK-1) hears it `direct`
    frames after each drive frame goes out, with playback at its frame
    `playback_frame`."""
    data, manifest = folders
    made = sweep_stimulus(
        sweep,
        RATE,
        limits=LIMITS,
        history=cold_state(RATE),
        speakers=(speaker,),
        lead_s=LEAD_S,
        tail_s=TAIL_S,
    )
    frames = len(made.drive)
    channel = 0 if speaker == "left" else 1
    heard = np.zeros(frames + playback_frame)
    heard[playback_frame:] = np.convolve(made.drive[:, channel], room(direct, gain))[:frames]
    rng = np.random.default_rng(len(take_id) + direct)
    box = to_24_bits(heard[:frames]) + rng.integers(-4, 5, frames, dtype=np.int32)
    if setup == "xlr":
        inputs = [
            ScriptedInput(
                InputIdentity(role="xlr", device=AUDIOBOX, channel=0, mic="", clock=AUDIOBOX),
                box,
            )
        ]
        capture = xlr_setup()
    else:
        inputs = [
            ScriptedInput(
                InputIdentity(role="umik", device=UMIK_1, channel=0, mic="", clock=UMIK_1),
                rng.integers(-(2**10), 2**10, frames, dtype=np.int32),
            ),
            ScriptedInput(
                InputIdentity(role="box", device=AUDIOBOX, channel=0, mic="", clock=AUDIOBOX),
                box,
            ),
        ]
        capture = two_mic_setup()
    device = FakeAudioDevice(inputs, output_channels=2, playback_frame=playback_frame)
    record_sweep_take(
        made,
        take_id=take_id,
        session=PlaybackSession(device, limits=LIMITS, clock=lambda: 0.0),
        setup=capture,
        position=position,
        level="listening",
        day="2026-12-05",
        portion="training",
        manifest=manifest,
        data_folder=data,
    )


def measure(folders, left="refL", right="refR", **options):
    data, manifest = folders
    return measure_speaker_timing(left, right, manifest=manifest, data_folder=data, **options)


def test_the_nearer_speaker_is_delayed_to_the_later_arrival_on_the_playback_clock(folders):
    # Left about 1.2 m, right about 1.3 m away; playback starts 1700 and 350
    # frames into the two recordings.
    record(folders, "refL", "left", 168, playback_frame=1700)
    record(folders, "refR", "right", 182, playback_frame=350)

    timing = measure(folders)

    assert (timing.left_arrival_samples, timing.right_arrival_samples) == (168, 182)
    assert timing.left_arrival_seconds == pytest.approx(168 / RATE)
    assert timing.right_arrival_seconds == pytest.approx(182 / RATE)
    assert timing.nearer == "left"
    assert (timing.left_delay_samples, timing.right_delay_samples) == (14, 0)
    assert timing.reference_position == "T0"
    assert timing.sample_rate == RATE


def test_the_right_speaker_nearer_is_delayed_instead(folders):
    record(folders, "refL", "left", 240, playback_frame=0)
    record(folders, "refR", "right", 203, playback_frame=2900)

    timing = measure(folders)

    assert (timing.left_arrival_samples, timing.right_arrival_samples) == (240, 203)
    assert timing.nearer == "right"
    assert (timing.left_delay_samples, timing.right_delay_samples) == (0, 37)


def test_equal_arrivals_are_a_tie_and_need_no_delay(folders):
    record(folders, "refL", "left", 175, playback_frame=900)
    record(folders, "refR", "right", 175, playback_frame=40)

    timing = measure(folders)

    assert timing.nearer == "tie"
    assert (timing.left_delay_samples, timing.right_delay_samples) == (0, 0)


def test_the_timing_mic_beside_the_umik_1_can_be_read_by_its_role(folders):
    record(folders, "refL", "left", 150, playback_frame=500, setup="two-mic")
    record(folders, "refR", "right", 161, playback_frame=1200, setup="two-mic")

    timing = measure(folders, role=TIMING)

    assert (timing.left_delay_samples, timing.right_delay_samples) == (11, 0)
    assert timing.role == TIMING


def test_the_umik_1_on_its_own_clock_is_refused(folders):
    record(folders, "refL", "left", 150, playback_frame=500, setup="two-mic")
    record(folders, "refR", "right", 161, playback_frame=1200, setup="two-mic")

    with pytest.raises(UnusableReference, match="playback clock"):
        measure(folders)


def test_a_take_of_the_wrong_speaker_is_refused(folders):
    record(folders, "refL", "left", 150, playback_frame=0)
    record(folders, "refR", "left", 160, playback_frame=0)

    with pytest.raises(UnusableReference, match="refR.*right"):
        measure(folders)


def test_takes_at_different_positions_are_refused(folders):
    record(folders, "refL", "left", 150, playback_frame=0)
    record(folders, "refR", "right", 160, playback_frame=0, position="T1")

    with pytest.raises(UnusableReference, match="T0.*T1"):
        measure(folders)


def test_a_recording_that_stops_before_the_sweep_has_arrived_is_refused(folders):
    # The capture is as long as the drive: playback 18000 frames into it leaves
    # 1200 frames of the 19200-frame tail, under the 2400 asked for.
    record(folders, "refL", "left", 150, playback_frame=18000)
    record(folders, "refR", "right", 160, playback_frame=0)

    with pytest.raises(UnusableReference, match="refL.*ends 1200 frames after the sweep"):
        measure(folders)


def test_a_mic_that_heard_no_sweep_is_refused(folders):
    record(folders, "refL", "left", 150, playback_frame=0)
    record(folders, "refR", "right", 160, playback_frame=0, gain=0.0)

    with pytest.raises(UnusableReference, match="refR.*no first arrival"):
        measure(folders)


def test_a_take_that_is_not_a_sweep_is_refused(folders):
    data, manifest = folders
    record(folders, "refL", "left", 150, playback_frame=0)
    record(folders, "refR", "right", 160, playback_frame=0)
    text = manifest.read_text(encoding="utf-8")
    manifest.write_text(text.replace('stimulus = "log-sweep', 'stimulus = "pink-noise', 1))

    with pytest.raises(UnusableReference, match="refL"):
        measure(folders)


def test_the_same_take_for_both_speakers_is_refused(folders):
    record(folders, "refL", "left", 150, playback_frame=0)

    with pytest.raises(UnusableReference, match="two"):
        measure(folders, right="refL")


def test_the_result_is_written_and_the_rig_keys_printed(folders, tmp_path, capsys):
    data, manifest = folders
    record(folders, "refL", "left", 168, playback_frame=1700)
    record(folders, "refR", "right", 182, playback_frame=350)
    out = tmp_path / "out"

    code = main(
        [
            "speaker-timing",
            "--left",
            "refL",
            "--right",
            "refR",
            "--manifest",
            str(manifest),
            "--data-root",
            str(data),
            "--output-dir",
            str(out),
        ]
    )

    assert code == 0
    result = json.loads((out / "result.json").read_text(encoding="utf-8"))
    assert result["left_take"] == "refL" and result["right_take"] == "refR"
    assert result["sample_rate"] == RATE
    assert result["left_arrival_samples"] == 168
    assert result["right_arrival_seconds"] == pytest.approx(182 / RATE)
    assert result["nearer"] == "left"
    assert (result["left_delay_samples"], result["right_delay_samples"]) == (14, 0)
    printed = capsys.readouterr().out
    for line in (
        "[speaker_timing]",
        'reference_position = "T0"',
        "left_arrival_samples = 168",
        "right_arrival_samples = 182",
        "left_delay_samples = 14",
        "right_delay_samples = 0",
    ):
        assert line in printed.splitlines()


def test_an_unusable_reference_fails_the_command_and_writes_nothing(folders, tmp_path, capsys):
    data, manifest = folders
    record(folders, "refL", "left", 150, playback_frame=0)
    record(folders, "refR", "left", 160, playback_frame=0)
    out = tmp_path / "out"

    code = main(
        [
            "speaker-timing",
            "--left",
            "refL",
            "--right",
            "refR",
            "--manifest",
            str(manifest),
            "--data-root",
            str(data),
            "--output-dir",
            str(out),
        ]
    )

    assert code == 1
    assert not out.exists()
    assert "refR" in capsys.readouterr().err


def test_the_default_result_folder(folders, tmp_path):
    record(folders, "refL", "left", 168, playback_frame=10)
    record(folders, "refR", "right", 182, playback_frame=20)

    path = write_speaker_timing(measure(folders), tmp_path / RESULT_FOLDER)

    assert path == tmp_path / "results" / "real-speaker-timing" / "result.json"
    assert json.loads(path.read_text(encoding="utf-8"))["reference_position"] == "T0"
