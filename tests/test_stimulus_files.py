"""A prepared audio file plays as a measurement stimulus: music, film and speech as
ordinary stereo, each channel alone, or the two in opposite polarity (D-08, D-16,
D-32), and an already processed comparison file as it was written (P-24, D-28),
each through the pre-check before it plays (P-27, P-35).

Nothing here plays or records: the device is the in-memory fake, and the files
are generated 48 kHz fixtures written to a temporary folder."""

import math

import numpy as np
import pytest
import soundfile

import speaker_correction.precheck as precheck_module
import speaker_correction.stimulus_files as stimulus_files_module
from speaker_correction.audio_device import (
    AUDIOBOX,
    UMIK_1,
    Closed,
    FakeAudioDevice,
    InputIdentity,
    Opened,
    Played,
    ScriptedInput,
)
from speaker_correction.measurement import two_mic_setup
from speaker_correction.playback import PlaybackRefused, PlaybackSession
from speaker_correction.precheck import STARTING_SUSTAINED_LIMITS, cold_state, precheck
from speaker_correction.stimulus_files import (
    PASSAGES,
    PassageStopped,
    comparison_drive,
    play_comparison,
    play_passage,
    read_stimulus,
    training_passage,
)
from speaker_correction.stop_latch import STOP_FILE, StopLatch, StopLatched

SAMPLE_RATE = 48000
FRAMES = 9600


@pytest.fixture(autouse=True)
def starting_limits(monkeypatch, tmp_path):
    """The starting limits (P-28), whatever William later commits (Q-24)."""
    empty = tmp_path / "measured.toml"
    empty.write_text("", encoding="utf-8")
    monkeypatch.setattr(precheck_module, "MEASURED_PATH", empty)


@pytest.fixture(autouse=True)
def data_folder(monkeypatch, tmp_path):
    """The default stop latch lives in a temporary data folder, never the real one."""
    folder = tmp_path / "data"
    monkeypatch.setattr(stimulus_files_module, "DATA_FOLDER", folder)
    return folder


def rig(frames: int = FRAMES) -> FakeAudioDevice:
    rng = np.random.default_rng(1)
    inputs = [
        ScriptedInput(
            InputIdentity(role=f"input-{n}", device=place, channel=0, mic="", clock=place),
            rng.integers(-(2**23), 2**23, size=frames, dtype=np.int32),
        )
        for n, place in enumerate((UMIK_1, AUDIOBOX))
    ]
    return FakeAudioDevice(inputs, output_channels=2, sample_rate=SAMPLE_RATE)


def session(device: FakeAudioDevice) -> PlaybackSession:
    return PlaybackSession(device, limits=STARTING_SUSTAINED_LIMITS, clock=lambda: 0.0)


def music(frames: int = FRAMES) -> np.ndarray:
    """Stereo 'music': different, uncorrelated content on each channel, about
    -26 dBFS RMS, faded in and out."""
    t = np.arange(frames) / SAMPLE_RATE
    left = 0.05 * np.sin(2 * np.pi * 220 * t) + 0.02 * np.sin(2 * np.pi * 1300 * t)
    right = 0.04 * np.sin(2 * np.pi * 330 * t + 0.4) + 0.02 * np.sin(2 * np.pi * 2100 * t)
    fade = np.minimum(1, np.minimum(np.arange(frames), np.arange(frames)[::-1]) / 480)
    return np.column_stack([left * fade, right * fade])


def write(path, samples, *, rate=SAMPLE_RATE, subtype="FLOAT"):
    soundfile.write(path, samples, rate, subtype=subtype)
    return path


def test_a_prepared_file_is_read_as_a_stimulus_of_its_kind(tmp_path):
    path = write(tmp_path / "music.wav", music())

    stimulus = read_stimulus(path, kind="music")

    assert stimulus.kind == "music"
    assert stimulus.sample_rate == SAMPLE_RATE
    assert stimulus.samples.shape == (FRAMES, 2)
    assert not stimulus.samples.flags.writeable
    np.testing.assert_allclose(stimulus.samples, music(), atol=1e-7)


@pytest.mark.parametrize("kind", ["music", "film", "speech", "comparison"])
def test_each_kind_is_accepted(tmp_path, kind):
    path = write(tmp_path / f"{kind}.wav", music())
    assert read_stimulus(path, kind=kind).kind == kind


def test_an_unknown_kind_a_wrong_rate_or_too_many_channels_are_refused(tmp_path):
    path = write(tmp_path / "music.wav", music())
    with pytest.raises(ValueError, match="kind"):
        read_stimulus(path, kind="sweep")
    slow = write(tmp_path / "slow.wav", music(), rate=44100)
    with pytest.raises(ValueError, match="44100"):
        read_stimulus(slow, kind="music")
    wide = write(tmp_path / "wide.wav", np.column_stack([music(), music()[:, :1]]))
    with pytest.raises(ValueError, match="channels"):
        read_stimulus(wide, kind="music")


def test_a_comparison_file_holds_the_two_speaker_channels(tmp_path):
    mono = write(tmp_path / "mono.wav", music()[:, 0])
    with pytest.raises(ValueError, match="two speaker channels"):
        read_stimulus(mono, kind="comparison")


def test_the_passages_are_ordinary_stereo_each_channel_alone_and_opposite_polarity():
    assert PASSAGES == ("stereo", "left", "right", "opposite")


@pytest.mark.parametrize("passage", PASSAGES)
def test_each_passage_reaches_the_fake_with_its_channel_relationship(tmp_path, passage):
    source = music()
    stimulus = read_stimulus(write(tmp_path / "music.wav", source), kind="music")
    left, right = stimulus.samples[:, 0], stimulus.samples[:, 1]
    fake = rig()

    play_passage(stimulus, passage, level_db=0.0, session=session(fake), setup=two_mic_setup())

    (sent,) = fake.played
    assert sent.shape == (FRAMES, 2)
    if passage == "stereo":
        np.testing.assert_array_equal(sent, stimulus.samples)
        assert abs(np.corrcoef(sent[:, 0], sent[:, 1])[0, 1]) < 0.1
    elif passage == "left":
        np.testing.assert_array_equal(sent[:, 0], left)
        assert not np.any(sent[:, 1])
    elif passage == "right":
        assert not np.any(sent[:, 0])
        np.testing.assert_array_equal(sent[:, 1], right)
    else:
        middle = (left + right) / 2
        np.testing.assert_array_equal(sent[:, 0], middle)
        np.testing.assert_array_equal(sent[:, 1], -middle)
        assert not np.any(sent[:, 0] + sent[:, 1])


def test_a_solo_passage_feeds_its_speaker_what_the_stereo_passage_does(tmp_path):
    """D-16: the input to each speaker is the same in its solo and both-together takes."""
    stimulus = read_stimulus(write(tmp_path / "music.wav", music()), kind="music")
    stereo = training_passage(stimulus, "stereo", level_db=-6.0)
    np.testing.assert_array_equal(
        training_passage(stimulus, "left", level_db=-6.0)[:, 0], stereo[:, 0]
    )
    np.testing.assert_array_equal(
        training_passage(stimulus, "right", level_db=-6.0)[:, 1], stereo[:, 1]
    )


def test_a_one_channel_file_plays_the_same_on_both_speakers_in_stereo(tmp_path):
    speech = music()[:, 0]
    stimulus = read_stimulus(write(tmp_path / "speech.wav", speech), kind="speech")

    stereo = training_passage(stimulus, "stereo", level_db=0.0)
    opposite = training_passage(stimulus, "opposite", level_db=0.0)

    np.testing.assert_array_equal(stereo[:, 0], stereo[:, 1])
    np.testing.assert_allclose(stereo[:, 0], speech, atol=1e-7)
    np.testing.assert_array_equal(opposite[:, 1], -opposite[:, 0])
    np.testing.assert_allclose(opposite[:, 0], speech, atol=1e-7)


def test_the_supplied_level_scales_every_channel_alike(tmp_path):
    stimulus = read_stimulus(write(tmp_path / "music.wav", music()), kind="music")
    gain = 10 ** (-12.0 / 20)
    for passage in PASSAGES:
        np.testing.assert_allclose(
            training_passage(stimulus, passage, level_db=-12.0),
            gain * training_passage(stimulus, passage, level_db=0.0),
            rtol=1e-12,
        )


def test_a_passage_is_refused_for_an_unknown_relationship_a_comparison_or_a_bad_level(tmp_path):
    path = write(tmp_path / "music.wav", music())
    stimulus = read_stimulus(path, kind="music")
    with pytest.raises(ValueError, match="passage"):
        training_passage(stimulus, "mid", level_db=0.0)
    with pytest.raises(ValueError, match="level"):
        training_passage(stimulus, "stereo", level_db=math.inf)
    with pytest.raises(ValueError, match="comparison"):
        training_passage(read_stimulus(path, kind="comparison"), "stereo", level_db=0.0)
    with pytest.raises(ValueError, match="comparison"):
        comparison_drive(stimulus, level_db=0.0)


def test_every_passage_sent_passes_the_pre_check_as_sent(tmp_path):
    stimulus = read_stimulus(write(tmp_path / "music.wav", music()), kind="music")
    fake = rig(frames=len(PASSAGES) * FRAMES)
    playback = session(fake)
    for passage in PASSAGES:
        play_passage(stimulus, passage, level_db=-3.0, session=playback, setup=two_mic_setup())
    assert len(fake.played) == len(PASSAGES)
    for sent in fake.played:
        assert precheck(sent, SAMPLE_RATE, STARTING_SUSTAINED_LIMITS).plays


def test_a_passage_too_loud_at_its_level_sends_nothing(tmp_path):
    stimulus = read_stimulus(write(tmp_path / "music.wav", music()), kind="music")
    fake = rig()

    with pytest.raises(PlaybackRefused) as refused:
        play_passage(stimulus, "left", level_db=24.0, session=session(fake), setup=two_mic_setup())

    assert fake.played == ()
    assert {failure.limit for failure in refused.value.failures} >= {"sample peak"}
    assert all(failure.speaker == 0 for failure in refused.value.failures)
    assert fake.log[-1] == Closed(roles=("measurement", "timing"))
    assert fake.opened == ()


def test_a_processed_file_plays_as_written_at_the_supplied_level(tmp_path):
    processed = (music() * 2**23).round() / 2**23
    path = write(tmp_path / "processed.wav", processed, subtype="PCM_24")
    fake = rig()
    playback = session(fake)

    capture = play_comparison(path, level_db=0.0, session=playback, setup=two_mic_setup())

    (sent,) = fake.played
    np.testing.assert_array_equal(sent, processed)
    assert any(isinstance(entry, Played) for entry in fake.log)
    assert capture.recording("measurement").samples.shape == (FRAMES,)
    assert playback.history == precheck(sent, SAMPLE_RATE, STARTING_SUSTAINED_LIMITS).projected


def test_a_processed_file_at_a_lower_supplied_level(tmp_path):
    path = write(tmp_path / "processed.wav", music())
    stimulus = read_stimulus(path, kind="comparison")
    fake = rig()

    play_comparison(path, level_db=-6.0, session=session(fake), setup=two_mic_setup())

    (sent,) = fake.played
    np.testing.assert_allclose(sent, 10 ** (-6 / 20) * stimulus.samples, rtol=1e-12)
    np.testing.assert_array_equal(sent, comparison_drive(stimulus, level_db=-6.0))


def test_a_failing_processed_file_sends_no_samples_and_reports_limit_and_excess(tmp_path):
    processed = music()
    processed[4000, 1] = 1.3
    path = write(tmp_path / "overshoot.wav", processed)
    fake = rig()
    playback = session(fake)

    with pytest.raises(PlaybackRefused) as refused:
        play_comparison(path, level_db=0.0, session=playback, setup=two_mic_setup())

    assert fake.played == ()
    assert not any(isinstance(entry, Played) for entry in fake.log)
    failures = {failure.limit: failure for failure in refused.value.failures}
    assert failures["sample peak"].speaker == 1
    assert failures["sample peak"].excess_db == pytest.approx(20 * math.log10(1.3), abs=1e-3)
    assert "sample peak" in str(refused.value)
    assert playback.history == cold_state(SAMPLE_RATE)
    assert fake.opened == ()


def test_a_processed_file_too_hot_for_the_history_is_refused(tmp_path):
    """The pre-check runs from the playback history at that moment: a file that
    plays from cold is refused straight after itself."""
    t = np.arange(20 * SAMPLE_RATE) / SAMPLE_RATE
    tone = math.sqrt(2) * 10 ** (-25.5 / 20) * np.sin(2 * np.pi * 15000 * t)
    ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(480) / 480)
    tone[:480] *= ramp
    tone[-480:] *= ramp[::-1]
    path = write(tmp_path / "hot.wav", np.column_stack([tone, 0.001 * np.ones_like(tone)]))
    fake = rig(frames=2 * tone.size)
    playback = session(fake)

    play_comparison(path, level_db=0.0, session=playback, setup=two_mic_setup(), block_frames=48000)
    with pytest.raises(PlaybackRefused) as refused:
        play_comparison(
            path, level_db=0.0, session=playback, setup=two_mic_setup(), block_frames=48000
        )

    assert len(fake.played) == 1
    (failure,) = refused.value.failures
    assert (failure.limit, failure.speaker) == ("tweeter slow average", 0)
    assert failure.excess_db == pytest.approx(0.87, abs=0.02)


# --- The stop latch (D-29, P-35, rig/stop-rule.md § The hold) ---------------


def latched(folder) -> StopLatch:
    """A latch holding the stop of an earlier clipped take, t0001."""
    latch = StopLatch(folder / STOP_FILE)
    latch.latch("t0001", "clipped", None)
    return latch


def clipped_rig(frames: int = FRAMES) -> FakeAudioDevice:
    """The rig, with the UMIK-1 on its top rail at frame 4000."""
    rng = np.random.default_rng(1)
    umik = np.rint(rng.standard_normal(frames) * 2000).astype(np.int32)
    umik[4000] = 2**23 - 1
    box = np.rint(rng.standard_normal(frames) * 2000).astype(np.int32)
    inputs = [
        ScriptedInput(
            InputIdentity(role=f"input-{n}", device=place, channel=0, mic="", clock=place),
            samples,
        )
        for n, (place, samples) in enumerate(((UMIK_1, umik), (AUDIOBOX, box)))
    ]
    return FakeAudioDevice(inputs, output_channels=2, sample_rate=SAMPLE_RATE)


def nothing_opened_or_played(device: FakeAudioDevice) -> None:
    assert device.played == ()
    assert not any(isinstance(entry, Opened | Played) for entry in device.log)


def test_a_latched_stop_refuses_a_passage_before_anything_opens(tmp_path, data_folder):
    latched(data_folder)
    stimulus = read_stimulus(write(tmp_path / "music.wav", music()), kind="music")
    fake = rig()

    with pytest.raises(StopLatched, match="t0001"):
        play_passage(stimulus, "stereo", level_db=0.0, session=session(fake), setup=two_mic_setup())

    nothing_opened_or_played(fake)


def test_a_latched_stop_refuses_a_comparison_before_anything_opens(tmp_path):
    latch = latched(tmp_path / "elsewhere")
    path = write(tmp_path / "processed.wav", music())
    fake = rig()

    with pytest.raises(StopLatched, match="t0001"):
        play_comparison(
            path, level_db=0.0, session=session(fake), setup=two_mic_setup(), stop_latch=latch
        )

    nothing_opened_or_played(fake)


def test_a_passage_whose_umik_clips_latches_the_stop(tmp_path, data_folder):
    stimulus = read_stimulus(write(tmp_path / "music.wav", music()), kind="music")
    clipped = clipped_rig()

    with pytest.raises(PassageStopped) as stopped:
        play_passage(
            stimulus, "stereo", level_db=0.0, session=session(clipped), setup=two_mic_setup()
        )

    assert stopped.value.stage == "clipped"
    assert stopped.value.fault.identity.device == UMIK_1
    assert isinstance(clipped.log[-1], Closed)
    stop = StopLatch(data_folder / STOP_FILE).stop()
    assert stop is not None and (stop.stage, stop.cause) == ("clipped", "clipped")

    healthy = rig()
    with pytest.raises(StopLatched):
        play_passage(
            stimulus, "stereo", level_db=0.0, session=session(healthy), setup=two_mic_setup()
        )
    nothing_opened_or_played(healthy)


def test_a_cleared_stop_lets_a_separate_checked_passage_play(tmp_path, data_folder):
    latched(data_folder).clear(by="William", reason="UMIK-1 gain checked")
    stimulus = read_stimulus(write(tmp_path / "music.wav", music()), kind="music")
    fake = rig()

    play_passage(stimulus, "stereo", level_db=0.0, session=session(fake), setup=two_mic_setup())

    assert len(fake.played) == 1
