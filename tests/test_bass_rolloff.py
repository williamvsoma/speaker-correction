"""The close-up sweeps yield a common bass roll-off (#223, P-07, P-41).

Each close-up source group is one sweep take recorded on the in-memory fake: the
mic on the playback clock hears the drive through a known woofer or port response,
so the speaker's fade they add up to is known. Nothing here plays or records."""

import json

import numpy as np
import pytest
import scipy.signal

from speaker_correction.audio_device import (
    AUDIOBOX,
    UMIK_1,
    FakeAudioDevice,
    InputIdentity,
    ScriptedInput,
)
from speaker_correction.bass_rolloff import (
    CLOSE_UP_POSITIONS,
    MissingCloseUpPath,
    UnmeasuredFade,
    UnusableReference,
    close_up_groups,
    estimate_bass_rolloff,
    load_bass_rolloff,
    write_bass_rolloff,
)
from speaker_correction.cli import main
from speaker_correction.log_sweep import LogSweep
from speaker_correction.measurement import two_mic_setup
from speaker_correction.playback import PlaybackSession
from speaker_correction.precheck import STARTING_SUSTAINED_LIMITS, cold_state
from speaker_correction.rig import MissingMeasurement
from speaker_correction.sweep_stimulus import record_sweep_take, sweep_stimulus

RATE = 48000
LIMITS = STARTING_SUSTAINED_LIMITS
SWEEP = LogSweep(start_hz=10.0, stop_hz=2_000.0, duration_s=2.0, level_dbfs=-24.0)
LEAD_S, TAIL_S = 0.1, 1.0

WOOFER_AREA_CM2, PORT_AREA_CM2 = 100.0, 25.0
PORT_WEIGHT = (PORT_AREA_CM2 / WOOFER_AREA_CM2) ** 0.5
"""The port's near-field pressure counts by the square root of its area over the
woofer's (Keele): 0.5 here."""

CORNERS = {"left": 48.0, "right": 52.0}
"""Each speaker's true fade: a fourth-order Butterworth high-pass, as a vented box."""

DELAY = 480
"""Frames from the drive going out to the close mic hearing it (10 ms: the interface's
latency and a few centimetres of air), the same for woofer and port."""


def fade_sos(corner_hz):
    return scipy.signal.butter(4, corner_hz, "highpass", fs=RATE, output="sos")


def impulse(sos, frames):
    x = np.zeros(frames)
    x[0] = 1.0
    return scipy.signal.sosfilt(sos, x)


def sources(speaker, frames):
    """The woofer's and the port's close-up responses: distinct, and summing with
    the port weight to the speaker's fourth-order fade, which neither shows alone."""
    total = impulse(fade_sos(CORNERS[speaker]), frames)
    woofer_sos = scipy.signal.butter(2, 0.6 * CORNERS[speaker], "highpass", fs=RATE, output="sos")
    woofer = 0.8 * impulse(woofer_sos, frames)
    port = (total - woofer) / PORT_WEIGHT
    return {"woofer": woofer, "port": port}


def to_24_bits(signal):
    return np.clip(np.rint(signal * 2**23), -(2**23), 2**23 - 1).astype(np.int32)


@pytest.fixture
def folders(tmp_path):
    data = tmp_path / "data"
    manifest = tmp_path / "rig" / "takes.toml"
    manifest.parent.mkdir()
    manifest.write_text("# The take manifest, for a test.\n", encoding="utf-8")
    measured = tmp_path / "rig" / "measured.toml"
    measured.write_text(
        f"[near_field]\nwoofer_area_cm2 = {WOOFER_AREA_CM2}\nport_area_cm2 = {PORT_AREA_CM2}\n",
        encoding="utf-8",
    )
    return {"data_folder": data, "manifest": manifest, "measured": measured}


def record(
    folders,
    speaker,
    source,
    *,
    take_id=None,
    sweep=SWEEP,
    response=None,
    gain=1.0,
    playback_frame=0,
):
    """One close-up sweep take of `speaker`'s `source` on the fake device."""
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
    if response is None:
        response = sources(speaker, frames)[source]
    h = np.concatenate([np.zeros(DELAY), response])
    column = ("left", "right").index(speaker)
    heard = np.zeros(frames + playback_frame)
    heard[playback_frame:] = gain * scipy.signal.fftconvolve(made.drive[:, column], h)[:frames]
    heard = heard[:frames]
    rng = np.random.default_rng(len(take_id or source))
    device = FakeAudioDevice(
        [
            ScriptedInput(
                InputIdentity(role="umik", device=UMIK_1, channel=0, mic="", clock=UMIK_1),
                rng.integers(-(2**10), 2**10, frames, dtype=np.int32),
            ),
            ScriptedInput(
                InputIdentity(role="box", device=AUDIOBOX, channel=0, mic="", clock=AUDIOBOX),
                to_24_bits(heard) + rng.integers(-4, 5, frames, dtype=np.int32),
            ),
        ],
        output_channels=2,
        playback_frame=playback_frame,
    )
    session = PlaybackSession(device, limits=LIMITS, clock=lambda: 0.0)
    record_sweep_take(
        made,
        take_id=take_id or f"close-{speaker}-{source}",
        session=session,
        setup=two_mic_setup(),
        position=CLOSE_UP_POSITIONS[(speaker, source)],
        level="listening",
        day="2026-12-05",
        portion="training",
        manifest=folders["manifest"],
        data_folder=folders["data_folder"],
    )


@pytest.fixture(scope="module")
def recorded(tmp_path_factory):
    """All four close-up source groups, recorded once for the module."""
    root = tmp_path_factory.mktemp("close-up")
    data = root / "data"
    manifest = root / "takes.toml"
    manifest.write_text("# The take manifest, for a test.\n", encoding="utf-8")
    measured = root / "measured.toml"
    measured.write_text(
        f"[near_field]\nwoofer_area_cm2 = {WOOFER_AREA_CM2}\nport_area_cm2 = {PORT_AREA_CM2}\n",
        encoding="utf-8",
    )
    folders = {"data_folder": data, "manifest": manifest, "measured": measured}
    for speaker in ("left", "right"):
        for source in ("woofer", "port"):
            record(folders, speaker, source)
    return folders


def record_all(folders, skip=()):
    for speaker in ("left", "right"):
        for source in ("woofer", "port"):
            if (speaker, source) not in skip:
                record(folders, speaker, source)


def true_db(corner_hz, frequencies):
    _, h = scipy.signal.sosfreqz(fade_sos(corner_hz), worN=frequencies, fs=RATE)
    return 20 * np.log10(np.abs(h))


def test_the_four_labelled_groups_are_found_by_position(recorded):
    groups = close_up_groups(manifest=recorded["manifest"])

    assert set(groups) == {
        ("left", "woofer"),
        ("left", "port"),
        ("right", "woofer"),
        ("right", "port"),
    }
    assert groups[("left", "port")] == ("close-left-port",)


def test_each_speaker_s_woofer_and_port_add_up_to_its_known_fade(recorded):
    estimate = estimate_bass_rolloff(**recorded)

    f = estimate.frequencies_hz
    fade = (f >= 20) & (f <= 150)
    for speaker, corner in CORNERS.items():
        shape = estimate.speakers[speaker].shape_db
        np.testing.assert_allclose(shape[fade], true_db(corner, f[fade]), atol=0.5)
        assert estimate.speakers[speaker].minus_3_db_hz == pytest.approx(corner, rel=0.03)
    # Neither source alone shows the fade: the woofer alone falls at 12 dB an octave.
    woofer = estimate.speakers["left"].sources["woofer"].shape_db
    assert np.max(np.abs(woofer[fade] - true_db(48.0, f[fade]))) > 6


def test_the_common_shape_is_the_mean_of_the_two_speakers_in_db(recorded):
    estimate = estimate_bass_rolloff(**recorded)

    left = estimate.speakers["left"].shape_db
    right = estimate.speakers["right"].shape_db
    np.testing.assert_allclose(estimate.common_db, (left + right) / 2)
    np.testing.assert_allclose(estimate.between_speakers_db, np.abs(left - right) / 2)


def test_the_target_follows_the_fade_and_is_flat_above_it(recorded):
    estimate = estimate_bass_rolloff(**recorded)
    rolloff = estimate.target

    f = estimate.frequencies_hz
    assert rolloff.sample_rate == RATE
    assert estimate.fade_top_hz < 200
    above = f >= estimate.fade_top_hz
    assert np.all(estimate.target_db[above] == 0.0)
    fade = f < estimate.fade_top_hz
    np.testing.assert_allclose(estimate.target_db[fade], estimate.common_db[fade])
    # The filter has the target's level: the mean fade through it, flat above.
    size = 1 << 18
    level = 20 * np.log10(np.abs(np.fft.rfft(rolloff.impulse_response, size)))
    bins = np.fft.rfftfreq(size, 1 / RATE)
    at = np.interp(f, bins, level)
    mean_fade = (true_db(48.0, f) + true_db(52.0, f)) / 2
    check = (f >= 20) & (f <= 150)
    np.testing.assert_allclose(at[check], mean_fade[check], atol=0.5)
    flat = (bins > 300) & (bins < 20_000)
    assert np.max(np.abs(level[flat])) < 0.1
    assert rolloff.corner_hz == pytest.approx(50.0, rel=0.03)
    # Minimum phase: it starts at once, with no delay of its own.
    assert np.argmax(np.abs(rolloff.impulse_response)) < 10


def test_the_result_and_target_files_hold_the_estimates_and_their_references(recorded, tmp_path):
    estimate = estimate_bass_rolloff(**recorded)

    result_path, target_path = write_bass_rolloff(estimate, tmp_path / "out")

    result = json.loads(result_path.read_text())
    assert set(result["speakers"]) == {"left", "right"}
    left = result["speakers"]["left"]
    assert left["minus_3_db_hz"] == pytest.approx(48.0, rel=0.03)
    assert left["sources"]["port"]["takes"][0]["take_id"] == "close-left-port"
    assert left["sources"]["port"]["takes"][0]["reference"].startswith("log-sweep ")
    assert left["port_weight"] == pytest.approx(PORT_WEIGHT)
    assert len(left["shape_db"]) == len(result["frequencies_hz"])
    common = result["common"]
    assert common["basis"] == "mean of the two speakers' shapes in dB"
    assert len(common["shape_db"]) == len(result["frequencies_hz"])
    assert common["between_speakers_db"]["max_in_upper_fade"] > 0
    assert "uncertainty" in result and "combination" in result and "normalization" in result

    with np.load(target_path) as target:
        assert int(target["sample_rate"]) == RATE
        assert set(target["take_ids"]) == {
            "close-left-woofer",
            "close-left-port",
            "close-right-woofer",
            "close-right-port",
        }
        assert len(target["sweep_references"]) == 4
        assert float(target["fade_top_hz"]) == pytest.approx(estimate.fade_top_hz)
    loaded = load_bass_rolloff(target_path)
    np.testing.assert_array_equal(loaded.impulse_response, estimate.target.impulse_response)
    assert loaded.corner_hz == estimate.target.corner_hz


def test_the_command_writes_both_files(recorded, tmp_path, capsys):
    out = tmp_path / "real-bass-rolloff"

    code = main(
        [
            "bass-rolloff",
            "--data-root",
            str(recorded["data_folder"]),
            "--manifest",
            str(recorded["manifest"]),
            "--measured",
            str(recorded["measured"]),
            "--output-dir",
            str(out),
        ]
    )

    assert code == 0
    assert (out / "result.json").is_file() and (out / "target.npz").is_file()
    printed = capsys.readouterr().out
    assert "left" in printed and "right" in printed and "fade" in printed


def test_a_missing_path_is_an_explicit_error(folders, capsys):
    record_all(folders, skip={("right", "port")})

    with pytest.raises(MissingCloseUpPath, match="close-up-right-port"):
        estimate_bass_rolloff(**folders)
    code = main(
        [
            "bass-rolloff",
            "--data-root",
            str(folders["data_folder"]),
            "--manifest",
            str(folders["manifest"]),
            "--measured",
            str(folders["measured"]),
            "--output-dir",
            str(folders["data_folder"] / "out"),
        ]
    )
    assert code == 1
    assert "close-up-right-port" in capsys.readouterr().err
    assert not (folders["data_folder"] / "out").exists()


@pytest.mark.parametrize("absent", ["manifest", "measured"])
def test_an_absent_manifest_or_measured_file_is_an_explicit_error(folders, capsys, absent):
    record_all(folders)
    missing = folders[absent].parent / "nope.toml"
    given = {**folders, absent: missing}
    out = folders["data_folder"] / "out"

    code = main(
        [
            "bass-rolloff",
            "--data-root",
            str(given["data_folder"]),
            "--manifest",
            str(given["manifest"]),
            "--measured",
            str(given["measured"]),
            "--output-dir",
            str(out),
        ]
    )

    assert code == 1
    err = capsys.readouterr().err
    assert err.startswith("speaker-correction: bass-rolloff: ")
    assert str(missing) in err
    assert not out.exists()


def test_a_reference_that_does_not_match_its_drive_is_unusable(folders):
    record_all(folders)
    manifest = folders["manifest"]
    text = manifest.read_text(encoding="utf-8")
    # The left woofer take's reference no longer names the sweep that played.
    first = text.index('id = "close-left-woofer"')
    end = text.index("[[take]]", first) if "[[take]]" in text[first:] else len(text)
    entry = text[first:end].replace("level_dbfs=-24.0", "level_dbfs=-23.0", 1)
    manifest.write_text(text[:first] + entry + text[end:], encoding="utf-8")

    with pytest.raises(UnusableReference, match="close-left-woofer"):
        estimate_bass_rolloff(**folders)


def test_a_close_up_take_missing_frames_is_unusable(folders):
    record_all(folders, skip={("left", "port")})
    # Capture began 2000 frames before playback, so the tail's last 2000 frames
    # were never captured.
    record(folders, "left", "port", playback_frame=2000)

    with pytest.raises(UnusableReference, match="close-left-port.*missing"):
        estimate_bass_rolloff(**folders)


def test_a_sweep_on_the_wrong_speaker_is_unusable(folders):
    record_all(folders, skip={("left", "port")})
    made = sweep_stimulus(
        SWEEP,
        RATE,
        limits=LIMITS,
        history=cold_state(RATE),
        speakers=("right",),
        lead_s=LEAD_S,
        tail_s=TAIL_S,
    )
    frames = len(made.drive)
    heard = scipy.signal.fftconvolve(made.drive[:, 1], sources("left", frames)["port"])[:frames]
    rng = np.random.default_rng(3)
    device = FakeAudioDevice(
        [
            ScriptedInput(
                InputIdentity(role="umik", device=UMIK_1, channel=0, mic="", clock=UMIK_1),
                rng.integers(-(2**10), 2**10, frames, dtype=np.int32),
            ),
            ScriptedInput(
                InputIdentity(role="box", device=AUDIOBOX, channel=0, mic="", clock=AUDIOBOX),
                to_24_bits(heard) + rng.integers(-4, 5, frames, dtype=np.int32),
            ),
        ],
        output_channels=2,
    )
    record_sweep_take(
        made,
        take_id="close-left-port",
        session=PlaybackSession(device, limits=LIMITS, clock=lambda: 0.0),
        setup=two_mic_setup(),
        position=CLOSE_UP_POSITIONS[("left", "port")],
        level="listening",
        day="2026-12-05",
        portion="training",
        manifest=folders["manifest"],
        data_folder=folders["data_folder"],
    )

    with pytest.raises(UnusableReference, match="right"):
        estimate_bass_rolloff(**folders)


def test_a_sweep_that_does_not_reach_the_fade_gives_no_default_cutoff(folders):
    high = LogSweep(start_hz=100.0, stop_hz=2_000.0, duration_s=2.0, level_dbfs=-24.0)
    for speaker in ("left", "right"):
        for source in ("woofer", "port"):
            record(folders, speaker, source, sweep=high)

    with pytest.raises(UnmeasuredFade, match="fade"):
        estimate_bass_rolloff(**folders)


def test_the_port_weight_comes_from_the_measured_areas(folders):
    record_all(folders)
    folders["measured"].write_text("# nothing measured yet\n", encoding="utf-8")

    with pytest.raises(MissingMeasurement, match="near_field.woofer_area_cm2"):
        estimate_bass_rolloff(**folders)


def test_repeated_takes_in_a_group_are_averaged_and_their_spread_reported(folders):
    record_all(folders)
    record(folders, "left", "woofer", take_id="close-left-woofer-2", gain=1.06)

    estimate = estimate_bass_rolloff(**folders)

    woofer = estimate.speakers["left"].sources["woofer"]
    assert woofer.take_ids == ("close-left-woofer", "close-left-woofer-2")
    assert woofer.repeat_spread_db is not None
    assert 0.1 < float(np.max(woofer.repeat_spread_db)) < 1.0
    assert estimate.speakers["right"].sources["woofer"].repeat_spread_db is None
