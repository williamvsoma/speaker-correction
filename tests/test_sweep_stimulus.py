"""A sine sweep as a measurement stimulus: the take names its range, duration and
fixed RMS level, and the stimulus gives the take its reproducible reference, its
exact drive and the frames where the sweep plays (#123, D-08, D-16, P-27, P-28,
P-34).

Nothing here plays or records: the device is the in-memory fake."""

import math

import numpy as np
import pytest
from scipy.signal import hilbert

from speaker_correction.audio_device import (
    AUDIOBOX,
    UMIK_1,
    FakeAudioDevice,
    InputIdentity,
    Played,
    ScriptedInput,
)
from speaker_correction.fixed_level import SignalRefused, rms_level_dbfs
from speaker_correction.log_sweep import LogSweep
from speaker_correction.measurement import TakeFailed, quantize_drive, two_mic_setup
from speaker_correction.playback import PlaybackSession
from speaker_correction.precheck import (
    STARTING_SUSTAINED_LIMITS,
    cold_state,
    played,
    precheck,
)
from speaker_correction.sweep_stimulus import (
    SweepStimulus,
    record_sweep_take,
    sweep_from_reference,
    sweep_stimulus,
)
from speaker_correction.takes import load_take, manifest_entry

RATE = 48000
LIMITS = STARTING_SUSTAINED_LIMITS

ROOM = LogSweep(start_hz=20.0, stop_hz=20_000.0, duration_s=10.0, level_dbfs=-24.0)
"""level-limits.md, Sweeps: a 10 s sweep from 20 Hz to 20 kHz may be -24 dBFS."""

MARKER = LogSweep(start_hz=100.0, stop_hz=16_000.0, duration_s=1.0, level_dbfs=-24.0)
"""A short timing-reference sweep (P-34)."""


def stimulus(sweep=ROOM, history=None, **options) -> SweepStimulus:
    if history is None:
        history = cold_state(RATE)
    return sweep_stimulus(sweep, RATE, limits=LIMITS, history=history, **options)


def instantaneous_frequency(samples: np.ndarray) -> np.ndarray:
    phase = np.unwrap(np.angle(hilbert(samples)))
    return np.diff(phase) * RATE / (2 * np.pi)


def test_the_sweep_has_the_requested_range_duration_and_fixed_rms_level_at_48_khz():
    made = stimulus(ROOM, lead_s=0.5, tail_s=2.0)

    assert made.sample_rate == RATE
    assert made.drive.shape == ((0.5 + 10 + 2) * RATE, 2)
    start, end = made.sweep_frames
    assert (start, end) == (0.5 * RATE, 10.5 * RATE)
    assert end - start == 10 * RATE
    # Silence before and after the sweep, for the room's decay.
    assert not np.any(made.drive[:start])
    assert not np.any(made.drive[end:])
    for channel in (0, 1):
        sweep = made.drive[start:end, channel]
        assert rms_level_dbfs(sweep) == pytest.approx(-24.0, abs=1e-6)
        frequency = instantaneous_frequency(sweep)
        t = (np.arange(frequency.size) + 0.5) / RATE
        inside = (t > 0.5) & (t < 9.5)
        slope, intercept = np.polyfit(t[inside], np.log(frequency[inside]), 1)
        assert math.exp(intercept) == pytest.approx(20.0, rel=0.01)
        assert math.exp(intercept + slope * 10.0) == pytest.approx(20_000.0, rel=0.01)


def test_the_drive_is_exactly_the_samples_on_the_24_bit_grid_that_passed_the_precheck():
    made = stimulus(MARKER, lead_s=0.1, tail_s=0.4)

    grid = quantize_drive(made.drive)
    np.testing.assert_array_equal(grid / 2**23, made.drive)
    assert not made.drive.flags.writeable
    verdict = precheck(made.drive, RATE, LIMITS, cold_state(RATE))
    assert verdict.plays and made.verdict.plays
    for got, want in zip(made.verdict.projected, verdict.projected, strict=True):
        assert got == want


def test_the_reference_regenerates_the_same_drive_sample_for_sample():
    made = stimulus(MARKER, speakers=("right",), lead_s=0.1, tail_s=0.4)

    sweep, options = sweep_from_reference(made.reference)
    assert sweep == MARKER
    assert options == {"sample_rate": RATE, "speakers": ("right",), "lead_s": 0.1, "tail_s": 0.4}
    again = sweep_stimulus(sweep, limits=LIMITS, history=cold_state(RATE), **options)
    assert again.reference == made.reference
    np.testing.assert_array_equal(again.drive, made.drive)
    # Played on the right alone, the left silent (D-16).
    assert not np.any(made.drive[:, 0])
    assert made.reference.startswith("log-sweep ")


def test_a_reference_not_made_by_the_stimulus_is_refused():
    with pytest.raises(ValueError, match="log-sweep"):
        sweep_from_reference("tones-1k-3k")
    with pytest.raises(ValueError, match="start_hz"):
        sweep_from_reference("log-sweep stop_hz=100")


def test_a_sweep_over_the_limits_is_refused_before_it_can_reach_a_device():
    # REW's default level, 12 dB over the table's -24 dBFS: the tweeter refuses it.
    with pytest.raises(SignalRefused, match="tweeter fast") as refused:
        stimulus(LogSweep(20.0, 20_000.0, 10.0, -12.0))
    assert refused.value.failures


TWEETER_MARKER = LogSweep(2_000.0, 20_000.0, 5.0, -24.25)
"""Nearly all in the tweeter band: plays cold, not straight after `after_loud`."""


def after_loud() -> tuple:
    """The playback history straight after #19's fixture, 20 s of 15 kHz at
    -25.5 dBFS on both speakers: the tweeter's slow average just under its limit."""
    t = np.arange(20 * RATE) / RATE
    tone = 10 ** (-25.5 / 20) * math.sqrt(2) * np.sin(2 * np.pi * 15_000 * t)
    return played(cold_state(RATE), np.stack([tone, tone], axis=1), RATE)


def test_the_sweep_is_checked_from_the_playback_history_it_follows():
    assert stimulus(TWEETER_MARKER).verdict.plays
    with pytest.raises(SignalRefused, match="tweeter slow"):
        stimulus(TWEETER_MARKER, history=after_loud())


UMIK = InputIdentity(role="umik", device=UMIK_1, channel=0, mic="", clock=UMIK_1)
BOX_1 = InputIdentity(role="box-1", device=AUDIOBOX, channel=0, mic="", clock=AUDIOBOX)


def rig(frames: int, playback_frame: int = 1234) -> FakeAudioDevice:
    rng = np.random.default_rng(0)
    return FakeAudioDevice(
        [
            ScriptedInput(UMIK, rng.integers(-(2**20), 2**20, frames, dtype=np.int32)),
            ScriptedInput(BOX_1, rng.integers(-(2**20), 2**20, frames, dtype=np.int32)),
        ],
        output_channels=2,
        playback_frame=playback_frame,
    )


@pytest.fixture
def folders(tmp_path):
    data = tmp_path / "data"
    manifest = tmp_path / "rig" / "takes.toml"
    manifest.parent.mkdir()
    manifest.write_text("# The take manifest, for a test.\n", encoding="utf-8")
    return data, manifest


def record(folders, made, session, take_id="s0001"):
    data, manifest = folders
    return record_sweep_take(
        made,
        take_id=take_id,
        session=session,
        setup=two_mic_setup(),
        position="T0",
        level="listening",
        day="2026-12-05",
        portion="training",
        block_frames=4800,
        manifest=manifest,
        data_folder=data,
    )


def test_a_sweep_take_keeps_the_reference_the_exact_drive_and_the_sweep_frames(folders):
    data, manifest = folders
    made = stimulus(MARKER, speakers=("left",), lead_s=0.1, tail_s=0.4)
    device = rig(len(made.drive), playback_frame=1234)
    session = PlaybackSession(device, limits=LIMITS, clock=lambda: 0.0)

    take = load_take(record(folders, made, session), manifest=manifest, data_folder=data)

    [sent] = device.played
    np.testing.assert_array_equal(sent, made.drive)
    assert take.stimulus == made.reference
    np.testing.assert_array_equal(take.drive.as_played(), made.drive)
    playback = take.drive.playback
    assert playback["start_frame"] == 1234
    assert playback["end_frame"] == 1234 + len(made.drive)
    # The sweep itself, on the playback clock: 0.1 s in, 1 s long.
    assert playback["sweep_start_frame"] == 1234 + 4800
    assert playback["sweep_end_frame"] == 1234 + 4800 + RATE
    assert manifest_entry(take.take_id, manifest=manifest)["stimulus"] == made.reference
    level = take.drive.level
    assert level["left_rms_dbfs"] == pytest.approx(
        rms_level_dbfs(made.drive[:, 0]), abs=1e-9
    )
    assert level["right_silent"] is True


def test_a_sweep_the_session_refuses_sends_no_frames_to_the_fake(folders):
    # Made from a cold history, played in a session that has just played loud.
    made = stimulus(TWEETER_MARKER)
    device = rig(len(made.drive))
    session = PlaybackSession(device, limits=LIMITS, history=after_loud(), clock=lambda: 0.0)

    with pytest.raises(TakeFailed, match="tweeter slow") as failed:
        record(folders, made, session)

    assert failed.value.stage == "refused"
    assert device.played == ()
    assert not any(isinstance(entry, Played) for entry in device.log)


def test_a_stimulus_at_another_rate_than_the_device_is_refused_before_anything_opens(folders):
    made = sweep_stimulus(
        LogSweep(100.0, 16_000.0, 0.5, -24.0), 44100, limits=LIMITS, history=cold_state(44100)
    )
    device = rig(48000)
    session = PlaybackSession(device, limits=LIMITS, clock=lambda: 0.0)

    with pytest.raises(TakeFailed, match="44100") as failed:
        record(folders, made, session)

    assert failed.value.stage == "drive"
    assert device.log == []


@pytest.mark.parametrize(
    "options",
    [
        {"lead_s": -0.1},
        {"tail_s": math.inf},
        {"speakers": ()},
        {"speakers": ("centre",)},
        {"speakers": ("left", "left")},
    ],
)
def test_bad_settings_are_refused(options):
    with pytest.raises(ValueError):
        stimulus(MARKER, **options)
