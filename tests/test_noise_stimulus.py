"""Pink noise at a fixed RMS level as a take's stimulus for the SPL estimate: the
take names its band, duration, level and seed, and the stimulus gives the take its
reproducible reference, its exact drive, the steady measurement window and the
digital RMS of each route in it (#124, Q-06, D-27, P-18, P-27, P-28).

Nothing here plays or records: the device is the in-memory fake."""

import math

import numpy as np
import pytest

from speaker_correction.audio_device import (
    AUDIOBOX,
    UMIK_1,
    FakeAudioDevice,
    InputIdentity,
    Played,
    ScriptedInput,
)
from speaker_correction.fixed_level import SignalRefused, rms_level_dbfs
from speaker_correction.measurement import TakeFailed, quantize_drive, record_take, two_mic_setup
from speaker_correction.noise_stimulus import (
    SPL_ESTIMATE_MAX_DBFS,
    NoiseStimulus,
    noise_from_reference,
    pink_noise_stimulus,
    record_noise_take,
)
from speaker_correction.pink_noise import PinkNoise
from speaker_correction.playback import PlaybackSession
from speaker_correction.precheck import (
    STARTING_SUSTAINED_LIMITS,
    cold_state,
    played,
    precheck,
)
from speaker_correction.takes import load_take, manifest_entry

RATE = 48000
LIMITS = STARTING_SUSTAINED_LIMITS

ESTIMATE = PinkNoise(duration_s=10.0, level_dbfs=-22.0, seed=7)
"""measurement.md, Estimating the full-scale level: pink noise at -22 dBFS RMS or
lower, 20 Hz to 20 kHz (level-limits.md, Noise and multitones)."""


def stimulus(noise=ESTIMATE, history=None, **options) -> NoiseStimulus:
    if history is None:
        history = cold_state(RATE)
    return pink_noise_stimulus(noise, RATE, limits=LIMITS, history=history, **options)


def power_between(samples: np.ndarray, low: float, high: float) -> float:
    """The share of the samples' power from `low` up to (not including) `high` Hz."""
    power = np.abs(np.fft.rfft(samples)) ** 2
    frequency = np.fft.rfftfreq(samples.size, 1 / RATE)
    return float(np.sum(power[(frequency >= low) & (frequency < high)]) / np.sum(power))


def test_the_noise_has_the_requested_band_shape_and_rms_level_on_the_drive():
    made = stimulus(lead_s=0.5, tail_s=1.0)

    start, end = made.noise_frames
    assert (start, end) == (0.5 * RATE, 10.5 * RATE)
    assert made.drive.shape == (11.5 * RATE, 2)
    assert not np.any(made.drive[:start])
    assert not np.any(made.drive[end:])
    octaves = math.log2(20_000 / 20)
    for channel in (0, 1):
        noise = made.drive[start:end, channel]
        # The requested level, to the 24-bit grid's step.
        assert rms_level_dbfs(noise) == pytest.approx(-22.0, abs=1e-5)
        # Equal power in each whole octave of the band, nothing outside it.
        for k in range(9):
            low = 20.0 * 2**k
            share = power_between(noise, low, 2 * low)
            assert 10 * math.log10(share * octaves) == pytest.approx(0.0, abs=0.1), low
        assert power_between(noise, 0.0, 15.0) < 1e-4
        assert power_between(noise, 21_000.0, RATE) < 1e-4


def test_the_spl_estimate_takes_minus_22_dbfs_rms_or_lower():
    assert SPL_ESTIMATE_MAX_DBFS == -22.0
    assert stimulus(PinkNoise(duration_s=5.0, level_dbfs=-22.0)).noise.level_dbfs == -22.0
    assert stimulus(PinkNoise(duration_s=5.0, level_dbfs=-30.0)).noise.level_dbfs == -30.0
    with pytest.raises(ValueError, match="-22"):
        stimulus(PinkNoise(duration_s=5.0, level_dbfs=-21.9))


def test_the_window_is_the_steady_noise_after_the_fade_and_settling_time():
    made = stimulus(lead_s=0.5, tail_s=1.0, settle_s=1.5)

    fade = round(ESTIMATE.fade_s * RATE)
    start, end = made.noise_frames
    assert made.window_frames == (start + fade + round(1.5 * RATE), end - fade)
    assert made.settle_s == 1.5


def test_each_route_reports_the_digital_rms_in_the_window():
    left = stimulus(speakers=("left",))
    right = stimulus(speakers=("right",))
    both = stimulus()

    assert (left.route, right.route, both.route) == ("left", "right", "left+right")
    first, last = both.window_frames
    assert left.window_frames == both.window_frames == right.window_frames
    # The same noise on each speaker, whichever plays: one speaker's channel is the
    # same alone and with the other.
    np.testing.assert_array_equal(left.drive[:, 0], both.drive[:, 0])
    np.testing.assert_array_equal(right.drive[:, 1], both.drive[:, 1])
    assert not np.any(left.drive[:, 1]) and not np.any(right.drive[:, 0])
    want = rms_level_dbfs(both.drive[first:last, 0])
    assert left.window_rms_dbfs == {"left": want}
    assert right.window_rms_dbfs == {"right": want}
    assert both.window_rms_dbfs == {"left": want, "right": want}
    # Close to the requested level: the window is most of a steady noise.
    assert want == pytest.approx(-22.0, abs=0.1)
    # Both speakers send twice the power of one: the digital level difference the
    # full-scale estimate works from.
    assert left.window_power_dbfs == pytest.approx(want, abs=1e-12)
    assert both.window_power_dbfs - left.window_power_dbfs == pytest.approx(
        10 * math.log10(2), abs=1e-9
    )


def test_the_drive_is_exactly_the_samples_on_the_24_bit_grid_that_passed_the_precheck():
    made = stimulus(lead_s=0.1, tail_s=0.4)

    np.testing.assert_array_equal(quantize_drive(made.drive) / 2**23, made.drive)
    assert not made.drive.flags.writeable
    verdict = precheck(made.drive, RATE, LIMITS, cold_state(RATE))
    assert verdict.plays and made.verdict.plays
    for got, want in zip(made.verdict.projected, verdict.projected, strict=True):
        assert got == want


def test_the_reference_regenerates_the_same_drive_sample_for_sample():
    made = stimulus(speakers=("right",), lead_s=0.1, tail_s=0.4, settle_s=0.25)

    assert made.reference.startswith("pink-noise ")
    noise, options = noise_from_reference(made.reference)
    assert noise == ESTIMATE
    assert options == {
        "sample_rate": RATE,
        "speakers": ("right",),
        "lead_s": 0.1,
        "tail_s": 0.4,
        "settle_s": 0.25,
    }
    again = pink_noise_stimulus(noise, limits=LIMITS, history=cold_state(RATE), **options)
    assert again.reference == made.reference
    np.testing.assert_array_equal(again.drive, made.drive)
    assert again.window_frames == made.window_frames


@pytest.mark.parametrize(
    "reference",
    [
        "log-sweep start_hz=20.0",
        "pink-noise duration_s=1.0",
        "pink-noise duration_s=1.0 duration_s=2.0",
        "pink-noise seed",
    ],
)
def test_a_reference_not_made_by_the_stimulus_is_refused(reference):
    with pytest.raises(ValueError):
        noise_from_reference(reference)


def hot() -> tuple:
    """The playback history straight after 20 s of 15 kHz at -24 dBFS on both
    speakers: the tweeter's slow average over its limit."""
    t = np.arange(20 * RATE) / RATE
    tone = 10 ** (-24 / 20) * math.sqrt(2) * np.sin(2 * np.pi * 15_000 * t)
    return played(cold_state(RATE), np.stack([tone, tone], axis=1), RATE)


@pytest.mark.parametrize("speakers", [("left",), ("right",), ("left", "right")])
def test_the_noise_is_checked_from_the_playback_history_on_every_routing(speakers):
    assert stimulus(speakers=speakers).verdict.plays
    with pytest.raises(SignalRefused, match="tweeter slow"):
        stimulus(speakers=speakers, history=hot())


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


def record(folders, made, session, take_id="n0001"):
    data, manifest = folders
    return record_noise_take(
        made,
        take_id=take_id,
        session=session,
        setup=two_mic_setup(),
        position="T0",
        level="listening",
        day="2026-12-06",
        portion="training",
        block_frames=4800,
        manifest=manifest,
        data_folder=data,
    )


SHORT = PinkNoise(duration_s=3.0, level_dbfs=-24.0, seed=3)


@pytest.mark.parametrize("speakers", [("left",), ("left", "right")])
def test_a_noise_take_keeps_the_reference_the_drive_the_window_and_its_rms(folders, speakers):
    data, manifest = folders
    made = stimulus(SHORT, speakers=speakers, lead_s=0.1, tail_s=0.4, settle_s=0.5)
    device = rig(len(made.drive), playback_frame=1234)
    session = PlaybackSession(device, limits=LIMITS, clock=lambda: 0.0)

    take = load_take(record(folders, made, session), manifest=manifest, data_folder=data)

    [sent] = device.played
    np.testing.assert_array_equal(sent, made.drive)
    np.testing.assert_array_equal(take.drive.as_played(), made.drive)
    assert take.stimulus == made.reference
    assert manifest_entry(take.take_id, manifest=manifest)["stimulus"] == made.reference
    playback = take.drive.playback
    assert playback["noise_start_frame"] == 1234 + made.noise_frames[0]
    assert playback["noise_end_frame"] == 1234 + made.noise_frames[1]
    assert playback["window_start_frame"] == 1234 + made.window_frames[0]
    assert playback["window_end_frame"] == 1234 + made.window_frames[1]
    level = take.drive.level
    assert level["requested_rms_dbfs"] == -24.0
    assert level["route"] == made.route
    for name, value in made.window_rms_dbfs.items():
        assert level[f"window_{name}_rms_dbfs"] == pytest.approx(value, abs=1e-12)
    assert level["window_power_dbfs"] == pytest.approx(made.window_power_dbfs, abs=1e-12)
    # Recomputed from the saved drive and window, the stored levels agree.
    first, last = made.window_frames
    saved = take.drive.as_played()
    assert level["window_left_rms_dbfs"] == pytest.approx(
        rms_level_dbfs(saved[first:last, 0]), abs=1e-12
    )
    if speakers == ("left",):
        assert "window_right_rms_dbfs" not in level
        assert level["right_silent"] is True


def test_a_noise_the_session_refuses_sends_no_frames_to_the_fake(folders):
    made = stimulus(SHORT, speakers=("right",))
    device = rig(len(made.drive))
    session = PlaybackSession(device, limits=LIMITS, history=hot(), clock=lambda: 0.0)

    with pytest.raises(TakeFailed, match="tweeter slow") as failed:
        record(folders, made, session)

    assert failed.value.stage == "refused"
    assert device.played == ()
    assert not any(isinstance(entry, Played) for entry in device.log)


def test_a_stimulus_at_another_rate_than_the_device_is_refused_before_anything_opens(folders):
    made = pink_noise_stimulus(SHORT, 44100, limits=LIMITS, history=cold_state(44100))
    device = rig(48000)
    session = PlaybackSession(device, limits=LIMITS, clock=lambda: 0.0)

    with pytest.raises(TakeFailed, match="44100") as failed:
        record(folders, made, session)

    assert failed.value.stage == "drive"
    assert device.log == []


def test_a_drive_level_entry_may_not_replace_a_checked_level(folders):
    data, manifest = folders
    made = stimulus(SHORT)
    device = rig(len(made.drive))
    session = PlaybackSession(device, limits=LIMITS, clock=lambda: 0.0)

    with pytest.raises(TakeFailed, match="left_rms_dbfs") as failed:
        record_take(
            made.drive,
            take_id="n0002",
            session=session,
            setup=two_mic_setup(),
            position="T0",
            level="listening",
            day="2026-12-06",
            stimulus=made.reference,
            portion="training",
            drive_level={"left_rms_dbfs": -10.0},
            manifest=manifest,
            data_folder=data,
        )

    assert failed.value.stage == "drive"
    assert device.log == []


@pytest.mark.parametrize(
    "options",
    [
        {"lead_s": -0.1},
        {"tail_s": math.inf},
        {"settle_s": -1.0},
        {"settle_s": 3.0},  # leaves no steady window in 3 s of noise
        {"speakers": ()},
        {"speakers": ("centre",)},
        {"speakers": ("left", "left")},
    ],
)
def test_bad_settings_are_refused(options):
    with pytest.raises(ValueError):
        stimulus(SHORT, **options)
