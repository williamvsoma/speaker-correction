"""Music-shaped noise at a fixed level as the level check's tweeter step: the
tweeter recipe steps the music-shaped noise up in level in place of held tones,
and each step's stimulus gives the take its reproducible reference, its exact
drive, its analysis windows and its series and step (#127, D-22, D-24, P-27,
P-28).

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
from speaker_correction.level_check_noise import (
    DEFAULT_SETTLE_S,
    DEFAULT_STEP_S,
    LevelCheckNoise,
    LevelCheckStep,
    level_check_noise,
    noise_from_reference,
    record_level_check_take,
    tweeter_level_check_steps,
)
from speaker_correction.measurement import TakeFailed, quantize_drive, two_mic_setup
from speaker_correction.music_shaped_noise import (
    MusicShapedNoise,
    generate_music_shaped_noise,
    music_spectrum_db,
)
from speaker_correction.playback import PlaybackSession
from speaker_correction.precheck import (
    STARTING_SUSTAINED_LIMITS,
    advance_silence,
    cold_state,
    played,
    precheck,
)
from speaker_correction.sustained import CROSSOVER_HZ
from speaker_correction.takes import load_take, manifest_entry

RATE = 48000
LIMITS = STARTING_SUSTAINED_LIMITS

STEP = LevelCheckStep(
    series="tweeter-T0-1",
    step=1,
    noise=MusicShapedNoise.tweeter_portion(duration_s=1.0, level_dbfs=-30.0, seed=5),
)


def stimulus(step=STEP, history=None, **options) -> LevelCheckNoise:
    if history is None:
        history = cold_state(RATE)
    return level_check_noise(step, RATE, limits=LIMITS, history=history, **options)


def power(samples: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return np.fft.rfftfreq(samples.size, 1 / RATE), np.abs(np.fft.rfft(samples)) ** 2


def share_between(samples: np.ndarray, low: float, high: float) -> float:
    """The share of the samples' power from `low` up to (not including) `high` Hz."""
    frequency, spectrum = power(samples)
    return float(np.sum(spectrum[(frequency >= low) & (frequency < high)]) / np.sum(spectrum))


# The recipe ---------------------------------------------------------------------


def test_the_tweeter_recipe_steps_music_shaped_noise_up_in_place_of_held_tones():
    steps = tweeter_level_check_steps(
        "tweeter-T0-1", start_dbfs=-36.0, stop_dbfs=-24.0, step_db=3.0, seed=5
    )

    assert [s.step for s in steps] == [1, 2, 3, 4, 5]
    assert {s.series for s in steps} == {"tweeter-T0-1"}
    assert [s.noise.level_dbfs for s in steps] == [-36.0, -33.0, -30.0, -27.0, -24.0]
    for s in steps:
        # Music-shaped noise from the crossover up, never a tone: the tweeter portion.
        assert s.noise == MusicShapedNoise.tweeter_portion(
            DEFAULT_STEP_S, s.noise.level_dbfs, seed=5
        )
        assert (s.noise.start_hz, s.noise.stop_hz) == (CROSSOVER_HZ, 15_700.0)


def test_the_recipe_ends_at_its_stop_level_or_the_last_step_below_it():
    steps = tweeter_level_check_steps("s", start_dbfs=-40.0, stop_dbfs=-33.0, step_db=2.0)
    assert [s.noise.level_dbfs for s in steps] == [-40.0, -38.0, -36.0, -34.0]
    one = tweeter_level_check_steps("s", start_dbfs=-30.0, stop_dbfs=-30.0, step_db=1.0)
    assert [s.noise.level_dbfs for s in one] == [-30.0]
    fine = tweeter_level_check_steps("s", start_dbfs=-30.0, stop_dbfs=-29.0, step_db=0.1)
    assert len(fine) == 11
    assert fine[-1].noise.level_dbfs == -29.0
    assert fine[3].noise.level_dbfs == -29.7


@pytest.mark.parametrize(
    "series, options",
    [
        ("", {}),
        ("two words", {}),
        ("-dash", {}),
        ("s", {"step_db": 0.0}),
        ("s", {"step_db": -1.0}),
        ("s", {"step_db": math.nan}),
        ("s", {"start_dbfs": -20.0, "stop_dbfs": -30.0}),
        ("s", {"start_dbfs": math.inf}),
        ("s", {"duration_s": 0.0}),
    ],
)
def test_a_recipe_that_cannot_make_steps_is_refused(series, options):
    settings = {"start_dbfs": -36.0, "stop_dbfs": -24.0, "step_db": 3.0, **options}
    with pytest.raises(ValueError):
        tweeter_level_check_steps(series, **settings)


@pytest.mark.parametrize(
    "series, step",
    [("", 1), ("a b", 1), ("s", 0), ("s", -2), ("s", 1.0), ("s", True)],
)
def test_a_step_without_a_plain_series_name_and_a_step_from_one_is_refused(series, step):
    with pytest.raises(ValueError):
        stimulus(LevelCheckStep(series, step, STEP.noise))


# The stimulus -------------------------------------------------------------------


def test_the_drive_holds_the_stage_0_noise_at_its_level_and_music_spectrum():
    long = LevelCheckStep("s", 1, MusicShapedNoise.tweeter_portion(10.0, -30.0, seed=2))
    made = stimulus(long, lead_s=0.5, tail_s=1.0)

    start, end = made.noise_frames
    assert (start, end) == (0.5 * RATE, 10.5 * RATE)
    assert made.drive.shape == (11.5 * RATE, 2)
    assert not np.any(made.drive[:start]) and not np.any(made.drive[end:])
    # The generator's contract (#28): its checked samples, put on the 24-bit grid.
    stage_0 = generate_music_shaped_noise(
        long.noise, RATE, limits=LIMITS, history=cold_state(RATE)
    ).samples
    np.testing.assert_array_equal(made.drive[start:end], quantize_drive(stage_0) / 2**23)
    for channel in (0, 1):
        noise = made.drive[start:end, channel]
        # The requested RMS level, to the 24-bit grid's step.
        assert rms_level_dbfs(noise) == pytest.approx(-30.0, abs=1e-4)
        # The music spectrum's fall from octave to octave above the crossover.
        frequency, spectrum = power(noise)
        fit = 10 ** (music_spectrum_db(np.maximum(frequency, 1.0)) / 10)
        for low in (2700.0, 3200.0, 4800.0, 6400.0):
            high = 1.5 * low
            band = (frequency >= low) & (frequency < high)
            got = np.sum(spectrum[band]) / np.sum(
                spectrum[(frequency >= 2700) & (frequency < 15_000)]
            )
            want = np.sum(fit[band]) / np.sum(fit[(frequency >= 2700) & (frequency < 15_000)])
            assert 10 * math.log10(got / want) == pytest.approx(0.0, abs=0.1), low
        # No held tone: no bin stands out of the noise by more than random spread.
        in_band = (
            spectrum[(frequency >= 2700) & (frequency < 15_000)]
            / fit[(frequency >= 2700) & (frequency < 15_000)]
        )
        assert in_band.max() / in_band.mean() < 3
        # Nothing below the crossover or above the fit but the fades' trace.
        assert share_between(noise, 0.0, 2400.0) < 1e-4
        assert share_between(noise, 16_500.0, RATE) < 1e-4


def test_the_windows_are_the_noise_and_its_steady_part_after_the_fade_and_settling():
    made = stimulus(lead_s=0.25, tail_s=0.5, settle_s=0.3)

    fade = round(STEP.noise.fade_s * RATE)
    start, end = made.noise_frames
    assert (start, end) == (round(0.25 * RATE), round(1.25 * RATE))
    assert made.window_frames == (start + fade + round(0.3 * RATE), end - fade)
    assert stimulus().window_frames == (fade + round(DEFAULT_SETTLE_S * RATE), RATE - fade)
    assert made.analysis_windows == {"noise": (start, end), "window": made.window_frames}


def test_each_route_reports_the_digital_rms_in_the_window():
    left = stimulus(speakers=("left",))
    both = stimulus()

    np.testing.assert_array_equal(left.drive[:, 0], both.drive[:, 0])
    assert not np.any(left.drive[:, 1])
    first, last = both.window_frames
    want = rms_level_dbfs(both.drive[first:last, 0])
    assert left.window_rms_dbfs == {"left": want}
    assert both.window_rms_dbfs == {"left": want, "right": want}
    assert want == pytest.approx(-30.0, abs=0.3)
    assert both.window_power_dbfs - left.window_power_dbfs == pytest.approx(
        10 * math.log10(2), abs=1e-9
    )


def test_each_step_s_drive_is_the_same_noise_at_its_fixed_level():
    steps = tweeter_level_check_steps("s", start_dbfs=-36.0, stop_dbfs=-30.0, step_db=3.0)
    drives = [stimulus(s).drive for s in steps]

    for lower, higher in zip(drives, drives[1:], strict=False):
        # Only the gain differs from one step to the next, to the grid's step.
        np.testing.assert_allclose(higher, lower * 10 ** (3 / 20), rtol=0, atol=2 / 2**23)
    # The same step made again is the same drive, sample for sample.
    np.testing.assert_array_equal(stimulus(steps[1]).drive, drives[1])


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

    assert made.reference.startswith("music-shaped-noise ")
    noise, options = noise_from_reference(made.reference)
    assert noise == STEP.noise
    assert options == {
        "sample_rate": RATE,
        "speakers": ("right",),
        "lead_s": 0.1,
        "tail_s": 0.4,
        "settle_s": 0.25,
    }
    again = level_check_noise(
        LevelCheckStep("another-series", 7, noise),
        limits=LIMITS,
        history=cold_state(RATE),
        **options,
    )
    assert again.reference == made.reference
    np.testing.assert_array_equal(again.drive, made.drive)
    assert again.window_frames == made.window_frames


@pytest.mark.parametrize(
    "reference",
    [
        "pink-noise duration_s=1.0",
        "music-shaped-noise duration_s=1.0",
        "music-shaped-noise duration_s=1.0 duration_s=2.0",
        "music-shaped-noise seed",
    ],
)
def test_a_reference_not_made_by_the_stimulus_is_refused(reference):
    with pytest.raises(ValueError):
        noise_from_reference(reference)


def test_the_series_and_step_go_to_the_take_metadata_apart_from_the_reference():
    made = stimulus(LevelCheckStep("tweeter-T0-2", 4, STEP.noise))

    assert made.level_check_entries() == {"series": "tweeter-T0-2", "step": 4}
    assert "tweeter-T0-2" not in made.reference
    assert made.level_entries()["requested_rms_dbfs"] == -30.0
    assert made.level_entries()["route"] == "left+right"


# The pre-check ------------------------------------------------------------------


def hot() -> tuple:
    """The playback history straight after 20 s of 15 kHz at -24 dBFS on both
    speakers: the tweeter's slow average over its limit."""
    t = np.arange(20 * RATE) / RATE
    tone = 10 ** (-24 / 20) * math.sqrt(2) * np.sin(2 * np.pi * 15_000 * t)
    return played(cold_state(RATE), np.stack([tone, tone], axis=1), RATE)


@pytest.mark.parametrize("speakers", [("left",), ("right",), ("left", "right")])
def test_the_step_is_checked_from_the_playback_history_on_every_routing(speakers):
    assert stimulus(speakers=speakers).verdict.plays
    with pytest.raises(SignalRefused, match="tweeter slow"):
        stimulus(speakers=speakers, history=hot())


def test_a_step_too_loud_for_the_tweeter_s_fast_limit_is_refused():
    # level-limits.md: 1 s in the tweeter band reaches the fast limit near -22.5 dBFS.
    loud = LevelCheckStep("s", 9, MusicShapedNoise.tweeter_portion(1.0, -20.0))
    with pytest.raises(SignalRefused, match="tweeter fast"):
        stimulus(loud)


# The take -----------------------------------------------------------------------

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


def record(folders, made, session, take_id="c0001"):
    data, manifest = folders
    return record_level_check_take(
        made,
        take_id=take_id,
        session=session,
        setup=two_mic_setup(),
        position="T0",
        level="level-check",
        day="2026-12-06",
        portion="training",
        block_frames=4800,
        manifest=manifest,
        data_folder=data,
    )


def test_a_step_s_take_keeps_its_reference_drive_windows_levels_series_and_step(folders):
    data, manifest = folders
    made = stimulus(LevelCheckStep("tweeter-T0-1", 3, STEP.noise), lead_s=0.1, tail_s=0.4)
    device = rig(len(made.drive), playback_frame=1234)
    session = PlaybackSession(device, limits=LIMITS, clock=lambda: 0.0)

    take = load_take(record(folders, made, session), manifest=manifest, data_folder=data)

    [sent] = device.played
    np.testing.assert_array_equal(sent, made.drive)
    np.testing.assert_array_equal(take.drive.as_played(), made.drive)
    assert take.stimulus == made.reference
    entry = manifest_entry(take.take_id, manifest=manifest)
    assert entry["stimulus"] == made.reference
    assert entry["level_check"] == {"series": "tweeter-T0-1", "step": 3}
    assert take.level_check == {"series": "tweeter-T0-1", "step": 3}
    playback = take.drive.playback
    assert playback["noise_start_frame"] == 1234 + made.noise_frames[0]
    assert playback["noise_end_frame"] == 1234 + made.noise_frames[1]
    assert playback["window_start_frame"] == 1234 + made.window_frames[0]
    assert playback["window_end_frame"] == 1234 + made.window_frames[1]
    level = take.drive.level
    assert level["requested_rms_dbfs"] == -30.0
    assert level["route"] == "left+right"
    assert level["window_power_dbfs"] == pytest.approx(made.window_power_dbfs, abs=1e-12)


def test_a_step_the_session_refuses_sends_no_frames_to_the_fake(folders):
    made = stimulus(speakers=("right",))
    device = rig(len(made.drive))
    session = PlaybackSession(device, limits=LIMITS, history=hot(), clock=lambda: 0.0)

    with pytest.raises(TakeFailed, match="tweeter slow") as failed:
        record(folders, made, session)

    assert failed.value.stage == "refused"
    assert device.played == ()
    assert not any(isinstance(entry, Played) for entry in device.log)


def test_a_series_plays_step_by_step_until_the_precheck_refuses_a_step(folders):
    # The recipe from -33 dBFS up in 3 dB steps, each step made from the history the
    # session will have after a 2 s rest. The refused step exists only as a refusal:
    # no drive, and nothing more goes to the device.
    steps = tweeter_level_check_steps(
        "tweeter-T0-1", start_dbfs=-33.0, stop_dbfs=-15.0, step_db=3.0
    )
    now = [0.0]
    device = rig(20 * RATE)
    session = PlaybackSession(device, limits=LIMITS, clock=lambda: now[0])
    recorded, refused = [], None
    for step in steps:
        now[0] += 2.0
        history = advance_silence(session.history, 2.0)
        try:
            made = stimulus(step, history=history)
        except SignalRefused as error:
            refused = (step, error)
            break
        recorded.append(record(folders, made, session, take_id=f"c{step.step:04d}"))
        now[0] += step.noise.duration_s

    assert [step.noise.level_dbfs for step in steps[: len(recorded)]] == [
        -33.0,
        -30.0,
        -27.0,
        -24.0,
    ]
    assert refused is not None and refused[0].noise.level_dbfs == -21.0
    assert "tweeter fast" in str(refused[1])
    assert len(device.played) == 4


def test_a_stimulus_at_another_rate_than_the_device_is_refused_before_anything_opens(folders):
    made = level_check_noise(STEP, 44100, limits=LIMITS, history=cold_state(44100))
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
        {"settle_s": -1.0},
        {"settle_s": 1.0},  # leaves no steady window in a 1 s step
        {"speakers": ()},
        {"speakers": ("centre",)},
        {"speakers": ("left", "left")},
    ],
)
def test_bad_settings_are_refused(options):
    with pytest.raises(ValueError):
        stimulus(**options)
