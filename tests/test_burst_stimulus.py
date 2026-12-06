"""A level-check step below the crossover as a take's stimulus: short bursts at the
frequency, length and fixed level the take plan supplies, with its rest between
them. The stimulus gives the take its reproducible reference, its fixed drive, each
burst's analysis window, and its level-check series and step; every burst and the
whole train pass the pre-check before anything can play (#126, D-22, D-24, P-22,
P-27, P-28).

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
from speaker_correction.burst_stimulus import (
    BurstStimulus,
    BurstTrain,
    BurstTrainRefused,
    burst_train_from_reference,
    burst_train_stimulus,
    record_burst_train_take,
)
from speaker_correction.fixed_level import SignalRefused, rms_level_dbfs
from speaker_correction.measurement import TakeFailed, quantize_drive, two_mic_setup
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
from speaker_correction.tone_burst import ToneBurst, generate_tone_burst

RATE = 48000
LIMITS = STARTING_SUSTAINED_LIMITS

STEP = BurstTrain(
    burst=ToneBurst(frequency_hz=500.0, duration_s=0.1, level_dbfs=-12.0), count=4, rest_s=1.5
)
"""A step of the level check as a take plan gives it: four 0.1 s bursts of 500 Hz at
-12 dBFS, 1.5 s apart."""


def stimulus(train=STEP, history=None, series="lc-500hz", step=3, **options) -> BurstStimulus:
    if history is None:
        history = cold_state(RATE)
    return burst_train_stimulus(
        train, RATE, series=series, step=step, limits=LIMITS, history=history, **options
    )


def zero_crossing_frequency(samples: np.ndarray) -> float:
    sign = np.signbit(samples)
    k = np.nonzero(sign[1:] != sign[:-1])[0]
    crossings = k + samples[k] / (samples[k] - samples[k + 1])
    return RATE / (2 * float(np.mean(np.diff(crossings))))


@pytest.mark.parametrize(
    "frequency_hz, duration_s, level_dbfs, rest_s",
    [(100.0, 0.1, -6.0, 2.0), (500.0, 0.2, -12.0, 1.0), (2000.0, 0.05, -20.0, 0.5)],
)
def test_each_burst_has_the_requested_frequency_length_and_level_and_the_rest_between_is_silent(
    frequency_hz, duration_s, level_dbfs, rest_s
):
    train = BurstTrain(ToneBurst(frequency_hz, duration_s, level_dbfs), count=3, rest_s=rest_s)
    made = stimulus(train, lead_s=0.25, tail_s=0.5)

    length = round(duration_s * RATE)
    rest = round(rest_s * RATE)
    lead = round(0.25 * RATE)
    assert made.burst_frames == tuple(
        (lead + k * (length + rest), lead + k * (length + rest) + length) for k in range(3)
    )
    assert made.drive.shape == (lead + 3 * length + 2 * rest + round(0.5 * RATE), 2)
    # Silence before the first burst, between bursts for exactly the rest, and after.
    edges = [0, *(f for span in made.burst_frames for f in span), len(made.drive)]
    for first, last in zip(edges[0::2], edges[1::2], strict=True):
        assert not np.any(made.drive[first:last])
    for (_, end), (start, _) in zip(made.burst_frames, made.burst_frames[1:], strict=False):
        assert start - end == rest
    # Every burst the same samples: a fixed drive for the step.
    first, last = made.burst_frames[0]
    one = made.drive[first:last]
    for start, end in made.burst_frames[1:]:
        np.testing.assert_array_equal(made.drive[start:end], one)
    for (start, _end), (w0, w1) in zip(made.burst_frames, made.window_frames, strict=True):
        steady = made.drive[w0:w1, 0]
        assert zero_crossing_frequency(steady) == pytest.approx(frequency_hz, rel=1e-4)
        # The tone at its fixed level: peaks sqrt(2) x the RMS level asked for, and over
        # whole cycles its RMS is that level, to the 24-bit grid.
        amplitude = math.sqrt(2) * 10 ** (level_dbfs / 20)
        assert np.max(np.abs(steady)) == pytest.approx(amplitude, rel=1e-3)
        period = RATE / frequency_hz
        whole = steady[: round(int(steady.size // period) * period)]
        assert rms_level_dbfs(whole) == pytest.approx(level_dbfs, abs=0.02)
        assert made.drive[start, 0] == 0.0
    for name, level in made.window_rms_dbfs.items():
        assert level == pytest.approx(level_dbfs, abs=0.05), name


def test_the_level_check_recipe_takes_bursts_only_below_the_crossover():
    # D-22, P-28: bursts below 2.6 kHz; music-shaped noise in the tweeter's range.
    assert CROSSOVER_HZ == 2600.0
    assert stimulus(BurstTrain(ToneBurst(2599.0, 0.05, -30.0), 2, 1.0)).verdict.plays
    for frequency_hz in (CROSSOVER_HZ, 5000.0, 44.0):
        with pytest.raises(ValueError, match="crossover"):
            stimulus(BurstTrain(ToneBurst(frequency_hz, 0.05, -30.0), 2, 1.0))


def test_each_window_is_its_burst_less_the_fades():
    made = stimulus(lead_s=0.1)
    fade = round(STEP.burst.fade_s * RATE)
    assert len(made.window_frames) == STEP.count
    for (start, end), window in zip(made.burst_frames, made.window_frames, strict=True):
        assert window == (start + fade, end - fade)


def test_the_take_metadata_names_the_series_and_step_and_the_fixed_settings():
    made = stimulus(speakers=("left",))
    assert made.route == "left"
    entries = made.level_entries()
    assert entries == {
        "level_check_series": "lc-500hz",
        "level_check_step": 3,
        "requested_rms_dbfs": -12.0,
        "burst_frequency_hz": 500.0,
        "burst_duration_s": 0.1,
        "burst_count": 4,
        "burst_rest_s": 1.5,
        "route": "left",
        "window_left_rms_dbfs": made.window_rms_dbfs["left"],
    }
    parts = made.stimulus_frames()
    assert list(parts) == [f"{kind}_{n}" for n in range(1, 5) for kind in ("burst", "window")]
    assert parts["burst_2"] == made.burst_frames[1]
    assert parts["window_4"] == made.window_frames[3]


def test_the_reference_regenerates_the_same_drive_sample_for_sample():
    made = stimulus(speakers=("right",), lead_s=0.1, tail_s=0.4)

    assert made.reference.startswith("tone-burst-train series=lc-500hz step=3 ")
    train, options = burst_train_from_reference(made.reference)
    assert train == STEP
    assert options == {
        "sample_rate": RATE,
        "series": "lc-500hz",
        "step": 3,
        "speakers": ("right",),
        "lead_s": 0.1,
        "tail_s": 0.4,
    }
    again = burst_train_stimulus(train, limits=LIMITS, history=cold_state(RATE), **options)
    assert again.reference == made.reference
    np.testing.assert_array_equal(again.drive, made.drive)
    assert again.window_frames == made.window_frames
    assert again.burst_frames == made.burst_frames


@pytest.mark.parametrize(
    "reference",
    [
        "pink-noise duration_s=1.0",
        "tone-burst-train series=lc step=1",
        "tone-burst-train series=lc series=lc",
        "tone-burst-train step",
    ],
)
def test_a_reference_not_made_by_the_stimulus_is_refused(reference):
    with pytest.raises(ValueError):
        burst_train_from_reference(reference)


def test_the_drive_is_exactly_the_samples_on_the_24_bit_grid_that_passed_the_precheck():
    made = stimulus(lead_s=0.1, tail_s=0.4)

    np.testing.assert_array_equal(quantize_drive(made.drive) / 2**23, made.drive)
    assert not made.drive.flags.writeable
    verdict = precheck(made.drive, RATE, LIMITS, cold_state(RATE))
    assert verdict.plays and made.verdict.plays
    for got, want in zip(made.verdict.projected, verdict.projected, strict=True):
        assert got == want


@pytest.mark.parametrize("speakers", [("left",), ("right",), ("left", "right")])
def test_a_train_is_refused_by_accumulated_power_although_its_burst_alone_passes(speakers):
    # A 0.1 s burst whose peaks touch full scale passes alone (level-limits.md, Tones
    # and bursts). Every 0.6 s, the woofer's fast average climbs from burst to burst
    # until the second one is over its limit.
    burst = ToneBurst(500.0, 0.1, -3.02)
    alone = generate_tone_burst(burst, RATE, limits=LIMITS, history=cold_state(RATE, 1))
    assert alone.verdict.plays
    assert stimulus(BurstTrain(burst, 1, 0.5), speakers=speakers).verdict.plays

    with pytest.raises(BurstTrainRefused) as refused:
        stimulus(BurstTrain(burst, 10, 0.5), speakers=speakers)

    assert isinstance(refused.value, SignalRefused)
    assert refused.value.burst == 2
    failures = refused.value.failures
    assert {(f.band, f.average) for f in failures} == {("woofer", "fast")}
    assert {f.speaker for f in failures} == {("left", "right").index(s) for s in speakers}
    assert "burst 2" in str(refused.value)
    # With the rest the level-limits table gives (a 0.1 s burst every 2 s), it plays.
    assert stimulus(BurstTrain(burst, 10, 1.9), speakers=speakers).verdict.plays


def test_the_slow_average_can_refuse_a_late_burst_of_a_long_train():
    # 0.1 s at -5 dBFS every 0.5 s: the fast average stays under its limit, but the
    # train's mean power (-12 dBFS) builds the slow one up over many bursts.
    burst = ToneBurst(500.0, 0.1, -5.0)
    with pytest.raises(BurstTrainRefused) as refused:
        stimulus(BurstTrain(burst, 100, 0.4))
    assert refused.value.burst == 41
    assert {(f.band, f.average) for f in refused.value.failures} == {("woofer", "slow")}
    assert stimulus(BurstTrain(burst, 10, 0.4)).verdict.plays


def test_a_burst_alone_over_a_limit_is_refused_as_the_first():
    with pytest.raises(BurstTrainRefused) as refused:
        stimulus(BurstTrain(ToneBurst(500.0, 0.1, -2.9), 3, 2.0))
    assert refused.value.burst == 1
    assert {f.limit for f in refused.value.failures} == {"sample peak", "true peak"}


def test_the_train_is_checked_from_the_playback_history():
    # The step before it heats the woofer: the same train is refused straight after,
    # and plays after a rest.
    burst = ToneBurst(500.0, 0.2, -4.6)
    train = BurstTrain(burst, 1, 0.0)
    first = stimulus(train)
    after = played(cold_state(RATE), first.drive, RATE)
    with pytest.raises(BurstTrainRefused):
        stimulus(train, history=after)
    assert stimulus(train, history=advance_silence(after, 5.0)).verdict.plays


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


def record(folders, made, session, take_id="b0001"):
    data, manifest = folders
    return record_burst_train_take(
        made,
        take_id=take_id,
        session=session,
        setup=two_mic_setup(),
        position="T0",
        level="level-check",
        day="2026-12-06",
        portion="training",
        manifest=manifest,
        data_folder=data,
    )


def test_a_burst_train_take_keeps_the_reference_the_drive_the_windows_and_the_step(folders):
    data, manifest = folders
    made = stimulus(speakers=("left",), lead_s=0.1, tail_s=0.4)
    device = rig(len(made.drive), playback_frame=1234)
    session = PlaybackSession(device, limits=LIMITS, clock=lambda: 0.0)

    take = load_take(record(folders, made, session), manifest=manifest, data_folder=data)

    [sent] = device.played
    np.testing.assert_array_equal(sent, made.drive)
    np.testing.assert_array_equal(take.drive.as_played(), made.drive)
    assert take.stimulus == made.reference
    assert manifest_entry(take.take_id, manifest=manifest)["stimulus"] == made.reference
    playback = take.drive.playback
    for n, ((b0, b1), (w0, w1)) in enumerate(
        zip(made.burst_frames, made.window_frames, strict=True), start=1
    ):
        assert playback[f"burst_{n}_start_frame"] == 1234 + b0
        assert playback[f"burst_{n}_end_frame"] == 1234 + b1
        assert playback[f"window_{n}_start_frame"] == 1234 + w0
        assert playback[f"window_{n}_end_frame"] == 1234 + w1
    level = take.drive.level
    assert level["level_check_series"] == "lc-500hz"
    assert level["level_check_step"] == 3
    assert level["requested_rms_dbfs"] == -12.0
    assert level["burst_rest_s"] == 1.5
    assert level["window_left_rms_dbfs"] == pytest.approx(made.window_rms_dbfs["left"], abs=1e-12)
    assert level["right_silent"] is True


def test_a_train_the_session_refuses_sends_no_frames_to_the_fake(folders):
    made = stimulus(BurstTrain(ToneBurst(500.0, 0.2, -4.6), 1, 0.0))
    hot = played(cold_state(RATE), made.drive, RATE)
    device = rig(len(made.drive))
    session = PlaybackSession(device, limits=LIMITS, history=hot, clock=lambda: 0.0)

    with pytest.raises(TakeFailed, match="woofer fast") as failed:
        record(folders, made, session)

    assert failed.value.stage == "refused"
    assert device.played == ()
    assert not any(isinstance(entry, Played) for entry in device.log)


def test_a_stimulus_at_another_rate_than_the_device_is_refused_before_anything_opens(folders):
    made = burst_train_stimulus(
        STEP, 44100, series="lc", step=1, limits=LIMITS, history=cold_state(44100)
    )
    device = rig(48000)
    session = PlaybackSession(device, limits=LIMITS, clock=lambda: 0.0)

    with pytest.raises(TakeFailed, match="44100") as failed:
        record(folders, made, session)

    assert failed.value.stage == "drive"
    assert device.log == []


@pytest.mark.parametrize(
    "train, options",
    [
        (BurstTrain(STEP.burst, 0, 1.0), {}),
        (BurstTrain(STEP.burst, 101, 1.0), {}),
        (BurstTrain(STEP.burst, 2, -1.0), {}),
        (BurstTrain(STEP.burst, 2, math.nan), {}),
        (STEP, {"lead_s": -0.1}),
        (STEP, {"tail_s": math.inf}),
        (STEP, {"speakers": ()}),
        (STEP, {"speakers": ("centre",)}),
        (STEP, {"speakers": ("left", "left")}),
        (STEP, {"series": ""}),
        (STEP, {"series": "lc 500"}),
        (STEP, {"step": 0}),
        (STEP, {"step": True}),
        (BurstTrain(ToneBurst(500.0, 0.004, -20.0), 2, 1.0), {}),
    ],
)
def test_bad_settings_are_refused(train, options):
    with pytest.raises(ValueError):
        stimulus(train, **options)
