"""Steady multitones as a measurement stimulus: the take supplies the tones and the
fixed level, and the stimulus gives the take its reproducible reference, its exact
drive, the driven frequencies and the fixed drive level, checked by the pre-check
before anything plays (#125, D-08, P-27, P-28).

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
from speaker_correction.measurement import TakeFailed, quantize_drive, two_mic_setup
from speaker_correction.multitone import Multitone, component_levels_dbfs
from speaker_correction.multitone_stimulus import (
    MultitoneStimulus,
    multitone_from_reference,
    multitone_stimulus,
    record_multitone_take,
)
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

TONES = Multitone(
    frequencies_hz=(100.0, 300.0, 1000.0, 3000.0, 8000.0),
    relative_levels_db=(0.0, -3.0, -6.0, -12.0, -20.0),
    duration_s=4.0,
    level_dbfs=-24.0,
)
"""Five tones on whole numbers of hertz, so 1 s windows hold whole periods."""


def stimulus(tones=TONES, history=None, **options) -> MultitoneStimulus:
    if history is None:
        history = cold_state(RATE)
    return multitone_stimulus(tones, RATE, limits=LIMITS, history=history, **options)


def bin_levels_dbfs(samples: np.ndarray, frequencies) -> list[float]:
    """Each frequency's RMS level in dBFS read from the Fourier bin it sits on, for
    `samples` holding a whole number of seconds."""
    spectrum = np.fft.rfft(samples) / samples.size
    seconds = samples.size / RATE
    levels = []
    for frequency in frequencies:
        amplitude = 2 * abs(spectrum[round(frequency * seconds)])
        levels.append(20 * math.log10(amplitude / math.sqrt(2)))
    return levels


def test_the_requested_tones_and_level_are_on_the_drive():
    made = stimulus(lead_s=0.5, tail_s=1.0, settle_s=0.0)

    start, end = made.tones_frames
    assert (start, end) == (0.5 * RATE, 4.5 * RATE)
    assert made.drive.shape == (5.5 * RATE, 2)
    assert not np.any(made.drive[:start]) and not np.any(made.drive[end:])
    # One whole second inside the window, away from the fades.
    first = made.window_frames[0]
    want = component_levels_dbfs(TONES)
    for channel in (0, 1):
        tones = made.drive[start:end, channel]
        # The fixed total level, to the 24-bit grid's step.
        assert rms_level_dbfs(tones) == pytest.approx(-24.0, abs=1e-5)
        steady = made.drive[first : first + RATE, channel]
        got = bin_levels_dbfs(steady, TONES.frequencies_hz)
        # Each tone at its relative level, to the 24-bit grid; at its level within
        # the little the 10 ms fades move the share (they lower the whole RMS).
        np.testing.assert_allclose(np.subtract(got, got[0]), np.subtract(want, want[0]), atol=1e-4)
        np.testing.assert_allclose(got, want, atol=0.02)
        # Nothing but the tones: all the steady second's power is on their bins.
        power = np.abs(np.fft.rfft(steady)) ** 2
        on = sum(power[round(f)] for f in TONES.frequencies_hz)
        assert on / power.sum() > 1 - 1e-6


@pytest.mark.parametrize("low", [44.9, 30.0, 20.0])
def test_a_held_component_below_45_hz_is_refused(low):
    tones = Multitone(
        frequencies_hz=(low, 1000.0),
        relative_levels_db=(0.0, 0.0),
        duration_s=2.0,
        level_dbfs=-30.0,
    )
    with pytest.raises(ValueError, match="45"):
        stimulus(tones)


def test_a_component_at_45_hz_is_held():
    tones = Multitone(
        frequencies_hz=(45.0, 1000.0),
        relative_levels_db=(0.0, 0.0),
        duration_s=2.0,
        level_dbfs=-30.0,
    )
    assert stimulus(tones).frequencies_hz == (45.0, 1000.0)


def test_the_stimulus_gives_the_driven_frequencies_and_fixed_level_for_take_metadata():
    made = stimulus(speakers=("left",))

    assert made.frequencies_hz == TONES.frequencies_hz
    assert made.level_dbfs == -24.0
    entries = made.level_entries()
    assert entries["requested_rms_dbfs"] == -24.0
    assert entries["route"] == "left"
    assert entries["tone_count"] == 5
    for k, (frequency, level) in enumerate(
        zip(TONES.frequencies_hz, component_levels_dbfs(TONES), strict=True), start=1
    ):
        assert entries[f"tone_{k}_hz"] == frequency
        assert entries[f"tone_{k}_dbfs"] == pytest.approx(level, abs=1e-12)
    assert entries["window_left_rms_dbfs"] == pytest.approx(-24.0, abs=0.05)
    assert "window_right_rms_dbfs" not in entries


def test_the_drive_is_exactly_the_samples_on_the_24_bit_grid_that_passed_the_precheck():
    made = stimulus(lead_s=0.1, tail_s=0.4)

    np.testing.assert_array_equal(quantize_drive(made.drive) / 2**23, made.drive)
    assert not made.drive.flags.writeable
    verdict = precheck(made.drive, RATE, LIMITS, cold_state(RATE))
    assert verdict.plays and made.verdict.plays
    for got, want in zip(made.verdict.projected, verdict.projected, strict=True):
        assert got == want


@pytest.mark.parametrize(
    "tones",
    [
        TONES,
        Multitone(
            frequencies_hz=(440.0, 97.5),
            relative_levels_db=(-1.5, 0.0),
            duration_s=1.25,
            level_dbfs=-31.7,
            fade_s=0.0,
            phases_rad=(0.1, -2.3),
        ),
    ],
)
def test_the_reference_regenerates_the_same_drive_sample_for_sample(tones):
    made = stimulus(tones, speakers=("right",), lead_s=0.1, tail_s=0.4, settle_s=0.25)

    assert made.reference.startswith("multitone ")
    again_tones, options = multitone_from_reference(made.reference)
    assert again_tones == tones
    assert options == {
        "sample_rate": RATE,
        "speakers": ("right",),
        "lead_s": 0.1,
        "tail_s": 0.4,
        "settle_s": 0.25,
    }
    again = multitone_stimulus(again_tones, limits=LIMITS, history=cold_state(RATE), **options)
    assert again.reference == made.reference
    np.testing.assert_array_equal(again.drive, made.drive)
    assert again.window_frames == made.window_frames


@pytest.mark.parametrize(
    "reference",
    [
        "pink-noise duration_s=1.0",
        "multitone duration_s=1.0",
        "multitone duration_s=1.0 duration_s=2.0",
        "multitone frequencies_hz",
    ],
)
def test_a_reference_not_made_by_the_stimulus_is_refused(reference):
    with pytest.raises(ValueError):
        multitone_from_reference(reference)


def hot() -> tuple:
    """The playback history straight after 20 s of 15 kHz at -24 dBFS on both
    speakers: the tweeter's slow average over its limit."""
    t = np.arange(20 * RATE) / RATE
    tone = 10 ** (-24 / 20) * math.sqrt(2) * np.sin(2 * np.pi * 15_000 * t)
    return played(cold_state(RATE), np.stack([tone, tone], axis=1), RATE)


@pytest.mark.parametrize("speakers", [("left",), ("right",), ("left", "right")])
def test_the_multitone_is_checked_from_the_playback_history_on_every_routing(speakers):
    assert stimulus(speakers=speakers).verdict.plays
    with pytest.raises(SignalRefused, match="tweeter slow"):
        stimulus(speakers=speakers, history=hot())


def test_a_multitone_over_a_sustained_limit_is_refused_and_gives_no_drive():
    # Two held tweeter tones at -28 dBFS each total -25 dBFS: over the tweeter's
    # slow limit, though each alone passes (level-limits.md, Noise and multitones).
    loud = Multitone(
        frequencies_hz=(5000.0, 8000.0),
        relative_levels_db=(0.0, 0.0),
        duration_s=60.0,
        level_dbfs=-28.0 + 10 * math.log10(2),
    )
    with pytest.raises(SignalRefused, match="tweeter slow"):
        stimulus(loud)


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


def record(folders, made, session, take_id="m0001"):
    data, manifest = folders
    return record_multitone_take(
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


SHORT = Multitone(
    frequencies_hz=(200.0, 700.0, 2500.0),
    relative_levels_db=(0.0, -2.0, -8.0),
    duration_s=2.0,
    level_dbfs=-26.0,
)


@pytest.mark.parametrize("speakers", [("left",), ("left", "right")])
def test_a_multitone_take_keeps_the_reference_the_tones_and_the_fixed_level(folders, speakers):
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
    assert playback["tones_start_frame"] == 1234 + made.tones_frames[0]
    assert playback["tones_end_frame"] == 1234 + made.tones_frames[1]
    assert playback["window_start_frame"] == 1234 + made.window_frames[0]
    assert playback["window_end_frame"] == 1234 + made.window_frames[1]
    level = take.drive.level
    assert level["requested_rms_dbfs"] == -26.0
    assert level["route"] == made.route
    assert level["tone_count"] == 3
    assert [level[f"tone_{k}_hz"] for k in (1, 2, 3)] == list(SHORT.frequencies_hz)
    for name, value in made.window_rms_dbfs.items():
        assert level[f"window_{name}_rms_dbfs"] == pytest.approx(value, abs=1e-12)
    # The reference read back from the saved take makes the drive it holds.
    tones, options = multitone_from_reference(take.stimulus)
    again = multitone_stimulus(tones, limits=LIMITS, history=cold_state(RATE), **options)
    np.testing.assert_array_equal(again.drive, take.drive.as_played())


def test_a_sustained_level_failure_in_the_session_sends_no_frames_to_the_fake(folders):
    made = stimulus(SHORT, speakers=("right",))
    device = rig(len(made.drive))
    session = PlaybackSession(device, limits=LIMITS, history=hot(), clock=lambda: 0.0)

    with pytest.raises(TakeFailed, match="tweeter slow") as failed:
        record(folders, made, session)

    assert failed.value.stage == "refused"
    assert device.played == ()
    assert not any(isinstance(entry, Played) for entry in device.log)


def test_a_stimulus_at_another_rate_than_the_device_is_refused_before_anything_opens(folders):
    made = multitone_stimulus(SHORT, 44100, limits=LIMITS, history=cold_state(44100))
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
        {"settle_s": 2.0},  # leaves no steady window in 2 s of tones
        {"speakers": ()},
        {"speakers": ("centre",)},
        {"speakers": ("left", "left")},
    ],
)
def test_bad_settings_are_refused(options):
    with pytest.raises(ValueError):
        stimulus(SHORT, **options)
