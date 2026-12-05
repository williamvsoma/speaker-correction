"""A recorded sweep take yields its impulse response, referenced to playback (#158,
D-08, P-34).

The takes are recorded on the in-memory fake: the timing mic's samples are the drive
through a known impulse response, so what comes back can be checked against it.
Nothing here plays or records."""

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
from speaker_correction.log_sweep import LogSweep
from speaker_correction.measurement import MEASUREMENT, two_mic_setup
from speaker_correction.playback import PlaybackSession
from speaker_correction.precheck import STARTING_SUSTAINED_LIMITS, cold_state
from speaker_correction.sweep_response import (
    RESPONSE_UNITS,
    TIMING_REFERENCE,
    NotOnPlaybackGrid,
    SweepWindowError,
    extract_sweep_response,
)
from speaker_correction.sweep_stimulus import record_sweep_take, sweep_stimulus
from speaker_correction.takes import load_take

RATE = 48000
LIMITS = STARTING_SUSTAINED_LIMITS
SWEEP = LogSweep(start_hz=100.0, stop_hz=16_000.0, duration_s=1.0, level_dbfs=-24.0)
LEAD_S, TAIL_S = 0.1, 0.4

DIRECT, DIRECT_GAIN = 137, 0.5
"""The direct sound arrives 137 frames after the drive frame went out (about 1 m)."""
REFLECTION, REFLECTION_GAIN = 348, 0.2
"""A reflection 211 frames later, 0.4 of the direct sound (-8 dB)."""


def room() -> np.ndarray:
    h = np.zeros(400)
    h[DIRECT] = DIRECT_GAIN
    h[REFLECTION] = REFLECTION_GAIN
    return h


def heard(drive: np.ndarray, h: np.ndarray, gain: float = 1.0) -> np.ndarray:
    """What a mic on the playback clock hears of the left speaker, in mic full scale."""
    return gain * np.convolve(drive[:, 0], h)[: len(drive)]


def to_24_bits(signal: np.ndarray) -> np.ndarray:
    """Native 24-bit samples, clipped at the input's full scale as the ADC clips."""
    return np.clip(np.rint(signal * 2**23), -(2**23), 2**23 - 1).astype(np.int32)


@pytest.fixture
def folders(tmp_path):
    data = tmp_path / "data"
    manifest = tmp_path / "rig" / "takes.toml"
    manifest.parent.mkdir()
    manifest.write_text("# The take manifest, for a test.\n", encoding="utf-8")
    return data, manifest


def record(folders, *, playback_frame=0, take_id="ir0001", speakers=("left",)):
    """A sweep take on the fake: the timing mic (AudioBox, playback clock) hears the
    drive through `room()`, with playback at its frame
    `playback_frame`; the UMIK-1 on its own clock hears noise."""
    data, manifest = folders
    made = sweep_stimulus(
        SWEEP,
        RATE,
        limits=LIMITS,
        history=cold_state(RATE),
        speakers=speakers,
        lead_s=LEAD_S,
        tail_s=TAIL_S,
    )
    frames = len(made.drive)
    timing = np.zeros(frames + playback_frame)
    timing[playback_frame:] = heard(made.drive, room())
    rng = np.random.default_rng(1)
    device = FakeAudioDevice(
        [
            ScriptedInput(
                InputIdentity(role="umik", device=UMIK_1, channel=0, mic="", clock=UMIK_1),
                rng.integers(-(2**10), 2**10, frames, dtype=np.int32),
            ),
            ScriptedInput(
                InputIdentity(role="box", device=AUDIOBOX, channel=0, mic="", clock=AUDIOBOX),
                # A few codes of the mic's own noise: the capture guard stops a
                # take on an input frozen at one value.
                to_24_bits(timing[:frames]) + rng.integers(-4, 5, frames, dtype=np.int32),
            ),
        ],
        output_channels=2,
        playback_frame=playback_frame,
    )
    session = PlaybackSession(device, limits=LIMITS, clock=lambda: 0.0)
    record_sweep_take(
        made,
        take_id=take_id,
        session=session,
        setup=two_mic_setup(),
        position="T0",
        level="listening",
        day="2026-12-05",
        portion="training",
        manifest=manifest,
        data_folder=data,
    )
    return made, timing


def extract(folders, take_id="ir0001", **options):
    data, manifest = folders
    return extract_sweep_response(take_id, manifest=manifest, data_folder=data, **options)


def peaks(h: np.ndarray, count: int) -> list[int]:
    """The `count` strongest local peaks of |h|, in order of time."""
    magnitude = np.abs(h)
    local = np.flatnonzero(
        (magnitude[1:-1] >= magnitude[:-2]) & (magnitude[1:-1] >= magnitude[2:])
    ) + 1
    return sorted(local[np.argsort(magnitude[local])[-count:]].tolist())


def test_the_direct_arrival_and_reflection_come_back_at_their_times_and_relative_levels(
    folders,
):
    made, _ = record(folders)

    response = extract(folders, role=TIMING)

    h = response.impulse_response
    assert response.units == RESPONSE_UNITS
    assert response.timing_reference == TIMING_REFERENCE
    assert len(h) == round(TAIL_S * RATE)
    assert peaks(h, 2) == [DIRECT, REFLECTION]
    assert h[REFLECTION] / h[DIRECT] == pytest.approx(REFLECTION_GAIN / DIRECT_GAIN, rel=0.01)
    # Nothing arrives before the direct sound but the band edges' ringing.
    assert np.max(np.abs(h[: DIRECT - 20])) < 0.03 * h[DIRECT]
    assert response.usable and response.problems == ()


def test_the_response_matches_the_known_one_over_the_frequencies_the_sweep_resolves(folders):
    record(folders)

    response = extract(folders, role=TIMING)

    size = 2 * (len(response.frequencies_hz) - 1)
    measured = np.fft.rfft(response.impulse_response, size)
    known = np.fft.rfft(room(), size)
    # Away from the band edges, whose ringing before lag 0 is cut off with the
    # response's start.
    middle = (response.frequencies_hz > 1_000) & (response.frequencies_hz < 12_000)
    # Mic full scale per drive full scale: the known taps themselves, not scaled.
    np.testing.assert_allclose(np.abs(measured[middle]), np.abs(known[middle]), rtol=0.01)


def test_the_timing_is_on_the_playback_clock_wherever_capture_began(folders):
    record(folders, playback_frame=1234)

    response = extract(folders, role=TIMING, response_frames=1000)

    take = load_take("ir0001", manifest=folders[1], data_folder=folders[0])
    assert take.input(TIMING).timing["playback_starts_at"] == 1234
    assert response.sweep_frames == (1234 + 4800, 1234 + 4800 + RATE)
    assert response.analysed_frames == (1234 + 4800, 1234 + 4800 + RATE + 1000)
    assert peaks(response.impulse_response, 2) == [DIRECT, REFLECTION]
    assert response.usable


def test_a_recording_put_on_the_playback_grid_by_the_caller_is_accepted(folders):
    made, timing = record(folders)
    # The UMIK-1 after the alignment step, as floats, 500 frames of its own first.
    resampled = np.concatenate([np.zeros(500), timing])

    response = extract(folders, recording=resampled, playback_starts_at=500)

    assert response.role is None
    assert peaks(response.impulse_response, 2) == [DIRECT, REFLECTION]
    assert response.impulse_response[REFLECTION] / response.impulse_response[
        DIRECT
    ] == pytest.approx(0.4, rel=0.01)


def test_the_original_drive_metadata_and_level_come_back(folders):
    made, _ = record(folders)

    response = extract(folders, role=TIMING)

    take = load_take("ir0001", manifest=folders[1], data_folder=folders[0])
    assert response.reference == made.reference == take.stimulus
    assert response.sweep == SWEEP
    assert response.sweep_level_dbfs == -24.0
    assert response.speakers == ("left",)
    assert dict(response.drive_level) == dict(take.drive.level)
    assert response.drive_level["right_silent"] is True
    assert dict(response.drive.playback) == dict(take.drive.playback)
    assert dict(response.drive.routing) == {"left": 0, "right": 1}
    np.testing.assert_array_equal(response.drive.as_played(), made.drive)


def test_frequencies_outside_the_sweep_are_reported_unresolved(folders):
    record(folders)

    response = extract(folders, role=TIMING)

    low, high = response.resolved_band_hz
    assert 0.6 * SWEEP.start_hz < low < 1.1 * SWEEP.start_hz
    assert 0.95 * SWEEP.stop_hz < high < 1.1 * SWEEP.stop_hz
    bands = response.unresolved_bands_hz
    assert bands[0][0] == 0.0 and bands[0][1] == pytest.approx(low, abs=1)
    assert bands[-1][1] == RATE / 2
    f = response.frequencies_hz
    assert not response.resolved[(f < 50) | (f > 18_000)].any()
    assert response.resolved[(f > 150) & (f < 15_000)].all()


def test_a_clipped_response_is_reported(folders):
    # Loud enough that the direct sound's peaks pass the input's full scale.
    # The capture guard stops such a take, so the clipped samples come as a
    # recording on the playback grid.
    _, timing = record(folders)

    response = extract(folders, recording=to_24_bits(40.0 * timing), playback_starts_at=0)

    assert response.clipped_frames > 0
    assert not response.usable
    assert any("clipped" in problem for problem in response.problems)


def test_frames_the_recording_does_not_hold_are_reported_missing(folders):
    # Capture began 1234 frames before playback and lasted the drive's length, so
    # the last 1234 frames of the tail were never captured.
    record(folders, playback_frame=1234)

    response = extract(folders, role=TIMING)

    assert response.missing_frames == 1234
    assert any("missing" in problem for problem in response.problems)
    assert peaks(response.impulse_response, 2) == [DIRECT, REFLECTION]


def test_non_finite_samples_are_reported_missing(folders):
    _, timing = record(folders)
    timing = timing.copy()
    timing[20_000:20_010] = np.nan

    response = extract(folders, recording=timing, playback_starts_at=0)

    assert response.missing_frames == 10
    assert np.all(np.isfinite(response.impulse_response))


def _edit_manifest(folders, old: str, new: str) -> None:
    manifest = folders[1]
    text = manifest.read_text(encoding="utf-8")
    assert old in text
    manifest.write_text(text.replace(old, new), encoding="utf-8")


def test_a_sweep_window_that_does_not_match_the_reference_is_refused(folders):
    record(folders)
    start = 4800
    _edit_manifest(
        folders, f'"sweep_start_frame" = {start}', f'"sweep_start_frame" = {start + 7}'
    )

    with pytest.raises(SweepWindowError, match="sweep window"):
        extract(folders, role=TIMING)


def test_a_drive_that_does_not_match_the_reference_is_refused(folders):
    record(folders)
    _edit_manifest(folders, "level_dbfs=-24.0", "level_dbfs=-23.0")

    with pytest.raises(SweepWindowError, match="differs from the sweep"):
        extract(folders, role=TIMING)


def test_a_take_whose_stimulus_is_not_a_sweep_is_refused(folders):
    made, _ = record(folders)
    _edit_manifest(folders, f'stimulus = "{made.reference}"', 'stimulus = "pink-noise"')

    with pytest.raises(SweepWindowError, match="not a sweep"):
        extract(folders, role=TIMING)


def test_an_input_on_another_clock_is_not_on_the_playback_grid(folders):
    record(folders)

    with pytest.raises(NotOnPlaybackGrid, match="P-34"):
        extract(folders, role=MEASUREMENT)
    with pytest.raises(NotOnPlaybackGrid, match="playback_starts_at"):
        extract(folders, recording=np.zeros(1000))


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"role": TIMING, "recording": np.zeros(10), "playback_starts_at": 0},
        {"role": TIMING, "response_frames": 0},
        {"role": TIMING, "response_frames": 1.5},
        {"role": TIMING, "playback_starts_at": 3},
        {"recording": np.zeros((10, 2)), "playback_starts_at": 0},
        {"recording": np.zeros(10), "playback_starts_at": 0, "full_scale": 0.0},
    ],
)
def test_arguments_it_cannot_use_are_refused(folders, options):
    record(folders)

    with pytest.raises(ValueError):
        extract(folders, **options)
