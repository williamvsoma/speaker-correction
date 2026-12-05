"""Two sweep snapshots on the playback grid give how much the room response stretched
between them (#165, P-10, P-17, P-34).

The takes are recorded on the in-memory fake: the timing mic hears the drive through a
generated room whose arrivals all come `factor` times later (or sooner) than in the
earlier snapshot, as when the speed of sound changes. Nothing here plays or records."""

import subprocess
import sys

import numpy as np
import pytest

from speaker_correction import estimate_room_stretch
from speaker_correction.audio_device import (
    AUDIOBOX,
    TIMING,
    UMIK_1,
    FakeAudioDevice,
    InputIdentity,
    ScriptedInput,
)
from speaker_correction.log_sweep import LogSweep
from speaker_correction.measurement import two_mic_setup
from speaker_correction.playback import PlaybackSession
from speaker_correction.precheck import STARTING_SUSTAINED_LIMITS, cold_state
from speaker_correction.room_stretch import (
    FACTOR_TOLERANCE,
    MAX_RESIDUAL_FRAMES,
    RoomStretch,
)
from speaker_correction.sweep_response import extract_sweep_response
from speaker_correction.sweep_stimulus import record_sweep_take, sweep_stimulus

RATE = 48000
LIMITS = STARTING_SUSTAINED_LIMITS
SWEEP = LogSweep(start_hz=100.0, stop_hz=16_000.0, duration_s=1.0, level_dbfs=-24.0)
LEAD_S, TAIL_S = 0.1, 0.4

ARRIVALS = (
    (137.0, 0.5),
    (348.0, 0.2),
    (611.0, -0.15),
    (905.0, 0.12),
    (1420.0, -0.1),
    (2210.0, 0.08),
    (3170.0, -0.07),
    (4400.0, 0.05),
    (6050.0, -0.04),
    (8300.0, 0.03),
    (11000.0, -0.025),
    (14200.0, 0.02),
)
"""The direct sound at 137 frames after a drive frame went out, then reflections over
0.3 s, each (frames after playback, gain)."""

STRETCH, SHRINK = 1.002, 0.998
"""The later snapshot's arrivals come 0.2% later or sooner: about 1 degree Celsius
colder or warmer (0.18% per degree)."""


def room(factor: float = 1.0, arrivals=ARRIVALS, reference: float = 0.0) -> np.ndarray:
    """The room's response with every arrival's time stretched by `factor` about frame
    `reference`, each arrival a band-limited (windowed sinc) impulse."""
    n = np.arange(round(TAIL_S * RATE))
    h = np.zeros(len(n))
    for time, gain in arrivals:
        at = reference + factor * (time - reference)
        near = np.abs(n - at) < 64
        x = n[near] - at
        h[near] += gain * np.sinc(x) * np.kaiser(129, 8.0)[np.rint(x).astype(int) + 64]
    return h


@pytest.fixture
def folders(tmp_path):
    data = tmp_path / "data"
    manifest = tmp_path / "rig" / "takes.toml"
    manifest.parent.mkdir()
    manifest.write_text("# The take manifest, for a test.\n", encoding="utf-8")
    return data, manifest


def record(folders, take_id, h, *, speakers=("left",), playback_frame=0, noise=0.0):
    """A sweep take on the fake whose timing mic hears the drive through `h`."""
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
    rng = np.random.default_rng(len(take_id) + sum(map(ord, take_id)))
    timing = np.zeros(frames + playback_frame)
    timing[playback_frame:] = np.convolve(made.drive[:, 0], h)[:frames]
    timing += noise * rng.standard_normal(len(timing))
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
                np.rint(timing[:frames] * 2**23).astype(np.int32)
                + rng.integers(-4, 5, frames, dtype=np.int32),
            ),
        ],
        output_channels=2,
        playback_frame=playback_frame,
    )
    record_sweep_take(
        made,
        take_id=take_id,
        session=PlaybackSession(device, limits=LIMITS, clock=lambda: 0.0),
        setup=two_mic_setup(),
        position="T0",
        level="listening",
        day="2026-12-05",
        portion="training",
        manifest=manifest,
        data_folder=data,
    )


def snapshot(folders, take_id):
    data, manifest = folders
    return extract_sweep_response(take_id, role=TIMING, manifest=manifest, data_folder=data)


def stretch(folders, earlier, later, **options):
    data, manifest = folders
    return estimate_room_stretch(
        earlier, later, role=TIMING, manifest=manifest, data_folder=data, **options
    )


@pytest.mark.parametrize("factor", [STRETCH, SHRINK])
def test_a_known_stretch_or_shrink_of_the_reflections_is_recovered(folders, factor):
    record(folders, "drift0001", room())
    # Capture began 777 frames before playback, so the last 777 frames of the tail
    # were not captured: both responses stop short of them.
    record(folders, "drift0002", room(factor), playback_frame=777)

    found = stretch(folders, "drift0001", "drift0002", response_frames=18_000)

    assert isinstance(found, RoomStretch)
    assert found.estimated and found.usable and found.problems == ()
    assert found.factor == pytest.approx(factor, abs=FACTOR_TOLERANCE)
    assert (found.earlier_take_id, found.later_take_id) == ("drift0001", "drift0002")
    # Stretched about lag 0, the moment a drive frame went out on the playback clock.
    assert found.reference_frame == 0
    assert found.reference_time_s == 0
    assert abs(found.shift_frames) < 0.1
    # The comparison span runs from the direct sound to the last reflection.
    start, end = found.span_frames
    assert start <= 137 and end >= 14_200
    assert found.span_s == pytest.approx((start / RATE, end / RATE))
    assert found.windows >= 12


def test_unchanged_snapshots_give_no_stretch(folders):
    record(folders, "drift0001", room())
    record(folders, "drift0002", room(), noise=1e-5)

    found = stretch(folders, "drift0001", "drift0002")

    assert found.factor == pytest.approx(1.0, abs=FACTOR_TOLERANCE)


def test_responses_already_extracted_are_compared_the_same_way(folders):
    record(folders, "drift0001", room())
    record(folders, "drift0002", room(STRETCH))

    by_id = stretch(folders, "drift0001", "drift0002")
    by_response = estimate_room_stretch(
        snapshot(folders, "drift0001"), snapshot(folders, "drift0002")
    )

    assert by_response.factor == by_id.factor
    assert by_response.span_frames == by_id.span_frames


def test_the_stretch_can_be_referenced_to_another_time(folders):
    # Arrivals stretched about the direct sound: it stays put, the rest moves.
    record(folders, "drift0001", room())
    record(folders, "drift0002", room(STRETCH, reference=137.0))

    found = stretch(folders, "drift0001", "drift0002", reference_frame=137)

    assert found.factor == pytest.approx(STRETCH, abs=FACTOR_TOLERANCE)
    assert found.reference_frame == 137
    assert found.reference_time_s == pytest.approx(137 / RATE)
    assert abs(found.shift_frames) < 0.1


def test_a_snapshot_with_only_the_direct_sound_has_too_little_timing_information(folders):
    direct_only = ARRIVALS[:1]
    record(folders, "drift0001", room(arrivals=direct_only))
    record(folders, "drift0002", room(STRETCH, arrivals=direct_only))

    found = stretch(folders, "drift0001", "drift0002")

    assert not found.estimated and not found.usable
    assert found.factor is None
    assert any("timing information" in problem for problem in found.problems)


def test_a_snapshot_that_heard_nothing_has_no_stretch(folders):
    record(folders, "drift0001", room())
    record(folders, "drift0002", np.zeros(10), noise=1e-4)

    found = stretch(folders, "drift0001", "drift0002")

    assert not found.estimated
    assert found.factor is None
    assert found.problems


def test_a_snapshot_with_its_own_problems_is_flagged(folders):
    record(folders, "drift0001", room())
    # Capture stopped 2000 frames before the tail's end: missing frames.
    record(folders, "drift0002", room(STRETCH), playback_frame=2000)

    found = stretch(folders, "drift0001", "drift0002")

    assert found.estimated
    assert not found.usable
    assert any("drift0002" in problem and "missing" in problem for problem in found.problems)


def test_snapshots_of_different_speakers_are_not_compared(folders):
    record(folders, "drift0001", room())
    record(folders, "drift0002", room(), speakers=("right",))

    with pytest.raises(ValueError, match="speakers"):
        stretch(folders, "drift0001", "drift0002")


@pytest.mark.parametrize(
    "options",
    [
        {"reference_frame": -1},
        {"reference_frame": 1.5},
        {"max_stretch": 0.0},
        {"span_frames": (100, 50)},
        {"span_frames": (0, 10**6)},
    ],
)
def test_settings_it_cannot_use_are_refused(folders, options):
    record(folders, "drift0001", room())
    record(folders, "drift0002", room())

    with pytest.raises(ValueError):
        stretch(folders, "drift0001", "drift0002", **options)


def test_the_package_exports_it_without_reaching_an_audio_device():
    probe = (
        "import sys, speaker_correction; "
        "print(callable(speaker_correction.estimate_room_stretch), "
        "'speaker_correction.audio_device' in sys.modules, 'sounddevice' in sys.modules)"
    )
    loaded = subprocess.run(
        [sys.executable, "-c", probe], check=True, capture_output=True, text=True
    ).stdout.split()

    assert loaded == ["True", "False", "False"]


def test_a_take_id_needs_the_input_to_read(folders):
    record(folders, "drift0001", room())
    record(folders, "drift0002", room())
    data, manifest = folders

    with pytest.raises(ValueError, match="role"):
        estimate_room_stretch("drift0001", "drift0002", manifest=manifest, data_folder=data)


@pytest.mark.parametrize("max_stretch", [0.02, 0.05])
def test_windows_that_match_another_arrival_never_give_a_usable_wrong_factor(
    folders, max_stretch
):
    # A wide search lets a window over a weak reflection match a stronger arrival
    # within reach (the 0.2 reflection at 348 frames against the direct sound at 137).
    record(folders, "drift0001", room())
    record(folders, "drift0002", room(1.006))

    found = stretch(folders, "drift0001", "drift0002", max_stretch=max_stretch)

    if found.factor is None:
        assert not found.usable
        assert found.problems
    else:
        assert found.factor == pytest.approx(1.006, abs=FACTOR_TOLERANCE)
        assert found.residual_frames <= MAX_RESIDUAL_FRAMES


def test_the_comparison_can_be_limited_to_a_span(folders):
    record(folders, "drift0001", room())
    record(folders, "drift0002", room(STRETCH))

    found = stretch(folders, "drift0001", "drift0002", span_frames=(0, 5000))

    assert found.usable
    assert found.factor == pytest.approx(STRETCH, abs=FACTOR_TOLERANCE)
    start, end = found.span_frames
    assert 0 <= start < end <= 5000
    assert found.windows >= 4
    assert np.all((found.window_times >= start) & (found.window_times <= end))
