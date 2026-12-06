"""Each interior sweep marker of a long take is predicted from its two neighbours by
P-17's time-stretch interpolation, and compared with its recording (#166, P-10,
P-17, P-34).

The long takes are recorded on the in-memory fake, on the ten-minute schedule
scaled down to seconds: the timing mic hears each marker's block through a room
of its own. In the gradual takes every arrival comes later in proportion to the
marker's time in the take, as when the room cools steadily; in the sudden one, a
reflection appears for one interior marker alone, as when a door opens. Nothing
here plays or records."""

import subprocess
import sys

import numpy as np
import pytest
from scipy.signal import oaconvolve

from speaker_correction import predict_neighbour_sweeps
from speaker_correction.audio_device import (
    AUDIOBOX,
    TIMING,
    UMIK_1,
    FakeAudioDevice,
    InputIdentity,
    ScriptedInput,
)
from speaker_correction.drift_check import DRIFT_BANDS_HZ, predict_sweep
from speaker_correction.log_sweep import LogSweep
from speaker_correction.long_take import MarkerSchedule, long_take, record_long_take
from speaker_correction.measurement import two_mic_setup
from speaker_correction.playback import PlaybackSession
from speaker_correction.precheck import STARTING_SUSTAINED_LIMITS, cold_state
from speaker_correction.sweep_response import SweepWindowError, extract_marker_response

RATE = 48000
LIMITS = STARTING_SUSTAINED_LIMITS
MARKER = LogSweep(start_hz=100.0, stop_hz=16_000.0, duration_s=1.0, level_dbfs=-24.0)
LEAD_S, TAIL_S = 0.4, 0.4
"""The silence before each marker's sweep outlasts the room, so the material's
reverberation has died before the sweep; the silence after holds its response."""

SECONDS = MarkerSchedule("test-four-second", 4.0)
"""The ten-minute schedule scaled down to seconds, for takes a test can hold."""

MATERIAL_S = 7.6
"""Markers start their sweeps at 0.4, 4.4, 8.4 and 12.4 s, and the end marker at
15.2 s: three interior markers, the last predicted from neighbours 6.8 s apart
where the schedule puts them 8 s apart."""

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

DOOR = (2900.0, 0.12)
"""A reflection that is there for one marker alone: a door opened and shut."""


def room(factor: float = 1.0, arrivals=ARRIVALS) -> np.ndarray:
    """The room's response with every arrival's time stretched by `factor`, each
    arrival a band-limited (windowed sinc) impulse."""
    n = np.arange(round(TAIL_S * RATE))
    h = np.zeros(len(n))
    for time, gain in arrivals:
        at = factor * time
        near = np.abs(n - at) < 64
        x = n[near] - at
        h[near] += gain * np.sinc(x) * np.kaiser(129, 8.0)[np.rint(x).astype(int) + 64]
    return h


def material(seconds: float = MATERIAL_S, level_dbfs: float = -30.0) -> np.ndarray:
    """Noise on the left speaker, standing in for the music between markers."""
    rng = np.random.default_rng(0)
    noise = np.zeros((round(seconds * RATE), 2))
    noise[:, 0] = rng.standard_normal(len(noise))
    noise[:, 0] *= 10 ** (level_dbfs / 20) / np.sqrt(np.mean(noise[:, 0] ** 2))
    return noise


def timeline():
    return long_take(
        material(),
        "generated noise -30 dBFS seed 0",
        MARKER,
        SECONDS,
        RATE,
        limits=LIMITS,
        history=cold_state(RATE),
        speakers=("left",),
        lead_s=LEAD_S,
        tail_s=TAIL_S,
    )


@pytest.fixture(scope="module")
def made():
    return timeline()


@pytest.fixture
def folders(tmp_path):
    data = tmp_path / "data"
    manifest = tmp_path / "rig" / "takes.toml"
    manifest.parent.mkdir()
    manifest.write_text("# The take manifest, for a test.\n", encoding="utf-8")
    return data, manifest


def record(folders, take, take_id, rooms):
    """A long take on the fake whose timing mic hears marker `k`'s block through
    `rooms[k]` and the material through the unchanged room."""
    data, manifest = folders
    drive = take.drive[:, 0]
    frames = len(drive)
    lead = take.marker.sweep_frames[0]
    block = len(take.marker.drive)
    material_part = drive.copy()
    timing = np.zeros(frames + round(TAIL_S * RATE) - 1)
    for frame, h in zip(take.plan.frames, rooms, strict=True):
        start = frame - lead
        part = np.zeros(frames)
        part[start : start + block] = drive[start : start + block]
        material_part[start : start + block] = 0.0
        timing += oaconvolve(part, h)
    timing += oaconvolve(material_part, room())
    rng = np.random.default_rng(166)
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
    )
    record_long_take(
        take,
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
    return take_id


def marker_response(folders, take_id, marker, **options):
    data, manifest = folders
    return extract_marker_response(
        take_id, marker, role=TIMING, manifest=manifest, data_folder=data, **options
    )


def test_each_marker_of_a_long_take_gives_its_own_playback_referenced_response(folders, made):
    rooms = [room(), room(), room(arrivals=(*ARRIVALS, DOOR)), room(), room()]
    take_id = record(folders, made, "long0001", rooms)

    for k, marker in enumerate(made.plan.ids):
        response = marker_response(folders, take_id, marker)
        assert response.marker == marker
        assert response.take_id == take_id
        assert response.usable
        assert response.sweep == MARKER
        assert len(response.impulse_response) == round(TAIL_S * RATE)
        h = response.impulse_response
        # Lag 0 is where the marker's sweep went out: the direct sound at 137.
        assert int(np.argmax(np.abs(h))) == 137
        assert h[348] / h[137] == pytest.approx(0.4, rel=0.02)
        door = round(DOOR[0])
        if k == 2:
            assert h[door] / h[137] == pytest.approx(DOOR[1] / 0.5, rel=0.05)
        else:
            assert abs(h[door] / h[137]) < 0.01


def test_a_marker_the_take_does_not_have_is_refused(folders, made):
    take_id = record(folders, made, "long0002", [room()] * 5)
    with pytest.raises(SweepWindowError, match="marker09"):
        marker_response(folders, take_id, "marker09")


def edit_manifest(folders, old, new):
    _, manifest = folders
    text = manifest.read_text(encoding="utf-8")
    assert old in text
    manifest.write_text(text.replace(old, new), encoding="utf-8")


def test_a_marker_window_or_block_that_does_not_match_the_plan_is_refused(folders, made):
    take_id = record(folders, made, "long0010", [room()] * 5)
    frame = made.plan.frames[2]
    edit_manifest(
        folders, f'"marker02_start_frame" = {frame}', f'"marker02_start_frame" = {frame + 7}'
    )
    with pytest.raises(SweepWindowError, match="marker02.*sweep window"):
        marker_response(folders, take_id, "marker02")
    # The other markers are still read.
    assert marker_response(folders, take_id, "marker01").usable

    take_id = record(folders, made, "long0011", [room()] * 5)
    edit_manifest(folders, "level_dbfs=-24.0", "level_dbfs=-23.0")
    with pytest.raises(SweepWindowError, match="differs from the sweep"):
        marker_response(folders, take_id, "marker01")


def test_the_package_exports_it_without_reaching_an_audio_device():
    probe = (
        "import sys, speaker_correction; "
        "print(callable(speaker_correction.predict_neighbour_sweeps), "
        "'speaker_correction.audio_device' in sys.modules, 'sounddevice' in sys.modules)"
    )
    loaded = subprocess.run(
        [sys.executable, "-c", probe], check=True, capture_output=True, text=True
    ).stdout.split()

    assert loaded == ["True", "False", "False"]


DRIFT = 0.002
"""Over the 15.2 s from the first marker's sweep to the end marker's, every arrival
comes 0.2% later: the room cools by about one degree Celsius, steadily."""


def gradual_rooms(take):
    """Each marker's room, stretched in proportion to its sweep's time in the take."""
    frames = np.array(take.plan.frames, dtype=float)
    return [room(1 + DRIFT * (f - frames[0]) / (frames[-1] - frames[0])) for f in frames]


def check(folders, take_id, **options):
    data, manifest = folders
    return predict_neighbour_sweeps(
        take_id, role=TIMING, manifest=manifest, data_folder=data, **options
    )


def test_gradual_drift_is_predicted_from_the_neighbours_with_a_small_residual(folders, made):
    take_id = record(folders, made, "long0003", gradual_rooms(made))
    result = check(folders, take_id)

    assert result.take_id == take_id
    assert [p.marker for p in result.predictions] == ["marker01", "marker02", "marker03"]
    assert [p.neighbours for p in result.predictions] == [
        ("marker00", "marker02"),
        ("marker01", "marker03"),
        ("marker02", "marker04"),
    ]
    assert result.bands_hz == DRIFT_BANDS_HZ
    frames = np.array(made.plan.frames, dtype=float)
    for k, prediction in enumerate(result.predictions, start=1):
        # The neighbours are two intervals apart on the schedule; the end marker
        # follows the material's last frame, closer than an interval.
        assert prediction.nominal_spacing_s == 8.0
        actual = (frames[k + 1] - frames[k - 1]) / RATE
        assert prediction.actual_span_s == pytest.approx(actual)
        assert prediction.fraction == pytest.approx((frames[k] - frames[k - 1]) / (actual * RATE))
        # The stretch between the neighbours, and the one interpolated for the marker.
        between = (1 + DRIFT * (frames[k + 1] - frames[0]) / (frames[-1] - frames[0])) / (
            1 + DRIFT * (frames[k - 1] - frames[0]) / (frames[-1] - frames[0])
        )
        assert prediction.stretch.factor == pytest.approx(between, abs=1e-5)
        own = (1 + DRIFT * (frames[k] - frames[0]) / (frames[-1] - frames[0])) / (
            1 + DRIFT * (frames[k - 1] - frames[0]) / (frames[-1] - frames[0])
        )
        assert prediction.factor == pytest.approx(own, abs=1e-5)
        assert prediction.predicted is not None
        assert len(prediction.discrepancy_db) == len(DRIFT_BANDS_HZ)
        # Measured -71 to -86 dB here: the band-limited room, noise and resampling.
        assert max(prediction.discrepancy_db) < -60.0, prediction.discrepancy_db
        assert prediction.usable
    assert [p.actual_span_s for p in result.predictions][-1] == pytest.approx(6.8)


def test_resampling_beats_averaging_the_neighbours_sample_by_sample(folders, made):
    take_id = record(folders, made, "long0004", gradual_rooms(made))
    [first, *_] = check(folders, take_id).predictions
    earlier, later = (marker_response(folders, take_id, m) for m in first.neighbours)
    averaged = 0.5 * (earlier.impulse_response + later.impulse_response)
    recorded = first.recorded
    # In the treble, a shift of a few frames at the late reflections cancels.
    frequencies = np.fft.rfftfreq(len(recorded), 1 / RATE)
    top = (frequencies >= 8000) & (frequencies <= 16000)
    error = np.abs(np.fft.rfft(recorded - averaged))[top]
    reference = np.abs(np.fft.rfft(recorded))[top]
    averaged_db = 10 * np.log10(np.sum(error**2) / np.sum(reference**2))
    # Measured: -9 dB averaged, -71 dB resampled.
    assert averaged_db > -15.0
    assert first.discrepancy_db[-1] < averaged_db - 40


def test_a_sudden_change_in_one_marker_shows_and_does_not_shape_its_own_prediction(folders, made):
    rooms = gradual_rooms(made)
    steady = record(folders, made, "long0005", rooms)
    rooms[2] = room(
        1
        + DRIFT
        * (made.plan.frames[2] - made.plan.frames[0])
        / (made.plan.frames[-1] - made.plan.frames[0]),
        arrivals=(*ARRIVALS, DOOR),
    )
    door = record(folders, made, "long0006", rooms)

    calm = {p.marker: p for p in check(folders, steady).predictions}
    sudden = {p.marker: p for p in check(folders, door).predictions}

    # The door shows against marker02's prediction in every band (-14 dB measured,
    # against -71 dB and below without it) ...
    assert min(sudden["marker02"].discrepancy_db) > -20.0
    assert max(calm["marker02"].discrepancy_db) < -60.0
    # ... a prediction made from its neighbours alone, the same as with no door.
    np.testing.assert_array_equal(sudden["marker02"].predicted, calm["marker02"].predicted)
    assert sudden["marker02"].factor == calm["marker02"].factor
    assert not np.array_equal(sudden["marker02"].recorded, calm["marker02"].recorded)
    # The neighbours it serves are predicted from it, and show it too, but less
    # than marker02 itself: the change is in marker02.
    for neighbour in ("marker01", "marker03"):
        assert min(sudden[neighbour].discrepancy_db) > -30.0
        assert max(sudden[neighbour].discrepancy_db) < min(sudden["marker02"].discrepancy_db)


def test_a_prediction_takes_the_neighbours_and_the_time_alone(folders, made):
    take_id = record(folders, made, "long0007", gradual_rooms(made))
    [_, middle, _] = check(folders, take_id).predictions
    earlier, later = (marker_response(folders, take_id, m) for m in middle.neighbours)

    predicted, stretch, factor = predict_sweep(earlier, later, at_frame=middle.times_frames[1])
    np.testing.assert_array_equal(predicted, middle.predicted)
    assert factor == middle.factor
    assert stretch.factor == middle.stretch.factor


def test_neighbours_too_plain_to_stretch_are_not_predicted_and_say_why(folders, made):
    direct = [room(arrivals=ARRIVALS[:1])] * 5
    take_id = record(folders, made, "long0008", direct)
    result = check(folders, take_id)

    for prediction in result.predictions:
        assert prediction.predicted is None
        assert prediction.factor is None
        assert prediction.discrepancy_db == (None,) * len(DRIFT_BANDS_HZ)
        assert not prediction.usable
        assert any("too little timing information" in p for p in prediction.problems)


def test_bands_outside_the_marker_are_not_scored(folders, made):
    take_id = record(folders, made, "long0009", gradual_rooms(made))
    result = check(folders, take_id, bands_hz=((20.0, 60.0), (1000.0, 4000.0)))
    for prediction in result.predictions:
        assert prediction.discrepancy_db[0] is None
        assert prediction.discrepancy_db[1] < -60.0
        assert any("20-60 Hz" in p for p in prediction.problems)


@pytest.mark.parametrize("bands", [(), ((500.0, 100.0),), ((0.0, 100.0),)])
def test_bands_that_are_not_bands_are_refused(folders, made, bands):
    with pytest.raises(ValueError, match="band"):
        check(folders, "anything", bands_hz=bands)
