"""Fits and analyses of long takes use only the stretches the neighbour check
accepted (#230, P-17, risk 3).

Two long takes are recorded on the in-memory fake on a schedule scaled down to
seconds (a marker every 2.5 s, six markers), and run through
`check_long_take_neighbours` with fixture limits. In one the room stretches
gradually over the take; in the other it stretches the same way and also changes
suddenly in one interval, between marker02 and marker03: a reflection appears and
stays, as when a door is opened and left open. `load_accepted_stretches` reads the
records back. Nothing here plays or records on a device."""

import json
import subprocess
import sys

import numpy as np
import pytest
from scipy.signal import oaconvolve

from speaker_correction import check_long_take_neighbours, load_accepted_stretches
from speaker_correction.audio_device import (
    AUDIOBOX,
    UMIK_1,
    FakeAudioDevice,
    InputIdentity,
    ScriptedInput,
)
from speaker_correction.drift_check import DRIFT_BANDS_HZ
from speaker_correction.log_sweep import LogSweep
from speaker_correction.long_take import MarkerSchedule, long_take, record_long_take
from speaker_correction.measurement import two_mic_setup
from speaker_correction.playback import PlaybackSession
from speaker_correction.precheck import STARTING_SUSTAINED_LIMITS, cold_state
from speaker_correction.sweep_spacing import FAIL, PASS, USABLE, SpacingCriteria
from speaker_correction.takes import UnknownTake, load_take

RATE = 48000
LIMITS = STARTING_SUSTAINED_LIMITS
MARKER = LogSweep(start_hz=100.0, stop_hz=16_000.0, duration_s=1.0, level_dbfs=-24.0)
LEAD_S, TAIL_S = 0.4, 0.4
SCHEDULE = MarkerSchedule("test-short", 2.5)
MATERIAL_S = 3.2
"""Six markers: at 0.4, 2.9, 5.4, 7.9 and 10.4 s, and the end marker."""

POLICY = SpacingCriteria(
    name="fixture policy",
    bands_hz=DRIFT_BANDS_HZ,
    max_discrepancy_db=(-40.0, -40.0, -35.0, -30.0),
)
"""The limits per band, as the owner would set them before measuring."""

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
DOOR = (2900.0, 0.12)
DRIFT = 0.002
RESPONSE_FRAMES = 16000
"""Each marker's response is read this far past its sweep: past the last arrival."""


def room(factor, arrivals):
    n = np.arange(round(TAIL_S * RATE))
    h = np.zeros(len(n))
    for time, gain in arrivals:
        at = factor * time
        near = np.abs(n - at) < 64
        x = n[near] - at
        h[near] += gain * np.sinc(x) * np.kaiser(129, 8.0)[np.rint(x).astype(int) + 64]
    return h


def timeline():
    rng = np.random.default_rng(0)
    noise = np.zeros((round(MATERIAL_S * RATE), 2))
    noise[:, 0] = rng.standard_normal(len(noise))
    noise[:, 0] *= 10 ** (-30 / 20) / np.sqrt(np.mean(noise[:, 0] ** 2))
    return long_take(
        noise,
        "generated noise -30 dBFS seed 0",
        MARKER,
        SCHEDULE,
        RATE,
        limits=LIMITS,
        history=cold_state(RATE),
        speakers=("left",),
        lead_s=LEAD_S,
        tail_s=TAIL_S,
    )


def rooms_for(take, change_after=None):
    """Each marker's room, stretched in proportion to its time in the take; when
    `change_after` is given, every marker after that one also hears the door."""
    frames = np.array(take.plan.frames, dtype=float)
    rooms = []
    for k, f in enumerate(frames):
        factor = 1 + DRIFT * (f - frames[0]) / (frames[-1] - frames[0])
        arrivals = ARRIVALS
        if change_after is not None and k > change_after:
            arrivals = (*ARRIVALS, DOOR)
        rooms.append(room(factor, arrivals))
    return rooms


def record(folders, take, take_id, rooms, *, start_frame):
    """Record `take` on the fake, the timing mic hearing each marker's block
    through its own room, with playback starting `start_frame` frames into the
    fake's clock. Capture stops after the drive's length, so the last
    `start_frame` frames of the end marker's tail are not captured: the check reads
    `RESPONSE_FRAMES`, which ends before them."""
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
    timing += oaconvolve(material_part, room(1.0, ARRIVALS))
    heard = np.zeros(frames + start_frame)
    heard[start_frame:] = timing[:frames]
    rng = np.random.default_rng(230)
    device = FakeAudioDevice(
        [
            ScriptedInput(
                InputIdentity(role="umik", device=UMIK_1, channel=0, mic="", clock=UMIK_1),
                rng.integers(-(2**10), 2**10, frames, dtype=np.int32),
            ),
            ScriptedInput(
                InputIdentity(role="box", device=AUDIOBOX, channel=0, mic="", clock=AUDIOBOX),
                np.rint(heard[:frames] * 2**23).astype(np.int32)
                + rng.integers(-4, 5, frames, dtype=np.int32),
            ),
        ],
        output_channels=2,
        playback_frame=start_frame,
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


@pytest.fixture(scope="module")
def folders(tmp_path_factory):
    root = tmp_path_factory.mktemp("accepted")
    data = root / "data"
    manifest = root / "rig" / "takes.toml"
    manifest.parent.mkdir()
    manifest.write_text("# The take manifest, for a test.\n", encoding="utf-8")
    results = root / "results" / "neighbour-check"
    return data, manifest, results


@pytest.fixture(scope="module")
def checked(folders):
    """The two long takes, recorded and checked once: by ID, their verdicts."""
    data, manifest, results = folders
    take = timeline()
    made = {
        "gradual": (rooms_for(take), 0),
        "sudden": (rooms_for(take, change_after=2), 1234),
    }
    verdicts = {}
    for take_id, (rooms, start_frame) in made.items():
        record((data, manifest), take, take_id, rooms, start_frame=start_frame)
        spacing, _ = check_long_take_neighbours(
            take_id,
            POLICY,
            response_frames=RESPONSE_FRAMES,
            results_folder=results,
            manifest=manifest,
            data_folder=data,
        )
        verdicts[take_id] = spacing
    return verdicts


def read(folders, take_id, results=None):
    _, manifest, default = folders
    return load_accepted_stretches(
        take_id, results_folder=default if results is None else results, manifest=manifest
    )


def playback(folders, take_id):
    data, manifest, _ = folders
    return load_take(take_id, manifest=manifest, data_folder=data).drive.playback


def test_a_gradual_drift_accepts_every_stretch(folders, checked):
    assert checked["gradual"].verdict == PASS
    accepted = read(folders, "gradual")
    assert accepted.reason is None
    assert [(s.start, s.end) for s in accepted.stretches] == [
        (f"marker{k:02d}", f"marker{k + 1:02d}") for k in range(5)
    ]
    assert len(accepted) == 5 and bool(accepted)


def test_the_stretches_beside_a_sudden_change_are_left_out(folders, checked):
    spacing = checked["sudden"]
    assert spacing.verdict == FAIL
    assert set(spacing.failing_markers) == {"marker02", "marker03"}
    accepted = read(folders, "sudden")
    assert accepted.reason is None
    assert [(s.start, s.end) for s in accepted] == [
        ("marker00", "marker01"),
        ("marker04", "marker05"),
    ]
    assert [(s.start, s.end) for s in accepted.left_out] == [
        ("marker01", "marker02"),
        ("marker02", "marker03"),
        ("marker03", "marker04"),
    ]
    assert all("failed the check" in s.reason for s in accepted.left_out)


def test_stretches_are_on_the_playback_grid(folders, checked):
    for take_id, start in (("gradual", 0), ("sudden", 1234)):
        table = playback(folders, take_id)
        assert table["start_frame"] == start
        accepted = read(folders, take_id)
        assert accepted.sample_rate == RATE
        assert accepted.clock == table["clock"]
        for stretch in accepted:
            assert stretch.start_frame == table[f"{stretch.start}_start_frame"]
            assert stretch.end_frame == table[f"{stretch.end}_start_frame"]
            assert stretch.frames == stretch.end_frame - stretch.start_frame > 0
    sudden = read(folders, "sudden").stretches
    gradual = read(folders, "gradual").stretches
    assert sudden[0].start_frame == gradual[0].start_frame + 1234


def test_only_usable_spans_in_the_record_are_accepted(folders, checked):
    record = json.loads((folders[2] / "sudden.json").read_text())
    usable = [s for s in record["usable_spans"] if s["disposition"] == USABLE]
    accepted = read(folders, "sudden")
    assert [(s["start"], s["end"]) for s in usable] == [(s.start, s.end) for s in accepted]


def edited(folders, tmp_path, take_id, edit):
    """A results folder holding `take_id`'s record as `edit` leaves it."""
    folder = tmp_path / "neighbour-check"
    folder.mkdir(exist_ok=True)
    text = (folders[2] / f"{take_id}.json").read_text()
    (folder / f"{take_id}.json").write_text(edit(text), encoding="utf-8")
    return folder


def test_a_take_with_no_record_yields_nothing_with_the_reason(folders, checked, tmp_path):
    accepted = read(folders, "gradual", results=tmp_path)
    assert accepted.stretches == () and not accepted and list(accepted) == []
    assert "no neighbour-check record" in accepted.reason
    assert str(tmp_path / "gradual.json") in accepted.reason


def _set(key, value):
    def edit(text):
        record = json.loads(text)
        record[key] = value
        return json.dumps(record)

    return edit


def _span(index, key, value):
    def edit(text):
        record = json.loads(text)
        record["usable_spans"][index][key] = value
        return json.dumps(record)

    return edit


@pytest.mark.parametrize(
    ("edit", "says"),
    [
        (lambda text: text[: len(text) // 2], "not JSON"),
        (lambda text: "[]", "not a JSON object"),
        (_set("take_id", "sudden"), "is the record of take 'sudden'"),
        (_set("usable_spans", None), "usable_spans"),
        (_set("sample_rate", 44100), "44100 Hz"),
        (_span(0, "disposition", "fine"), "disposition"),
        (_span(0, "start_frame", 1.5), "start_frame"),
        (_span(0, "start_frame", 12345), "marker00"),
        (_span(0, "start", "marker99"), "marker99"),
    ],
)
def test_an_unreadable_record_yields_nothing_with_the_reason(
    folders, checked, tmp_path, edit, says
):
    results = edited(folders, tmp_path, "gradual", edit)
    accepted = read(folders, "gradual", results=results)
    assert accepted.stretches == ()
    assert "unreadable" in accepted.reason and says in accepted.reason


def test_a_record_with_no_accepted_stretch_yields_nothing_with_the_reason(
    folders, checked, tmp_path
):
    def none_usable(text):
        record = json.loads(text)
        for span in record["usable_spans"]:
            if span["disposition"] == USABLE:
                span["disposition"] = "unchecked"
                span["reason"] = "marker01 could not be checked"
        return json.dumps(record)

    results = edited(folders, tmp_path, "sudden", none_usable)
    accepted = read(folders, "sudden", results=results)
    assert accepted.stretches == ()
    assert "no accepted stretch" in accepted.reason
    assert len(accepted.left_out) == 5


def test_a_take_the_manifest_does_not_list_is_refused(folders, checked):
    with pytest.raises(UnknownTake):
        read(folders, "no-such-take")


def test_a_take_listed_without_a_drive_and_markers_is_refused(folders, checked, tmp_path):
    manifest = tmp_path / "takes.toml"
    manifest.write_text(
        folders[1].read_text() + '[[take]]\nid = "short"\nposition = "T0"\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="is not a long take"):
        load_accepted_stretches("short", results_folder=folders[2], manifest=manifest)


def test_a_drive_with_no_playback_start_frame_yields_nothing_with_the_reason(
    folders, checked, tmp_path
):
    text = folders[1].read_text()
    listed = '"clock" = "AudioBox iTwo", "start_frame" = 0, '
    assert text.count(listed) == 1
    manifest = tmp_path / "takes.toml"
    manifest.write_text(text.replace(listed, '"clock" = "AudioBox iTwo", '), encoding="utf-8")
    accepted = load_accepted_stretches("gradual", results_folder=folders[2], manifest=manifest)
    assert accepted.stretches == ()
    assert "unreadable" in accepted.reason and "start_frame" in accepted.reason


def test_a_span_that_ends_where_it_starts_yields_nothing_with_the_reason(
    folders, checked, tmp_path
):
    """The first span is made to run from marker01's sweep start to marker01's, so
    both its frames agree with the manifest's playback table and the check that
    it ends after it starts is the one that refuses it."""

    def empty_span(text):
        record = json.loads(text)
        first, second = record["usable_spans"][:2]
        first["start"] = first["end"] = second["start"]
        first["start_frame"] = first["end_frame"] = second["start_frame"]
        return json.dumps(record)

    results = edited(folders, tmp_path, "gradual", empty_span)
    accepted = read(folders, "gradual", results=results)
    assert accepted.stretches == ()
    assert "unreadable" in accepted.reason and "before it starts" in accepted.reason


def test_the_package_root_loads_no_audio_device():
    code = (
        "import sys, speaker_correction; "
        "assert speaker_correction.load_accepted_stretches; "
        "assert 'speaker_correction.audio_device' not in sys.modules; "
        "assert 'sounddevice' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)

