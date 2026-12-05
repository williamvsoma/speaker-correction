"""The neighbour check reports whether a long take's sweep spacing holds, and asks
for a five-minute take only after a measured failure (#167, P-10, P-17).

Long takes are recorded on the in-memory fake on two schedules scaled down to
seconds: one standing in for the ten-minute schedule (a marker every 5 s) and one
for the five-minute follow-up (every 2.5 s). The timing mic hears each marker's
block through a room of its own: stretched steadily over the take, as when the room
cools, or with a reflection for one interior marker alone, as when a door opens.
Nothing here plays or records."""

import dataclasses
import json
import subprocess
import sys

import numpy as np
import pytest
from scipy.signal import oaconvolve

from speaker_correction import check_long_take_neighbours, check_sweep_spacing
from speaker_correction.audio_device import (
    AUDIOBOX,
    TIMING,
    UMIK_1,
    FakeAudioDevice,
    InputIdentity,
    ScriptedInput,
)
from speaker_correction.drift_check import DRIFT_BANDS_HZ, predict_neighbour_sweeps
from speaker_correction.log_sweep import LogSweep
from speaker_correction.long_take import FIVE_MINUTES, MarkerSchedule, long_take, record_long_take
from speaker_correction.measurement import two_mic_setup
from speaker_correction.playback import PlaybackSession
from speaker_correction.precheck import STARTING_SUSTAINED_LIMITS, cold_state
from speaker_correction.sweep_spacing import (
    FAIL,
    FIVE_MINUTE_INTERVAL_S,
    INCONCLUSIVE,
    PASS,
    UNCHECKED,
    UNUSABLE,
    USABLE,
    SpacingCriteria,
    check_take_spacing,
    read_spacing_criteria,
    usable_spans,
)

RATE = 48000
LIMITS = STARTING_SUSTAINED_LIMITS
MARKER = LogSweep(start_hz=100.0, stop_hz=16_000.0, duration_s=1.0, level_dbfs=-24.0)
LEAD_S, TAIL_S = 0.4, 0.4

TEN = MarkerSchedule("test-ten-minute", 5.0)
"""The ten-minute schedule scaled down: markers at 0.4, 5.4, 10.4 and 14.8 s."""

FIVE = MarkerSchedule("test-five-minute", 2.5)
"""The five-minute schedule scaled down: markers at 0.4, 2.9, 5.4 and 7.8 s."""

MATERIAL_S = {TEN: 9.0, FIVE: 2.0}

CRITERIA = SpacingCriteria(
    name="test limits",
    bands_hz=DRIFT_BANDS_HZ,
    max_discrepancy_db=(-40.0, -40.0, -35.0, -30.0),
)
"""Named limits per band, supplied as the owner would before measuring."""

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


def room(factor: float = 1.0, arrivals=ARRIVALS) -> np.ndarray:
    n = np.arange(round(TAIL_S * RATE))
    h = np.zeros(len(n))
    for time, gain in arrivals:
        at = factor * time
        near = np.abs(n - at) < 64
        x = n[near] - at
        h[near] += gain * np.sinc(x) * np.kaiser(129, 8.0)[np.rint(x).astype(int) + 64]
    return h


def timeline(schedule):
    rng = np.random.default_rng(0)
    noise = np.zeros((round(MATERIAL_S[schedule] * RATE), 2))
    noise[:, 0] = rng.standard_normal(len(noise))
    noise[:, 0] *= 10 ** (-30 / 20) / np.sqrt(np.mean(noise[:, 0] ** 2))
    return long_take(
        noise,
        "generated noise -30 dBFS seed 0",
        MARKER,
        schedule,
        RATE,
        limits=LIMITS,
        history=cold_state(RATE),
        speakers=("left",),
        lead_s=LEAD_S,
        tail_s=TAIL_S,
    )


def rooms_for(take, door_at=None, direct_only=False):
    """Each marker's room, stretched in proportion to its time in the take, with
    the door's reflection at marker `door_at` alone."""
    frames = np.array(take.plan.frames, dtype=float)
    rooms = []
    for k, f in enumerate(frames):
        factor = 1 + DRIFT * (f - frames[0]) / (frames[-1] - frames[0])
        arrivals = ARRIVALS[:1] if direct_only else ARRIVALS
        if k == door_at:
            arrivals = (*arrivals, DOOR)
        rooms.append(room(factor, arrivals))
    return rooms


def record(folders, take, take_id, rooms):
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
    rng = np.random.default_rng(167)
    device = FakeAudioDevice(
        [
            ScriptedInput(
                InputIdentity(role="umik", device=UMIK_1, channel=0, mic="", clock=UMIK_1),
                rng.integers(-(2**10), 2**10, frames, dtype=np.int32),
            ),
            ScriptedInput(
                InputIdentity(role="box", device=AUDIOBOX, channel=0, mic="", clock=AUDIOBOX),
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


@pytest.fixture(scope="module")
def folders(tmp_path_factory):
    root = tmp_path_factory.mktemp("spacing")
    data = root / "data"
    manifest = root / "rig" / "takes.toml"
    manifest.parent.mkdir()
    manifest.write_text("# The take manifest, for a test.\n", encoding="utf-8")
    return data, manifest


@pytest.fixture(scope="module")
def takes(folders):
    """Manifest long takes, recorded once: by ID, what each stands for."""
    ten, five = timeline(TEN), timeline(FIVE)
    made = {
        "ten-steady": (ten, rooms_for(ten)),
        "ten-door": (ten, rooms_for(ten, door_at=1)),
        "ten-direct": (ten, rooms_for(ten, direct_only=True)),
        "five-steady": (five, rooms_for(five)),
        "five-door": (five, rooms_for(five, door_at=2)),
    }
    for take_id, (take, rooms) in made.items():
        record(folders, take, take_id, rooms)
    return {take_id: take for take_id, (take, _) in made.items()}


def predictions(folders, take_id, **options):
    data, manifest = folders
    return predict_neighbour_sweeps(
        take_id, role=TIMING, manifest=manifest, data_folder=data, **options
    )


def spacing(folders, take_id, follow_up=None):
    return check_sweep_spacing(
        predictions(folders, take_id),
        CRITERIA,
        follow_up=None if follow_up is None else predictions(folders, follow_up),
        follow_up_interval_s=FIVE.interval_s,
    )


def test_a_ten_minute_pass_requests_no_follow_up(folders, takes):
    result = spacing(folders, "ten-steady")

    assert result.verdict == PASS
    assert result.first.verdict == PASS
    assert not result.follow_up_requested
    assert result.follow_up is None
    assert result.first.failures == ()
    assert result.first.unchecked == ()
    assert result.first.interior == result.first.checked == 2
    # The check tests twice the spacing: neighbours two intervals apart.
    assert result.first.interval_s == TEN.interval_s
    assert result.first.neighbour_span_s == 2 * TEN.interval_s
    assert result.sweep_interval_s == TEN.interval_s
    assert result.sweep_interval_minutes == pytest.approx(TEN.interval_s / 60)
    # Measured -70 dB and below for the steady room.
    assert all(w is not None and w < -60 for w in result.first.worst_db)


def test_an_interior_change_fails_and_requests_a_five_minute_take(folders, takes):
    result = spacing(folders, "ten-door")

    assert result.verdict == FAIL
    assert result.follow_up_requested
    assert result.sweep_interval_s is None
    # The door is at marker01; marker02 is predicted from it and shows it too.
    assert "marker01" in result.first.failing_markers
    [door] = [f for f in result.first.failures if f.marker == "marker01"]
    assert door.bands_hz == DRIFT_BANDS_HZ
    assert any("marker01" in reason for reason in result.first.reasons)
    metrics = result.result()["metrics"]
    assert metrics["follow_up_requested"] is True
    assert metrics["sweep_interval_minutes"] is None
    assert metrics["first"]["neighbour_span_minutes"] == pytest.approx(2 * TEN.interval_s / 60)
    assert {"marker": "marker01", "bands": [f"{lo:g}-{hi:g} Hz" for lo, hi in DRIFT_BANDS_HZ]} in (
        metrics["first"]["failing"]
    )


def test_a_five_minute_follow_up_that_passes_gives_its_interval(folders, takes):
    result = spacing(folders, "ten-door", follow_up="five-steady")

    assert result.first.verdict == FAIL
    assert result.follow_up.verdict == PASS
    assert result.verdict == PASS
    assert not result.follow_up_requested
    assert result.sweep_interval_s == FIVE.interval_s
    assert result.follow_up.neighbour_span_s == 2 * FIVE.interval_s
    # The first take's failure is kept beside the follow-up's pass.
    assert "marker01" in result.first.failing_markers


def test_a_five_minute_follow_up_that_fails_says_so(folders, takes):
    result = spacing(folders, "ten-door", follow_up="five-door")

    assert result.follow_up.verdict == FAIL
    assert result.verdict == FAIL
    assert not result.follow_up_requested
    assert result.sweep_interval_s is None
    assert "marker02" in result.follow_up.failing_markers


def test_unusable_sweeps_are_inconclusive_and_request_nothing(folders, takes):
    result = spacing(folders, "ten-direct")

    assert result.verdict == INCONCLUSIVE
    assert not result.follow_up_requested
    assert result.sweep_interval_s is None
    assert [u.marker for u in result.first.unchecked] == ["marker01", "marker02"]
    assert all(
        any("too little timing information" in p for p in u.problems)
        for u in result.first.unchecked
    )
    assert result.first.checked == 0


def test_too_few_interior_markers_are_inconclusive(folders, takes):
    found = predictions(folders, "ten-steady")
    demanding = dataclasses.replace(CRITERIA, min_interior=3)
    assert check_sweep_spacing(found, demanding, follow_up_interval_s=2.5).verdict == INCONCLUSIVE
    none = dataclasses.replace(found, predictions=())
    result = check_sweep_spacing(none, CRITERIA, follow_up_interval_s=2.5)
    assert result.verdict == INCONCLUSIVE
    assert "0 interior markers checked" in result.first.reasons[-1]


def test_a_measured_failure_beside_an_unusable_marker_still_fails(folders, takes):
    found = predictions(folders, "ten-door")
    first, second = found.predictions
    blind = dataclasses.replace(second, discrepancy_db=(None,) * 4, problems=("no stretch",))
    result = check_sweep_spacing(
        dataclasses.replace(found, predictions=(first, blind)), CRITERIA, follow_up_interval_s=2.5
    )
    assert result.first.verdict == FAIL
    assert result.first.failing_markers == ("marker01",)
    assert [u.marker for u in result.first.unchecked] == ["marker02"]
    assert result.follow_up_requested


def test_the_rig_drift_result_is_plain_json(folders, takes):
    result = spacing(folders, "ten-steady")
    text = json.dumps(result.result(), allow_nan=False)
    loaded = json.loads(text)

    assert loaded["name"] == "rig-drift"
    metrics = loaded["metrics"]
    assert metrics["verdict"] == PASS
    assert metrics["sweep_interval_minutes"] == pytest.approx(TEN.interval_s / 60)
    assert metrics["criteria"]["name"] == "test limits"
    assert metrics["criteria"]["max_discrepancy_db"]["8000-16000 Hz"] == -30.0
    assert set(metrics["first"]["discrepancy_db"]) == {"marker01", "marker02"}
    assert metrics["first"]["worst_discrepancy_db"]["100-500 Hz"] < -60
    assert metrics["follow_up"] is None


def test_a_follow_up_on_the_wrong_schedule_or_bands_is_refused(folders, takes):
    found = predictions(folders, "ten-steady")
    with pytest.raises(ValueError, match="not the follow-up's"):
        check_sweep_spacing(found, CRITERIA, follow_up=found, follow_up_interval_s=2.5)
    with pytest.raises(ValueError, match="shorter"):
        check_sweep_spacing(found, CRITERIA, follow_up_interval_s=5.0)
    # The real follow-up schedule is the five-minute one.
    assert FIVE_MINUTE_INTERVAL_S == FIVE_MINUTES.interval_s
    other = dataclasses.replace(CRITERIA, bands_hz=((100.0, 1000.0),), max_discrepancy_db=(-40,))
    with pytest.raises(ValueError, match="scored in"):
        check_sweep_spacing(found, other, follow_up_interval_s=2.5)


@pytest.mark.parametrize(
    "changes",
    [
        {"name": ""},
        {"max_discrepancy_db": (-40.0,)},
        {"max_discrepancy_db": (-40.0, float("nan"), -40.0, -40.0)},
        {"min_interior": 0},
        {"bands_hz": ()},
    ],
)
def test_criteria_that_do_not_hold_together_are_refused(changes):
    with pytest.raises(ValueError):
        dataclasses.replace(CRITERIA, **changes)


def test_criteria_are_read_from_toml(tmp_path):
    path = tmp_path / "criteria.toml"
    path.write_text(
        'name = "stage 2"\nmin_interior = 2\n'
        "[[band]]\nlow_hz = 100\nhigh_hz = 500\nmax_discrepancy_db = -30\n"
        "[[band]]\nlow_hz = 500\nhigh_hz = 2000\nmax_discrepancy_db = -25.5\n",
        encoding="utf-8",
    )
    criteria = read_spacing_criteria(path)
    assert criteria == SpacingCriteria(
        "stage 2", ((100.0, 500.0), (500.0, 2000.0)), (-30.0, -25.5), min_interior=2
    )
    path.write_text('name = "x"\nbands = 1\n', encoding="utf-8")
    with pytest.raises(ValueError, match="unknown"):
        read_spacing_criteria(path)
    for band in ("1", "[1]", '"a"', "[[1, 2]]"):
        path.write_text(f'name = "x"\nband = {band}\n', encoding="utf-8")
        with pytest.raises(ValueError, match=r"\[\[band\]\]"):
            read_spacing_criteria(path)


def neighbour_check(folders, take_id, results):
    data, manifest = folders
    return check_long_take_neighbours(
        take_id,
        CRITERIA,
        role=TIMING,
        results_folder=results,
        manifest=manifest,
        data_folder=data,
        follow_up_interval_s=FIVE.interval_s,
    )


def test_each_long_take_gets_its_own_neighbour_check_file(folders, takes, tmp_path):
    results = tmp_path / "results" / "neighbour-check"
    written = {}
    for take_id in ("ten-steady", "five-steady"):
        verdict, path = neighbour_check(folders, take_id, results)
        assert path == results / f"{take_id}.json"
        assert verdict.verdict == PASS
        written[take_id] = json.loads(path.read_text(encoding="utf-8"))
    assert sorted(p.name for p in results.iterdir()) == ["five-steady.json", "ten-steady.json"]

    steady = written["ten-steady"]
    assert steady["take_id"] == "ten-steady"
    assert steady["schedule"] == TEN.name
    assert steady["verdict"]["verdict"] == PASS
    assert [p["marker"] for p in steady["predictions"]] == ["marker01", "marker02"]
    for prediction in steady["predictions"]:
        assert set(prediction["discrepancy_db"]) == {
            f"{lo:g}-{hi:g} Hz" for lo, hi in DRIFT_BANDS_HZ
        }
        assert max(prediction["discrepancy_db"].values()) < -60
        assert prediction["over_limit"] == []
        assert prediction["usable"]
    spans = steady["usable_spans"]
    plan = takes["ten-steady"].plan
    pairs = list(zip(plan.ids[:-1], plan.ids[1:], strict=True))
    assert [(s["start"], s["end"]) for s in spans] == pairs
    assert [s["start_frame"] for s in spans] == list(plan.frames[:-1])
    assert {s["disposition"] for s in spans} == {USABLE}
    assert written["five-steady"]["schedule"] == FIVE.name


@pytest.mark.parametrize(
    ("take_id", "requested", "interval"),
    [
        ("ten-door", True, None),
        ("ten-steady", False, TEN.interval_s / 60),
        ("five-door", False, None),
    ],
)
def test_the_neighbour_check_file_says_whether_a_five_minute_take_is_requested(
    folders, takes, tmp_path, take_id, requested, interval
):
    verdict, path = neighbour_check(folders, take_id, tmp_path)
    written = json.loads(path.read_text(encoding="utf-8"))

    assert verdict.follow_up_requested is requested
    assert verdict.sweep_interval_minutes == interval
    assert written["follow_up_requested"] is requested
    assert written["sweep_interval_minutes"] == interval


def test_a_failed_interior_sweep_marks_its_adjoining_stretches_unusable(folders, takes, tmp_path):
    results = tmp_path / "neighbour-check"
    verdict, path = neighbour_check(folders, "five-door", results)
    written = json.loads(path.read_text(encoding="utf-8"))

    assert verdict.verdict == FAIL
    assert written["verdict"]["verdict"] == FAIL
    # The door is at marker02 of four markers. Its neighbours, predicted from it,
    # show it as well, so here every stretch touches a failed marker.
    failed = set(verdict.failing_markers)
    assert "marker02" in failed
    spans = {(s["start"], s["end"]): s for s in written["usable_spans"]}
    for pair in (("marker01", "marker02"), ("marker02", "marker03")):
        assert spans[pair]["disposition"] == UNUSABLE
        assert "marker02" in spans[pair]["reason"]
    for (start, end), span in spans.items():
        expected = UNUSABLE if {start, end} & failed else USABLE
        assert span["disposition"] == expected
    door = next(p for p in written["predictions"] if p["marker"] == "marker02")
    assert len(door["over_limit"]) == len(DRIFT_BANDS_HZ)


def test_only_the_stretches_next_to_a_failed_marker_are_unusable(folders, takes):
    found = predictions(folders, "ten-steady")
    first, second = found.predictions
    failed = dataclasses.replace(first, discrepancy_db=(-10.0, -60.0, -60.0, -60.0))
    verdict = check_take_spacing(dataclasses.replace(found, predictions=(failed, second)), CRITERIA)
    plan = takes["ten-steady"].plan

    spans = usable_spans(plan.ids, plan.frames, verdict)
    assert [(s.start, s.end, s.disposition) for s in spans] == [
        ("marker00", "marker01", UNUSABLE),
        ("marker01", "marker02", UNUSABLE),
        ("marker02", "marker03", USABLE),
    ]
    assert verdict.failures[0].bands_hz == (DRIFT_BANDS_HZ[0],)


def test_a_marker_that_cannot_be_checked_leaves_its_stretches_unchecked(folders, takes, tmp_path):
    verdict, path = neighbour_check(folders, "ten-direct", tmp_path)
    written = json.loads(path.read_text(encoding="utf-8"))

    assert verdict.verdict == INCONCLUSIVE
    assert {s["disposition"] for s in written["usable_spans"]} == {UNCHECKED}
    assert all(p["discrepancy_db"]["100-500 Hz"] is None for p in written["predictions"])


def test_the_package_exports_the_check_without_reaching_an_audio_device():
    probe = (
        "import sys, speaker_correction; "
        "print(callable(speaker_correction.check_sweep_spacing), "
        "callable(speaker_correction.check_long_take_neighbours), "
        "'speaker_correction.audio_device' in sys.modules)"
    )
    loaded = subprocess.run(
        [sys.executable, "-c", probe], check=True, capture_output=True, text=True
    ).stdout.split()
    assert loaded == ["True", "True", "False"]


def test_the_neighbour_check_command_writes_the_take_file(
    folders, takes, tmp_path, capsys, monkeypatch
):
    from speaker_correction import sweep_spacing
    from speaker_correction.cli import main

    # The generated takes run the two schedules scaled down to seconds.
    monkeypatch.setattr(sweep_spacing, "FIVE_MINUTE_INTERVAL_S", FIVE.interval_s)
    data, manifest = folders
    criteria = tmp_path / "criteria.toml"
    criteria.write_text(
        'name = "test limits"\n'
        + "".join(
            f"[[band]]\nlow_hz = {lo}\nhigh_hz = {hi}\nmax_discrepancy_db = {limit}\n"
            for (lo, hi), limit in zip(DRIFT_BANDS_HZ, CRITERIA.max_discrepancy_db, strict=True)
        ),
        encoding="utf-8",
    )
    output = tmp_path / "out"
    arguments = ["neighbour-check", "ten-door", "--criteria", str(criteria)]
    arguments += ["--output-dir", str(output), "--manifest", str(manifest)]
    arguments += ["--data-root", str(data)]

    assert main(arguments) == 0
    printed = capsys.readouterr().out
    assert "ten-door: fail" in printed
    assert "marker01 is over" in printed
    assert "a five-minute take is requested" in printed
    assert "passing interval" not in printed
    written = json.loads((output / "ten-door.json").read_text(encoding="utf-8"))
    assert written["verdict"]["verdict"] == FAIL
    assert written["follow_up_requested"] is True

    assert main(["neighbour-check", "ten-steady", *arguments[2:]]) == 0
    printed = capsys.readouterr().out
    assert f"passing interval: {TEN.interval_s / 60:g} minutes" in printed
    assert "five-minute take" not in printed

    assert main(["neighbour-check", "five-door", *arguments[2:]]) == 0
    printed = capsys.readouterr().out
    assert "five-door: fail" in printed
    assert "five-minute take" not in printed
    assert "passing interval" not in printed

    bad = tmp_path / "bad.toml"
    bad.write_text('name = "x"\nband = 1\n', encoding="utf-8")
    assert main(["neighbour-check", "ten-door", "--criteria", str(bad), *arguments[4:]]) == 1
    assert "[[band]]" in capsys.readouterr().err

    assert main(["neighbour-check", "no-such-take", *arguments[2:]]) == 1
    assert "no-such-take" in capsys.readouterr().err
