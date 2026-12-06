"""The collection program runs a take plan in sequence (P-25, P-27, D-29, ADR 0004).

A plan names each take's ID, stimulus, level, mic position, day and portion, in the
order they are to be recorded. `collect` runs the plan's unfinished takes at the
mic position the caller says the mics are at, one at a time through the one-take
path (`measurement.record_take`), and reports each completed take by its manifest
ID. A refused pre-check, a failed save or a latched stop ends the run there and
says where. What was recorded stays recorded, and a plan already started is taken
up again only when resuming is asked for. Each planned take's last status is kept
beside the takes, where the collection agent reads it.

Nothing here plays or records: the device is the in-memory fake, on a fake clock.
"""

import hashlib
import json

import numpy as np
import pytest

from speaker_correction import admission, collection
from speaker_correction.admission import Admission, WorkerPause
from speaker_correction.audio_device import (
    AUDIOBOX,
    UMIK_1,
    FakeAudioDevice,
    FakeClock,
    InputIdentity,
    Opened,
    Played,
    ScriptedInput,
)
from speaker_correction.cli import main
from speaker_correction.collection import (
    COMPLETE,
    FAILED,
    INTERRUPTED,
    MOVE,
    PLANNED,
    RECORDED,
    STOPPED,
    CollectionRefused,
    PlanError,
    collect,
    plan_status,
    read_plan,
    unattended_guard,
)
from speaker_correction.level_guard import GuardRefused
from speaker_correction.playback import PlaybackSession
from speaker_correction.precheck import STARTING_SUSTAINED_LIMITS, cold_state, played, precheck
from speaker_correction.quiet import reserve
from speaker_correction.stop_latch import STOP_FILE, StopLatch
from speaker_correction.takes import manifest_entry, take_listed

BLOCK = 2400
UMIK = InputIdentity(role="umik", device=UMIK_1, channel=0, mic="", clock=UMIK_1)
BOX_1 = InputIdentity(role="box-1", device=AUDIOBOX, channel=0, mic="", clock=AUDIOBOX)
HIGH = 2**23 - 1
DAY = "2026-12-05"


def sweep(level=-30, speakers="left+right", duration=0.25):
    return (
        f"log-sweep start_hz=20 stop_hz=20000 duration_s={duration} level_dbfs={level} "
        f"fade_s=0.01 speakers={speakers} lead_s=0.05 tail_s=0.05 sample_rate=48000"
    )


LOUD = sweep(level=0)  # peak +3 dBFS: the pre-check refuses it


def plan_text(takes, name="day1"):
    lines = [f'name = "{name}"', 'setup = "two-mic"', ""]
    for take in takes:
        take = {
            "level": "L-30",
            "position": "T0",
            "day": DAY,
            "portion": "training",
            "stimulus": sweep(),
            **take,
        }
        lines.append("[[take]]")
        lines.extend(f'{key} = "{value}"' for key, value in take.items())
        lines.append("")
    return "\n".join(lines)


def write_plan(tmp_path, takes, name="day1"):
    path = tmp_path / f"{name}.toml"
    path.write_text(plan_text(takes, name), encoding="utf-8")
    return path


def mic_noise(frames, seed, rms=2000.0):
    rng = np.random.default_rng(seed)
    return np.rint(rng.standard_normal(frames) * rms).astype(np.int32)


def rig(clock, *, umik=None, frames=200 * BLOCK):
    return FakeAudioDevice(
        [
            ScriptedInput(UMIK, (umik or (lambda n: mic_noise(n, 1)))(frames)),
            ScriptedInput(BOX_1, mic_noise(frames, 2)),
        ],
        output_channels=2,
        clock=clock,
    )


@pytest.fixture
def folders(tmp_path):
    data = tmp_path / "data"
    manifest = tmp_path / "rig" / "takes.toml"
    manifest.parent.mkdir()
    manifest.write_text("# The take manifest, for a test.\n", encoding="utf-8")
    return data, manifest


def unguarded(take):
    """A guard factory that arms no level guard: the fake device has no SPL to guard."""
    return None


def admitted(data, session="test-session"):
    """An admitted session: its quiet reservation taken in a stand-in MacBook
    checkout beside the data folder, both desktop workers confirmed paused."""
    checkout = data.parent / "macbook"
    checkout.mkdir(exist_ok=True)
    reserve(checkout, session)
    return Admission(
        session=session,
        admitted=True,
        checkout=checkout.resolve(),
        quiet_reserved=True,
        workers=(
            WorkerPause("runner", "acquired", True, True),
            WorkerPause("sandcastle", "acquired", True, True),
        ),
        record=data / "sessions" / f"{session}.json",
    )


def run(
    folders, plan, device, clock, *, position="T0", resume=False, lines=None, guard=unguarded
):
    data, manifest = folders
    return collect(
        read_plan(plan),
        position=position,
        session=PlaybackSession(device, limits=STARTING_SUSTAINED_LIMITS, clock=clock),
        resume=resume,
        guard=guard,
        admission=admitted(data),
        block_frames=BLOCK,
        manifest=manifest,
        data_folder=data,
        progress=None if lines is None else lines.append,
    )


def states(plan, folders):
    data, manifest = folders
    return {
        status.take_id: status.state
        for status in plan_status(read_plan(plan), manifest=manifest, data_folder=data)
    }


def checksums(data):
    return {
        path.relative_to(data): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted((data / "takes").rglob("*.flac"))
    }


def three(tmp_path, **second):
    return write_plan(
        tmp_path,
        [
            {"id": "s0001", "stimulus": sweep(speakers="left")},
            {"id": "s0002", "stimulus": sweep(speakers="right"), **second},
            {"id": "s0003", "stimulus": sweep(speakers="left+right")},
        ],
    )


# --- The plan is followed ---------------------------------------------------


def test_a_run_follows_the_plan_and_reports_each_take_by_its_manifest_id(tmp_path, folders):
    plan = write_plan(
        tmp_path,
        [
            {"id": "s0001", "stimulus": sweep(speakers="left"), "level": "L-30"},
            {
                "id": "s0002",
                "stimulus": sweep(speakers="right", level=-33),
                "level": "L-33",
                "portion": "validation",
            },
            {"id": "s0003", "stimulus": sweep(), "day": "2026-12-06"},
        ],
    )
    clock = FakeClock(0.0)
    device = rig(clock)
    lines = []

    report = run(folders, plan, device, clock, lines=lines)

    assert report.outcome == COMPLETE
    assert report.recorded == ("s0001", "s0002", "s0003")
    data, manifest = folders
    for take_id in report.recorded:
        assert take_listed(take_id, manifest=manifest)
    first, second, third = (manifest_entry(t, manifest=manifest) for t in report.recorded)
    assert (first["position"], first["level"], first["portion"]) == ("T0", "L-30", "training")
    assert (second["level"], second["portion"]) == ("L-33", "validation")
    assert third["day"] == "2026-12-06"
    assert second["stimulus"].startswith("log-sweep ") and "level_dbfs=-33.0" in second["stimulus"]
    # The fake was sent the three drives, in the plan's order: left, right, both.
    assert len(device.played) == 3
    left, right, both = device.played
    assert np.any(left[:, 0]) and not np.any(left[:, 1])
    assert np.any(right[:, 1]) and not np.any(right[:, 0])
    assert np.any(both[:, 0]) and np.any(both[:, 1])
    assert [line for line in lines if "recorded" in line] == [
        "recorded s0001 (1 of 3)",
        "recorded s0002 (2 of 3)",
        "recorded s0003 (3 of 3)",
    ]
    assert states(plan, folders) == dict.fromkeys(report.recorded, RECORDED)


def test_the_run_stops_where_the_mics_must_move(tmp_path, folders):
    plan = write_plan(
        tmp_path,
        [{"id": "s0001"}, {"id": "s0002"}, {"id": "s0003", "position": "T1"}, {"id": "s0004"}],
    )
    clock = FakeClock(0.0)
    device = rig(clock)

    report = run(folders, plan, device, clock)

    assert report.outcome == MOVE
    assert report.recorded == ("s0001", "s0002")
    assert report.next_position == "T1"
    assert "move the mics to T1" in report.summary()
    assert len(device.played) == 2
    assert states(plan, folders)["s0003"] == PLANNED

    moved = rig(clock)
    after = run(folders, plan, moved, clock, position="T1", resume=True)
    assert after.recorded == ("s0003",)
    assert after.outcome == MOVE and after.next_position == "T0"


# --- A failure ends the run and says where -----------------------------------


def test_every_signal_is_pre_checked_and_a_refusal_stops_the_run(tmp_path, folders):
    plan = three(tmp_path, stimulus=LOUD)
    clock = FakeClock(0.0)
    device = rig(clock)

    report = run(folders, plan, device, clock)

    assert report.outcome == STOPPED
    assert report.recorded == ("s0001",)
    assert (report.stopped.take_id, report.stopped.stage) == ("s0002", "refused")
    assert "s0002" in report.summary() and "refused" in report.summary()
    assert len(device.played) == 1  # the refused drive never reached the fake
    data, manifest = folders
    assert not take_listed("s0002", manifest=manifest)
    assert states(plan, folders) == {"s0001": RECORDED, "s0002": FAILED, "s0003": PLANNED}


def test_every_drive_played_passed_the_pre_check(tmp_path, folders):
    plan = three(tmp_path)
    clock = FakeClock(0.0)
    device = rig(clock)
    run(folders, plan, device, clock)
    history = cold_state(48000, 2)
    assert len(device.played) == 3
    for drive in device.played:
        verdict = precheck(drive, 48000, STARTING_SUSTAINED_LIMITS, history)
        assert verdict.plays
        history = played(history, drive, 48000)


def test_a_failed_save_stops_the_run(tmp_path, folders):
    plan = three(tmp_path)
    data, manifest = folders
    (data / "takes" / "s0002").mkdir(parents=True)  # something already holds it

    clock = FakeClock(0.0)
    report = run(folders, plan, rig(clock), clock)

    assert report.outcome == STOPPED
    assert report.recorded == ("s0001",)
    assert (report.stopped.take_id, report.stopped.stage) == ("s0002", "save")
    assert states(plan, folders) == {"s0001": RECORDED, "s0002": FAILED, "s0003": PLANNED}


def test_a_latched_stop_stops_the_run_before_anything_plays(tmp_path, folders):
    plan = three(tmp_path)
    data, _ = folders
    StopLatch(data / STOP_FILE).latch("t0009", "clipped", None)

    clock = FakeClock(0.0)
    device = rig(clock)
    report = run(folders, plan, device, clock)

    assert report.outcome == STOPPED
    assert report.recorded == ()
    assert (report.stopped.take_id, report.stopped.stage) == ("s0001", "latched")
    assert device.played == ()
    assert not any(isinstance(entry, Opened | Played) for entry in device.log)


def test_a_stop_during_the_run_latches_and_holds_on_resume_until_cleared(tmp_path, folders):
    plan = three(tmp_path)
    clock = FakeClock(0.0)

    def clipped_later(frames):  # the second take's UMIK-1 capture holds a rail
        samples = mic_noise(frames, 1)
        samples[BLOCK * 7 + 4000] = HIGH
        return samples

    report = run(folders, plan, rig(clock, umik=clipped_later), clock)

    assert report.recorded == ("s0001",)
    assert (report.stopped.take_id, report.stopped.stage) == ("s0002", "clipped")
    data, _ = folders
    assert StopLatch(data / STOP_FILE).latched

    healthy = rig(clock)
    again = run(folders, plan, healthy, clock, resume=True)
    assert (again.stopped.take_id, again.stopped.stage) == ("s0002", "latched")
    assert healthy.played == ()

    StopLatch(data / STOP_FILE).clear(by="agent", reason="UMIK-1 gain checked")
    cleared = run(folders, plan, rig(clock), clock, resume=True)
    assert cleared.outcome == COMPLETE
    assert cleared.recorded == ("s0002", "s0003")


# --- Every take goes through the level guard (D-29, P-35) -------------------


def test_the_guard_factory_is_required(tmp_path, folders):
    data, manifest = folders
    clock = FakeClock(0.0)
    with pytest.raises(TypeError, match="guard"):
        collect(  # type: ignore[call-arg]
            read_plan(three(tmp_path)),
            position="T0",
            session=PlaybackSession(rig(clock), limits=STARTING_SUSTAINED_LIMITS, clock=clock),
            manifest=manifest,
            data_folder=data,
        )


def test_a_refused_guard_stops_the_run_at_that_take_before_anything_opens(tmp_path, folders):
    plan = three(tmp_path)
    data, _ = folders

    def refuse_second(take):
        if take.take_id == "s0002":
            raise GuardRefused("rig/stop-rule.md is still marked status: pending")
        return None

    clock = FakeClock(0.0)
    device = rig(clock)
    report = run(folders, plan, device, clock, guard=refuse_second)

    assert report.outcome == STOPPED
    assert report.recorded == ("s0001",)
    assert (report.stopped.take_id, report.stopped.stage) == ("s0002", "guard")
    assert "status: pending" in report.stopped.message
    kept = json.loads((data / "collections" / "day1.json").read_text(encoding="utf-8"))
    second = next(take for take in kept["takes"] if take["id"] == "s0002")
    assert (second["state"], second["stage"]) == (FAILED, "guard")
    assert kept["stopped_at"] == "s0002"
    assert len(device.played) == 1  # the first take's drive only
    assert sum(isinstance(entry, Opened) for entry in device.log) == 1


def test_a_pending_stop_rule_refuses_every_unattended_take(tmp_path, folders):
    plan = three(tmp_path)
    policy = tmp_path / "stop-rule.md"
    policy.write_text("---\nstatus: pending\n---\n", encoding="utf-8")
    guard = unattended_guard(
        calibration=None,  # type: ignore[arg-type]
        latency_frames=0,
        measured=tmp_path / "measured.toml",
        policy=policy,
    )

    clock = FakeClock(0.0)
    device = rig(clock)
    report = run(folders, plan, device, clock, guard=guard)

    assert report.recorded == ()
    assert (report.stopped.take_id, report.stopped.stage) == ("s0001", "guard")
    assert "pending" in report.stopped.message
    assert device.played == ()
    assert not any(isinstance(entry, Opened | Played) for entry in device.log)


def test_the_unattended_guard_is_armed_for_each_take_as_planned(tmp_path, monkeypatch):
    plan = read_plan(three(tmp_path, position="T1"))
    armed = []
    monkeypatch.setattr(collection, "arm_unattended", lambda **given: armed.append(given))
    guard = unattended_guard(calibration="cal", latency_frames=7)  # type: ignore[arg-type]
    for take in plan.takes:
        guard(take)
    assert [(a["stimulus"], a["speakers"], a["position"]) for a in armed] == [
        ("sweep", "left", "T0"),
        ("sweep", "right", "T1"),
        ("sweep", "both", "T0"),
    ]
    assert {(a["calibration"], a["latency_frames"]) for a in armed} == {("cal", 7)}


# --- Completed takes stay, and only an explicit resume goes on ---------------


def test_a_started_plan_is_not_run_again_without_resume(tmp_path, folders):
    plan = three(tmp_path, stimulus=LOUD)
    clock = FakeClock(0.0)
    run(folders, plan, rig(clock), clock)
    data, _ = folders
    before = checksums(data)

    device = rig(clock)
    with pytest.raises(CollectionRefused, match="resume"):
        run(folders, plan, device, clock)

    assert device.played == ()
    assert not any(isinstance(entry, Opened | Played) for entry in device.log)
    assert checksums(data) == before


def test_resume_goes_on_from_the_unfinished_work_and_keeps_completed_takes(tmp_path, folders):
    refused = three(tmp_path, stimulus=LOUD)
    clock = FakeClock(0.0)
    run(folders, refused, rig(clock), clock)
    data, manifest = folders
    before = checksums(data)
    entry = manifest_entry("s0001", manifest=manifest)

    fixed = three(tmp_path)  # the plan, its second stimulus corrected
    device = rig(clock)
    report = run(folders, fixed, device, clock, resume=True)

    assert report.outcome == COMPLETE
    assert report.recorded == ("s0002", "s0003")
    assert len(device.played) == 2
    assert manifest_entry("s0001", manifest=manifest) == entry
    after = checksums(data)
    assert {path: after[path] for path in before} == before
    assert states(fixed, folders) == dict.fromkeys(("s0001", "s0002", "s0003"), RECORDED)


def test_resuming_a_finished_plan_plays_nothing(tmp_path, folders):
    plan = three(tmp_path)
    clock = FakeClock(0.0)
    run(folders, plan, rig(clock), clock)
    device = rig(clock)
    report = run(folders, plan, device, clock, resume=True)
    assert report.outcome == COMPLETE and report.recorded == ()
    assert device.played == ()


def test_a_recorded_take_the_plan_now_describes_otherwise_refuses_the_resume(tmp_path, folders):
    plan = three(tmp_path)
    clock = FakeClock(0.0)
    run(folders, plan, rig(clock), clock)
    changed = write_plan(
        tmp_path,
        [{"id": "s0001", "level": "L-20", "stimulus": sweep(speakers="left")}, {"id": "s0004"}],
    )
    device = rig(clock)
    with pytest.raises(CollectionRefused, match="s0001.*level"):
        run(folders, changed, device, clock, resume=True)
    assert device.played == ()


class Interrupting(FakeAudioDevice):
    """A fake whose capture is interrupted by Ctrl-C at the `at`-th block read."""

    def __init__(self, *args, at, **kwargs):
        super().__init__(*args, **kwargs)
        self.reads = 0
        self.at = at

    def read_block(self, role, frames, timeout=None):
        self.reads += 1
        if self.reads == self.at:
            raise KeyboardInterrupt
        return super().read_block(role, frames, timeout)


def test_an_interruption_keeps_completed_takes_and_is_resumed_on_request(tmp_path, folders):
    plan = three(tmp_path)
    clock = FakeClock(0.0)
    frames = 200 * BLOCK
    device = Interrupting(
        [ScriptedInput(UMIK, mic_noise(frames, 1)), ScriptedInput(BOX_1, mic_noise(frames, 2))],
        output_channels=2,
        clock=clock,
        at=20,  # inside the second take
    )
    with pytest.raises(KeyboardInterrupt):
        run(folders, plan, device, clock)

    assert not device.playing and device.opened == ()
    assert states(plan, folders) == {"s0001": RECORDED, "s0002": INTERRUPTED, "s0003": PLANNED}
    with pytest.raises(CollectionRefused):
        run(folders, plan, rig(clock), clock)
    report = run(folders, plan, rig(clock), clock, resume=True)
    assert report.recorded == ("s0002", "s0003")


def test_the_status_file_shows_each_planned_take(tmp_path, folders):
    plan = three(tmp_path, stimulus=LOUD)
    clock = FakeClock(0.0)
    run(folders, plan, rig(clock), clock)
    data, _ = folders

    status = json.loads((data / "collections" / "day1.json").read_text(encoding="utf-8"))

    assert status["plan"] == "day1"
    assert [t["id"] for t in status["takes"]] == ["s0001", "s0002", "s0003"]
    assert [t["state"] for t in status["takes"]] == [RECORDED, FAILED, PLANNED]
    assert status["takes"][1]["stage"] == "refused"
    assert "s0002" in status["takes"][1]["message"]
    assert status["stopped_at"] == "s0002"


# --- Plans ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("takes", "match"),
    [
        ([], "no take"),
        ([{"id": "s0001"}, {"id": "s0001"}], "twice"),
        ([{"id": "s0001", "portion": "test"}], "portion"),
        ([{"id": "s0001", "stimulus": "pink noise"}], "stimulus"),
        ([{"id": "s0001", "position": ""}], "position"),
        ([{"id": "../x"}], "plain name"),
    ],
)
def test_a_bad_plan_is_refused_when_read(tmp_path, takes, match):
    with pytest.raises(PlanError, match=match):
        read_plan(write_plan(tmp_path, takes))


def test_a_plan_take_missing_a_field_is_refused(tmp_path):
    path = tmp_path / "p.toml"
    path.write_text('name = "p"\n[[take]]\nid = "s1"\nstimulus = "x"\n', encoding="utf-8")
    with pytest.raises(PlanError, match="level"):
        read_plan(path)


# --- The command ------------------------------------------------------------


def test_the_command_runs_the_plan_on_the_device_it_is_given(
    tmp_path, folders, capsys, monkeypatch
):
    plan = three(tmp_path, stimulus=LOUD)
    data, manifest = folders
    clock = FakeClock(0.0)
    device = rig(clock)
    monkeypatch.setattr(
        collection,
        "open_session",
        lambda: PlaybackSession(device, limits=STARTING_SUSTAINED_LIMITS, clock=clock),
    )
    monkeypatch.setattr(collection, "command_guard", lambda: unguarded)
    monkeypatch.setattr(admission, "admit", lambda session, **_: admitted(data, session))
    common = ["--data-root", str(data), "--manifest", str(manifest), "--session", "s1"]

    assert main(["collect", str(plan), "--position", "T0", *common]) == 1
    out = capsys.readouterr().out
    assert "recorded s0001" in out and "stopped at s0002" in out

    assert main(["collect", str(plan), "--position", "T0", *common]) == 1
    assert "resume" in capsys.readouterr().err

    assert main(["collect", str(plan), "--status", *common]) == 0
    shown = capsys.readouterr().out
    assert "s0001  recorded" in shown and "s0002  failed" in shown and "s0003  planned" in shown


def test_the_command_refuses_a_run_it_cannot_guard_before_opening_a_session(
    tmp_path, folders, capsys, monkeypatch
):
    plan = three(tmp_path)
    data, manifest = folders
    opened = []
    monkeypatch.setattr(collection, "open_session", lambda: opened.append(1))
    common = ["--data-root", str(data), "--manifest", str(manifest), "--session", "s1"]

    assert main(["collect", str(plan), "--position", "T0", *common]) == 1
    err = capsys.readouterr().err
    assert "D-29" in err and "rig/stop-rule.md" in err
    assert opened == []
    assert not take_listed("s0001", manifest=manifest)
    assert not (data / "collections" / "day1.json").exists()


def test_the_command_without_a_device_adapter_plays_nothing(
    tmp_path, folders, capsys, monkeypatch
):
    monkeypatch.setattr(collection, "command_guard", lambda: unguarded)
    plan = three(tmp_path)
    data, manifest = folders
    assert (
        main(
            [
                "collect",
                str(plan),
                "--position",
                "T0",
                "--session",
                "s1",
                "--data-root",
                str(data),
                "--manifest",
                str(manifest),
            ]
        )
        == 1
    )
    assert "no audio device" in capsys.readouterr().err
    assert not take_listed("s0001", manifest=manifest)
