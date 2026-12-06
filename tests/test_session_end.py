"""A collection session ends by resuming what it paused on the desktop and
releasing the MacBook's quiet reservation (ADR 0004, Quiet).

`session_end.end_session` runs `desktop resume` over SSH for a session whose
record (`sessions/<id>.json`, written by admission) says it may hold a desktop
worker, reads what the desktop says of each, and releases the MacBook's quiet
reservation. `collect` ends the session itself once its plan is complete; a mic
move or a latched stop keeps everything held. The desktop is a fake `ssh` here,
answering canned replies, or one that runs the real `desktop pause` and
`desktop resume` against a test runner checkout and a fake Sandcastle. Nothing
plays: the device is the in-memory fake.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from conftest import make_checkout
from fake_sandcastle import FakeSandcastle, wait_until
from fake_ssh import FakeSsh, fake_desktop_ssh

from speaker_correction import admission, collection
from speaker_correction.admission import DesktopLink, admit
from speaker_correction.audio_device import (
    UMIK_1,
    FakeAudioDevice,
    FakeClock,
    InputIdentity,
    ScriptedInput,
)
from speaker_correction.cli import main
from speaker_correction.desktop import DesktopRefused
from speaker_correction.playback import PlaybackSession
from speaker_correction.precheck import STARTING_SUSTAINED_LIMITS
from speaker_correction.quiet import (
    experiment_running,
    hold_pause,
    holder,
    pause_holds,
    reserve,
)
from speaker_correction.session_end import (
    CANCELLED,
    COMPLETED,
    FAILED,
    SessionBusy,
    collecting,
    end_session,
)
from speaker_correction.stop_latch import STOP_FILE, StopLatch

SESSION = "day1-am"


def worker(state, held, **more):
    return {"state": state, "held": held, **more}


def reply(command, runner, sandcastle, *, session=SESSION, ok=None):
    workers = {"runner": runner, "sandcastle": sandcastle}
    if ok is None:
        ok = all(w["state"] != "failed" for w in workers.values())
    return json.dumps({"session": session, "command": command, "ok": ok, "workers": workers})


BOTH_ACQUIRED = reply("pause", worker("acquired", True), worker("acquired", True))
SANDCASTLE_EARLIER = reply("pause", worker("acquired", True), worker("already_paused", False))
SANDCASTLE_PENDING = reply(
    "pause",
    worker("acquired", True),
    worker("failed", True, unconfirmed=True, reason="not confirmed after 600 s: pending"),
)
BOTH_RESUMED = reply("resume", worker("resumed", True), worker("resumed", True))
SANDCASTLE_LEFT = reply("resume", worker("resumed", True), worker("left_paused", False))
RESUME_FAILED = reply(
    "resume",
    worker("resumed", True),
    {
        "state": "failed",
        "reason": "Sandcastle did not resume (exit 1): failed: pause.json could not be removed",
    },
)
SANDCASTLE_NOW_RESUMED = reply("resume", worker("not_held", False), worker("resumed", True))


@pytest.fixture
def ssh(tmp_path) -> FakeSsh:
    return FakeSsh(tmp_path / "fake-ssh")


@pytest.fixture
def macbook(tmp_path) -> Path:
    folder = tmp_path / "macbook"
    folder.mkdir()
    return folder


@pytest.fixture
def data(tmp_path) -> Path:
    return tmp_path / "data"


def link(ssh: FakeSsh) -> DesktopLink:
    return DesktopLink(ssh=str(ssh.path), timeout=30.0)


def admit_with(ssh, macbook, data):
    return admit(SESSION, checkout=macbook, data_folder=data, link=link(ssh))


def end_with(ssh, macbook, data, outcome):
    return end_session(
        SESSION, outcome=outcome, checkout=macbook, data_folder=data, link=link(ssh)
    )


def record(data) -> dict:
    return json.loads((data / "sessions" / f"{SESSION}.json").read_text())


def given_state(ssh) -> dict:
    return json.loads(ssh.stdin.read_text())


# --- What the end resumes -----------------------------------------------------


def test_ending_an_admitted_session_resumes_what_it_holds_and_releases_quiet(
    ssh, macbook, data
):
    ssh.answer(SANDCASTLE_EARLIER, 0)
    assert admit_with(ssh, macbook, data).admitted
    ssh.answer_resume(SANDCASTLE_LEFT, 0)

    ended = end_with(ssh, macbook, data, COMPLETED)

    assert ended.released, ended.summary()
    (call,) = ssh.resumes()
    assert f"speaker-correction desktop resume --session {SESSION} --state -" in call
    assert "BatchMode=yes" in call
    # What the desktop said of each worker at the pause goes with the resume,
    # for a desktop that has lost its own record of the session.
    state = given_state(ssh)
    assert state["session"] == SESSION and state["command"] == "pause"
    assert state["workers"]["runner"] == {"state": "acquired", "held": True}
    assert state["workers"]["sandcastle"] == {"state": "already_paused", "held": False}
    assert [(w.name, w.state, w.held) for w in ended.workers] == [
        ("runner", "resumed", False),
        ("sandcastle", "left_paused", False),
    ]
    assert ended.quiet_released and holder(macbook) is None
    kept = record(data)
    assert kept["ended"]["outcome"] == COMPLETED
    assert kept["holds"] == {"runner": False, "sandcastle": False}
    assert kept["quiet"]["released"] is True
    assert kept["end_attempts"][-1]["workers"]["runner"]["state"] == "resumed"


def test_a_partial_start_ended_by_the_agent_resumes_what_the_attempt_acquired(
    ssh, macbook, data
):
    ssh.answer(SANDCASTLE_PENDING, 3)
    assert not admit_with(ssh, macbook, data).admitted
    ssh.answer_resume(BOTH_RESUMED, 0)

    ended = end_with(ssh, macbook, data, FAILED)

    assert ended.released
    assert len(ssh.resumes()) == 1
    # Sandcastle's pause was requested by the session, though not confirmed.
    assert given_state(ssh)["workers"]["sandcastle"]["held"] is True
    assert holder(macbook) is None
    assert record(data)["ended"]["outcome"] == FAILED


def test_a_start_that_never_reached_the_desktop_asks_it_nothing(ssh, macbook, data):
    with experiment_running(macbook):
        assert not admit_with(ssh, macbook, data).quiet_reserved

    ended = end_with(ssh, macbook, data, FAILED)

    assert ended.released
    assert ssh.calls() == []
    assert not ended.quiet_released
    assert [w.state for w in ended.workers] == ["not_held", "not_held"]


def test_a_session_unknown_here_asks_the_desktop_nothing(ssh, macbook, data):
    ended = end_with(ssh, macbook, data, CANCELLED)
    assert ended.released and ssh.calls() == []


def test_an_ambiguous_admission_reply_still_resumes_without_a_state(ssh, macbook, data):
    ssh.answer("", 0, sleep=5)
    quick = DesktopLink(ssh=str(ssh.path), timeout=0.3)
    timed_out = admit(SESSION, checkout=macbook, data_folder=data, link=quick)
    assert not timed_out.admitted
    ssh.answer_resume(BOTH_RESUMED, 0)

    ended = end_with(ssh, macbook, data, FAILED)

    assert ended.released
    (call,) = ssh.resumes()
    # No reply came from the desktop, so nothing is given in its place: the
    # desktop's own record decides what the session holds.
    assert "--state" not in call


# --- A failed resume ----------------------------------------------------------


def test_a_failed_resume_names_the_service_and_a_repeat_finishes_it(ssh, macbook, data):
    ssh.answer(BOTH_ACQUIRED, 0)
    assert admit_with(ssh, macbook, data).admitted
    ssh.answer_resume(RESUME_FAILED, 1)

    ended = end_with(ssh, macbook, data, COMPLETED)

    assert not ended.released
    runner, sandcastle = ended.workers
    assert (runner.state, runner.held) == ("resumed", False)
    assert (sandcastle.state, sandcastle.held) == ("failed", True)
    assert "pause.json could not be removed" in sandcastle.reason
    text = ended.summary()
    assert "Sandcastle (sandcastle) is still paused for session day1-am" in text
    assert "pause.json could not be removed" in text
    assert f"speaker-correction session end --session {SESSION}" in text
    # The MacBook is quiet no more: playback and capture have ended.
    assert ended.quiet_released and holder(macbook) is None
    kept = record(data)
    assert kept["holds"] == {"runner": False, "sandcastle": True}
    assert kept["end_attempts"][-1]["exit"] == 1

    # Once fixed, the same command again: only Sandcastle is still to resume.
    ssh.answer_resume(SANDCASTLE_NOW_RESUMED, 0)
    again = end_with(ssh, macbook, data, COMPLETED)

    assert again.released
    assert len(ssh.resumes()) == 2
    assert given_state(ssh)["workers"]["runner"]["held"] is False
    assert given_state(ssh)["workers"]["sandcastle"]["held"] is True
    kept = record(data)
    assert kept["holds"] == {"runner": False, "sandcastle": False}
    assert len(kept["end_attempts"]) == 2
    assert kept["ended"]["outcome"] == COMPLETED

    # Nothing is held any more: a third end asks the desktop nothing.
    assert end_with(ssh, macbook, data, COMPLETED).released
    assert len(ssh.resumes()) == 2


@pytest.mark.parametrize(
    ("stdout", "code", "stderr", "problem"),
    [
        ("", 255, "ssh: connect to host desktop port 22: Connection refused\n", "unreachable"),
        ("resumed, I think", 0, "", "ambiguous"),
        (BOTH_RESUMED.replace(SESSION, "other"), 0, "", "ambiguous"),
        (BOTH_RESUMED, 1, "", "ambiguous"),  # exit 1 though nothing failed
        (RESUME_FAILED, 0, "", "ambiguous"),  # exit 0 though Sandcastle failed
    ],
)
def test_a_resume_without_a_usable_reply_keeps_both_held_for_a_retry(
    ssh, macbook, data, stdout, code, stderr, problem
):
    ssh.answer(BOTH_ACQUIRED, 0)
    assert admit_with(ssh, macbook, data).admitted
    ssh.answer_resume(stdout, code, stderr)

    ended = end_with(ssh, macbook, data, CANCELLED)

    assert not ended.released
    assert [(w.state, w.held) for w in ended.workers] == [(problem, True), (problem, True)]
    assert "The job runner (runner) may still be paused" in ended.summary()
    assert "Sandcastle (sandcastle) may still be paused" in ended.summary()
    assert record(data)["holds"] == {"runner": True, "sandcastle": True}


# --- The end closes the session -------------------------------------------------


def test_an_ended_session_is_not_admitted_again(ssh, macbook, data):
    ssh.answer(BOTH_ACQUIRED, 0)
    assert admit_with(ssh, macbook, data).admitted
    ssh.answer_resume(BOTH_RESUMED, 0)
    assert end_with(ssh, macbook, data, CANCELLED).released

    with pytest.raises(DesktopRefused, match="has ended"):
        admit_with(ssh, macbook, data)
    assert holder(macbook) is None
    assert len(ssh.calls()) == 2


def test_the_end_waits_for_no_collect_run_and_refuses_one_still_running(ssh, macbook, data):
    ssh.answer(BOTH_ACQUIRED, 0)
    assert admit_with(ssh, macbook, data).admitted

    with collecting(SESSION, data), pytest.raises(SessionBusy, match="still running"):
        end_with(ssh, macbook, data, CANCELLED)

    assert ssh.resumes() == []
    assert holder(macbook) == SESSION


def test_an_outcome_not_in_the_list_is_refused(ssh, macbook, data):
    with pytest.raises(ValueError, match="completed, cancelled or failed"):
        end_with(ssh, macbook, data, "done")


def test_a_start_refused_for_another_sessions_quiet_ends_leaving_that_reservation(
    ssh, checkout, data, monkeypatch
):
    reserve(checkout, "other")
    refused = admit_with(ssh, checkout, data)
    assert not refused.admitted and refused.quiet_holder == "other"

    ended = end_with(ssh, checkout, data, FAILED)

    assert ended.released, ended.summary()
    assert not ended.quiet_released and not ended.quiet_problem
    assert "held by session 'other'" in ended.summary()
    assert "left alone" in ended.summary()
    assert "Fix the MacBook's reservation" not in ended.summary()
    assert holder(checkout) == "other"
    assert ssh.calls() == []

    # As a command, and again: the end is over, the other session's hold stays.
    monkeypatch.setenv("PATH", f"{ssh.folder}:{os.environ['PATH']}")
    for _ in range(2):
        again = command(
            checkout, "session", "end", "--session", SESSION, "--outcome", FAILED,
            "--data-root", str(data),
        )
        assert again.returncode == 0, again.stdout + again.stderr
    assert holder(checkout) == "other"


def test_a_session_ended_between_its_admission_and_collect_plays_nothing(
    tmp_path, ssh, macbook, data, manifest
):
    ssh.answer(BOTH_ACQUIRED, 0)
    admitted = admit_with(ssh, macbook, data)
    assert admitted.admitted
    ssh.answer_resume(BOTH_RESUMED, 0)
    assert end_with(ssh, macbook, data, CANCELLED).released
    plan = collection.read_plan(two_positions(tmp_path))
    clock = FakeClock(0.0)
    fake = device(clock)

    with pytest.raises(collection.CollectionRefused, match="no longer holds"):
        collection.collect(
            plan,
            position="T0",
            session=PlaybackSession(fake, limits=STARTING_SUSTAINED_LIMITS, clock=clock),
            guard=lambda take: None,
            wake=lambda take: None,
            admission=admitted,
            manifest=manifest,
            data_folder=data,
        )
    assert fake.log == []


def test_collect_admits_the_session_under_its_lock(
    tmp_path, ssh, checkout, data, manifest, monkeypatch, capsys
):
    plan = two_positions(tmp_path)
    monkeypatch.setattr(collection, "open_session", lambda: None)
    monkeypatch.setattr(collection, "command_guard", lambda: (lambda take: None))
    monkeypatch.setattr(collection, "command_wake", lambda: (lambda take: None))
    monkeypatch.setattr(admission, "SSH", str(ssh.path))
    monkeypatch.chdir(checkout)
    ssh.answer(BOTH_ACQUIRED, 0)
    common = ["--data-root", str(data), "--manifest", str(manifest), "--session", SESSION]

    # An end of the session runs: the admission waits for nothing and changes nothing.
    with collecting(SESSION, data):
        assert main(["collect", str(plan), "--position", "T0", *common]) == 1
    assert "still running" in capsys.readouterr().err
    assert ssh.calls() == []
    assert holder(checkout) is None
    assert not (data / "sessions" / f"{SESSION}.json").exists()


# --- A manual experiment on the MacBook starts again only afterwards ----------


def command(checkout: Path, *arguments: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "speaker_correction.cli", *arguments],
        cwd=checkout,
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_a_manual_experiment_starts_again_only_once_the_session_is_cancelled(
    ssh, checkout, data, monkeypatch
):
    ssh.answer(BOTH_ACQUIRED, 0)
    ssh.answer_resume(BOTH_RESUMED, 0)
    assert admit_with(ssh, checkout, data).admitted

    refused = command(checkout, "experiment", "tiny", "--device", "cpu")
    assert refused.returncode == 1 and SESSION in refused.stderr

    # The agent cancels the session with the command, as its own process.
    monkeypatch.setenv("PATH", f"{ssh.folder}:{os.environ['PATH']}")
    ended = command(
        checkout, "session", "end", "--session", SESSION, "--outcome", CANCELLED,
        "--data-root", str(data),
    )
    assert ended.returncode == 0, ended.stdout + ended.stderr
    assert "runner: resumed" in ended.stdout and "quiet released" in ended.stdout
    assert len(ssh.resumes()) == 1

    started = command(checkout, "experiment", "tiny", "--device", "cpu")
    assert started.returncode == 0, started.stderr
    assert (checkout / "results/tiny/result.json").exists()


def test_the_end_command_exits_1_naming_what_is_still_paused(ssh, checkout, data, monkeypatch):
    ssh.answer(BOTH_ACQUIRED, 0)
    assert admit_with(ssh, checkout, data).admitted
    ssh.answer_resume(RESUME_FAILED, 1)
    monkeypatch.setenv("PATH", f"{ssh.folder}:{os.environ['PATH']}")

    ended = command(
        checkout, "session", "end", "--session", SESSION, "--outcome", FAILED,
        "--data-root", str(data),
    )

    assert ended.returncode == 1
    assert "Sandcastle (sandcastle) is still paused" in ended.stdout


# --- collect: through a mic move and a latched stop, then complete --------------


def two_positions(tmp_path) -> Path:
    path = tmp_path / "two.toml"
    takes = []
    for take_id, position in (("s0001", "T0"), ("s0002", "T1")):
        takes.append(
            f'[[take]]\nid = "{take_id}"\n'
            'stimulus = "log-sweep start_hz=20 stop_hz=20000 duration_s=0.25 level_dbfs=-30 '
            'fade_s=0.01 speakers=left lead_s=0.05 tail_s=0.05 sample_rate=48000"\n'
            f'level = "L-30"\nposition = "{position}"\nday = "2026-12-05"\n'
            'portion = "training"\n'
        )
    path.write_text('name = "two"\nsetup = "umik-only"\n' + "".join(takes), encoding="utf-8")
    return path


@pytest.fixture
def manifest(tmp_path) -> Path:
    path = tmp_path / "rig" / "takes.toml"
    path.parent.mkdir()
    path.write_text("# The take manifest, for a test.\n", encoding="utf-8")
    return path


def device(clock):
    umik = InputIdentity(role="umik", device=UMIK_1, channel=0, mic="", clock=UMIK_1)
    noise = np.rint(np.random.default_rng(1).standard_normal(200 * 2400) * 2000).astype(np.int32)
    return FakeAudioDevice([ScriptedInput(umik, noise)], output_channels=2, clock=clock)


def test_a_mic_move_and_a_latched_stop_keep_everything_held_and_completion_ends_it(
    tmp_path, ssh, checkout, data, manifest, monkeypatch, capsys
):
    plan = two_positions(tmp_path)
    clock = FakeClock(0.0)
    devices = []

    def session():
        devices.append(device(clock))
        return PlaybackSession(devices[-1], limits=STARTING_SUSTAINED_LIMITS, clock=clock)

    monkeypatch.setattr(collection, "open_session", session)
    monkeypatch.setattr(collection, "command_guard", lambda: (lambda take: None))
    monkeypatch.setattr(collection, "command_wake", lambda: (lambda take: None))
    monkeypatch.setattr(admission, "SSH", str(ssh.path))
    monkeypatch.chdir(checkout)
    ssh.answer(BOTH_ACQUIRED, 0)
    ssh.answer_resume(BOTH_RESUMED, 0)
    common = ["--data-root", str(data), "--manifest", str(manifest), "--session", SESSION]
    moved = ["--resume", "--mics-moved", "--out-of-room", "--reply", "moved, out"]

    # The mic move: playback stopped, the session keeps everything.
    assert main(["collect", str(plan), "--position", "T0", *common]) == 3
    assert ssh.resumes() == []
    assert holder(checkout) == SESSION
    assert "ended" not in record(data)
    capsys.readouterr()

    # A latched stop at the next take: still held.
    StopLatch(data / STOP_FILE).latch("s0001", "clipped", None)
    assert main(["collect", str(plan), "--position", "T1", *common, *moved]) == 1
    assert "(latched)" in capsys.readouterr().out
    assert ssh.resumes() == []
    assert holder(checkout) == SESSION
    assert command(checkout, "experiment", "tiny", "--device", "cpu").returncode == 1

    # Cleared, the plan completes and the session ends with it.
    StopLatch(data / STOP_FILE).clear(by="agent", reason="UMIK-1 gain checked")
    assert main(["collect", str(plan), "--position", "T1", "--resume", *common]) == 0
    out = capsys.readouterr().out
    assert "The plan is complete" in out
    assert "session day1-am ended (completed)" in out
    assert len(ssh.resumes()) == 1
    assert holder(checkout) is None
    assert record(data)["ended"]["outcome"] == COMPLETED
    assert sum(len(d.played) for d in devices) == 2


def test_a_complete_plan_whose_resume_fails_exits_5_and_names_the_service(
    tmp_path, ssh, checkout, data, manifest, monkeypatch, capsys
):
    plan = two_positions(tmp_path)
    plan.write_text(plan.read_text().replace('"T1"', '"T0"'))
    clock = FakeClock(0.0)
    monkeypatch.setattr(
        collection,
        "open_session",
        lambda: PlaybackSession(device(clock), limits=STARTING_SUSTAINED_LIMITS, clock=clock),
    )
    monkeypatch.setattr(collection, "command_guard", lambda: (lambda take: None))
    monkeypatch.setattr(collection, "command_wake", lambda: (lambda take: None))
    monkeypatch.setattr(admission, "SSH", str(ssh.path))
    monkeypatch.chdir(checkout)
    ssh.answer(BOTH_ACQUIRED, 0)
    ssh.answer_resume(RESUME_FAILED, 1)
    common = ["--data-root", str(data), "--manifest", str(manifest), "--session", SESSION]

    assert main(["collect", str(plan), "--position", "T0", *common]) == 5
    out = capsys.readouterr().out
    assert "The plan is complete" in out
    assert "Sandcastle (sandcastle) is still paused for session day1-am" in out
    assert holder(checkout) is None


# --- Through the real desktop commands -------------------------------------------


@pytest.fixture
def fake_desktop(tmp_path):
    runner = make_checkout(tmp_path / "runner")
    sandcastle = FakeSandcastle(tmp_path / "sandcastle")
    ssh = fake_desktop_ssh(tmp_path / "ssh-to-fake-desktop", runner, sandcastle.root)
    yield DesktopLink(ssh=str(ssh)), runner, sandcastle
    sandcastle.stop()


def test_the_real_desktop_is_resumed_once_the_session_ends(fake_desktop, macbook, data):
    link, runner, sandcastle = fake_desktop
    sandcastle.start()
    assert admit(SESSION, checkout=macbook, data_folder=data, link=link).admitted
    assert pause_holds(runner) and sandcastle.requested

    ended = end_session(
        SESSION, outcome=COMPLETED, checkout=macbook, data_folder=data, link=link
    )

    assert ended.released, ended.summary()
    assert [w.state for w in ended.workers] == ["resumed", "resumed"]
    assert pause_holds(runner) == []
    assert not sandcastle.requested
    wait_until(lambda: sandcastle.activity == "working", "Sandcastle works again")


def test_workers_paused_before_the_session_stay_paused_after_it(fake_desktop, macbook, data):
    link, runner, sandcastle = fake_desktop
    hold_pause(runner, "william")
    sandcastle.request_pause()
    sandcastle.start()
    admitted = admit(SESSION, checkout=macbook, data_folder=data, link=link)
    assert [w.state for w in admitted.workers] == ["already_paused", "already_paused"]

    ended = end_session(
        SESSION, outcome=COMPLETED, checkout=macbook, data_folder=data, link=link
    )

    assert ended.released, ended.summary()
    assert [w.state for w in ended.workers] == ["left_paused", "left_paused"]
    assert [hold.holder for hold in pause_holds(runner)] == ["william"]
    assert sandcastle.requested


def test_a_partial_real_pause_is_resumed_when_the_agent_ends_the_failed_start(
    fake_desktop, macbook, data
):
    link, runner, sandcastle = fake_desktop
    sandcastle.ticket("inf")
    sandcastle.start()
    wait_until(lambda: sandcastle.activity == "working", "a ticket is being worked")
    waiting = admit(SESSION, checkout=macbook, data_folder=data, link=link)
    assert waiting.unconfirmed() == ("sandcastle",)
    assert pause_holds(runner) and sandcastle.requested

    ended = end_session(SESSION, outcome=FAILED, checkout=macbook, data_folder=data, link=link)

    assert ended.released, ended.summary()
    assert pause_holds(runner) == []
    assert not sandcastle.requested
    assert holder(macbook) is None


def test_a_collect_run_of_a_session_whose_lock_is_held_plays_nothing(
    tmp_path, ssh, macbook, data, manifest
):
    ssh.answer(BOTH_ACQUIRED, 0)
    admitted = admit_with(ssh, macbook, data)
    plan = collection.read_plan(two_positions(tmp_path))
    clock = FakeClock(0.0)
    fake = device(clock)

    with collecting(SESSION, data), pytest.raises(collection.CollectionRefused, match="running"):
        collection.collect(
            plan,
            position="T0",
            session=PlaybackSession(fake, limits=STARTING_SUSTAINED_LIMITS, clock=clock),
            guard=lambda take: None,
            wake=lambda take: None,
            admission=admitted,
            manifest=manifest,
            data_folder=data,
        )
    assert fake.log == []
