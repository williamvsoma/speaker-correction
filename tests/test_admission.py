"""The first take waits for a confirmed desktop pause and a reserved quiet MacBook
(ADR 0004, Quiet).

`admission.admit` takes the MacBook's quiet reservation, then asks the desktop
over SSH to pause the job runner and Sandcastle (`desktop pause`). The desktop is
a fake `ssh` here: a script that logs what it was asked and answers with a given
reply and exit status, or one that runs the real `desktop pause` here against a
test runner checkout and a fake Sandcastle. Nothing plays: the device is the in-memory fake.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import make_checkout
from fake_sandcastle import FakeSandcastle, wait_until

from speaker_correction import admission, collection
from speaker_correction.admission import (
    AMBIGUOUS,
    PENDING,
    UNREACHABLE,
    DesktopLink,
    admit,
    read_verification,
)
from speaker_correction.audio_device import FakeAudioDevice, FakeClock, Opened, Played
from speaker_correction.cli import main
from speaker_correction.collection import CollectionRefused, collect, read_plan
from speaker_correction.playback import PlaybackSession
from speaker_correction.precheck import STARTING_SUSTAINED_LIMITS
from speaker_correction.quiet import experiment_running, holder, pause_holds, release
from speaker_correction.takes import take_listed

SESSION = "day1-am"


def worker(state, held, **more):
    return {"state": state, "held": held, **more}


def reply(runner, sandcastle, *, session=SESSION, ok=None):
    workers = {"runner": runner, "sandcastle": sandcastle}
    if ok is None:
        ok = all(w["state"] != "failed" for w in workers.values())
    return json.dumps({"session": session, "command": "pause", "ok": ok, "workers": workers})


BOTH_PAUSED = reply(
    worker("acquired", True, detail="paused for day1-am; quiet confirmed"),
    worker("already_paused", False, detail="paused"),
)
SANDCASTLE_PENDING = reply(
    worker("acquired", True, detail="paused for day1-am; quiet confirmed"),
    worker(
        "failed",
        True,
        unconfirmed=True,
        reason="not confirmed after 600 s: pause pending: ticket #77 still building",
    ),
)


class FakeSsh:
    """A stand-in `ssh`: logs its arguments and answers `stdout`, `stderr` and
    `code`, after `sleep` seconds."""

    def __init__(self, folder: Path):
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)
        self.path = folder / "ssh"
        self.log = folder / "ssh.log"
        self.answer("", 0)

    def answer(self, stdout: str, code: int, stderr: str = "", sleep: float = 0) -> None:
        (self.folder / "stdout").write_text(stdout + ("\n" if stdout else ""))
        (self.folder / "stderr").write_text(stderr)
        self.path.write_text(
            "#!/bin/sh\n"
            f"printf '%s\\n' \"$*\" >> '{self.log}'\n"
            f"sleep {sleep}\n"
            f"cat '{self.folder / 'stderr'}' >&2\n"
            f"cat '{self.folder / 'stdout'}'\n"
            f"exit {code}\n"
        )
        self.path.chmod(0o755)

    def calls(self) -> list[str]:
        return self.log.read_text().splitlines() if self.log.exists() else []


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


def link(ssh: FakeSsh, timeout: float = 30.0) -> DesktopLink:
    return DesktopLink(ssh=str(ssh.path), timeout=timeout)


def admit_with(ssh, macbook, data, answer=None, timeout=30.0):
    return admit(
        SESSION,
        checkout=macbook,
        data_folder=data,
        link=link(ssh, timeout),
        verification=answer,
    )


def record(data) -> dict:
    return json.loads((data / "sessions" / f"{SESSION}.json").read_text())


# --- Both pauses confirmed and the MacBook reserved -------------------------


def test_confirmed_pauses_and_the_reservation_admit_and_each_worker_state_is_recorded(
    ssh, macbook, data
):
    ssh.answer(BOTH_PAUSED, 0)

    admitted = admit_with(ssh, macbook, data)

    assert admitted.admitted and admitted.question is None
    assert holder(macbook) == SESSION
    (call,) = ssh.calls()
    assert "desktop" in call.split()
    assert f"speaker-correction desktop pause --session {SESSION}" in call
    assert "BatchMode=yes" in call
    kept = record(data)
    assert kept["admitted"] is True
    assert kept["quiet"]["reserved"] is True
    workers = kept["desktop"]["workers"]
    assert (workers["runner"]["state"], workers["runner"]["held"]) == ("acquired", True)
    assert (workers["sandcastle"]["state"], workers["sandcastle"]["held"]) == (
        "already_paused",
        False,
    )
    assert kept["desktop"]["exit"] == 0
    assert kept["desktop"]["reply"]["workers"]["runner"]["state"] == "acquired"


# --- What blocks the first take ---------------------------------------------


def test_a_pending_pause_blocks_and_asks_william_naming_the_service(ssh, macbook, data):
    ssh.answer(SANDCASTLE_PENDING, 3)

    waiting = admit_with(ssh, macbook, data)

    assert not waiting.admitted
    assert waiting.unconfirmed() == ("sandcastle",)
    sandcastle = waiting.workers[1]
    assert sandcastle.problem == PENDING and "ticket #77" in sandcastle.reason
    assert waiting.question.startswith("Question for William:")
    assert "Sandcastle (sandcastle) is not confirmed paused" in waiting.question
    assert "job runner" not in waiting.question
    assert "desktop quiet verified: sandcastle" in waiting.question
    # The partial pause is recorded: the runner this session paused, Sandcastle
    # requested and held, so the cleanup resumes both.
    workers = record(data)["desktop"]["workers"]
    assert (workers["runner"]["state"], workers["runner"]["held"]) == ("acquired", True)
    assert workers["sandcastle"]["state"] == "failed"
    assert workers["sandcastle"]["held"] is True
    assert workers["sandcastle"]["problem"] == PENDING
    assert record(data)["admitted"] is False
    assert record(data)["question"] == waiting.question


def test_an_unreachable_host_blocks_and_names_both_services(ssh, macbook, data):
    ssh.answer("", 255, stderr="ssh: connect to host desktop port 22: Connection refused\n")

    waiting = admit_with(ssh, macbook, data)

    assert not waiting.admitted
    assert waiting.unconfirmed() == ("runner", "sandcastle")
    assert all(w.problem == UNREACHABLE for w in waiting.workers)
    assert "Connection refused" in waiting.question
    assert "The job runner (runner)" in waiting.question
    assert "Sandcastle (sandcastle)" in waiting.question
    assert "desktop quiet verified: runner, sandcastle" in waiting.question
    assert record(data)["desktop"]["exit"] == 255
    assert {w["state"] for w in record(data)["desktop"]["workers"].values()} == {"unknown"}
    # The reply gives no held, so the record says the session may hold both,
    # for the cleanup (#153) to resume.
    assert {w["held"] for w in record(data)["desktop"]["workers"].values()} == {True}


@pytest.mark.parametrize(
    ("stdout", "code", "unconfirmed"),
    [
        ("paused, I think", 0, ("runner", "sandcastle")),  # not JSON
        ("", 0, ("runner", "sandcastle")),  # nothing at all
        (  # exit 0 while the reply says Sandcastle failed
            reply(worker("acquired", True), worker("failed", True, reason="x"), ok=True),
            0,
            ("runner", "sandcastle"),
        ),
        (  # a state the desktop never gives
            reply(worker("acquired", True), worker("paused", True)),
            1,
            ("sandcastle",),
        ),
        (  # held missing
            reply(worker("acquired", True), {"state": "acquired"}),
            1,
            ("sandcastle",),
        ),
        (BOTH_PAUSED.replace(SESSION, "other-session"), 0, ("runner", "sandcastle")),
        (  # exit 3 (pending) though nothing failed
            BOTH_PAUSED,
            3,
            ("runner", "sandcastle"),
        ),
        (BOTH_PAUSED, 2, ("runner", "sandcastle")),  # an exit status not in the contract
    ],
)
def test_an_ambiguous_response_blocks_and_names_the_unconfirmed_services(
    ssh, macbook, data, stdout, code, unconfirmed
):
    ssh.answer(stdout, code)

    waiting = admit_with(ssh, macbook, data)

    assert not waiting.admitted
    assert waiting.unconfirmed() == unconfirmed
    for name in unconfirmed:
        assert f"({name}) is not confirmed paused, {AMBIGUOUS}" in waiting.question
    assert record(data)["admitted"] is False


def test_no_reply_in_time_blocks_and_the_request_is_recorded_first(ssh, macbook, data):
    ssh.answer(BOTH_PAUSED, 0, sleep=5)

    waiting = admit_with(ssh, macbook, data, timeout=0.5)

    assert not waiting.admitted
    assert "no reply from the desktop within 0.5 s" in waiting.question
    kept = record(data)
    assert kept["desktop"]["exit"] is None
    assert kept["desktop"]["asked_at"]
    # The desktop's pause carries on after the hangup and may hold both workers.
    assert {w.held for w in waiting.workers} == {True}
    assert {w["held"] for w in kept["desktop"]["workers"].values()} == {True}


def test_the_request_is_recorded_as_held_before_the_desktop_answers(ssh, macbook, data):
    # The fake ssh reads the record while it is being asked.
    seen = ssh.folder / "seen.json"
    ssh.answer(BOTH_PAUSED, 0)
    script = ssh.path.read_text().replace(
        "sleep 0\n", f"cp '{data / 'sessions' / (SESSION + '.json')}' '{seen}'\n"
    )
    ssh.path.write_text(script)

    admit_with(ssh, macbook, data)

    during = json.loads(seen.read_text())
    assert during["admitted"] is False
    assert during["desktop"]["workers"] == {
        "runner": {"state": "requested", "held": True},
        "sandcastle": {"state": "requested", "held": True},
    }


# --- William's explicit verification ----------------------------------------


@pytest.mark.parametrize(
    "answer",
    ["ok", "yes", "Go ahead", "looks quiet to me", "desktop quiet verified", "verified"],
)
def test_a_generic_acknowledgement_leaves_the_session_waiting(ssh, macbook, data, answer):
    ssh.answer(SANDCASTLE_PENDING, 3)

    waiting = admit_with(ssh, macbook, data, answer=answer)

    assert not waiting.admitted
    assert waiting.unconfirmed() == ("sandcastle",)
    assert waiting.verified == ()
    assert record(data)["answer_not_taken"] == answer


def test_william_verifying_the_unconfirmed_service_admits(ssh, macbook, data):
    ssh.answer(SANDCASTLE_PENDING, 3)
    assert not admit_with(ssh, macbook, data).admitted
    assert record(data)["outstanding"] == ["sandcastle"]

    admitted = admit_with(ssh, macbook, data, answer="Desktop quiet verified:  Sandcastle")

    assert admitted.admitted
    assert admitted.verified == ("sandcastle",)
    kept = record(data)
    assert kept["verified"] == {
        "by": "William",
        "services": ["sandcastle"],
        "answer": "Desktop quiet verified:  Sandcastle",
    }
    # What the desktop said is kept as it said it.
    assert kept["desktop"]["workers"]["sandcastle"]["problem"] == PENDING
    # A verification never skips asking the desktop.
    assert len(ssh.calls()) == 2
    # The answer is used: the question it answered is no longer outstanding.
    assert kept["outstanding"] == []


def test_verifying_one_service_leaves_the_other_waiting(ssh, macbook, data):
    ssh.answer("", 255, stderr="ssh: Could not resolve hostname desktop\n")
    assert not admit_with(ssh, macbook, data).admitted

    waiting = admit_with(ssh, macbook, data, answer="desktop quiet verified: runner")

    assert not waiting.admitted
    assert waiting.unconfirmed() == ("sandcastle",)
    # The answer was for the last run's question; this run asks again about
    # every service the desktop left unconfirmed.
    assert "Sandcastle (sandcastle)" in waiting.question
    assert "desktop quiet verified: runner, sandcastle" in waiting.question
    assert record(data)["outstanding"] == ["runner", "sandcastle"]

    both = admit_with(ssh, macbook, data, answer="desktop quiet verified: runner and sandcastle")
    assert both.admitted
    assert len(record(data)["attempts"]) == 2


def test_an_answer_with_no_question_outstanding_is_not_taken(ssh, macbook, data):
    ssh.answer(SANDCASTLE_PENDING, 3)

    unasked = admit_with(ssh, macbook, data, answer="desktop quiet verified: sandcastle")

    assert not unasked.admitted
    assert unasked.verified == ()
    assert record(data)["outstanding"] == ["sandcastle"]


def test_an_answer_passed_again_on_a_later_run_does_not_admit_a_new_failure(
    ssh, macbook, data
):
    answer = "desktop quiet verified: runner, sandcastle"
    ssh.answer(SANDCASTLE_PENDING, 3)
    assert not admit_with(ssh, macbook, data).admitted
    assert admit_with(ssh, macbook, data, answer=answer).admitted

    # The next collect run, at the next mic position, with the same answer,
    # while the desktop is unreachable: William never saw this failure.
    ssh.answer("", 255, stderr="ssh: connect to host desktop port 22: Connection refused\n")
    later = admit_with(ssh, macbook, data, answer=answer)

    assert not later.admitted
    assert later.verified == ()
    assert later.question.startswith("Question for William:")
    assert "Connection refused" in later.question
    kept = record(data)
    assert kept["admitted"] is False
    assert kept["answer_not_taken"] == answer
    assert kept["outstanding"] == ["runner", "sandcastle"]


def test_read_verification_takes_only_named_services():
    assert read_verification("desktop quiet verified: runner, sandcastle", ["runner"]) == (
        "runner",
    )
    assert read_verification("desktop quiet verified: everything", ["runner"]) == ()
    assert read_verification("desktop quiet verified: runner, laptop", ["runner"]) == ()
    assert read_verification(None, ["runner"]) == ()


# --- The MacBook's quiet reservation ----------------------------------------


def test_a_running_experiment_refuses_the_reservation_and_the_desktop_is_not_asked(
    ssh, macbook, data
):
    ssh.answer(BOTH_PAUSED, 0)

    with experiment_running(macbook):
        waiting = admit_with(
            ssh, macbook, data, answer="desktop quiet verified: runner, sandcastle"
        )

    assert not waiting.admitted
    assert not waiting.quiet_reserved
    assert "experiment is running" in waiting.question
    assert "MacBook" in waiting.question
    assert ssh.calls() == []
    assert holder(macbook) is None
    assert record(data)["quiet"]["reserved"] is False

    again = admit_with(ssh, macbook, data)
    assert again.admitted and holder(macbook) == SESSION


def test_another_session_holding_the_reservation_asks_for_its_cleanup(ssh, macbook, data):
    ssh.answer(BOTH_PAUSED.replace(SESSION, "other"), 0)
    assert admit("other", checkout=macbook, data_folder=data, link=link(ssh)).admitted

    waiting = admit_with(ssh, macbook, data)

    assert not waiting.admitted and not waiting.quiet_reserved
    assert "collection session 'other'" in waiting.question
    assert "cleanup" in waiting.question
    assert "speaker-correction experiment release-quiet --session other" in waiting.question
    assert "Ctrl-C" not in waiting.question
    assert "experiment running" not in waiting.question
    assert holder(macbook) == "other"
    assert len(ssh.calls()) == 1


def test_the_reservation_is_held_on_a_partial_failure(ssh, macbook, data):
    ssh.answer(SANDCASTLE_PENDING, 3)
    admit_with(ssh, macbook, data)
    assert holder(macbook) == SESSION


def command(checkout: Path, *arguments: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "speaker_correction.cli", *arguments],
        cwd=checkout,
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_a_manual_experiment_is_refused_while_the_admitted_session_holds_quiet(
    ssh, checkout, data
):
    ssh.answer(BOTH_PAUSED, 0)
    assert admit_with(ssh, checkout, data).admitted

    refused = command(checkout, "experiment", "tiny", "--device", "cpu")
    assert refused.returncode == 1
    assert SESSION in refused.stderr and "quiet reservation" in refused.stderr
    assert not (checkout / "results/tiny").exists()

    # The session's cleanup (#153) releases it; this stands in for it.
    assert release(checkout, SESSION)

    started = command(checkout, "experiment", "tiny", "--device", "cpu")
    assert started.returncode == 0, started.stderr
    assert (checkout / "results/tiny/result.json").exists()


# --- collect plays nothing for a session not admitted ------------------------


def one_take_plan(tmp_path, level=-30):
    path = tmp_path / "one.toml"
    path.write_text(
        'name = "one"\nsetup = "umik-only"\n[[take]]\nid = "s0001"\n'
        f'stimulus = "log-sweep start_hz=20 stop_hz=20000 duration_s=0.25 level_dbfs={level} '
        'fade_s=0.01 speakers=left lead_s=0.05 tail_s=0.05 sample_rate=48000"\n'
        'level = "L-30"\nposition = "T0"\nday = "2026-12-05"\nportion = "training"\n',
        encoding="utf-8",
    )
    return read_plan(path)


@pytest.fixture
def manifest(tmp_path) -> Path:
    path = tmp_path / "rig" / "takes.toml"
    path.parent.mkdir()
    path.write_text("# The take manifest, for a test.\n", encoding="utf-8")
    return path


def device(clock):
    import numpy as np

    from speaker_correction.audio_device import UMIK_1, InputIdentity, ScriptedInput

    umik = InputIdentity(role="umik", device=UMIK_1, channel=0, mic="", clock=UMIK_1)
    noise = np.rint(np.random.default_rng(1).standard_normal(200 * 2400) * 2000).astype(np.int32)
    return FakeAudioDevice([ScriptedInput(umik, noise)], output_channels=2, clock=clock)


def collect_one(plan, admitted, fake, clock, data, manifest):
    return collect(
        plan,
        position="T0",
        session=PlaybackSession(fake, limits=STARTING_SUSTAINED_LIMITS, clock=clock),
        guard=lambda take: None,
        wake=lambda take: None,
        admission=admitted,
        block_frames=2400,
        manifest=manifest,
        data_folder=data,
    )


@pytest.mark.parametrize("answer", [None, "ok"])
def test_a_supervised_one_take_session_not_admitted_plays_nothing(
    tmp_path, ssh, macbook, data, manifest, answer
):
    ssh.answer(SANDCASTLE_PENDING, 3)
    waiting = admit_with(ssh, macbook, data, answer=answer)
    clock = FakeClock(0.0)
    fake = device(clock)

    with pytest.raises(CollectionRefused, match="not admitted") as refused:
        collect_one(one_take_plan(tmp_path), waiting, fake, clock, data, manifest)

    assert "Sandcastle" in str(refused.value)
    assert fake.played == ()
    assert not any(isinstance(entry, (Opened, Played)) for entry in fake.log)
    assert not take_listed("s0001", manifest=manifest)


def test_once_admitted_the_take_plays_and_every_signal_is_still_pre_checked(
    tmp_path, ssh, macbook, data, manifest
):
    ssh.answer(BOTH_PAUSED, 0)
    admitted = admit_with(ssh, macbook, data)
    clock = FakeClock(0.0)

    loud = device(clock)
    report = collect_one(one_take_plan(tmp_path, level=0), admitted, loud, clock, data, manifest)
    assert report.outcome == collection.STOPPED and report.stopped.stage == "refused"
    assert loud.played == ()

    fake = device(clock)
    (tmp_path / "data" / "collections" / "one.json").unlink()
    report = collect_one(one_take_plan(tmp_path), admitted, fake, clock, data, manifest)
    assert report.outcome == collection.COMPLETE
    assert len(fake.played) == 1
    assert take_listed("s0001", manifest=manifest)


def test_a_session_whose_reservation_was_released_plays_nothing(
    tmp_path, ssh, macbook, data, manifest
):
    ssh.answer(BOTH_PAUSED, 0)
    admitted = admit_with(ssh, macbook, data)
    release(macbook, SESSION)
    clock = FakeClock(0.0)
    fake = device(clock)

    with pytest.raises(CollectionRefused, match="no longer holds"):
        collect_one(one_take_plan(tmp_path), admitted, fake, clock, data, manifest)
    assert fake.played == ()


# --- The command --------------------------------------------------------------


def test_the_command_waits_with_a_question_and_plays_nothing(
    tmp_path, ssh, checkout, data, manifest, monkeypatch, capsys
):
    plan = tmp_path / "one.toml"
    one_take_plan(tmp_path)  # writes the plan
    clock = FakeClock(0.0)
    fake = device(clock)
    monkeypatch.setattr(
        collection,
        "open_session",
        lambda: PlaybackSession(fake, limits=STARTING_SUSTAINED_LIMITS, clock=clock),
    )
    monkeypatch.setattr(collection, "command_guard", lambda: (lambda take: None))
    monkeypatch.setattr(collection, "command_wake", lambda: (lambda take: None))
    monkeypatch.setattr(admission, "SSH", str(ssh.path))
    monkeypatch.chdir(checkout)
    common = ["--data-root", str(data), "--manifest", str(manifest)]
    run = ["collect", str(plan), "--position", "T0", "--session", SESSION, *common]

    ssh.answer(SANDCASTLE_PENDING, 3)
    assert main(run) == 4
    out = capsys.readouterr().out
    assert out.startswith("Question for William:") and "Sandcastle" in out
    assert fake.played == ()

    assert main([*run, "--desktop-verified", "ok"]) == 4
    assert fake.played == ()

    assert main([*run, "--desktop-verified", "desktop quiet verified: sandcastle"]) == 0
    assert len(fake.played) == 1
    assert holder(checkout) == SESSION
    assert "recorded s0001" in capsys.readouterr().out


def test_a_run_needs_a_session(tmp_path, data, manifest):
    one_take_plan(tmp_path)
    with pytest.raises(SystemExit):
        main(["collect", str(tmp_path / "one.toml"), "--position", "T0"])


# --- Through the real desktop command ----------------------------------------

# A stand-in ssh that runs, here, the remote command's `desktop pause` against a
# test runner checkout and a fake Sandcastle, as the desktop would.
SSH_TO_FAKE_DESKTOP = """\
#!{python}
import shlex, subprocess, sys
remote = shlex.split(sys.argv[-1])
session = remote[remote.index("--session") + 1]
done = subprocess.run(
    [{python!r}, "-m", "speaker_correction.cli", "desktop", "pause", "--session", session,
     "--runner", {runner!r}, "--sandcastle", {sandcastle!r}, "--wait", "0.5"],
    cwd={sandcastle!r},
)
sys.exit(done.returncode)
"""


@pytest.fixture
def fake_desktop(tmp_path):
    runner = make_checkout(tmp_path / "runner")
    sandcastle = FakeSandcastle(tmp_path / "sandcastle")
    ssh = tmp_path / "ssh-to-fake-desktop"
    ssh.write_text(
        SSH_TO_FAKE_DESKTOP.format(
            python=sys.executable, runner=str(runner), sandcastle=str(sandcastle.root)
        )
    )
    ssh.chmod(0o755)
    yield DesktopLink(ssh=str(ssh)), runner, sandcastle
    sandcastle.stop()


def test_the_real_desktop_command_admits_a_quiet_desktop(fake_desktop, macbook, data):
    link, runner, sandcastle = fake_desktop
    sandcastle.start()

    admitted = admit(SESSION, checkout=macbook, data_folder=data, link=link)

    assert admitted.admitted, admitted.question
    assert [w.state for w in admitted.workers] == ["acquired", "acquired"]
    assert [hold.holder for hold in pause_holds(runner)] == [SESSION]
    assert sandcastle.requested
    workers = record(data)["desktop"]["workers"]
    assert workers["runner"]["held"] and workers["sandcastle"]["held"]


def test_the_real_desktop_command_with_work_still_running_blocks(fake_desktop, macbook, data):
    link, runner, sandcastle = fake_desktop
    sandcastle.ticket("inf")
    sandcastle.start()
    wait_until(lambda: sandcastle.activity == "working", "a ticket is being worked")

    waiting = admit(SESSION, checkout=macbook, data_folder=data, link=link)

    assert not waiting.admitted
    assert waiting.unconfirmed() == ("sandcastle",)
    assert "Sandcastle (sandcastle) is not confirmed paused, pending" in waiting.question
    workers = record(data)["desktop"]["workers"]
    assert workers["runner"]["state"] == "acquired"
    assert (workers["sandcastle"]["state"], workers["sandcastle"]["held"]) == ("failed", True)
