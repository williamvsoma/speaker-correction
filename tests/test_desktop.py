"""One command pauses both desktop workers for a collection session, and one
resumes what the session paused (ADR 0004, Quiet). The job runner is the real
runner pause on a test checkout with a fake job process; Sandcastle is a fake
run behind a control script with the real one's exit contract. The command runs
as its own process, as over SSH. Nothing here trains, plays or records."""

import json
import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest
from fake_sandcastle import FakeSandcastle, wait_until

from speaker_correction.desktop import RECORDS
from speaker_correction.quiet import experiment_runs, hold_pause, pause_holds, release_pause
from speaker_correction.runner import owning

# Holds the running lock, as an experiment and its script do, until stopped.
FAKE_JOB = """\
import fcntl, pathlib, signal, sys, time
root = pathlib.Path(sys.argv[1])
if sys.argv[2:] == ["stubborn"]:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
lock = open(root / ".runs" / "running.lock", "a")
fcntl.flock(lock, fcntl.LOCK_SH)
(root / "job-ready").write_text("")
time.sleep(60)
"""


@pytest.fixture
def sandcastle(tmp_path: Path):
    fake = FakeSandcastle(tmp_path / "sandcastle")
    yield fake
    fake.stop()


def run_job(checkout: Path, *how: str):
    """A job the runner is running: a fake experiment holding the running lock."""
    (checkout / ".runs").mkdir(exist_ok=True)
    job = subprocess.Popen(
        [sys.executable, "-c", FAKE_JOB, str(checkout), *how], start_new_session=True
    )
    wait_until(lambda: (checkout / "job-ready").exists(), "the fake job holds the lock")
    with owning(checkout, "serve", "cpu") as owner:
        owner.running("fit-slow", job.pid)
        yield job
    if job.poll() is None:
        job.kill()
    job.wait()


@pytest.fixture
def running_job(checkout: Path):
    yield from run_job(checkout)


@pytest.fixture
def stubborn_job(checkout: Path):
    """A running job that ignores SIGTERM: the pause waits out its grace period."""
    yield from run_job(checkout, "stubborn")


def options(checkout: Path, sandcastle: FakeSandcastle) -> list[str]:
    return ["--runner", str(checkout), "--sandcastle", str(sandcastle.root)]


def desktop(
    command: str,
    session: str,
    checkout: Path,
    sandcastle: FakeSandcastle,
    *more: str,
    stdin: str | None = None,
):
    """`speaker-correction desktop <command>` in the Sandcastle checkout, as the
    collection program runs it over SSH. Returns the exit status and the reply."""
    done = subprocess.run(
        [sys.executable, "-m", "speaker_correction.cli", "desktop", command,
         "--session", session, *options(checkout, sandcastle), *more],
        cwd=sandcastle.root,
        input=stdin,
        capture_output=True,
        text=True,
        timeout=120,
    )
    reply = json.loads(done.stdout) if done.stdout.strip() else None
    return done.returncode, reply, done


def states(reply) -> dict:
    return {name: worker["state"] for name, worker in reply["workers"].items()}


def holders(checkout: Path) -> list[str]:
    return [hold.holder for hold in pause_holds(checkout)]


def test_a_pause_stops_active_work_on_both_and_succeeds_only_once_both_are_quiet(
    checkout, running_job, sandcastle
):
    # The ticket lasts until the pause is requested: however long the command
    # takes to start, the request lands mid-ticket and only that ticket ends.
    sandcastle.ticket("pause")
    sandcastle.start()
    wait_until(lambda: sandcastle.activity == "working", "a ticket is being worked")

    code, reply, done = desktop("pause", "s1", checkout, sandcastle)

    assert code == 0, done.stderr
    assert reply["ok"] and reply["session"] == "s1"
    assert states(reply) == {"runner": "acquired", "sandcastle": "acquired"}
    assert reply["workers"]["runner"]["held"] and reply["workers"]["sandcastle"]["held"]
    assert "stopped fit-slow" in reply["workers"]["runner"]["detail"]
    # No background work from either still runs.
    assert running_job.poll() is not None
    assert not experiment_runs(checkout)
    assert sandcastle.activity == "held"
    assert sandcastle.tickets_done == 1  # the ticket it had started was finished first
    assert holders(checkout) == ["s1"]
    assert "runner: acquired" in done.stderr and "sandcastle: acquired" in done.stderr


def test_an_already_paused_desktop_is_reported_and_left_paused_by_the_resume(
    checkout, sandcastle
):
    hold_pause(checkout, "william")
    sandcastle.request_pause()
    sandcastle.start()

    code, reply, done = desktop("pause", "s1", checkout, sandcastle)

    assert code == 0, done.stderr
    assert states(reply) == {"runner": "already_paused", "sandcastle": "already_paused"}
    # The runner's pause is held by holders: the session holds it too, so it
    # stays paused if William resumes first. Sandcastle's request is not its own.
    assert reply["workers"]["runner"]["held"] is True
    assert reply["workers"]["sandcastle"]["held"] is False
    assert "paused by william" in reply["workers"]["runner"]["detail"]
    assert holders(checkout) == ["william", "s1"]

    code, reply, done = desktop("resume", "s1", checkout, sandcastle)

    assert code == 0, done.stderr
    assert states(reply) == {"runner": "left_paused", "sandcastle": "left_paused"}
    assert holders(checkout) == ["william"]
    assert sandcastle.requested
    assert sandcastle.activity == "held"


def test_a_worker_failing_to_acknowledge_leaves_the_other_paused(checkout, running_job, sandcastle):
    sandcastle.ticket("inf")
    sandcastle.start()

    code, reply, done = desktop("pause", "s1", checkout, sandcastle, "--wait", "0.5")

    assert code == 3, done.stderr
    assert not reply["ok"]
    assert states(reply) == {"runner": "acquired", "sandcastle": "failed"}
    sandcastle_state = reply["workers"]["sandcastle"]
    assert "not confirmed after 0.5 s" in sandcastle_state["reason"]
    assert "pause pending" in sandcastle_state["reason"]
    assert sandcastle_state["held"] is True  # this session's request stands
    # The runner, acquired before Sandcastle failed, stays paused.
    assert holders(checkout) == ["s1"]
    assert running_job.poll() is not None
    assert sandcastle.requested


def test_a_failed_sandcastle_is_exit_1_with_its_reason(checkout, sandcastle):
    sandcastle.start()
    (sandcastle.state / "broken").write_text("")

    code, reply, done = desktop("pause", "s1", checkout, sandcastle)

    assert code == 1
    assert states(reply) == {"runner": "acquired", "sandcastle": "failed"}
    assert "pause.json cannot be read" in reply["workers"]["sandcastle"]["reason"]
    assert reply["workers"]["sandcastle"]["held"] is False
    assert holders(checkout) == ["s1"]


def test_a_resume_after_a_partial_pause_releases_what_the_session_holds(
    checkout, running_job, sandcastle
):
    sandcastle.ticket("inf")
    sandcastle.start()
    code, pause_reply, _ = desktop("pause", "s1", checkout, sandcastle, "--wait", "0.3")
    assert code == 3

    code, reply, done = desktop("resume", "s1", checkout, sandcastle)

    assert code == 0, done.stderr
    assert reply["ok"] and reply["command"] == "resume"
    assert states(reply) == {"runner": "resumed", "sandcastle": "resumed"}
    assert holders(checkout) == []
    assert not sandcastle.requested


def test_a_worker_that_fails_to_resume_is_named_and_a_repeat_resumes_it(checkout, sandcastle):
    sandcastle.start()
    assert desktop("pause", "s1", checkout, sandcastle)[0] == 0
    (sandcastle.state / "resume-broken").write_text("")

    code, reply, done = desktop("resume", "s1", checkout, sandcastle)

    assert code == 1
    assert states(reply) == {"runner": "resumed", "sandcastle": "failed"}
    assert "Sandcastle did not resume" in reply["workers"]["sandcastle"]["reason"]
    assert "sandcastle: failed" in done.stderr
    assert sandcastle.requested

    (sandcastle.state / "resume-broken").unlink()
    code, reply, _ = desktop("resume", "s1", checkout, sandcastle)

    assert code == 0
    assert states(reply) == {"runner": "not_held", "sandcastle": "resumed"}
    assert not sandcastle.requested


def test_a_repeated_resume_releases_nothing_more(checkout, sandcastle):
    sandcastle.start()
    assert desktop("pause", "s1", checkout, sandcastle)[0] == 0
    assert desktop("resume", "s1", checkout, sandcastle)[0] == 0
    # Paused since by someone else: the repeat must not undo their pauses.
    hold_pause(checkout, "william")
    sandcastle.request_pause()

    code, reply, done = desktop("resume", "s1", checkout, sandcastle)

    assert code == 0, done.stderr
    assert states(reply) == {"runner": "not_held", "sandcastle": "not_held"}
    assert holders(checkout) == ["william"]
    assert sandcastle.requested


def test_a_repeated_pause_by_the_same_session_stays_acquired(checkout, sandcastle):
    sandcastle.start()
    assert desktop("pause", "s1", checkout, sandcastle)[0] == 0

    code, reply, _ = desktop("pause", "s1", checkout, sandcastle)

    assert code == 0
    assert states(reply) == {"runner": "acquired", "sandcastle": "acquired"}
    assert desktop("resume", "s1", checkout, sandcastle)[1]["workers"]["sandcastle"] == {
        "state": "resumed",
        "detail": "resumed: the pause is cleared.",
    }
    assert holders(checkout) == [] and not sandcastle.requested


def test_a_dropped_ssh_connection_leaves_the_pause_held(checkout, running_job, sandcastle):
    sandcastle.ticket(1.5)
    sandcastle.start()
    wait_until(lambda: sandcastle.activity == "working", "a ticket is being worked")
    record = sandcastle.root / RECORDS / "s1.json"

    process = subprocess.Popen(
        [sys.executable, "-m", "speaker_correction.cli", "desktop", "pause",
         "--session", "s1", *options(checkout, sandcastle)],
        cwd=sandcastle.root,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )

    def asked_sandcastle() -> bool:
        if not record.exists():
            return False
        workers = json.loads(record.read_text())["workers"]
        return workers.get("sandcastle", {}).get("state") == "requested"

    wait_until(asked_sandcastle, "the pause has reached Sandcastle")
    # The connection drops: nobody reads any more, and sshd hangs up on the
    # command's process group.
    process.stdout.close()
    process.stderr.close()
    os.killpg(process.pid, signal.SIGHUP)
    process.wait(timeout=60)

    workers = json.loads(record.read_text())["workers"]
    assert {name: worker["state"] for name, worker in workers.items()} == {
        "runner": "acquired",
        "sandcastle": "acquired",
    }
    assert holders(checkout) == ["s1"]
    assert running_job.poll() is not None
    assert sandcastle.requested and sandcastle.activity == "held"

    # The collection program never saw the reply; the resume finds the record.
    code, reply, done = desktop("resume", "s1", checkout, sandcastle)

    assert code == 0, done.stderr
    assert states(reply) == {"runner": "resumed", "sandcastle": "resumed"}
    assert holders(checkout) == [] and not sandcastle.requested


def test_the_pause_reply_given_back_counts_where_the_desktop_has_no_record(checkout, sandcastle):
    sandcastle.start()
    code, pause_reply, done = desktop("pause", "s1", checkout, sandcastle)
    assert code == 0
    (sandcastle.root / RECORDS / "s1.json").unlink()

    code, reply, done = desktop(
        "resume", "s1", checkout, sandcastle, "--state", "-", stdin=json.dumps(pause_reply)
    )

    assert code == 0, done.stderr
    assert states(reply) == {"runner": "resumed", "sandcastle": "resumed"}
    # The resume is recorded: giving the same state again releases nothing more.
    sandcastle.request_pause()
    code, reply, _ = desktop(
        "resume", "s1", checkout, sandcastle, "--state", "-", stdin=json.dumps(pause_reply)
    )
    assert states(reply) == {"runner": "not_held", "sandcastle": "not_held"}
    assert sandcastle.requested


def test_another_sessions_state_or_a_bad_id_is_refused(checkout, sandcastle):
    sandcastle.start()
    code, pause_reply, _ = desktop("pause", "s1", checkout, sandcastle)
    (sandcastle.root / RECORDS / "s1.json").unlink()

    code, reply, done = desktop(
        "resume", "s2", checkout, sandcastle, "--state", "-", stdin=json.dumps(pause_reply)
    )
    assert code == 1 and reply is None
    assert "session 's1'" in done.stderr

    code, reply, done = desktop("pause", "../x", checkout, sandcastle)
    assert code == 1 and reply is None
    assert "session id" in done.stderr
    assert holders(checkout) == ["s1"]


def test_a_missing_runner_checkout_fails_the_runner_only(tmp_path, sandcastle):
    sandcastle.start()
    missing = tmp_path / "nowhere"

    code, reply, done = desktop("pause", "s1", missing, sandcastle)

    assert code == 1
    assert states(reply) == {"runner": "failed", "sandcastle": "acquired"}
    assert "no job runner checkout" in reply["workers"]["runner"]["reason"]
    assert not missing.exists()


def test_a_resume_during_a_pause_still_waiting_on_sandcastle_ends_the_session(
    checkout, running_job, sandcastle
):
    sandcastle.ticket(3.0)
    sandcastle.start()
    wait_until(lambda: sandcastle.activity == "working", "a ticket is being worked")
    path = sandcastle.root / RECORDS / "s1.json"

    process = subprocess.Popen(
        [sys.executable, "-m", "speaker_correction.cli", "desktop", "pause",
         "--session", "s1", *options(checkout, sandcastle), "--wait", "10"],
        cwd=sandcastle.root,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    def asked_sandcastle() -> bool:
        if not path.exists():
            return False
        workers = json.loads(path.read_text())["workers"]
        return workers.get("sandcastle", {}).get("state") == "requested"

    wait_until(asked_sandcastle, "the pause has reached Sandcastle")
    # The MacBook gives up on the pause and ends the session.
    code, reply, done = desktop("resume", "s1", checkout, sandcastle)
    out, err = process.communicate(timeout=60)

    assert code == 0, done.stderr
    assert states(reply) == {"runner": "resumed", "sandcastle": "resumed"}
    pause_reply = json.loads(out)
    assert process.returncode == 1, err
    assert pause_reply["workers"]["sandcastle"]["state"] == "failed"
    assert "resume" in pause_reply["workers"]["sandcastle"]["reason"]
    # Nothing stays paused, and the record says so.
    assert holders(checkout) == []
    assert not sandcastle.requested
    record = json.loads(path.read_text())
    assert record["released"] is True
    assert not any(worker["held"] for worker in record["workers"].values())

    code, reply, done = desktop("resume", "s1", checkout, sandcastle)

    assert code == 0, done.stderr
    assert states(reply) == {"runner": "not_held", "sandcastle": "not_held"}


def test_a_pause_after_the_sessions_resume_pauses_nothing(checkout, sandcastle):
    sandcastle.start()
    assert desktop("pause", "s1", checkout, sandcastle)[0] == 0
    assert desktop("resume", "s1", checkout, sandcastle)[0] == 0

    code, reply, done = desktop("pause", "s1", checkout, sandcastle)

    assert code == 1
    assert states(reply) == {"runner": "failed", "sandcastle": "failed"}
    assert "already resumed" in reply["workers"]["runner"]["reason"]
    assert holders(checkout) == [] and not sandcastle.requested


def test_a_runner_hold_already_gone_is_not_held_on_resume(checkout, sandcastle):
    sandcastle.start()
    assert desktop("pause", "s1", checkout, sandcastle)[0] == 0
    # The record says the session holds the runner, but its hold is gone.
    release_pause(checkout, "s1")

    code, reply, done = desktop("resume", "s1", checkout, sandcastle)

    assert code == 0, done.stderr
    assert states(reply) == {"runner": "not_held", "sandcastle": "resumed"}
    assert "s1 held no pause" in reply["workers"]["runner"]["detail"]


def test_a_resume_while_the_runner_is_being_stopped_keeps_sandcastle_unasked(
    checkout, stubborn_job, sandcastle
):
    sandcastle.start()
    process = subprocess.Popen(
        [sys.executable, "-m", "speaker_correction.cli", "desktop", "pause",
         "--session", "s1", *options(checkout, sandcastle)],
        cwd=sandcastle.root,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    # The pause has taken its hold and waits for the job, which ignores SIGTERM.
    wait_until(lambda: holders(checkout) == ["s1"], "the pause holds the runner")

    code, reply, done = desktop("resume", "s1", checkout, sandcastle)
    out, err = process.communicate(timeout=20)

    assert code == 0, done.stderr
    assert states(reply) == {"runner": "resumed", "sandcastle": "not_held"}
    pause_reply = json.loads(out)
    assert states(pause_reply) == {"runner": "failed", "sandcastle": "failed"}
    # The pause asked Sandcastle nothing after the resume: nothing stays paused.
    assert holders(checkout) == []
    assert not sandcastle.requested
    assert sandcastle.activity == "working"


def test_a_resume_signals_no_process_left_named_by_a_pause_gone(checkout, sandcastle):
    sandcastle.start()
    assert desktop("pause", "s1", checkout, sandcastle)[0] == 0
    # A pause killed outright leaves its process id in the record; since, an
    # unrelated process has it, which SIGUSR1 would end.
    other = subprocess.Popen(["sleep", "60"])
    path = sandcastle.root / RECORDS / "s1.json"
    record = json.loads(path.read_text())
    record["pausing"] = other.pid
    path.write_text(json.dumps(record))
    (sandcastle.state / "resume-seconds").write_text("1.5")
    try:
        first = subprocess.Popen(
            [sys.executable, "-m", "speaker_correction.cli", "desktop", "resume",
             "--session", "s1", *options(checkout, sandcastle)],
            cwd=sandcastle.root,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        # The first resume holds the session's lock while Sandcastle resumes;
        # the collection program, its connection dropped, runs the resume again.
        wait_until(lambda: (sandcastle.state / "resuming").exists(), "the resume holds the lock")
        code, reply, done = desktop("resume", "s1", checkout, sandcastle)
        _, first_err = first.communicate(timeout=60)

        assert first.returncode == 0, first_err
        assert code == 0, done.stderr
        assert other.poll() is None, "the second resume signalled a process not the pause"
        assert "pausing" not in json.loads(path.read_text())
    finally:
        other.kill()
        other.wait()
