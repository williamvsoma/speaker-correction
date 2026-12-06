"""A collection session pauses the desktop's job runner (ADR 0004, Quiet): no
experiment starts while any hold remains, a running job is stopped and stays
pending, and the pause succeeds only once nothing can still train. Each hold is
released only by its own holder. Nothing here trains, plays or records: the
jobs are a few lines of plain Python."""

import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
from serving import declare, log_of

from speaker_correction.cli import main
from speaker_correction.jobs import JobDeferred, run_one
from speaker_correction.pause import QUIET_UNCONFIRMED, QuietUnconfirmed, pause, resume
from speaker_correction.queue import declared_jobs
from speaker_correction.quiet import (
    QuietRefused,
    RunnerPaused,
    experiment_runs,
    pause_holds,
    reserve,
)
from speaker_correction.runner import owning

# Holds the running lock, as an experiment and its script do, and trains until
# stopped; with "stubborn" it ignores SIGTERM, as a script stuck in a GPU call might.
FAKE_CHILD = """\
import fcntl, pathlib, signal, sys, time
root = pathlib.Path(sys.argv[1])
if sys.argv[2] == "stubborn":
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
lock = open(root / ".runs" / "running.lock", "a")
fcntl.flock(lock, fcntl.LOCK_SH)
(root / "child-ready").write_text("")
deadline = time.monotonic() + 60
while time.monotonic() < deadline:
    time.sleep(0.01)
"""


def cli(checkout: Path, *arguments: str) -> subprocess.CompletedProcess:
    """`speaker-correction <arguments>` as its own process, as the collection
    program runs it over SSH."""
    return subprocess.run(
        [sys.executable, "-m", "speaker_correction.cli", *arguments],
        cwd=checkout,
        capture_output=True,
        text=True,
        timeout=120,
    )


def wait_until(condition, what: str, timeout: float = 60.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, what
        time.sleep(0.02)


def fake_child(checkout: Path, kind: str = "plain") -> subprocess.Popen:
    (checkout / ".runs").mkdir(exist_ok=True)
    child = subprocess.Popen(
        [sys.executable, "-c", FAKE_CHILD, str(checkout), kind], start_new_session=True
    )
    wait_until(lambda: (checkout / "child-ready").exists(), "the fake child holds the lock")
    return child


def state(root: Path, name: str) -> str:
    return {job.name: job.state for job in declared_jobs(root)}[name]


def test_a_pause_stops_a_fake_active_child_and_confirms_quiet(checkout):
    child = fake_child(checkout)
    with owning(checkout, "serve", "cpu") as owner:
        owner.running("fake", child.pid)

        paused = pause(checkout, "trial", timeout=30)

    assert child.wait(timeout=10) == -signal.SIGTERM
    assert paused.acquired and paused.already == ()
    assert paused.stopped == "fake"
    assert not experiment_runs(checkout)
    assert "paused for trial" in paused.report()
    assert "stopped fake, which stays pending" in paused.report()


def test_a_child_that_ignores_the_stop_is_killed_after_the_grace(checkout):
    child = fake_child(checkout, "stubborn")
    with owning(checkout, "serve", "cpu") as owner:
        owner.running("fake", child.pid)

        paused = pause(checkout, "trial", timeout=30, grace=0.5)

    assert child.wait(timeout=10) == -signal.SIGKILL
    assert paused.stopped == "fake"
    assert not experiment_runs(checkout)


def test_an_unconfirmed_pause_is_a_failure_of_its_own_and_keeps_the_hold(checkout):
    # An experiment the runner did not start (by hand): the pause cannot stop it.
    child = fake_child(checkout)
    try:
        with pytest.raises(QuietUnconfirmed, match="did not start"):
            pause(checkout, "trial", timeout=0.3)

        done = cli(checkout, "jobs", "pause", "--holder", "trial", "--timeout", "0.3")
        assert done.returncode == QUIET_UNCONFIRMED == 3
        assert "quiet not confirmed" in done.stderr
        assert "jobs resume --holder trial" in done.stderr
        assert child.poll() is None
        # The hold stays: nothing new starts meanwhile.
        assert [hold.holder for hold in pause_holds(checkout)] == ["trial"]
    finally:
        child.kill()
        child.wait()

    done = cli(checkout, "jobs", "pause", "--holder", "trial")
    assert done.returncode == 0, done.stderr
    assert "quiet confirmed" in done.stdout


def test_an_unconfirmed_pause_names_what_still_runs_not_the_job_it_stopped(checkout):
    by_hand = fake_child(checkout)
    (checkout / "child-ready").unlink()
    served = fake_child(checkout)
    try:
        with owning(checkout, "serve", "cpu") as owner:
            owner.running("fake", served.pid)
            # The runner's job is stopped; the runner then forgets its group,
            # as it does once its experiment has ended.
            with pytest.raises(QuietUnconfirmed) as raised:
                pause(
                    checkout,
                    "trial",
                    timeout=1.0,
                    sleep=lambda s: (
                        owner.running(None) if served.poll() is not None else None,
                        time.sleep(s),
                    ),
                )
        assert served.wait(timeout=10) == -signal.SIGTERM
        message = str(raised.value)
        assert "did not start (by hand, say)" in message
        assert "it stopped the runner's fake, which stays pending" in message
        assert "still runs after" not in message
        assert by_hand.poll() is None
    finally:
        by_hand.kill()
        by_hand.wait()


def test_other_failures_exit_1(checkout):
    done = cli(checkout, "jobs", "pause", "--holder", "  ")
    assert done.returncode == 1
    assert "non-empty id" in done.stderr
    with pytest.raises(QuietRefused):
        resume(checkout, "")


def test_nothing_starts_while_paused(checkout, git, monkeypatch, capsys):
    done = cli(checkout, "jobs", "pause", "--holder", "take-03")
    assert done.returncode == 0, done.stderr
    assert "paused for take-03; quiet confirmed" in done.stdout
    before = git(checkout, "rev-parse", "HEAD")

    with pytest.raises(JobDeferred, match="paused by take-03"):
        run_one("tiny", "cpu", root=checkout)
    monkeypatch.chdir(checkout)
    assert main(["jobs", "run-one", "tiny", "--device", "cpu"]) == 1
    assert "paused by take-03" in capsys.readouterr().err
    # The experiment command itself refuses too, which is what settles a race.
    assert main(["experiment", "tiny", "--device", "cpu"]) == 1
    assert "paused (held by take-03)" in capsys.readouterr().err

    assert git(checkout, "rev-parse", "HEAD") == before
    assert not (checkout / "results" / "tiny").exists()
    assert not (checkout / ".runs" / "failed").exists()

    assert main(["jobs", "list"]) == 0
    assert "paused by take-03 since" in capsys.readouterr().out

    done = cli(checkout, "jobs", "resume", "--holder", "take-03")
    assert done.returncode == 0
    assert "pause released by take-03; the queue resumes" in done.stdout
    run_one("tiny", "cpu", root=checkout)
    assert (checkout / "results" / "tiny" / "result.json").exists()


def test_a_pause_stops_the_served_job_which_runs_again_after_resume(host, serving):
    declare(host, "first")
    (host / ".runs" / "hold").write_text("")  # `first` trains until this goes.
    runner = serving(host)
    runner.until(lambda: log_of(host) == ["start first"], "the job starts")

    done = cli(host, "jobs", "pause", "--holder", "trial")

    assert done.returncode == 0, done.stderr
    assert "paused for trial; stopped first, which stays pending; quiet confirmed" in (
        done.stdout
    )
    assert not experiment_runs(host)
    runner.until(lambda: any("first stays pending" in m for m in runner.messages), "deferred")
    runner.until(lambda: any("paused by trial; waiting" in m for m in runner.messages), "waits")
    assert state(host, "first") == "pending"
    assert not (host / ".runs" / "failed" / "first.json").exists()
    assert not (host / "results" / "first").exists()
    assert not any(m.startswith("failed first") for m in runner.messages)

    (host / ".runs" / "hold").unlink()
    time.sleep(0.3)
    assert log_of(host) == ["start first"]  # Still quiet.

    assert cli(host, "jobs", "resume", "--holder", "trial").returncode == 0
    runner.until(lambda: state(host, "first") == "complete", "the job runs again")
    runner.close()
    assert log_of(host) == ["start first", "start first", "end first"]


@pytest.mark.parametrize("delay", [0.0, 0.05, 0.2, 0.5, 1.0])
def test_a_pause_racing_a_launch_leaves_nothing_training(host, git, delay):
    """Whichever comes first, once the pause reports success nothing runs, nothing
    is committed or recorded as failed, and the job stays pending."""
    declare(host, "first")
    (host / ".runs" / "hold").write_text("")
    before = git(host, "rev-parse", "HEAD")
    launch = subprocess.Popen(
        [sys.executable, "-m", "speaker_correction.cli", "jobs", "run-one", "first"]
        + ["--device", "cpu"],
        cwd=host,
        stderr=subprocess.PIPE,
        text=True,
    )
    time.sleep(delay)

    done = cli(host, "jobs", "pause", "--holder", "racer")

    assert done.returncode == 0, done.stderr
    assert not experiment_runs(host)
    started = log_of(host)
    (host / ".runs" / "hold").unlink()
    assert launch.wait(timeout=60) == 1
    assert "first stays pending" in launch.stderr.read()
    assert log_of(host) == started  # Nothing trained after the pause.
    assert "end first" not in started
    assert git(host, "rev-parse", "HEAD") == before
    assert state(host, "first") == "pending"
    assert not (host / ".runs" / "failed" / "first.json").exists()


def test_two_holders_each_release_only_their_own_hold(host, serving):
    declare(host, "first")
    first = pause(host, "session-a")
    second = pause(host, "session-b")
    assert first.acquired
    assert not second.acquired
    assert second.already == ("paused by session-a",)
    assert "already paused (paused by session-a); session-b holds it too" in second.report()

    runner = serving(host)
    runner.until(
        lambda: "paused by session-a; paused by session-b; waiting" in runner.messages,
        "the runner waits for both",
    )

    left = resume(host, "session-a")
    assert left.released and left.remaining == ("paused by session-b",)
    assert "the runner stays paused (paused by session-b)" in left.report()
    runner.until(
        lambda: "paused by session-b; waiting" in runner.messages,
        "the runner still waits for session-b",
    )
    assert log_of(host) == []

    # A repeated resume of a released hold changes nothing.
    again = resume(host, "session-a")
    assert not again.released and again.remaining == ("paused by session-b",)
    assert log_of(host) == []

    assert resume(host, "session-b").report() == "pause released by session-b; the queue resumes"
    runner.until(lambda: state(host, "first") == "complete", "the job runs once both resume")
    runner.close()


def test_resume_is_safe_to_repeat(checkout, monkeypatch, capsys):
    monkeypatch.chdir(checkout)
    assert main(["jobs", "resume", "--holder", "trial"]) == 0
    assert "trial held no pause; the queue resumes" in capsys.readouterr().out
    assert main(["jobs", "pause", "--holder", "trial"]) == 0
    assert main(["jobs", "pause", "--holder", "trial"]) == 0
    assert "already paused (paused by trial)" in capsys.readouterr().out
    assert [hold.holder for hold in pause_holds(checkout)] == ["trial"]
    assert main(["jobs", "resume", "--holder", "trial"]) == 0
    assert main(["jobs", "resume", "--holder", "trial"]) == 0
    assert "trial held no pause" in capsys.readouterr().out
    assert pause_holds(checkout) == []


def test_an_already_paused_runner_stays_paused_after_this_holder_resumes(host, serving):
    declare(host, "first")
    reserve(host, "session-1")  # The quiet reservation already keeps it quiet.

    paused = pause(host, "trial")
    assert not paused.acquired
    assert paused.already == ("quiet reserved by session-1",)

    resumed = resume(host, "trial")
    assert resumed.remaining == ("quiet reserved by session-1",)
    runner = serving(host)
    runner.until(
        lambda: any("quiet reserved by session-1; waiting" in m for m in runner.messages),
        "the runner stays quiet",
    )
    assert log_of(host) == []
    runner.close()


def test_a_restarted_runner_observes_every_hold_and_none_expires(host, serving):
    declare(host, "first")
    pause(host, "session-a")
    pause(host, "session-b")
    runner = serving(host)
    runner.until(lambda: any("waiting" in m for m in runner.messages), "waits")
    runner.close()

    # The runner restarts (after a crash, say) and the collection program crashed
    # too: the holds are a plain file, so both are still there.
    runner = serving(host)
    runner.until(
        lambda: any("paused by session-a; paused by session-b" in m for m in runner.messages),
        "the restarted runner observes both holds",
    )
    time.sleep(0.5)
    assert log_of(host) == []
    with pytest.raises(RunnerPaused, match="session-a, session-b"):
        from speaker_correction.quiet import experiment_running

        with experiment_running(host):
            pass
    resume(host, "session-a")
    resume(host, "session-b")
    runner.until(lambda: state(host, "first") == "complete", "the job runs")
    runner.close()
