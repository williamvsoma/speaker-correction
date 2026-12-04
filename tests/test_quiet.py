"""A collection session holds the MacBook quiet: while its quiet reservation is
held no experiment starts in the checkout, and it cannot be taken while one is
running (ADR 0004, Quiet). Each launch and reservation here is its own process,
as on the MacBook: the collection program and William's terminal."""

import subprocess
import sys
import time
from pathlib import Path

import pytest

from speaker_correction.cli import main
from speaker_correction.quiet import QuietRefused, release, reserve


@pytest.fixture
def waits(checkout: Path) -> Path:
    """The checkout, for the experiment `waits`, which holds on until the test
    writes `go`."""
    return checkout


def command(checkout: Path, *arguments: str) -> subprocess.Popen:
    """`speaker-correction <arguments>` as a separate process in the checkout."""
    return subprocess.Popen(
        [sys.executable, "-m", "speaker_correction.cli", *arguments],
        cwd=checkout,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def finish(process: subprocess.Popen) -> tuple[int, str]:
    _, err = process.communicate(timeout=60)
    return process.returncode, err


def wait_until(condition, timeout: float = 30.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)


def launch(checkout: Path, name: str = "tiny") -> subprocess.Popen:
    return command(checkout, "experiment", name, "--device", "cpu")


def test_the_reservation_fails_while_an_experiment_is_running(waits):
    running = launch(waits, "waits")
    wait_until(lambda: (waits / "started").exists())

    code, err = finish(command(waits, "experiment", "reserve-quiet", "--session", "s1"))

    assert code == 1
    assert "experiment is running" in err
    with pytest.raises(QuietRefused, match="experiment is running"):
        reserve(waits, "s1")

    (waits / "go").write_text("")
    assert finish(running)[0] == 0
    code, _ = finish(command(waits, "experiment", "reserve-quiet", "--session", "s1"))
    assert code == 0


def test_a_launch_is_refused_while_held_and_starts_after_release(checkout):
    code, _ = finish(command(checkout, "experiment", "reserve-quiet", "--session", "take-03"))
    assert code == 0

    code, err = finish(launch(checkout))
    assert code == 1
    assert "take-03" in err
    assert not (checkout / "results/tiny").exists()
    assert not (checkout / ".runs/tiny").exists()

    code, _ = finish(command(checkout, "experiment", "release-quiet", "--session", "take-03"))
    assert code == 0

    code, _ = finish(launch(checkout))
    assert code == 0
    assert (checkout / "results/tiny/result.json").exists()


def test_the_job_runner_is_refused_too(checkout, monkeypatch, capsys):
    reserve(checkout, "take-03")
    monkeypatch.chdir(checkout)

    assert main(["jobs", "run-one", "tiny", "--device", "cpu"]) == 1
    assert not (checkout / "results/tiny").exists()


def test_the_reservation_survives_the_collection_program_crashing(checkout):
    crash = subprocess.run(
        [
            sys.executable,
            "-c",
            "import os, signal, sys\n"
            "from speaker_correction.quiet import reserve\n"
            "reserve(sys.argv[1], 'crashed-session')\n"
            "os.kill(os.getpid(), signal.SIGKILL)\n",
            str(checkout),
        ],
    )
    assert crash.returncode == -9

    code, err = finish(launch(checkout))
    assert code == 1
    assert "crashed-session" in err

    release(checkout, "crashed-session")
    assert finish(launch(checkout))[0] == 0


def test_release_is_safe_to_repeat(checkout, monkeypatch):
    monkeypatch.chdir(checkout)
    assert main(["experiment", "release-quiet", "--session", "s1"]) == 0
    assert main(["experiment", "reserve-quiet", "--session", "s1"]) == 0
    assert main(["experiment", "release-quiet", "--session", "s1"]) == 0
    assert main(["experiment", "release-quiet", "--session", "s1"]) == 0


def test_the_same_session_may_reserve_again_and_another_is_named(checkout, monkeypatch, capsys):
    monkeypatch.chdir(checkout)
    assert main(["experiment", "reserve-quiet", "--session", "s1"]) == 0
    assert main(["experiment", "reserve-quiet", "--session", "s1"]) == 0

    assert main(["experiment", "reserve-quiet", "--session", "s2"]) == 1
    assert "s1" in capsys.readouterr().err
    assert main(["experiment", "release-quiet", "--session", "s2"]) == 1
    assert "s1" in capsys.readouterr().err

    # Still held by s1.
    assert main(["experiment", "tiny", "--device", "cpu"]) == 1
    assert "s1" in capsys.readouterr().err


def test_the_reservation_holds_from_anywhere_in_the_checkout(checkout, monkeypatch):
    monkeypatch.chdir(checkout / "experiments")
    assert main(["experiment", "reserve-quiet", "--session", "s1"]) == 0

    monkeypatch.chdir(checkout)
    assert main(["experiment", "tiny", "--device", "cpu"]) == 1


def test_the_quiet_commands_need_a_session(checkout, monkeypatch):
    monkeypatch.chdir(checkout)
    with pytest.raises(SystemExit):
        main(["experiment", "reserve-quiet"])
    with pytest.raises(SystemExit):
        main(["experiment", "tiny"])


@pytest.mark.parametrize("first", ["launch", "reservation"])
@pytest.mark.parametrize("delay", [0.0, 0.01, 0.03, 0.1])
def test_a_launch_racing_the_reservation_never_runs_while_it_is_held(waits, first, delay):
    """Whichever comes first wins: the launch starts and the reservation fails, or
    the reservation is taken and the launch is refused. Never both."""
    if first == "launch":
        running = launch(waits, "waits")
        time.sleep(delay)
        reserving = command(waits, "experiment", "reserve-quiet", "--session", "racer")
    else:
        reserving = command(waits, "experiment", "reserve-quiet", "--session", "racer")
        time.sleep(delay)
        running = launch(waits, "waits")
    reserved = finish(reserving)[0] == 0

    wait_until(lambda: running.poll() is not None or (waits / "started").exists())
    started = (waits / "started").exists()

    assert reserved != started
    (waits / "go").write_text("")
    code, err = finish(running)
    if reserved:
        assert code == 1
        assert "racer" in err
    else:
        assert code == 0
