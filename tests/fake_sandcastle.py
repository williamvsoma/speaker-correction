"""A fake Sandcastle for the desktop pause tests: a checkout whose
`.sandcastle/collection-control.sh` keeps the real one's exit contract
(docs/agents/sandcastle.md, Pausing for a collection session), and a run process
that works tickets and holds before the next one while a pause is requested.

Files in `.sandcastle/`:
- pause.json: the pause request, from `pause` until `resume`;
- activity: what the run says it does, "working" or "held"; run.pid its process;
- ticket-seconds: how long a ticket takes ("inf": it never ends; "pause+<s>":
  it ends <s> seconds after a pause is requested, so the pause waits on it);
- tickets-done: how many tickets the run has finished;
- broken / resume-broken: `pause` and `status` / `resume` fail with exit 1;
- resume-seconds: how long `resume` takes, having written `resuming` first.
The run checks the request and says what it does under state.lock, and the
control script requests the pause under it, so a request is never missed."""

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

CONTROL = """\
import fcntl, os, pathlib, sys, time
state = pathlib.Path(__file__).resolve().parent
args = sys.argv[1:]

def alive():
    try:
        pid = int((state / "run.pid").read_text())
        os.kill(pid, 0)
        return True
    except (OSError, ValueError):
        return False

def status():
    if not (state / "pause.json").exists():
        return 4, "running: no pause is requested."
    activity = (state / "activity").read_text() if (state / "activity").exists() else ""
    if not alive() or activity == "held":
        return 0, "paused: the run is held and starts no ticket work."
    return 3, "pause pending: the run has been working; it holds once its work is done."

def finish(code, text):
    print(text, file=sys.stderr if code == 1 else sys.stdout)
    sys.exit(code)

command = args[0] if args else ""
if command in ("pause", "status") and (state / "broken").exists():
    finish(1, "failed: pause.json cannot be read")
if command == "status":
    finish(*status())
if command == "pause":
    wait = float(args[2]) if len(args) == 3 else 0.0
    with open(state / "state.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (state / "pause.json").exists():
            print("A pause was already requested; it stands.")
        else:
            (state / "pause.json").write_text('{"requestedAt": "now"}\\n')
    until = time.monotonic() + wait
    while True:
        code, text = status()
        if code == 0 or time.monotonic() >= until:
            finish(code, text)
        time.sleep(0.02)
if command == "resume":
    if (state / "resume-broken").exists():
        finish(1, "failed: pause.json could not be removed")
    if (state / "resume-seconds").exists():
        (state / "resuming").write_text("")
        time.sleep(float((state / "resume-seconds").read_text()))
    there = (state / "pause.json").exists()
    (state / "pause.json").unlink(missing_ok=True)
    finish(0, "resumed: " + ("the pause is cleared." if there else "no pause was requested."))
finish(2, "usage: collection-control.sh pause [--wait <seconds>] | status | resume")
"""

RUN = """\
import fcntl, os, pathlib, sys, time
state = pathlib.Path(sys.argv[1])
(state / "run.pid").write_text(str(os.getpid()))
done = 0
while True:
    with open(state / "state.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        paused = (state / "pause.json").exists()
        (state / "activity").write_text("held" if paused else "working")
    if paused:
        time.sleep(0.02)
        continue
    seconds = (state / "ticket-seconds").read_text()
    if seconds.startswith("pause+"):
        while not (state / "pause.json").exists():
            time.sleep(0.02)
        seconds = seconds.removeprefix("pause+")
    end = time.monotonic() + float(seconds)
    while time.monotonic() < end:
        time.sleep(0.02)
    done += 1
    (state / "tickets-done").write_text(str(done))
"""


class FakeSandcastle:
    def __init__(self, root: Path):
        self.root = root
        self.state = root / ".sandcastle"
        self.state.mkdir(parents=True)
        control = self.state / "collection-control.sh"
        control.write_text(f"#!{sys.executable}\n{CONTROL}")
        control.chmod(0o755)
        subprocess.run(["git", "init", "--quiet", str(root)], check=True)
        self.run: subprocess.Popen | None = None
        self.ticket(0.05)

    def ticket(self, seconds: float) -> None:
        (self.state / "ticket-seconds").write_text(str(seconds))

    def ticket_until_pause(self, seconds: float) -> None:
        """Tickets that last until a pause is requested and `seconds` after it:
        the run is working when the request comes, however late it comes."""
        (self.state / "ticket-seconds").write_text(f"pause+{seconds}")

    def start(self) -> None:
        """Start the run, and wait until it has said what it does."""
        self.run = subprocess.Popen(
            [sys.executable, "-c", RUN, str(self.state)], start_new_session=True
        )
        wait_until(lambda: (self.state / "activity").exists(), "the fake run starts")

    def stop(self) -> None:
        if self.run is not None and self.run.poll() is None:
            os.killpg(self.run.pid, signal.SIGKILL)
            self.run.wait()

    def request_pause(self) -> None:
        (self.state / "pause.json").write_text('{"requestedAt": "earlier"}\n')

    @property
    def requested(self) -> bool:
        return (self.state / "pause.json").exists()

    @property
    def activity(self) -> str:
        return (self.state / "activity").read_text()

    @property
    def tickets_done(self) -> int:
        path = self.state / "tickets-done"
        return int(path.read_text()) if path.exists() else 0


def wait_until(condition, what: str, timeout: float = 30.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, what
        time.sleep(0.02)
