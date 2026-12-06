"""Serving the queue in tests: a job that notes its start and end, its
declaration on the tracked branch, and `serve` running in a thread, as `jobs
serve` runs in its terminal. Shared by the serve and pause tests."""

import subprocess
import threading
import time
from pathlib import Path

from speaker_correction.jobs import serve

# Notes its start and end in .runs/serial.log; with .runs/hold present it holds
# on after starting until the file is removed.
SERIAL = """\
import argparse, json, pathlib, sys, time, tomllib
parser = argparse.ArgumentParser()
for option in ("--config", "--output-dir", "--device"):
    parser.add_argument(option)
arguments = parser.parse_args()
name = tomllib.loads(pathlib.Path(arguments.config).read_text())["name"]
log = pathlib.Path(".runs/serial.log")
with log.open("a") as file:
    file.write(f"start {name}\\n")
deadline = time.monotonic() + 30
while pathlib.Path(".runs/hold").exists():
    if time.monotonic() > deadline:
        sys.exit("held too long")
    time.sleep(0.01)
time.sleep(0.2)
output = pathlib.Path(arguments.output_dir)
(output / "result.json").write_text(json.dumps({"name": name, "metrics": {}}))
with log.open("a") as file:
    file.write(f"end {name}\\n")
"""


def run_git(root: Path, *arguments: str) -> str:
    return subprocess.run(
        ["git", *arguments], cwd=root, check=True, capture_output=True, text=True
    ).stdout.strip()



def declare(root: Path, name: str, script: str = SERIAL) -> None:
    folder = root / "experiments" / name
    folder.mkdir(parents=True)
    (folder / "run.py").write_text(script)
    (folder / "config.toml").write_text(f"name = \"{name}\"\n")
    (folder / "job.toml").write_text("queued = true\n")
    run_git(root, "add", f"experiments/{name}")
    run_git(root, "commit", "--quiet", "-m", f"Queue {name}")
    # A declaration reaches the runner through the tracked branch, as on main.
    run_git(root, "push", "--quiet", "origin", "main")


class Serving:
    """`serve` running in a thread, as `jobs serve` runs in its terminal."""

    def __init__(self, root: Path, data_root: Path | None = None):
        self.root = root
        self.data_root = data_root
        self.stop = threading.Event()
        self.messages: list[str] = []
        self.errors: list[BaseException] = []
        self.thread = threading.Thread(target=self._serve, daemon=True)
        self.thread.start()

    def _serve(self) -> None:
        try:
            serve(
                "cpu",
                root=self.root,
                interval=0.05,
                data_root=self.data_root,
                stop=self.stop,
                log=self.messages.append,
            )
        except BaseException as error:
            self.errors.append(error)

    def until(self, condition, what: str, timeout: float = 60.0) -> None:
        deadline = time.monotonic() + timeout
        while not condition():
            assert not self.errors, self.errors
            assert time.monotonic() < deadline, f"{what}; runner said: {self.messages}"
            time.sleep(0.02)

    def close(self) -> None:
        self.stop.set()
        self.thread.join(timeout=60)
        assert not self.thread.is_alive()
        assert not self.errors, self.errors


def log_of(root: Path) -> list[str]:
    path = root / ".runs" / "serial.log"
    return path.read_text().splitlines() if path.exists() else []
