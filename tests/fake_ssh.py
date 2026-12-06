"""A stand-in `ssh` for the collection session's tests: it logs what it was
asked and answers a `desktop pause` and a `desktop resume` each with a given
reply on standard output, standard error and exit status, after `sleep`
seconds. What a resume is given on standard input (`--state -`) is kept in
`resume-stdin`."""

from pathlib import Path


class FakeSsh:
    def __init__(self, folder: Path):
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)
        self.path = folder / "ssh"
        self.log = folder / "ssh.log"
        self.stdin = folder / "resume-stdin"
        self._pause = ("", 0, "", 0)
        self._resume = ("", 0, "", 0)
        self._write()

    def answer(self, stdout: str, code: int, stderr: str = "", sleep: float = 0) -> None:
        """How `desktop pause` answers."""
        self._pause = (stdout, code, stderr, sleep)
        self._write()

    def answer_resume(self, stdout: str, code: int, stderr: str = "", sleep: float = 0) -> None:
        """How `desktop resume` answers."""
        self._resume = (stdout, code, stderr, sleep)
        self._write()

    def _write(self) -> None:
        for verb, (stdout, _, stderr, _) in (("pause", self._pause), ("resume", self._resume)):
            (self.folder / f"{verb}-stdout").write_text(stdout + ("\n" if stdout else ""))
            (self.folder / f"{verb}-stderr").write_text(stderr)
        resume = self._resume
        pause = self._pause
        self.path.write_text(
            "#!/bin/sh\n"
            f"printf '%s\\n' \"$*\" >> '{self.log}'\n"
            'case "$*" in\n'
            '  *"desktop resume"*)\n'
            f"    cat > '{self.stdin}'\n"
            f"    sleep {resume[3]}\n"
            f"    cat '{self.folder / 'resume-stderr'}' >&2\n"
            f"    cat '{self.folder / 'resume-stdout'}'\n"
            f"    exit {resume[1]};;\n"
            "esac\n"
            f"sleep {pause[3]}\n"
            f"cat '{self.folder / 'pause-stderr'}' >&2\n"
            f"cat '{self.folder / 'pause-stdout'}'\n"
            f"exit {pause[1]}\n"
        )
        self.path.chmod(0o755)

    def calls(self) -> list[str]:
        return self.log.read_text().splitlines() if self.log.exists() else []

    def resumes(self) -> list[str]:
        return [call for call in self.calls() if "desktop resume" in call]


# A stand-in ssh that runs, here, the remote command's `desktop pause` or
# `desktop resume` against a test runner checkout and a fake Sandcastle, as the
# desktop would, passing on what it is given on standard input.
SSH_TO_FAKE_DESKTOP = """\
#!{python}
import shlex, subprocess, sys
remote = shlex.split(sys.argv[-1])
session = remote[remote.index("--session") + 1]
verb = remote[remote.index("desktop") + 1]
more = ["--wait", "0.5"] if verb == "pause" else []
if "--state" in remote:
    more += ["--state", "-"]
done = subprocess.run(
    [{python!r}, "-m", "speaker_correction.cli", "desktop", verb, "--session", session,
     "--runner", {runner!r}, "--sandcastle", {sandcastle!r}, *more],
    cwd={sandcastle!r},
)
sys.exit(done.returncode)
"""


def fake_desktop_ssh(path: Path, runner: Path, sandcastle: Path) -> Path:
    """Write the stand-in ssh at `path`, for a desktop whose runner checkout is
    `runner` and whose Sandcastle checkout is `sandcastle`."""
    import sys

    path.write_text(
        SSH_TO_FAKE_DESKTOP.format(
            python=sys.executable, runner=str(runner), sandcastle=str(sandcastle)
        )
    )
    path.chmod(0o755)
    return path
