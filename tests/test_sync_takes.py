"""`rig/sync-takes.sh` copies the data folder between the MacBook and the Linux
desktop with rsync over SSH (ADR 0004).

The first tests put stand-ins for `rsync` and `ssh` on PATH and read back the
exact invocation. The last runs the real rsync through a local SSH shim between
two isolated home folders, one for each machine, and checks every take's FLAC
against the checksum in a generated take manifest.
"""

import hashlib
import os
import shutil
import subprocess
import tomllib
from pathlib import Path

import numpy as np
import pytest

from speaker_correction.takes import MicInput, write_take

SCRIPT = Path(__file__).resolve().parents[1] / "rig" / "sync-takes.sh"
DATA = Path("data") / "speaker-correction"
"""The data folder relative to each machine's home: ~/data/speaker-correction/."""


def run(args, home: Path, path: str, extra_env=None):
    env = {"HOME": str(home), "PATH": path, "LC_ALL": "C"}
    env.update(extra_env or {})
    return subprocess.run(
        [str(SCRIPT), *args], env=env, capture_output=True, text=True, timeout=120
    )


def stub(folder: Path, name: str, body: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_text("#!/bin/sh\n" + body, encoding="utf-8")
    path.chmod(0o755)


@pytest.fixture
def stubs(tmp_path):
    """Stand-in rsync and ssh that record their arguments, one per line."""
    bin_ = tmp_path / "bin"
    log = tmp_path / "calls"
    record = 'for a in "$@"; do printf "%s\\n" "$a"; done >> "$CALLS"\n'
    stub(bin_, "rsync", f'printf "rsync\\n" >> "$CALLS"\n{record}exit "${{RSYNC_EXIT:-0}}"\n')
    stub(bin_, "ssh", f'printf "ssh\\n" >> "$CALLS"\n{record}exit 0\n')
    home = tmp_path / "macbook"
    (home / DATA).mkdir(parents=True)
    path = f"{bin_}:/usr/bin:/bin"
    return home, path, log


def calls(log: Path) -> list[str]:
    return log.read_text(encoding="utf-8").splitlines()


def test_to_desktop_runs_rsync_from_the_macbook_data_folder_to_the_desktop_one(stubs):
    home, path, log = stubs

    result = run(["desktop.local", "to-desktop"], home, path, {"CALLS": str(log)})

    assert result.returncode == 0, result.stderr
    assert calls(log) == [
        "rsync",
        "--archive",
        "--checksum",
        "-e",
        "ssh",
        f"{home}/data/speaker-correction/",
        "desktop.local:~/data/speaker-correction/",
    ]


def test_to_macbook_runs_rsync_from_the_desktop_data_folder_to_the_macbook_one(stubs):
    home, path, log = stubs

    result = run(["william@desktop", "to-macbook"], home, path, {"CALLS": str(log)})

    assert result.returncode == 0, result.stderr
    assert calls(log) == [
        "rsync",
        "--archive",
        "--checksum",
        "-e",
        "ssh",
        "william@desktop:~/data/speaker-correction/",
        f"{home}/data/speaker-correction/",
    ]
    assert (home / DATA).is_dir()


@pytest.mark.parametrize("direction", ["to-desktop", "to-macbook"])
def test_a_failed_transfer_is_reported_with_rsyncs_exit_status(stubs, direction):
    home, path, log = stubs

    result = run(["desktop", direction], home, path, {"CALLS": str(log), "RSYNC_EXIT": "23"})

    assert result.returncode == 23
    assert "failed" in result.stderr
    assert "23" in result.stderr
    assert "desktop" in result.stderr


@pytest.mark.parametrize(
    "args",
    [
        [],
        ["desktop"],
        ["desktop", "sideways"],
        ["", "to-desktop"],
        ["-oProxyCommand=x", "to-desktop"],
        ["desktop", "to-desktop", "extra"],
    ],
)
def test_wrong_arguments_print_the_usage_and_copy_nothing(stubs, args):
    home, path, log = stubs

    result = run(args, home, path, {"CALLS": str(log)})

    assert result.returncode == 2
    assert "usage" in result.stderr.lower()
    assert not log.exists()


def test_to_desktop_without_a_data_folder_copies_nothing(stubs):
    home, path, log = stubs
    shutil.rmtree(home)
    home.mkdir()

    result = run(["desktop", "to-desktop"], home, path, {"CALLS": str(log)})

    assert result.returncode == 1
    assert "data/speaker-correction" in result.stderr
    assert not log.exists()


# The real rsync, through a local SSH shim.

needs_rsync = pytest.mark.skipif(
    shutil.which("rsync") is None and not os.environ.get("CI"),
    reason="rsync is not installed here (on CI the test runs and needs it)",
)


def take(take_id, *, data, manifest, seed):
    rng = np.random.default_rng(seed)
    room = rng.integers(-(2**23), 2**23, size=(4800, 1), dtype=np.int32)
    timing = rng.integers(-(2**15), 2**15, size=(2400, 2), dtype=np.int16)
    write_take(
        take_id,
        position="T0",
        level="listening",
        day="2026-12-05",
        stimulus="sweep-20s-48k sha256:ab12",
        portion="training",
        inputs=[
            MicInput(role="room", mic="UMIK-1", samples=room, sample_rate=48000),
            MicInput(role="timing", mic="PreSonus M7", samples=timing, sample_rate=48000),
        ],
        manifest=manifest,
        data_folder=data,
    )


def manifest_files(manifest: Path) -> dict[str, str]:
    """Each FLAC the manifest names, relative to the data folder, with its SHA-256."""
    with manifest.open("rb") as file:
        entries = tomllib.load(file)["take"]
    return {i["file"]: i["sha256"] for entry in entries for i in entry["input"]}


def check_copied(manifest: Path, source: Path, destination: Path, take_ids) -> None:
    files = manifest_files(manifest)
    for take_id in take_ids:
        named = [f for f in files if f.startswith(f"takes/{take_id}/")]
        assert named, take_id
        for file in named:
            copied = (destination / file).read_bytes()
            assert copied == (source / file).read_bytes(), file
            assert hashlib.sha256(copied).hexdigest() == files[file], file


@needs_rsync
def test_the_real_rsync_copies_every_take_both_ways_byte_for_byte(tmp_path):
    macbook, desktop = tmp_path / "macbook", tmp_path / "desktop"
    macbook.mkdir()
    desktop.mkdir()
    bin_ = tmp_path / "bin"
    # The shim stands in for `ssh host command`: like sshd it runs the command
    # through a shell in the desktop's home, so ~ is the desktop's.
    stub(
        bin_,
        "ssh",
        'printf "%s\\n" "$1" >> "$SSH_HOSTS"\nshift\n'
        'cd "$DESKTOP_HOME" && HOME="$DESKTOP_HOME" exec /bin/sh -c "$*"\n',
    )
    rsync_dir = str(Path(shutil.which("rsync")).parent)
    path = f"{bin_}:{rsync_dir}:/usr/bin:/bin"
    hosts = tmp_path / "hosts"
    env = {"DESKTOP_HOME": str(desktop), "SSH_HOSTS": str(hosts)}

    repo = tmp_path / "repo"
    manifest = repo / "rig" / "takes.toml"
    manifest.parent.mkdir(parents=True)
    manifest.write_text("# The take manifest, for a test.\n", encoding="utf-8")
    mac_data, desk_data = macbook / DATA, desktop / DATA

    take("t0001", data=mac_data, manifest=manifest, seed=1)
    take("t0002", data=mac_data, manifest=manifest, seed=2)
    # A take only the desktop holds, absent from the MacBook's folder.
    take("t0003", data=desk_data, manifest=manifest, seed=3)
    desk_only = (desk_data / "takes" / "t0003").rglob("*.flac")
    desk_only_bytes = {p: p.read_bytes() for p in desk_only}
    manifest_bytes = manifest.read_bytes()

    result = run(["desktop", "to-desktop"], macbook, path, env)

    assert result.returncode == 0, result.stderr
    assert manifest.read_bytes() == manifest_bytes
    check_copied(manifest, mac_data, desk_data, ["t0001", "t0002"])
    assert desk_only_bytes and all(p.read_bytes() == b for p, b in desk_only_bytes.items())
    assert not (macbook / DATA / "takes" / "t0003").exists()

    take("t0004", data=desk_data, manifest=manifest, seed=4)
    manifest_bytes = manifest.read_bytes()

    result = run(["desktop", "to-macbook"], macbook, path, env)

    assert result.returncode == 0, result.stderr
    assert manifest.read_bytes() == manifest_bytes
    check_copied(manifest, desk_data, mac_data, ["t0001", "t0002", "t0003", "t0004"])
    assert manifest_files(manifest).keys() == {
        str(p.relative_to(mac_data)) for p in mac_data.rglob("*.flac")
    }
    assert hosts.read_text(encoding="utf-8").split() == ["desktop", "desktop"]
    # The take manifest is left to Git: the sync neither copies nor changes it.
    assert not list(macbook.rglob("takes.toml")) and not list(desktop.rglob("takes.toml"))


@needs_rsync
def test_a_transfer_the_desktop_refuses_is_reported(tmp_path):
    macbook = tmp_path / "macbook"
    (macbook / DATA).mkdir(parents=True)
    bin_ = tmp_path / "bin"
    stub(bin_, "ssh", 'echo "ssh: connect to host $1 port 22: Connection refused" >&2\nexit 255\n')
    rsync_dir = str(Path(shutil.which("rsync")).parent)

    result = run(["desktop", "to-desktop"], macbook, f"{bin_}:{rsync_dir}:/usr/bin:/bin")

    assert result.returncode != 0
    assert "Connection refused" in result.stderr
    assert "failed" in result.stderr
