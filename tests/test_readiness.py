"""A queued job waits for the takes it names (ADR 0004, D-31).

Each test has a temporary checkout (conftest.py) with its own take manifest,
`rig/takes.toml`, and takes written from generated samples into a recorder's
data folder. The runner's data folder starts empty; a test copies the takes into
it as rsync would. No private recording is read and nothing plays."""

import builtins
import io
import json
import pathlib
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import soundfile

import speaker_correction.readiness as readiness
from speaker_correction.cli import main
from speaker_correction.jobs import JobFailed, experiment_command, run_one
from speaker_correction.queue import declared_jobs, job_state, pending_jobs
from speaker_correction.takes import DATA_FOLDER, MicInput, write_take

# A script on generated data: it takes no --data-root.
GENERATED = """\
import argparse, json, pathlib
parser = argparse.ArgumentParser()
for option in ("--config", "--output-dir", "--device"):
    parser.add_argument(option, required=True)
arguments = parser.parse_args()
output = pathlib.Path(arguments.output_dir)
output.mkdir(parents=True, exist_ok=True)
(output / "result.json").write_text(json.dumps({"name": "generated", "metrics": {}}))
"""

# A script on recorded takes: it is told where the data folder is, and notes it.
RECORDED = """\
import argparse, json, pathlib, tomllib
parser = argparse.ArgumentParser()
for option in ("--config", "--output-dir", "--device", "--data-root"):
    parser.add_argument(option, required=True)
arguments = parser.parse_args()
name = tomllib.loads(pathlib.Path(arguments.config).read_text())["name"]
data = pathlib.Path(arguments.data_root)
output = pathlib.Path(arguments.output_dir)
output.mkdir(parents=True, exist_ok=True)
(output / "result.json").write_text(json.dumps({
    "name": name,
    "metrics": {"takes": len(list((data / "takes").iterdir()))},
    "data_root": arguments.data_root,
}))
"""


def take(take_id: str, portion: str, recorder: Path, manifest: Path, seed: int) -> None:
    """A take of generated 16-bit samples, written as the recorder writes one."""
    samples = np.random.default_rng(seed).integers(-(2**15), 2**15, (4800, 1), dtype=np.int16)
    write_take(
        take_id,
        position="T0",
        level="listening",
        day="2027-01-10",
        stimulus="multitone-10s sha256:00",
        portion=portion,
        inputs=[MicInput(role="room", mic="UMIK-1", samples=samples, sample_rate=48000)],
        manifest=manifest,
        data_folder=recorder,
    )


def run_git(root: Path, *arguments: str) -> str:
    return subprocess.run(
        ["git", *arguments], cwd=root, check=True, capture_output=True, text=True
    ).stdout.strip()


def declare(root: Path, name: str, job: str, script: str = RECORDED) -> None:
    folder = root / "experiments" / name
    folder.mkdir(parents=True)
    (folder / "run.py").write_text(script)
    (folder / "config.toml").write_text(f"name = \"{name}\"\n")
    (folder / "job.toml").write_text(job)
    run_git(root, "add", f"experiments/{name}")
    run_git(root, "commit", "--quiet", "-m", f"Queue {name}")


@pytest.fixture
def recorder(checkout: Path, tmp_path: Path) -> Path:
    """The recorder's data folder, holding a training and a locked test take,
    both listed in the checkout's committed take manifest."""
    folder = tmp_path / "recorder"
    manifest = checkout / "rig" / "takes.toml"
    manifest.parent.mkdir()
    manifest.write_text("# The take manifest, for a test.\n")
    take("t-train", "training", folder, manifest, seed=1)
    take("t-locked", "locked_test", folder, manifest, seed=2)
    run_git(checkout, "add", "rig")
    run_git(checkout, "commit", "--quiet", "-m", "List two takes")
    declare(checkout, "generated", "queued = true\n", GENERATED)
    return folder


@pytest.fixture
def data(tmp_path: Path) -> Path:
    """The runner's data folder, empty until a test copies takes into it."""
    folder = tmp_path / "data"
    folder.mkdir()
    return folder


def copy(recorder: Path, data: Path, take_id: str) -> None:
    shutil.copytree(recorder / "takes" / take_id, data / "takes" / take_id)


def states(root: Path, data: Path) -> dict[str, tuple[str, str]]:
    return {job.name: (job.state, job.problem) for job in declared_jobs(root, data_folder=data)}


def test_a_waiting_job_becomes_pending_once_its_take_is_copied(checkout, recorder, data):
    declare(checkout, "fit-room", 'queued = true\nrequired_takes = ["t-train"]\n')

    state, reason = states(checkout, data)["fit-room"]
    assert state == "waiting"
    assert "t-train" in reason and "not in the data folder yet" in reason
    assert states(checkout, data)["generated"] == ("pending", "")

    # Part way through the copy the file is there, but not all of it.
    flac = recorder / "takes" / "t-train" / "room.flac"
    partial = data / "takes" / "t-train" / "room.flac"
    partial.parent.mkdir(parents=True)
    partial.write_bytes(flac.read_bytes()[: flac.stat().st_size // 2])
    state, reason = states(checkout, data)["fit-room"]
    assert state == "waiting"
    assert "t-train" in reason and "checksum" in reason
    assert states(checkout, data)["generated"] == ("pending", "")

    shutil.copyfile(flac, partial)

    assert states(checkout, data)["fit-room"] == ("pending", "")
    assert [job.name for job in pending_jobs(checkout, data_folder=data)] == [
        "fit-room",
        "generated",
    ]


def test_a_take_the_manifest_does_not_list_yet_keeps_the_job_waiting(checkout, recorder, data):
    declare(checkout, "fit-new", 'queued = true\nrequired_takes = ["t-train", "t-new"]\n')
    copy(recorder, data, "t-train")

    state, reason = states(checkout, data)["fit-new"]
    assert state == "waiting"
    assert "no entry" in reason and "t-new" in reason

    # The manifest entry arrives (by a pull) with the take already copied.
    take("t-new", "validation", data, checkout / "rig" / "takes.toml", seed=3)

    assert states(checkout, data)["fit-new"] == ("pending", "")


def test_a_job_without_required_takes_stays_pending_without_a_data_folder(checkout, recorder):
    assert job_state(checkout, "generated", data_folder=checkout / "no-such-folder").state == (
        "pending"
    )


class Opened(AssertionError):
    pass


@pytest.fixture
def guard_recordings(monkeypatch, data):
    """Once armed, fails any open of a FLAC in the runner's data folder, however
    it is opened."""
    armed = []

    def check(path):
        inside = Path(path).resolve().is_relative_to(data.resolve())
        if armed and str(path).endswith(".flac") and inside:
            raise Opened(f"{path} was opened")

    real_open, real_path_open = io.open, pathlib.Path.open

    def guarded_open(file, *args, **kwargs):
        if isinstance(file, (str, Path)):
            check(file)
        return real_open(file, *args, **kwargs)

    def guarded_path_open(self, *args, **kwargs):
        check(self)
        return real_path_open(self, *args, **kwargs)

    def guarded(original):
        def wrapper(file, *args, **kwargs):
            check(file)
            return original(file, *args, **kwargs)

        return wrapper

    monkeypatch.setattr(builtins, "open", guarded_open)
    monkeypatch.setattr(io, "open", guarded_open)
    monkeypatch.setattr(pathlib.Path, "open", guarded_path_open)
    monkeypatch.setattr(soundfile, "read", guarded(soundfile.read))
    monkeypatch.setattr(soundfile, "SoundFile", guarded(soundfile.SoundFile))
    monkeypatch.setattr(readiness, "_sha256", guarded(readiness._sha256))
    return lambda: armed.append(True)


def test_the_guard_catches_an_opened_recording(checkout, recorder, data, guard_recordings):
    declare(checkout, "fit-room", 'queued = true\nrequired_takes = ["t-train"]\n')
    copy(recorder, data, "t-train")
    guard_recordings()

    with pytest.raises(Opened):
        job_state(checkout, "fit-room", data_folder=data)


def test_a_job_naming_a_locked_test_take_is_refused_without_opening_any_recording(
    checkout, recorder, data, guard_recordings, git
):
    # The locked take is named last and is fully copied, so only its portion
    # can refuse the job, and the training take before it must not be hashed.
    declare(checkout, "peeks", 'queued = true\nrequired_takes = ["t-train", "t-locked"]\n')
    copy(recorder, data, "t-train")
    copy(recorder, data, "t-locked")
    guard_recordings()
    before = git(checkout, "rev-parse", "HEAD")

    state, reason = states(checkout, data)["peeks"]
    assert state == "refused"
    assert "t-locked" in reason and "locked_test" in reason and "opens_locked_test" in reason
    assert "peeks" not in [job.name for job in pending_jobs(checkout, data_folder=data)]
    with pytest.raises(JobFailed, match="refused and is not launched"):
        run_one("peeks", "cpu", root=checkout, data_root=data)

    assert git(checkout, "rev-parse", "HEAD") == before
    assert not (checkout / ".runs" / "peeks").exists()
    assert not (checkout / ".runs" / "failed" / "peeks.json").exists()


def test_a_job_refused_for_the_locked_test_is_refused_queued_or_not(checkout, recorder, data):
    declare(checkout, "peeks", 'queued = false\nrequired_takes = ["t-locked"]\n')
    copy(recorder, data, "t-locked")

    assert states(checkout, data)["peeks"][0] == "refused"
    with pytest.raises(JobFailed, match="refused"):
        run_one("peeks", "cpu", root=checkout, data_root=data)


def test_the_locked_test_evaluation_may_name_locked_test_takes(checkout, recorder, data):
    declare(
        checkout,
        "locked-test-evaluation",
        'queued = true\nrequired_takes = ["t-locked"]\nopens_locked_test = true\n',
    )
    assert states(checkout, data)["locked-test-evaluation"][0] == "waiting"

    copy(recorder, data, "t-locked")

    assert states(checkout, data)["locked-test-evaluation"] == ("pending", "")


def test_a_waiting_job_run_by_name_is_not_launched(checkout, recorder, data, git):
    declare(checkout, "fit-room", 'queued = true\nrequired_takes = ["t-train"]\n')
    before = git(checkout, "rev-parse", "HEAD")

    with pytest.raises(JobFailed, match="waiting and is not launched.*t-train"):
        run_one("fit-room", "cpu", root=checkout, data_root=data)

    assert git(checkout, "rev-parse", "HEAD") == before
    assert not (checkout / ".runs" / "failed" / "fit-room.json").exists()


def test_the_script_gets_the_runners_data_root_and_no_data_file_is_committed(
    checkout, recorder, git
):
    # A data folder inside the checkout, the worst place for one: still only
    # the result is committed.
    data = checkout / "data"
    copy(recorder, data, "t-train")
    declare(checkout, "fit-room", 'queued = true\nrequired_takes = ["t-train"]\n')

    commit = run_one("fit-room", "cpu", root=checkout, data_root=data)

    files = git(checkout, "show", "--name-only", "--format=", commit).splitlines()
    assert files == ["results/fit-room/result.json"]
    assert not [f for f in git(checkout, "ls-files").splitlines() if f.endswith(".flac")]
    result = json.loads((checkout / "results/fit-room/result.json").read_text())
    assert result["data_root"] == str(data.resolve())
    assert result["metrics"] == {"takes": 1}


def test_the_runner_passes_the_data_root_only_to_an_experiment_on_takes():
    assert experiment_command("fit-room", "cuda", Path("/data")) == [
        "uv",
        "run",
        "speaker-correction",
        "experiment",
        "fit-room",
        "--device",
        "cuda",
        "--data-root",
        "/data",
    ]


def test_the_data_root_defaults_to_the_documented_data_folder():
    assert readiness.resolve_data_root() == DATA_FOLDER.resolve()
    assert DATA_FOLDER == Path.home() / "data" / "speaker-correction"
    assert readiness.resolve_data_root("~/elsewhere") == (Path.home() / "elsewhere").resolve()


def test_the_experiment_command_tells_only_a_recorded_data_script_where_the_data_is(
    checkout, recorder, data, monkeypatch
):
    declare(checkout, "fit-room", 'queued = true\nrequired_takes = ["t-train"]\n')
    copy(recorder, data, "t-train")
    monkeypatch.chdir(checkout)

    assert main(["experiment", "fit-room", "--device", "cpu", "--data-root", str(data)]) == 0
    result = json.loads((checkout / "results/fit-room/result.json").read_text())
    assert result["data_root"] == str(data.resolve())

    # A generated-data script takes no --data-root; it is not given one.
    assert main(["experiment", "generated", "--device", "cpu", "--data-root", str(data)]) == 0


@pytest.mark.parametrize(
    ("declaration", "problem"),
    [
        ('queued = true\nrequired_takes = "t-train"\n', "required_takes"),
        ('queued = true\nrequired_takes = ["t-train", "t-train"]\n', "distinct"),
        ("queued = true\nrequired_takes = [1]\n", "required_takes"),
        ('queued = true\nrequired_takes = [""]\n', "required_takes"),
        ('queued = true\nopens_locked_test = "yes"\n', "opens_locked_test"),
    ],
)
def test_a_declaration_naming_takes_badly_is_invalid(checkout, recorder, declaration, problem):
    declare(checkout, "fit-room", declaration)

    job = job_state(checkout, "fit-room")

    assert job.state == "invalid"
    assert problem in job.problem


def test_jobs_list_shows_why_a_job_waits_or_is_refused(
    checkout, recorder, data, monkeypatch, capsys
):
    declare(checkout, "fit-room", 'queued = true\nrequired_takes = ["t-train"]\n')
    declare(checkout, "peeks", 'queued = true\nrequired_takes = ["t-locked"]\n')
    monkeypatch.chdir(checkout)

    status = main(["jobs", "list", "--data-root", str(data)])

    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "runner: none"
    listed = {line.split()[0]: line for line in lines[1:]}
    assert listed["fit-room"].split()[1] == "waiting:" and "t-train" in listed["fit-room"]
    assert listed["peeks"].split()[1] == "refused:" and "locked_test" in listed["peeks"]
    assert listed["generated"].split() == ["generated", "pending"]
    # A refused job needs the owner, as an invalid one does.
    assert status == 1
