"""The job runner's queue: experiments declared by `experiments/<name>/job.toml` (ADR 0004).

A queue declaration sits beside the experiment's `run.py` and `config.toml` and
holds an explicit boolean:

    queued = true

A recorded-data experiment also names the takes it reads, by their IDs in the
take manifest, and the locked-test evaluation alone declares that it opens the
locked test (D-31):

    required_takes = ["2027-01-10-T0-music-01", "2027-01-10-T1-music-01"]
    opens_locked_test = true

The job's name is the folder's name. Each declared job is in one state:

- pending: queued, `results/<name>/result.json` is not committed, and every
  take it names is in the data folder;
- complete: `results/<name>/result.json` is committed at HEAD;
- not queued: `queued = false`;
- refused: without a committed result, it names a take in the locked test and
  does not declare `opens_locked_test = true` (`readiness`). It is never
  launched;
- failed: queued, without a committed result, and its last run failed in the
  experiment folder committed now (`runner.failure`). `serve` does not launch
  it again until the folder changes or the record is removed;
- waiting: queued, and a take it names has no entry in the take manifest, or
  its FLAC is not in the data folder with its checksum yet (`readiness`). It
  becomes pending once they are;
- invalid: the declaration cannot be read as above, its `run.py` or `config.toml`
  is missing, or a result file is there but not committed. An invalid job is
  never launched.

An experiment folder without a `job.toml` is not a declared job. Jobs are found
in name order, so the same checkout always gives the same pending work.
"""

import subprocess
import tomllib
from dataclasses import dataclass
from pathlib import Path

from speaker_correction.experiment import RESULT_NAME, experiment_folder, result_folder
from speaker_correction.readiness import (  # noqa: F401  (WAITING and REFUSED are job states too)
    MANIFEST,
    READY,
    REFUSED,
    WAITING,
    check_portions,
    check_takes,
)
from speaker_correction.runner import failure
from speaker_correction.takes import DATA_FOLDER

DECLARATION_NAME = "job.toml"

PENDING = "pending"
COMPLETE = "complete"
NOT_QUEUED = "not queued"
FAILED = "failed"
INVALID = "invalid"

KEYS = ("queued", "required_takes", "opens_locked_test")
"""The keys a queue declaration may hold; only `queued` is required."""


@dataclass(frozen=True)
class Declaration:
    """What a `job.toml` says."""

    queued: bool
    required_takes: tuple[str, ...] = ()
    """The IDs, in the take manifest, of the takes the experiment reads; none
    for an experiment on generated data."""
    opens_locked_test: bool = False


@dataclass(frozen=True)
class Job:
    name: str
    state: str
    problem: str = ""
    """Why the job is invalid, refused, failed or waiting; empty otherwise."""
    required_takes: tuple[str, ...] = ()
    opens_locked_test: bool = False


def declared_jobs(root: Path, *, data_folder: Path = DATA_FOLDER) -> list[Job]:
    """Every job declared under `experiments/` in the checkout at `root`, by name,
    the takes they name looked for in `data_folder`."""
    experiments = Path(root) / "experiments"
    if not experiments.is_dir():
        return []
    names = sorted(
        folder.name
        for folder in experiments.iterdir()
        if folder.is_dir() and (folder / DECLARATION_NAME).is_file()
    )
    return [job_state(root, name, data_folder=data_folder) for name in names]


def pending_jobs(root: Path, *, data_folder: Path = DATA_FOLDER) -> list[Job]:
    """The jobs the runner may launch, in name order."""
    return [job for job in declared_jobs(root, data_folder=data_folder) if job.state == PENDING]


def job_state(root: Path, name: str, *, data_folder: Path = DATA_FOLDER) -> Job:
    """The state of the job `name`, declared or not, the takes it names looked
    for in `data_folder` as the take manifest of the checkout lists them.

    An experiment without a `job.toml` is reported as not queued.
    """
    root = Path(root)
    folder = experiment_folder(root, name)
    declaration = folder / DECLARATION_NAME
    if not declaration.is_file():
        return Job(name, NOT_QUEUED)
    try:
        declared = read_declaration(declaration, shown=f"experiments/{name}/{DECLARATION_NAME}")
    except InvalidDeclaration as error:
        return Job(name, INVALID, str(error))
    for needed in ("run.py", "config.toml"):
        if not (folder / needed).is_file():
            return Job(name, INVALID, f"experiments/{name}/{needed} does not exist")

    def job(state: str, problem: str = "") -> Job:
        return Job(name, state, problem, declared.required_takes, declared.opens_locked_test)

    result = result_folder(root, name) / RESULT_NAME
    relative = result.relative_to(root).as_posix()
    if _committed(root, relative):
        return job(COMPLETE)
    if result.exists():
        return job(INVALID, f"{relative} exists but is not committed")
    manifest = root / MANIFEST
    if declared.required_takes:
        # The portions come first: nothing has looked at a recording yet.
        portions = check_portions(
            declared.required_takes,
            manifest=manifest,
            opens_locked_test=declared.opens_locked_test,
        )
        if portions.state == REFUSED:
            return job(REFUSED, portions.reason)
    if not declared.queued:
        return job(NOT_QUEUED)
    reason = failure(root, name)
    if reason is not None:
        return job(FAILED, reason)
    if declared.required_takes:
        takes = check_takes(
            declared.required_takes,
            manifest=manifest,
            data_folder=data_folder,
            opens_locked_test=declared.opens_locked_test,
        )
        if takes.state != READY:
            return job(takes.state, takes.reason)
    return job(PENDING)


class InvalidDeclaration(ValueError):
    """A `job.toml` that does not hold an explicit `queued` boolean, optionally
    `required_takes` and `opens_locked_test`, and nothing else."""


def read_declaration(path: Path, shown: str | None = None) -> Declaration:
    """What the declaration at `path` says.

    `shown` is how an error names the file; `path` by default.
    """
    shown = shown or str(path)
    try:
        declaration = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as error:
        raise InvalidDeclaration(f"{shown} is not valid TOML: {error}") from error
    unknown = sorted(set(declaration) - set(KEYS))
    if unknown:
        raise InvalidDeclaration(
            f"{shown} has keys it does not know: {', '.join(unknown)}"
            f" (only {', '.join(KEYS)}; the name is the folder's)"
        )
    if "queued" not in declaration:
        raise InvalidDeclaration(f"{shown} does not say queued = true or queued = false")
    if not isinstance(declaration["queued"], bool):
        raise InvalidDeclaration(
            f"{shown}: queued must be a boolean, true or false, not {declaration['queued']!r}"
        )
    takes = declaration.get("required_takes", [])
    if (
        not isinstance(takes, list)
        or not all(isinstance(take, str) and take for take in takes)
        or len(set(takes)) != len(takes)
    ):
        raise InvalidDeclaration(
            f"{shown}: required_takes must be a list of distinct take IDs from the take "
            f"manifest, not {takes!r}"
        )
    opens = declaration.get("opens_locked_test", False)
    if not isinstance(opens, bool):
        raise InvalidDeclaration(
            f"{shown}: opens_locked_test must be a boolean, true or false, not {opens!r}"
        )
    return Declaration(declaration["queued"], tuple(takes), opens)


def required_takes(root: Path, name: str) -> tuple[str, ...]:
    """The takes the experiment `name` declares it reads; none when it has no
    readable `job.toml`."""
    declaration = experiment_folder(root, name) / DECLARATION_NAME
    if not declaration.is_file():
        return ()
    try:
        return read_declaration(declaration).required_takes
    except InvalidDeclaration:
        return ()


def _committed(root: Path, relative: str) -> bool:
    process = subprocess.run(
        ["git", "cat-file", "-e", f"HEAD:{relative}"], cwd=root, capture_output=True
    )
    return process.returncode == 0
