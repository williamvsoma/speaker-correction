"""The job runner's queue: experiments declared by `experiments/<name>/job.toml` (ADR 0004).

A queue declaration sits beside the experiment's `run.py` and `config.toml` and
holds one key, an explicit boolean:

    queued = true

The job's name is the folder's name. Each declared job is in one state:

- pending: queued, and `results/<name>/result.json` is not committed;
- complete: `results/<name>/result.json` is committed at HEAD;
- not queued: `queued = false`;
- failed: queued, without a committed result, and its last run failed in the
  experiment folder committed now (`runner.failure`). `serve` does not launch
  it again until the folder changes or the record is removed;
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
from speaker_correction.runner import failure

DECLARATION_NAME = "job.toml"

PENDING = "pending"
COMPLETE = "complete"
NOT_QUEUED = "not queued"
FAILED = "failed"
INVALID = "invalid"


@dataclass(frozen=True)
class Job:
    name: str
    state: str
    problem: str = ""
    """Why the job is invalid or failed; empty otherwise."""


def declared_jobs(root: Path) -> list[Job]:
    """Every job declared under `experiments/` in the checkout at `root`, by name."""
    experiments = Path(root) / "experiments"
    if not experiments.is_dir():
        return []
    names = sorted(
        folder.name
        for folder in experiments.iterdir()
        if folder.is_dir() and (folder / DECLARATION_NAME).is_file()
    )
    return [job_state(root, name) for name in names]


def pending_jobs(root: Path) -> list[Job]:
    """The jobs the runner may launch, in name order."""
    return [job for job in declared_jobs(root) if job.state == PENDING]


def job_state(root: Path, name: str) -> Job:
    """The state of the job `name`, declared or not.

    An experiment without a `job.toml` is reported as not queued.
    """
    root = Path(root)
    folder = experiment_folder(root, name)
    declaration = folder / DECLARATION_NAME
    if not declaration.is_file():
        return Job(name, NOT_QUEUED)
    try:
        queued = read_declaration(declaration, shown=f"experiments/{name}/{DECLARATION_NAME}")
    except InvalidDeclaration as error:
        return Job(name, INVALID, str(error))
    for needed in ("run.py", "config.toml"):
        if not (folder / needed).is_file():
            return Job(name, INVALID, f"experiments/{name}/{needed} does not exist")

    result = result_folder(root, name) / RESULT_NAME
    relative = result.relative_to(root).as_posix()
    if _committed(root, relative):
        return Job(name, COMPLETE)
    if result.exists():
        return Job(name, INVALID, f"{relative} exists but is not committed")
    if not queued:
        return Job(name, NOT_QUEUED)
    reason = failure(root, name)
    if reason is not None:
        return Job(name, FAILED, reason)
    return Job(name, PENDING)


class InvalidDeclaration(ValueError):
    """A `job.toml` that does not hold exactly an explicit `queued` boolean."""


def read_declaration(path: Path, shown: str | None = None) -> bool:
    """Whether the declaration at `path` queues its experiment.

    `shown` is how an error names the file; `path` by default.
    """
    shown = shown or str(path)
    try:
        declaration = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as error:
        raise InvalidDeclaration(f"{shown} is not valid TOML: {error}") from error
    unknown = sorted(set(declaration) - {"queued"})
    if unknown:
        raise InvalidDeclaration(
            f"{shown} has keys it does not know: {', '.join(unknown)}"
            " (only queued; the name is the folder's)"
        )
    if "queued" not in declaration:
        raise InvalidDeclaration(f"{shown} does not say queued = true or queued = false")
    if not isinstance(declaration["queued"], bool):
        raise InvalidDeclaration(
            f"{shown}: queued must be a boolean, true or false, not {declaration['queued']!r}"
        )
    return declaration["queued"]


def _committed(root: Path, relative: str) -> bool:
    process = subprocess.run(
        ["git", "cat-file", "-e", f"HEAD:{relative}"], cwd=root, capture_output=True
    )
    return process.returncode == 0
