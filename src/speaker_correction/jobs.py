"""The job runner's first host path: run one named pending experiment and commit
its result (ADR 0004).

The runner works in an ordinary Git checkout on the Linux desktop, outside any
Sandcastle sandbox. It runs the same `uv run speaker-correction experiment`
command William runs by hand, and when that leaves `results/<name>/result.json`
it commits the result and the plot beside it, and nothing else. Pushing the
commit to the branch Sandcastle reads is described in `docs/agents/job-runner.md`.
"""

import shutil
import subprocess
from pathlib import Path

from speaker_correction.experiment import PLOT_NAMES, RESULT_NAME, result_folder
from speaker_correction.queue import INVALID, job_state


class JobFailed(RuntimeError):
    """The job did not finish with a result, so nothing was committed."""


def experiment_command(name: str, device: str) -> list[str]:
    """The command the runner dispatches, the same one William can type."""
    return ["uv", "run", "speaker-correction", "experiment", name, "--device", device]


def checkout_root(start: Path) -> Path:
    """The top of the Git checkout holding `start`."""
    return Path(_git(Path(start), "rev-parse", "--show-toplevel"))


def run_one(name: str, device: str, *, root: Path) -> str:
    """Run the pending experiment `name` in the checkout at `root` and commit its result.

    Returns the commit's hash. Raises `JobFailed`, with no commit made, when the
    experiment already has a result (it is not pending), its queue declaration
    `job.toml` is invalid, it does not finish with a result,
    or its result cannot be committed, in which case the collected result is
    removed again so the experiment stays pending.
    """
    root = Path(root).resolve()
    results = result_folder(root, name)
    result = results / RESULT_NAME
    if result.exists():
        raise JobFailed(f"experiment {name!r} is not pending: {result} already exists")
    job = job_state(root, name)
    if job.state == INVALID:
        raise JobFailed(f"experiment {name!r} is invalid and is not launched: {job.problem}")

    process = subprocess.run(experiment_command(name, device), cwd=root)
    if process.returncode != 0 or not result.is_file():
        raise JobFailed(
            f"experiment {name!r} did not finish (status {process.returncode}); no result committed"
        )

    paths = [str(p.relative_to(root)) for p in (results / plot for plot in PLOT_NAMES)]
    paths = [p for p in paths if (root / p).is_file()] + [str(result.relative_to(root))]
    try:
        _git(root, "add", "--", *paths)
        # Naming the paths commits only them, whatever else is staged in the checkout.
        _git(root, "commit", "--quiet", "-m", f"Result of experiment {name}", "--", *paths)
    except JobFailed as error:
        # Without a commit the result must not stay behind: the experiment is
        # pending again and the next run starts it afresh.
        subprocess.run(["git", "reset", "-q", "--", *paths], cwd=root, capture_output=True)
        shutil.rmtree(results, ignore_errors=True)
        raise JobFailed(f"experiment {name!r} result not committed: {error}") from error
    return _git(root, "rev-parse", "HEAD")


def _git(root: Path, *arguments: str) -> str:
    process = subprocess.run(["git", *arguments], cwd=root, capture_output=True, text=True)
    if process.returncode != 0:
        raise JobFailed(f"git {' '.join(arguments)} failed: {process.stderr.strip()}")
    return process.stdout.strip()
