"""The experiment command: run one experiment's script and collect its result (ADR 0004).

An experiment lives in `experiments/<name>/`: a script `run.py` and its normal
configuration `config.toml`. The script is called with `--config`, `--output-dir`
and `--device`, and writes into the output directory a `result.json` holding at
least `name` (the experiment's name) and `metrics` (an object), and optionally a
plot, `plot.png` or `plot.svg`. Anything else it writes, a checkpoint say, stays
in the output directory.

Only a run that exits with status 0 and leaves a complete `result.json` is
collected: the plot and then `result.json` are copied to `results/<name>/`.
`results/<name>/result.json` is the completion file, so a failed or incomplete
run leaves none. The same command runs on the desktop under the job runner and
by hand on the MacBook.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

RESULT_NAME = "result.json"
PLOT_NAMES = ("plot.png", "plot.svg")
RUNS_FOLDER = ".runs"
"""Where a run writes by default, under the checkout. Git ignores it."""


class ExperimentFailed(RuntimeError):
    """The experiment did not finish with a complete result, so none was collected."""


def experiment_folder(root: Path, name: str) -> Path:
    return Path(root) / "experiments" / name


def result_folder(root: Path, name: str) -> Path:
    return Path(root) / "results" / name


def run_experiment(
    name: str,
    device: str,
    *,
    root: Path,
    config: Path | None = None,
    output_dir: Path | None = None,
) -> Path:
    """Run `experiments/<name>/run.py` from the checkout at `root` and collect its result.

    Returns the path of the collected `results/<name>/result.json`. Raises
    `ExperimentFailed` when the script is missing, exits with an error, or leaves
    no complete result; nothing is then written under `results/<name>/`.
    """
    root = Path(root).resolve()
    script = experiment_folder(root, name) / "run.py"
    if not script.is_file():
        raise ExperimentFailed(
            f"experiment {name!r} has no script: experiments/{name}/run.py does not exist"
        )
    config = Path(config) if config is not None else experiment_folder(root, name) / "config.toml"
    if not config.is_file():
        raise ExperimentFailed(f"experiment {name!r} has no config: {config} does not exist")
    output_dir = Path(output_dir) if output_dir is not None else root / RUNS_FOLDER / name

    # A result left by an earlier run must not pass for this one's.
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)

    process = subprocess.run(
        [
            sys.executable,
            str(script),
            "--config",
            str(config),
            "--output-dir",
            str(output_dir),
            "--device",
            device,
        ],
        cwd=root,
    )
    if process.returncode != 0:
        raise ExperimentFailed(
            f"experiment {name!r} exited with status {process.returncode}; no result collected"
        )
    _check_result(name, output_dir / RESULT_NAME)
    return _collect(output_dir, result_folder(root, name))


def _check_result(name: str, path: Path) -> None:
    if not path.is_file():
        raise ExperimentFailed(f"experiment {name!r} wrote no {RESULT_NAME} in {path.parent}")
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise ExperimentFailed(
            f"experiment {name!r} wrote a {RESULT_NAME} that is not JSON: {error}"
        ) from error
    if not isinstance(result, dict):
        raise ExperimentFailed(f"experiment {name!r} wrote a {RESULT_NAME} that is not an object")
    if result.get("name") != name:
        raise ExperimentFailed(
            f"experiment {name!r} wrote a {RESULT_NAME} named {result.get('name')!r}"
        )
    if not isinstance(result.get("metrics"), dict):
        raise ExperimentFailed(f"experiment {name!r} wrote a {RESULT_NAME} without metrics")


def _collect(output_dir: Path, results: Path) -> Path:
    """Copy the plot, then the result last, so the completion file appears only
    once everything beside it is in place."""
    results.mkdir(parents=True, exist_ok=True)
    for plot in PLOT_NAMES:
        if (output_dir / plot).is_file():
            shutil.copyfile(output_dir / plot, results / plot)
        elif (results / plot).exists():
            (results / plot).unlink()
    destination = results / RESULT_NAME
    partial = results / (RESULT_NAME + ".partial")
    shutil.copyfile(output_dir / RESULT_NAME, partial)
    os.replace(partial, destination)
    return destination
