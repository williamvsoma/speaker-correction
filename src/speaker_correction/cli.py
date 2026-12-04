"""The `speaker-correction` command.

speaker-correction experiment <name> --device <device>
    Run experiments/<name>/run.py from this checkout and collect its result
    into results/<name>/. The same command on the desktop and the MacBook.

speaker-correction jobs run-one <name> --device <device>
    The job runner: run the pending experiment <name> with the command above
    and commit its result (ADR 0004, docs/agents/job-runner.md).

speaker-correction jobs list
    Every job declared by experiments/<name>/job.toml, in name order, with its
    state: pending, complete, not queued or invalid. Exits 1 if any is invalid.
"""

import argparse
import sys
from pathlib import Path

from speaker_correction.experiment import ExperimentFailed, run_experiment
from speaker_correction.jobs import JobFailed, checkout_root, run_one
from speaker_correction.queue import INVALID, declared_jobs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="speaker-correction")
    commands = parser.add_subparsers(dest="command", required=True)

    experiment = commands.add_parser(
        "experiment", help="run one experiment and collect its result into results/<name>/"
    )
    experiment.add_argument("name")
    experiment.add_argument("--device", required=True, help="cpu, cuda or mps")
    experiment.add_argument("--config", type=Path, help="default experiments/<name>/config.toml")
    experiment.add_argument("--output-dir", type=Path, help="default .runs/<name>")

    jobs = commands.add_parser("jobs", help="the job runner")
    job_commands = jobs.add_subparsers(dest="job_command", required=True)
    run = job_commands.add_parser(
        "run-one", help="run one pending experiment and commit its result"
    )
    run.add_argument("name")
    run.add_argument("--device", required=True, help="cpu, cuda or mps")
    job_commands.add_parser("list", help="list the declared jobs and their states")

    arguments = parser.parse_args(argv)
    try:
        if arguments.command == "experiment":
            result = run_experiment(
                arguments.name,
                arguments.device,
                root=Path.cwd(),
                config=arguments.config,
                output_dir=arguments.output_dir,
            )
            print(f"result collected: {result}")
        elif arguments.job_command == "list":
            return list_jobs(checkout_root(Path.cwd()))
        else:
            commit = run_one(arguments.name, arguments.device, root=checkout_root(Path.cwd()))
            print(f"result of {arguments.name} committed: {commit}")
    except (ExperimentFailed, JobFailed) as error:
        print(f"speaker-correction: {error}", file=sys.stderr)
        return 1
    return 0


def list_jobs(root: Path) -> int:
    jobs = declared_jobs(root)
    if not jobs:
        print("no jobs declared: no experiments/<name>/job.toml")
    width = max((len(job.name) for job in jobs), default=0)
    for job in jobs:
        line = f"{job.name:<{width}}  {job.state}"
        print(f"{line}: {job.problem}" if job.problem else line)
    return 1 if any(job.state == INVALID for job in jobs) else 0


if __name__ == "__main__":
    sys.exit(main())
