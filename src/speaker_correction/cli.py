"""The `speaker-correction` command.

speaker-correction experiment <name> --device <device>
    Run experiments/<name>/run.py from this checkout and collect its result
    into results/<name>/, or leave it in --output-dir. The same command on the
    desktop and by hand on the MacBook. It commits nothing.

speaker-correction experiment reserve-quiet --session <id>
speaker-correction experiment release-quiet --session <id>
    A collection session holds this checkout quiet: while the reservation is
    held no experiment starts (ADR 0004, Quiet).

speaker-correction jobs run-one <name> --device <device>
    The job runner: run the pending experiment <name> with the command above
    and commit its result (ADR 0004, docs/agents/job-runner.md).

speaker-correction jobs list
    Every job declared by experiments/<name>/job.toml, in name order, with its
    state: pending, complete, not queued or invalid. Exits 1 if any is invalid.

speaker-correction simulate [--effort-lambda <λ>]
    Fit a linear corrector to a simulated room and print its held-out error.
    --effort-lambda charges the fit for the drive it sends to the simulated
    speaker (the effort penalty, P-01); the default 0 charges nothing.
"""

import argparse
import sys
from pathlib import Path

from speaker_correction.devices import DEVICES, DeviceUnavailable
from speaker_correction.experiment import ExperimentFailed, run_experiment
from speaker_correction.jobs import JobFailed, checkout_root, run_one
from speaker_correction.queue import INVALID, declared_jobs
from speaker_correction.quiet import QuietRefused, QuietReserved, release, reserve
from speaker_correction.simulation import (
    SAMPLE_RATE,
    fit_linear,
    generate_input,
    held_out_error,
    simulate_room,
)

RESERVE_QUIET = "reserve-quiet"
RELEASE_QUIET = "release-quiet"


def simulate(seed: int, seconds: float, sample_rate: int, effort_lambda: float = 0.0) -> float:
    """Fit a linear corrector to a simulated room on one generated input and return
    its error on another (ADR 0001, P-09), charging `effort_lambda` for drive."""
    room = simulate_room(seed=seed, sample_rate=sample_rate)
    frames = round(seconds * sample_rate)
    corrector = fit_linear(
        room, generate_input(seed=seed + 1, frames=frames), effort_lambda=effort_lambda
    )
    return held_out_error(room, corrector, generate_input(seed=seed + 2, frames=frames))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="speaker-correction")
    commands = parser.add_subparsers(dest="command", required=True)

    experiment = commands.add_parser(
        "experiment",
        help="run one experiment, or reserve or release quiet for a collection session",
        description="speaker-correction experiment <name> --device <device> | "
        f"experiment {RESERVE_QUIET} --session <id> | experiment {RELEASE_QUIET} --session <id>",
    )
    experiment.add_argument("name", help=f"the experiment, or {RESERVE_QUIET} or {RELEASE_QUIET}")
    experiment.add_argument("--device", choices=DEVICES, help="cpu, cuda or mps")
    experiment.add_argument("--config", type=Path, help="default experiments/<name>/config.toml")
    experiment.add_argument(
        "--output-dir",
        type=Path,
        help="leave result.json and the plot here instead of collecting them into results/<name>/",
    )
    experiment.add_argument("--session", help="the collection session's id, for the quiet commands")

    jobs = commands.add_parser("jobs", help="the job runner")
    job_commands = jobs.add_subparsers(dest="job_command", required=True)
    run = job_commands.add_parser(
        "run-one", help="run one pending experiment and commit its result"
    )
    run.add_argument("name")
    run.add_argument("--device", required=True, choices=DEVICES, help="cpu, cuda or mps")
    job_commands.add_parser("list", help="list the declared jobs and their states")

    simulate_parser = commands.add_parser(
        "simulate",
        help="fit a linear corrector to a simulated room and print its held-out error",
    )
    simulate_parser.add_argument("--seed", type=int, default=0, help="the room's seed")
    simulate_parser.add_argument(
        "--seconds", type=float, default=2.0, help="length of the fitting and held-out inputs"
    )
    simulate_parser.add_argument("--sample-rate", type=int, default=SAMPLE_RATE)
    simulate_parser.add_argument(
        "--effort-lambda",
        type=float,
        default=0.0,
        help="weight of the effort penalty on drive; caps boost at 1 / (2 sqrt(λ)) (default 0)",
    )

    arguments = parser.parse_args(argv)

    if arguments.command == "simulate":
        if not 0 < arguments.seconds < float("inf"):
            simulate_parser.error(f"--seconds must be positive and finite, not {arguments.seconds}")
        if arguments.sample_rate <= 0:
            simulate_parser.error(f"--sample-rate must be positive, not {arguments.sample_rate}")
        try:
            error = simulate(
                arguments.seed, arguments.seconds, arguments.sample_rate, arguments.effort_lambda
            )
        except ValueError as problem:
            simulate_parser.error(str(problem))
        print(f"held_out_mse {error:.6e}")
        return 0

    quiet_command = arguments.command == "experiment" and arguments.name in (
        RESERVE_QUIET,
        RELEASE_QUIET,
    )
    if quiet_command and arguments.session is None:
        experiment.error(f"{arguments.name} needs --session <id>")
    if arguments.command == "experiment" and not quiet_command and arguments.device is None:
        experiment.error("an experiment needs --device cpu, cuda or mps")

    try:
        root = _root()
        if quiet_command and arguments.name == RESERVE_QUIET:
            reserve(root, arguments.session)
            print(f"quiet reserved for collection session {arguments.session}")
        elif quiet_command:
            if release(root, arguments.session):
                print(f"quiet released by collection session {arguments.session}")
            else:
                print("no quiet reservation was held")
        elif arguments.command == "experiment":
            result = run_experiment(
                arguments.name,
                arguments.device,
                root=root,
                config=arguments.config,
                output_dir=arguments.output_dir,
            )
            print(f"result written: {result}")
        elif arguments.job_command == "list":
            return list_jobs(checkout_root(Path.cwd()))
        else:
            commit = run_one(arguments.name, arguments.device, root=root)
            print(f"result of {arguments.name} committed: {commit}")
    except (
        ExperimentFailed,
        JobFailed,
        DeviceUnavailable,
        QuietReserved,
        QuietRefused,
    ) as error:
        print(f"speaker-correction: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("speaker-correction: stopped; no result collected", file=sys.stderr)
        return 130
    return 0


def _root() -> Path:
    """The top of the checkout holding the current folder, so a run and a
    reservation started anywhere in it meet; the current folder outside Git."""
    try:
        return checkout_root(Path.cwd())
    except JobFailed:
        return Path.cwd()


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
