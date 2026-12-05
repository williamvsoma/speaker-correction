"""The `speaker-correction` command.

speaker-correction experiment <name> --device <device>
    Run experiments/<name>/run.py from this checkout and collect its result
    into results/<name>/, or leave it in --output-dir. The same command on the
    desktop and by hand on the MacBook. It commits nothing. An experiment whose
    job.toml names required_takes is given --data-root, the data folder
    (default ~/data/speaker-correction/).

speaker-correction experiment reserve-quiet --session <id>
speaker-correction experiment release-quiet --session <id>
    A collection session holds this checkout quiet: while the reservation is
    held no experiment starts (ADR 0004, Quiet).

speaker-correction jobs run-one <name> --device <device> [--data-root <folder>]
    The job runner: run the pending experiment <name> with the command above
    and commit its result (ADR 0004, docs/agents/job-runner.md).

speaker-correction jobs serve --device <device> [--interval <seconds>] [--data-root <folder>]
    The job runner serving the queue: run the pending jobs one at a time,
    bringing the checkout up to date with its tracked branch and pushing the
    results between jobs, until stopped with Ctrl-C. A job naming takes waits
    until they are in the data folder.

speaker-correction jobs list [--data-root <folder>]
    The job runner owning this checkout, if any, and every job declared by
    experiments/<name>/job.toml, in name order, with its state: pending,
    running, complete, waiting, refused, failed, not queued or invalid. Exits 1
    if any is invalid or refused.

speaker-correction simulate [--effort-lambda <λ>]
    Fit a linear corrector to a simulated room and print its held-out error.
    --effort-lambda charges the fit for the drive it sends to the simulated
    speaker (the effort penalty, P-01); the default 0 charges nothing.

speaker-correction neighbour-check <take-id> --criteria <file> [--role <role>]
        [--output-dir <folder>] [--data-root <folder>] [--manifest <file>]
    The P-17 check on one long take named by its manifest ID: predict each
    interior marker from its two neighbours, judge the sweep spacing against
    the acceptance criteria (a TOML file: name, [[band]] low_hz, high_hz,
    max_discrepancy_db) and write results/neighbour-check/<take-id>.json of
    this checkout, or into --output-dir. It prints whether a five-minute take is
    requested (a measured failure at a longer spacing) or the interval that
    passed. Every long take is checked with it.

speaker-correction runtime-reference [--output-dir <folder>]
    Write the reference files the Rust corrector is tested against (ADR 0002)
    into runtime/reference/linear/ of this checkout, or into --output-dir: one
    folder per fixture (left_to_left, right_to_right, left_to_right,
    right_to_left, combined), each with a fixed generated stereo input, its four-path filter,
    the Python system's output and their metadata.
"""

import argparse
import signal
import sys
from pathlib import Path

from speaker_correction.devices import DEVICES, DeviceUnavailable
from speaker_correction.experiment import ExperimentFailed, run_experiment
from speaker_correction.jobs import JobFailed, checkout_root, run_one, serve
from speaker_correction.queue import INVALID, REFUSED, declared_jobs, required_takes
from speaker_correction.quiet import QuietRefused, QuietReserved, release, reserve
from speaker_correction.readiness import resolve_data_root
from speaker_correction.runner import RunnerBusy, runner_status
from speaker_correction.runtime_reference import FOLDER, write_reference
from speaker_correction.simulation import (
    SAMPLE_RATE,
    fit_linear,
    generate_input,
    generate_room,
    held_out_error,
)
from speaker_correction.sweep_spacing import check_long_take_neighbours, read_spacing_criteria

NEIGHBOUR_CHECK = Path("results") / "neighbour-check"
RESERVE_QUIET = "reserve-quiet"
RELEASE_QUIET = "release-quiet"
DATA_ROOT_HELP = (
    "the data folder holding the recorded takes (default ~/data/speaker-correction/)"
)


SIMULATE_LOOKAHEAD = 2048
SIMULATE_LOOKBACK = 2047
"""The simulate command's short filter, in samples: 4,096 taps, about 85 ms at
48 kHz, quick to fit on the CPU. The 500 ms starting lookback is
`fit_linear`'s own default."""


def simulate(seed: int, seconds: float, sample_rate: int, effort_lambda: float = 0.0) -> float:
    """Fit a linear corrector to a simulated room on one generated input and return
    its error on another (ADR 0001, P-09), charging `effort_lambda` for drive."""
    room = generate_room(seed=seed, sample_rate=sample_rate)
    frames = round(seconds * sample_rate)
    corrector = fit_linear(
        room,
        generate_input(seed=seed + 1, frames=frames),
        lookback_ms=SIMULATE_LOOKBACK * 1000 / sample_rate,
        lookahead_ms=SIMULATE_LOOKAHEAD * 1000 / sample_rate,
        sample_rate_hz=sample_rate,
        effort_lambda=effort_lambda,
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
    experiment.add_argument("--data-root", type=Path, help=DATA_ROOT_HELP)

    jobs = commands.add_parser("jobs", help="the job runner")
    job_commands = jobs.add_subparsers(dest="job_command", required=True)
    run = job_commands.add_parser(
        "run-one", help="run one pending experiment and commit its result"
    )
    run.add_argument("name")
    run.add_argument("--device", required=True, choices=DEVICES, help="cpu, cuda or mps")
    run.add_argument("--data-root", type=Path, help=DATA_ROOT_HELP)
    serve_parser = job_commands.add_parser(
        "serve", help="run the pending jobs one at a time until stopped"
    )
    serve_parser.add_argument("--device", required=True, choices=DEVICES, help="cpu, cuda or mps")
    serve_parser.add_argument(
        "--interval",
        type=float,
        default=60.0,
        help="seconds between looks at the tracked branch while no job is pending (default 60)",
    )
    serve_parser.add_argument("--data-root", type=Path, help=DATA_ROOT_HELP)
    list_parser = job_commands.add_parser(
        "list", help="list the runner, the declared jobs and their states"
    )
    list_parser.add_argument("--data-root", type=Path, help=DATA_ROOT_HELP)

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

    reference_parser = commands.add_parser(
        "runtime-reference",
        help="write the reference files the Rust corrector is tested against",
    )
    reference_parser.add_argument(
        "--output-dir", type=Path, help=f"default {FOLDER}/ of this checkout"
    )

    neighbour_parser = commands.add_parser(
        "neighbour-check",
        help="check one long take's sweep spacing from its neighbour predictions (P-17)",
    )
    neighbour_parser.add_argument("take_id", help="the long take's ID in the take manifest")
    neighbour_parser.add_argument(
        "--criteria", type=Path, required=True, help="the acceptance criteria, a TOML file"
    )
    neighbour_parser.add_argument(
        "--role", default="timing", help="the input the markers are read from (default timing)"
    )
    neighbour_parser.add_argument(
        "--output-dir", type=Path, help=f"default {NEIGHBOUR_CHECK}/ of this checkout"
    )
    neighbour_parser.add_argument("--data-root", type=Path, help=DATA_ROOT_HELP)
    neighbour_parser.add_argument(
        "--manifest", type=Path, help="the take manifest (default rig/takes.toml of this checkout)"
    )

    arguments = parser.parse_args(argv)

    if arguments.command == "neighbour-check":
        return neighbour_check(arguments)

    if arguments.command == "runtime-reference":
        folder = arguments.output_dir or _root() / FOLDER
        for path in write_reference(folder):
            print(f"written: {path}")
        return 0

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
            # Only an experiment on recorded takes is told where they are.
            reads_takes = bool(required_takes(root, arguments.name))
            result = run_experiment(
                arguments.name,
                arguments.device,
                root=root,
                config=arguments.config,
                output_dir=arguments.output_dir,
                data_root=resolve_data_root(arguments.data_root) if reads_takes else None,
            )
            print(f"result written: {result}")
        elif arguments.job_command == "list":
            return list_jobs(checkout_root(Path.cwd()), data_root=arguments.data_root)
        elif arguments.job_command == "serve":
            if not 0 < arguments.interval < float("inf"):
                serve_parser.error(f"--interval must be positive, not {arguments.interval}")
            _stop_on_terminate()
            serve(
                arguments.device,
                root=checkout_root(Path.cwd()),
                interval=arguments.interval,
                data_root=arguments.data_root,
            )
        else:
            _stop_on_terminate()
            commit = run_one(
                arguments.name, arguments.device, root=root, data_root=arguments.data_root
            )
            print(f"result of {arguments.name} committed: {commit}")
    except (
        ExperimentFailed,
        JobFailed,
        DeviceUnavailable,
        QuietReserved,
        QuietRefused,
        RunnerBusy,
    ) as error:
        print(f"speaker-correction: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("speaker-correction: stopped; no result collected", file=sys.stderr)
        return 130
    return 0


def neighbour_check(arguments: argparse.Namespace) -> int:
    """Run the neighbour check on one long take and print its verdict."""
    root = _root()
    try:
        criteria = read_spacing_criteria(arguments.criteria)
        spacing, path = check_long_take_neighbours(
            arguments.take_id,
            criteria,
            role=arguments.role,
            results_folder=arguments.output_dir or root / NEIGHBOUR_CHECK,
            manifest=arguments.manifest or root / "rig" / "takes.toml",
            data_folder=resolve_data_root(arguments.data_root),
        )
    except (OSError, ValueError, LookupError) as error:
        print(f"speaker-correction: {error}", file=sys.stderr)
        return 1
    print(
        f"{spacing.take_id}: {spacing.verdict} at {spacing.interval_s / 60:g}-minute spacing "
        f"(neighbours {spacing.neighbour_span_s / 60:g} minutes apart), "
        f"{spacing.checked} of {spacing.interior} interior markers checked, "
        f"criteria {criteria.name!r}"
    )
    for reason in spacing.reasons:
        print(f"  {reason}")
    if spacing.follow_up_requested:
        print("a five-minute take is requested")
    if spacing.sweep_interval_minutes is not None:
        print(f"passing interval: {spacing.sweep_interval_minutes:g} minutes")
    print(f"written: {path}")
    return 0


def _root() -> Path:
    """The top of the checkout holding the current folder, so a run and a
    reservation started anywhere in it meet; the current folder outside Git."""
    try:
        return checkout_root(Path.cwd())
    except JobFailed:
        return Path.cwd()


def _stop_on_terminate() -> None:
    """A runner stopped by SIGTERM (kill, systemctl stop) stops as on Ctrl-C:
    its experiment is stopped and nothing is collected or committed."""

    def interrupt(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)


def list_jobs(root: Path, data_root: Path | None = None) -> int:
    runner = runner_status(root)
    if runner is None:
        print("runner: none")
    else:
        doing = f"running {runner.job}" if runner.job else "between jobs"
        print(
            f"runner: jobs {runner.command} on {runner.device}, process {runner.pid}, "
            f"since {runner.started_at}, {doing}"
        )
    jobs = declared_jobs(root, data_folder=resolve_data_root(data_root))
    if not jobs:
        print("no jobs declared: no experiments/<name>/job.toml")
    width = max((len(job.name) for job in jobs), default=0)
    for job in jobs:
        state = "running" if runner is not None and runner.job == job.name else job.state
        line = f"{job.name:<{width}}  {state}"
        print(f"{line}: {job.problem}" if job.problem else line)
    return 1 if any(job.state in (INVALID, REFUSED) for job in jobs) else 0


if __name__ == "__main__":
    sys.exit(main())
