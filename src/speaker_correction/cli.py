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

speaker-correction stop show [--data-root <folder>]
speaker-correction stop clear --by William|agent --reason <why> [--data-root <folder>]
    The stop the level or capture guard latched (stop.json in the data folder):
    show it (exits 1 while one is latched), or clear it, as William or the
    collection agent, with a reason for the log and the next take's manifest.
    A clear plays nothing; the next take is asked for separately.

speaker-correction collect <plan.toml> --position <position> [--resume]
        [--data-root <folder>] [--manifest <rig/takes.toml>]
speaker-correction collect <plan.toml> --position <position> --resume
        --mics-moved --out-of-room --reply <William's reply>
        [--data-root <folder>] [--manifest <rig/takes.toml>]
speaker-correction collect <plan.toml> --status
        [--data-root <folder>] [--manifest <rig/takes.toml>]
    Run a take plan's unfinished takes in order at the mic position the mics are
    at now, each through the pre-check, the level guard (D-29) and the one-take
    path, and report each recorded take by its manifest ID (collection.py). It
    ends when the plan is complete (exit 0), when the next take needs the mics
    moved (exit 3), or at a take that failed: refused, guard refused, not saved,
    a latched stop (exit 1, naming the take and the stage). A started plan runs
    again only with --resume, from its first unfinished take. At a mic move the
    device is stopped, the plan is kept waiting for the move, and the report
    ends with the question the agent asks William. While it waits, every run
    is refused before a session opens until William's reply is given: the
    second form, at the awaited position, with --mics-moved and --out-of-room
    only when he has said both. A latched stop still needs `stop clear`.
    --status prints every planned take's last status, and the move it waits
    for, and plays nothing. The command cannot yet
    get the UMIK-1 calibration and device latency the level guard needs, and no
    audio device adapter is built, so a run refuses before a session opens and
    plays nothing.

speaker-correction runtime-reference [--output-dir <folder>]
    Write the reference files the Rust corrector is tested against (ADR 0002)
    into runtime/reference/linear/ of this checkout, or into --output-dir: a
    fixed generated stereo input, its four-path filter fixture with only
    left_to_left active, the Python system's output and their metadata.
"""

import argparse
import signal
import sys
from pathlib import Path

from speaker_correction import collection
from speaker_correction.collection import (
    MOVE,
    STOPPED,
    CollectionRefused,
    MoveConfirmation,
    NoAudioDevice,
    NoLevelGuard,
    PlanError,
    admit_run,
    collect,
    plan_status,
    read_plan,
    waiting_move,
)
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
from speaker_correction.stop_latch import (
    CLEARERS,
    STOP_FILE,
    ClearRefused,
    StopLatch,
    StopLatched,
)
from speaker_correction.takes import DATA_FOLDER, MANIFEST_PATH

RESERVE_QUIET = "reserve-quiet"
RELEASE_QUIET = "release-quiet"
DATA_ROOT_HELP = "the data folder holding the recorded takes (default ~/data/speaker-correction/)"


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

    stop_parser = commands.add_parser(
        "stop", help="show the latched stop, or clear it as William or the agent"
    )
    stop_commands = stop_parser.add_subparsers(dest="stop_command", required=True)
    stop_show = stop_commands.add_parser("show", help="show the latched stop; exit 1 if one is")
    stop_show.add_argument("--data-root", type=Path, help=DATA_ROOT_HELP)
    stop_clear = stop_commands.add_parser(
        "clear", help="clear the latched stop; this plays nothing"
    )
    stop_clear.add_argument("--by", required=True, choices=CLEARERS, help="who clears it")
    stop_clear.add_argument("--reason", help="why, for the log and the next take's manifest")
    stop_clear.add_argument("--data-root", type=Path, help=DATA_ROOT_HELP)

    collect_parser = commands.add_parser(
        "collect",
        help="run a take plan's unfinished takes in order at the current mic position",
    )
    collect_parser.add_argument("plan", type=Path, help="the take plan (TOML)")
    collect_parser.add_argument("--position", help="the mic position the mics are at now")
    collect_parser.add_argument(
        "--resume",
        action="store_true",
        help="go on with a started plan from its first unfinished take",
    )
    collect_parser.add_argument(
        "--mics-moved",
        action="store_true",
        help="William has replied that the mics are at --position (resuming after a move)",
    )
    collect_parser.add_argument(
        "--out-of-room",
        action="store_true",
        help="William has replied that he is out of the room (resuming after a move)",
    )
    collect_parser.add_argument(
        "--reply", help="William's reply, in his words, for the plan's status (after a move)"
    )
    collect_parser.add_argument(
        "--status", action="store_true", help="print each planned take's status; play nothing"
    )
    collect_parser.add_argument("--data-root", type=Path, help=DATA_ROOT_HELP)
    collect_parser.add_argument(
        "--manifest", type=Path, help="the take manifest (default rig/takes.toml of this checkout)"
    )

    arguments = parser.parse_args(argv)

    if arguments.command == "collect":
        if not arguments.status and not arguments.position:
            collect_parser.error("a run needs --position, the mic position the mics are at now")
        return collect_command(arguments)

    if arguments.command == "stop":
        if arguments.stop_command == "clear" and not (arguments.reason or "").strip():
            stop_clear.error("a stop is cleared with --reason, for the log and the manifest")
        return stop_command(arguments)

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


def collect_command(arguments: argparse.Namespace) -> int:
    """The collect command: run a take plan, or print its status."""
    data_root = arguments.data_root or DATA_FOLDER
    manifest = arguments.manifest or MANIFEST_PATH
    try:
        plan = read_plan(arguments.plan)
        if arguments.status:
            for status in plan_status(plan, manifest=manifest, data_folder=data_root):
                line = f"{status.take_id}  {status.state}  at {status.position}"
                if status.stage:
                    line += f"  ({status.stage}): {status.message}"
                print(line)
            waiting = waiting_move(plan, data_folder=data_root)
            if waiting is not None:
                print(
                    f"waiting for William to move the mics to {waiting.position} for "
                    f"{waiting.take_id}; playback stopped at {waiting.since}"
                )
            return 0
        moved = None
        if arguments.mics_moved or arguments.out_of_room or arguments.reply is not None:
            moved = MoveConfirmation(
                position=arguments.position,
                mics_moved=arguments.mics_moved,
                out_of_room=arguments.out_of_room,
                reply=arguments.reply or "",
            )
        # A run the plan's state refuses (a mic move not yet confirmed, ...) opens nothing.
        admit_run(
            plan,
            position=arguments.position,
            resume=arguments.resume,
            moved=moved,
            manifest=manifest,
            data_folder=data_root,
        )
        guard = collection.command_guard()
        report = collect(
            plan,
            position=arguments.position,
            session=collection.open_session(),
            guard=guard,
            resume=arguments.resume,
            moved=moved,
            manifest=manifest,
            data_folder=data_root,
            progress=print,
        )
    except (PlanError, CollectionRefused, NoLevelGuard, NoAudioDevice) as error:
        print(f"speaker-correction: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("speaker-correction: interrupted; completed takes are kept", file=sys.stderr)
        return 130
    print(report.summary())
    if report.outcome == STOPPED:
        return 1
    return 3 if report.outcome == MOVE else 0


def stop_command(arguments: argparse.Namespace) -> int:
    """`stop show` and `stop clear`, on the stop latched in the data folder."""
    data_root = arguments.data_root or DATA_FOLDER
    latch = StopLatch(data_root / STOP_FILE)
    if arguments.stop_command == "show":
        try:
            stop = latch.stop()
        except StopLatched as error:
            print(f"stopped: {error}")
            return 1
        if stop is None:
            print(f"no stop is latched in {latch.path}")
            return 0
        print(f"stopped: {stop}")
        return 1
    try:
        clearance = latch.clear(by=arguments.by, reason=arguments.reason)
    except ClearRefused as error:
        print(f"speaker-correction: {error}", file=sys.stderr)
        return 1
    print(
        f"cleared by {clearance.by} ({clearance.reason}): {clearance.stop}. Nothing plays "
        f"until the next take is asked for."
    )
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
