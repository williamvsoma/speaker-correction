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

speaker-correction jobs pause --holder <id> [--timeout <seconds>]
speaker-correction jobs resume --holder <id>
    A collection session pauses the job runner of this checkout (ADR 0004,
    Quiet): no experiment starts while any hold remains, and a job running is
    stopped and stays pending. pause exits 0 only once no experiment runs, and
    says whether this holder paused the runner or it was already paused; 3 when
    quiet is not confirmed (the hold stays). resume releases only this holder's
    hold and is safe to repeat. A hold never expires.

speaker-correction desktop pause --session <id> [--runner <checkout>] [--sandcastle <checkout>]
        [--timeout <seconds>] [--wait <seconds>]
speaker-correction desktop resume --session <id> [--state -] [--runner <checkout>]
        [--sandcastle <checkout>]
    Run on the desktop over SSH by the collection program (ADR 0004, Quiet):
    pause the job runner and then Sandcastle for a collection session, or
    release what the session holds on them (desktop.py). Each prints one JSON
    object on standard output giving each worker's state: for pause acquired,
    already_paused or failed with the reason; for resume resumed, left_paused,
    not_held or failed. pause exits 0 once both are confirmed paused with no
    work of either running, 3 when every pause stands but one is not confirmed
    yet, 1 otherwise; resume exits 1 when a worker fails to resume. Nothing is
    rolled back on a failure, a dropped connection leaves the pause held, and
    resume is safe to repeat. --state - reads the pause reply on standard input.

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

speaker-correction collect <plan.toml> --position <position> --session <id> [--resume]
        [--desktop-host <host>] [--desktop-verified <answer>]
        [--data-root <folder>] [--manifest <rig/takes.toml>]
speaker-correction collect <plan.toml> --position <position> --session <id> --resume
        --mics-moved --out-of-room --reply <William's reply>
        [--desktop-host <host>] [--desktop-verified <answer>]
        [--data-root <folder>] [--manifest <rig/takes.toml>]
speaker-correction collect <plan.toml> --status
        [--data-root <folder>] [--manifest <rig/takes.toml>]
    Run a take plan's unfinished takes in order at the mic position the mics are
    at now, each through the pre-check, the level guard (D-29) and the one-take
    path, each after its wake step (the wake signal on both speakers, the wait
    and an awake check on each, from the wake.* keys in rig/measured.toml), and
    report each recorded take by its manifest ID (collection.py). It ends when
    the plan is complete (exit 0), when the next take needs the mics moved
    (exit 3), or at a take that failed: refused, guard refused, wake settings
    missing, a speaker asleep, not saved, a latched stop (exit 1, naming the
    take and the stage). A started plan runs again only with --resume, from its
    first unfinished take. Before the first take the session is admitted
    (admission.py, ADR 0004): the MacBook's quiet reservation and the desktop
    pause over SSH. Unless both desktop workers are confirmed paused, or
    --desktop-verified gives William's answer 'desktop quiet verified:
    <services>' naming each unconfirmed one, it prints a question for William
    and exits 4, playing nothing. An answer counts once, for the question it
    answers. Once the plan is complete the session ends (session end, below):
    exit 0 when everything is released, 5 when something is still held, named.
    At a mic move the device is stopped, the plan is
    kept waiting for the move, and the report ends with the question the agent
    asks William. While it waits, every run is refused before a session opens
    until William's reply is given: the second form, at the awaited position,
    with --mics-moved and --out-of-room only when he has said both. A latched
    stop still needs `stop clear`. --status prints every planned take's last
    status, and the move it waits for, and plays nothing. The command cannot yet
    get the UMIK-1 calibration and device latency the level guard needs, and no
    audio device adapter is built, so a run refuses before a session opens and
    plays nothing.

speaker-correction session end --session <id> --outcome completed|cancelled|failed
        [--desktop-host <host>] [--data-root <folder>]
    End a collection session once playback and capture have ended
    (session_end.py, ADR 0004): run `desktop resume` over SSH for what the
    session's record (sessions/<id>.json) says it may hold on the desktop, and
    release its quiet reservation in this checkout. collect ends a completed
    plan's session itself; a mic move or a latched stop keeps everything held.
    The agent ends a cancelled session, and a failed one, a start never
    admitted among them. Prints each worker resumed, left_paused, not_held, or
    failed / unreachable / ambiguous and still held, named with the reason;
    exits 1 while anything is held. Safe to repeat: it asks the desktop again
    only for what is still held. An ended session is not admitted again.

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
    into runtime/reference/ of this checkout, or into --output-dir. linear/
    holds one folder per fixture (left_to_left, right_to_right, left_to_right,
    right_to_left, combined), each with a fixed generated stereo input, its
    four-path filter, the Python system's output and their metadata. timing/
    holds one folder per timing case (zero_lookahead, left_delayed,
    right_delayed): the same files, with the lookahead and the time alignment
    applied. streaming/ holds one input with its four unequal paths and
    the whole-file output of it and its tail, for the core fed in blocks.
    speaker-gain/ holds the same input and paths, and the output of the
    corrector with unequal speaker gains around a stand-in residual.
    bypass/ holds one volume-adjusted input with its corrected and
    uncorrected output, and a stream switched off and on again.
    recent-power/ holds an input whose channels differ, each speaker's power
    history as the Python corrector passes it to the residual, and the output
    with a stand-in residual that uses it.
    output-check/nonfinite/ holds an input, a stand-in residual that turns
    NaN, +inf or -inf on either speaker, the uncorrected and the normal
    output, and the checked stream of each fault (P-22): each faulted block
    uncorrected, the corrector rerun from its reset state after it.
    export-linear/ holds a generated linear fit in the runtime export format
    (export/), a held-out input and the Python system's output of it.
    precheck/true-peak/ holds a safe signal, one with a stored sample above
    full scale, one with an overshoot between the frames either side of a
    block boundary and a loud tone refused where a cut would overshoot, with
    Python's true peak and verdict per channel (P-35).
    precheck/sustained/ holds candidate spans and rests with the Python
    playback check's verdict, each speaker's four maxima and the playback
    history after each, against fixture limits.

speaker-correction runaway-evidence [--output-dir <folder>] [--policy <file>]
    Run the output check's runaway metric (P-22, speaker_correction.runtime_runaway)
    on generated signals through the Python corrector with a stand-in residual:
    nominal correction, transients, quiet input and silence, and injected
    sustained finite runaway, for a grid of ratios and durations. Writes
    result.json into results/runtime-output-check/ of this checkout, or into
    --output-dir, with each grid point's false firings and detection delays.
    The policy file (results/runtime-output-check/policy.toml by default),
    pending or approved, is judged too. Nothing plays.

speaker-correction export-runtime [--output-dir <folder>] [--seed <n>] [--seconds <s>]
        [--lookahead-ms <ms>] [--lookback-ms <ms>] [--room-length-s <s>]
    Fit the four linear paths to two generated rooms and export them for the
    Rust corrector in the format of runtime/export-format.md: export.json and
    one float64 file per path, into .runs/runtime-export/ of this checkout
    (not tracked) or into --output-dir. It reads the export back and checks
    that the filters and their apply_linear output are identical.

speaker-correction speaker-timing --left <take> --right <take> [--role <role>]
        [--data-root <folder>] [--output-dir <folder>]
    Read the two reference sweeps at the reference position, the left
    speaker's and the right's, through the take manifest: each speaker's first
    arrival on the playback clock and the delay that aligns them (D-05). Write
    results/real-speaker-timing/result.json of this checkout, or into
    --output-dir, and print the [speaker_timing] table for rig/measured.toml.
    --role names the mic input on the playback clock to read (default
    measurement: the XLR mic; timing for the mic beside the UMIK-1).

speaker-correction bass-rolloff [--data-root <folder>] [--output-dir <folder>]
        [--manifest <takes.toml>] [--measured <measured.toml>] [--role <role>]
    Estimate the speakers' own bass roll-off from the four close-up source
    groups of rig/takes.toml (each speaker's woofer and port, P-07, P-41) and
    write result.json and target.npz into results/real-bass-rolloff/ of this
    checkout, or --output-dir. A missing group or an unusable sweep reference
    is an error (exit 1); nothing is written then.
"""

import argparse
import json
import signal
import sys
from pathlib import Path

import numpy

from speaker_correction import admission, collection
from speaker_correction.bass_rolloff import (
    MissingCloseUpPath,
    estimate_bass_rolloff,
    write_bass_rolloff,
)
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
from speaker_correction.desktop import (
    DEFAULT_RUNNER,
    DEFAULT_SANDCASTLE,
    RECORDS,
    SANDCASTLE_WAIT_SECONDS,
    Desktop,
    DesktopRefused,
    emit,
    pause_desktop,
    pause_exit,
    read_state,
    resume_desktop,
    resume_exit,
    summary,
)
from speaker_correction.devices import DEVICES, DeviceUnavailable
from speaker_correction.experiment import ExperimentFailed, run_experiment
from speaker_correction.jobs import JobFailed, checkout_root, run_one, serve
from speaker_correction.pause import (
    CONFIRM_TIMEOUT_SECONDS,
    QUIET_UNCONFIRMED,
    QuietUnconfirmed,
    pause,
    resume,
)
from speaker_correction.queue import INVALID, REFUSED, declared_jobs, required_takes
from speaker_correction.quiet import (
    QuietRefused,
    QuietReserved,
    RunnerPaused,
    pause_holds,
    release,
    reserve,
)
from speaker_correction.readiness import resolve_data_root
from speaker_correction.rig import MEASURED_PATH, MissingMeasurement
from speaker_correction.runner import RunnerBusy, runner_status
from speaker_correction.runtime_bypass import write_bypass_reference
from speaker_correction.runtime_export import (
    GENERATED_LOOKAHEAD_MS,
    GENERATED_LOOKBACK_MS,
    GENERATED_ROOM_LENGTH_S,
    GENERATED_SECONDS,
    MANIFEST,
    export_linear,
    fit_generated,
    read_runtime_export,
)
from speaker_correction.runtime_export_reference import write_export_reference
from speaker_correction.runtime_output_check import write_output_check_reference
from speaker_correction.runtime_recent_power import write_recent_power_reference
from speaker_correction.runtime_reference import FOLDER, write_reference
from speaker_correction.runtime_speaker_gain import write_speaker_gain_reference
from speaker_correction.runtime_streaming import write_streaming_reference
from speaker_correction.runtime_sustained import write_sustained_reference
from speaker_correction.runtime_timing import write_timing_reference
from speaker_correction.runtime_true_peak import write_true_peak_reference
from speaker_correction.session_end import (
    COMPLETED,
    OUTCOMES,
    SessionBusy,
    collecting,
    end_session,
)
from speaker_correction.simulation import (
    PATHS,
    SAMPLE_RATE,
    apply_linear,
    fit_linear,
    generate_input,
    generate_room,
    generate_stereo_input,
    held_out_error,
)
from speaker_correction.stop_latch import (
    CLEARERS,
    STOP_FILE,
    ClearRefused,
    StopLatch,
    StopLatched,
)
from speaker_correction.sweep_spacing import check_long_take_neighbours, read_spacing_criteria
from speaker_correction.takes import DATA_FOLDER, MANIFEST_PATH, TakeError

BASS_ROLLOFF_FOLDER = Path("results") / "real-bass-rolloff"
"""Where `bass-rolloff` writes result.json and target.npz, under the checkout."""
NEIGHBOUR_CHECK = Path("results") / "neighbour-check"
WAITING_FOR_WILLIAM = 4
"""collect's exit status when the session is not admitted: it waits on William's answer."""
SESSION_NOT_RELEASED = 5
"""collect's exit status when the plan is complete but the session's end left
something held: a desktop worker not resumed, or the MacBook's reservation."""
RESERVE_QUIET = "reserve-quiet"
RELEASE_QUIET = "release-quiet"
DATA_ROOT_HELP = "the data folder holding the recorded takes (default ~/data/speaker-correction/)"

EXPORT_FOLDER = Path(".runs") / "runtime-export"
"""Where `export-runtime` writes, relative to the top of the checkout."""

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
    pause_parser = job_commands.add_parser(
        "pause", help="pause the runner for a collection session and confirm quiet"
    )
    pause_parser.add_argument("--holder", required=True, help="the collection session's id")
    pause_parser.add_argument(
        "--timeout",
        type=float,
        default=CONFIRM_TIMEOUT_SECONDS,
        help="seconds to wait for a running experiment to end (default "
        f"{CONFIRM_TIMEOUT_SECONDS:g}); then exit {QUIET_UNCONFIRMED}",
    )
    resume_parser = job_commands.add_parser(
        "resume", help="release this holder's pause of the runner"
    )
    resume_parser.add_argument("--holder", required=True, help="the collection session's id")
    list_parser = job_commands.add_parser(
        "list", help="list the runner, the declared jobs and their states"
    )
    list_parser.add_argument("--data-root", type=Path, help=DATA_ROOT_HELP)

    desktop = commands.add_parser(
        "desktop", help="pause or resume the desktop's job runner and Sandcastle for a session"
    )
    desktop_commands = desktop.add_subparsers(dest="desktop_command", required=True)
    desktop_pause = desktop_commands.add_parser(
        "pause", help="pause the job runner and Sandcastle and confirm both"
    )
    desktop_resume = desktop_commands.add_parser(
        "resume", help="release what this session holds on the job runner and Sandcastle"
    )
    for desktop_parser in (desktop_pause, desktop_resume):
        desktop_parser.add_argument("--session", required=True, help="the collection session's id")
        desktop_parser.add_argument(
            "--runner", type=Path, default=DEFAULT_RUNNER, help=f"default {DEFAULT_RUNNER}"
        )
        desktop_parser.add_argument(
            "--sandcastle",
            type=Path,
            default=DEFAULT_SANDCASTLE,
            help=f"default {DEFAULT_SANDCASTLE}",
        )
    desktop_pause.add_argument(
        "--timeout",
        type=float,
        default=CONFIRM_TIMEOUT_SECONDS,
        help=f"seconds for the runner's job to end (default {CONFIRM_TIMEOUT_SECONDS:g})",
    )
    desktop_pause.add_argument(
        "--wait",
        type=float,
        default=SANDCASTLE_WAIT_SECONDS,
        help="seconds for Sandcastle to finish the work it has started "
        f"(default {SANDCASTLE_WAIT_SECONDS:g})",
    )
    desktop_resume.add_argument(
        "--state",
        choices=["-"],
        help="read the pause's reply on standard input; used where the desktop has no record",
    )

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
        "--output-dir", type=Path, help=f"default {FOLDER.parent}/ of this checkout"
    )

    runaway_parser = commands.add_parser(
        "runaway-evidence",
        help="run the runaway metric on generated signals and write its evidence (P-22)",
    )
    runaway_parser.add_argument(
        "--output-dir", type=Path, help="default results/runtime-output-check/ of this checkout"
    )
    runaway_parser.add_argument(
        "--policy", type=Path, help="default results/runtime-output-check/policy.toml"
    )

    export_parser = commands.add_parser(
        "export-runtime",
        help="export a generated linear fit for the Rust corrector (runtime/export-format.md)",
    )
    export_parser.add_argument(
        "--output-dir", type=Path, help=f"default {EXPORT_FOLDER}/ of this checkout"
    )
    export_parser.add_argument("--seed", type=int, default=0, help="the rooms' and input's seed")
    export_parser.add_argument(
        "--seconds", type=float, default=GENERATED_SECONDS, help="length of the fitting input"
    )
    export_parser.add_argument("--lookahead-ms", type=float, default=GENERATED_LOOKAHEAD_MS)
    export_parser.add_argument("--lookback-ms", type=float, default=GENERATED_LOOKBACK_MS)
    export_parser.add_argument(
        "--room-length-s",
        type=float,
        default=GENERATED_ROOM_LENGTH_S,
        help="length of each generated room response",
    )

    timing_parser = commands.add_parser(
        "speaker-timing",
        help="read the two reference sweeps and the delay that aligns the speakers (D-05)",
    )
    timing_parser.add_argument("--left", required=True, help="the left speaker's sweep take")
    timing_parser.add_argument("--right", required=True, help="the right speaker's sweep take")
    timing_parser.add_argument(
        "--role",
        default="measurement",
        help="the mic input on the playback clock to read (default measurement)",
    )
    timing_parser.add_argument("--data-root", type=Path, help=DATA_ROOT_HELP)
    timing_parser.add_argument(
        "--manifest", type=Path, help="the take manifest (default rig/takes.toml of this checkout)"
    )
    timing_parser.add_argument(
        "--output-dir", type=Path, help="default results/real-speaker-timing/ of this checkout"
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
    collect_parser.add_argument(
        "--session", help="the collection session's id: its quiet reservation and desktop pause"
    )
    collect_parser.add_argument(
        "--desktop-host", default="desktop", help="the desktop's SSH host (default desktop)"
    )
    collect_parser.add_argument(
        "--desktop-verified",
        metavar="ANSWER",
        help="William's answer to the admission question, given word for word",
    )
    collect_parser.add_argument("--data-root", type=Path, help=DATA_ROOT_HELP)
    collect_parser.add_argument(
        "--manifest", type=Path, help="the take manifest (default rig/takes.toml of this checkout)"
    )

    session_parser = commands.add_parser(
        "session", help="end a collection session: resume the desktop, release quiet"
    )
    session_commands = session_parser.add_subparsers(dest="session_command", required=True)
    session_end = session_commands.add_parser(
        "end", help="resume what the session paused on the desktop and release its quiet"
    )
    session_end.add_argument("--session", required=True, help="the collection session's id")
    session_end.add_argument(
        "--outcome",
        required=True,
        choices=OUTCOMES,
        help="how it ends: completed, cancelled, or failed (a start never admitted among them)",
    )
    session_end.add_argument(
        "--desktop-host", default="desktop", help="the desktop's SSH host (default desktop)"
    )
    session_end.add_argument("--data-root", type=Path, help=DATA_ROOT_HELP)

    rolloff_parser = commands.add_parser(
        "bass-rolloff",
        help="estimate the speakers' bass roll-off from the close-up woofer and port sweeps",
    )
    rolloff_parser.add_argument("--data-root", type=Path, help=DATA_ROOT_HELP)
    rolloff_parser.add_argument(
        "--output-dir", type=Path, help=f"default {BASS_ROLLOFF_FOLDER}/ of this checkout"
    )
    rolloff_parser.add_argument(
        "--manifest", type=Path, default=MANIFEST_PATH, help="default rig/takes.toml"
    )
    rolloff_parser.add_argument(
        "--measured", type=Path, default=MEASURED_PATH, help="default rig/measured.toml"
    )
    rolloff_parser.add_argument(
        "--role",
        help="the input to read in every take (default: the measurement input if it is on "
        "the playback clock, else the timing input)",
    )

    arguments = parser.parse_args(argv)

    if arguments.command == "collect":
        if not arguments.status and not arguments.position:
            collect_parser.error("a run needs --position, the mic position the mics are at now")
        if not arguments.status and not arguments.session:
            collect_parser.error("a run needs --session, the collection session's id")
        return collect_command(arguments)

    if arguments.command == "session":
        return session_command(arguments)

    if arguments.command == "desktop":
        for option in ("timeout", "wait"):
            value = getattr(arguments, option, 0.0)
            if not 0 <= value < float("inf"):
                desktop_pause.error(f"--{option} must be 0 or more, not {value}")
        return desktop_command(arguments)

    if arguments.command == "stop":
        if arguments.stop_command == "clear" and not (arguments.reason or "").strip():
            stop_clear.error("a stop is cleared with --reason, for the log and the manifest")
        return stop_command(arguments)

    if arguments.command == "bass-rolloff":
        return bass_rolloff(arguments)

    if arguments.command == "speaker-timing":
        return speaker_timing(arguments)

    if arguments.command == "neighbour-check":
        return neighbour_check(arguments)

    if arguments.command == "export-runtime":
        try:
            fit = fit_generated(
                seed=arguments.seed,
                seconds=arguments.seconds,
                lookahead_ms=arguments.lookahead_ms,
                lookback_ms=arguments.lookback_ms,
                room_length_s=arguments.room_length_s,
            )
        except ValueError as problem:
            export_parser.error(str(problem))
        folder = arguments.output_dir or _root() / EXPORT_FOLDER
        return export_runtime(fit, folder)

    if arguments.command == "runtime-reference":
        folder = arguments.output_dir or _root() / FOLDER.parent
        for path in [
            *write_reference(folder / "linear"),
            *write_timing_reference(folder / "timing"),
            *write_streaming_reference(folder / "streaming"),
            *write_speaker_gain_reference(folder / "speaker-gain"),
            *write_bypass_reference(folder / "bypass"),
            *write_recent_power_reference(folder / "recent-power"),
            *write_output_check_reference(folder / "output-check" / "nonfinite"),
            *write_export_reference(folder / "export-linear"),
            *write_true_peak_reference(folder / "precheck" / "true-peak"),
            *write_sustained_reference(folder / "precheck" / "sustained"),
        ]:
            print(f"written: {path}")
        return 0

    if arguments.command == "runaway-evidence":
        from speaker_correction.runaway_evidence import RESULTS, write_runaway_evidence
        from speaker_correction.runtime_runaway import POLICY

        policy = arguments.policy or POLICY
        if arguments.policy is not None and not policy.exists():
            runaway_parser.error(f"no policy file {policy}")
        try:
            path = write_runaway_evidence(arguments.output_dir or RESULTS, policy)
        except ValueError as problem:
            runaway_parser.error(str(problem))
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
        elif arguments.job_command == "pause":
            if not 0 <= arguments.timeout < float("inf"):
                pause_parser.error(f"--timeout must be 0 or more, not {arguments.timeout}")
            try:
                paused = pause(
                    checkout_root(Path.cwd()), arguments.holder, timeout=arguments.timeout
                )
            except QuietUnconfirmed as error:
                print(f"speaker-correction: {error}", file=sys.stderr)
                return QUIET_UNCONFIRMED
            print(paused.report())
        elif arguments.job_command == "resume":
            print(resume(checkout_root(Path.cwd()), arguments.holder).report())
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
        RunnerPaused,
        RunnerBusy,
    ) as error:
        print(f"speaker-correction: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("speaker-correction: stopped; no result collected", file=sys.stderr)
        return 130
    return 0


def desktop_command(arguments: argparse.Namespace) -> int:
    """`desktop pause` and `desktop resume`, run on the desktop over SSH."""
    # A dropped SSH connection hangs up on the command: it goes on to the end,
    # so the pause it took is recorded, and nothing is undone.
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    try:
        root = checkout_root(Path.cwd())
    except JobFailed as error:
        emit(f"speaker-correction: run it in the desktop checkout: {error}", sys.stderr)
        return 1
    desktop = Desktop(
        runner=arguments.runner.expanduser().resolve(),
        sandcastle=arguments.sandcastle.expanduser().resolve(),
        records=root / RECORDS,
        runner_timeout=getattr(arguments, "timeout", 0.0),
        sandcastle_wait=getattr(arguments, "wait", 0.0),
    )

    def say(text: str) -> None:
        emit(text, sys.stderr)

    try:
        if arguments.desktop_command == "pause":
            reply = pause_desktop(arguments.session, desktop, say)
            code = pause_exit(reply)
        else:
            state = read_state(sys.stdin.read()) if arguments.state == "-" else None
            reply = resume_desktop(arguments.session, desktop, state, say)
            code = resume_exit(reply)
    except DesktopRefused as error:
        emit(f"speaker-correction: {error}", sys.stderr)
        return 1
    emit(summary(reply), sys.stderr)
    emit(json.dumps(reply))
    return code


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
        wake = collection.command_wake()
        session = collection.open_session()
        # Under the session's lock, so an end of it never writes the record at once.
        try:
            with collecting(arguments.session, data_root):
                admitted = admission.admit(
                    arguments.session,
                    checkout=_root(),
                    data_folder=data_root,
                    link=admission.DesktopLink(host=arguments.desktop_host, ssh=admission.SSH),
                    verification=arguments.desktop_verified,
                    say=lambda line: print(line, file=sys.stderr),
                )
        except SessionBusy as error:
            raise CollectionRefused(
                f"session {arguments.session} is busy: another collect run of it, or its "
                f"end, is still running; nothing was admitted and nothing played"
            ) from error
        if not admitted.admitted:
            print(admitted.question)
            return WAITING_FOR_WILLIAM
        report = collect(
            plan,
            position=arguments.position,
            session=session,
            guard=guard,
            admission=admitted,
            wake=wake,
            resume=arguments.resume,
            moved=moved,
            manifest=manifest,
            data_folder=data_root,
            progress=print,
        )
    except (
        PlanError, CollectionRefused, NoLevelGuard, NoAudioDevice, DesktopRefused
    ) as error:
        print(f"speaker-correction: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("speaker-correction: interrupted; completed takes are kept", file=sys.stderr)
        return 130
    print(report.summary())
    if report.outcome == STOPPED:
        return 1
    if report.outcome == MOVE:
        return 3
    # The plan is complete: playback and capture have ended, and so does the
    # session. A mic move or a stop keeps everything held for the next take.
    try:
        ended = end_session(
            admitted.session,
            outcome=COMPLETED,
            checkout=admitted.checkout,
            data_folder=data_root,
            link=admission.DesktopLink(host=arguments.desktop_host, ssh=admission.SSH),
            say=lambda line: print(line, file=sys.stderr),
        )
    except (SessionBusy, DesktopRefused) as error:
        print(f"speaker-correction: the session did not end: {error}", file=sys.stderr)
        return SESSION_NOT_RELEASED
    print(ended.summary())
    return 0 if ended.released else SESSION_NOT_RELEASED


def session_command(arguments: argparse.Namespace) -> int:
    """`session end`: resume the desktop and release quiet for a session."""
    try:
        ended = end_session(
            arguments.session,
            outcome=arguments.outcome,
            checkout=_root(),
            data_folder=arguments.data_root or DATA_FOLDER,
            link=admission.DesktopLink(host=arguments.desktop_host, ssh=admission.SSH),
            say=lambda line: print(line, file=sys.stderr),
        )
    except (SessionBusy, DesktopRefused) as error:
        print(f"speaker-correction: {error}", file=sys.stderr)
        return 1
    print(ended.summary())
    return 0 if ended.released else 1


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


def bass_rolloff(arguments: argparse.Namespace) -> int:
    """Estimate the bass roll-off, write its two files and print a summary."""
    try:
        estimate = estimate_bass_rolloff(
            manifest=arguments.manifest,
            data_folder=resolve_data_root(arguments.data_root),
            measured=arguments.measured,
            role=arguments.role,
        )
    except (MissingCloseUpPath, MissingMeasurement, TakeError, ValueError) as error:
        print(f"speaker-correction: bass-rolloff: {error}", file=sys.stderr)
        return 1
    folder = arguments.output_dir or _root() / BASS_ROLLOFF_FOLDER
    result, target = write_bass_rolloff(estimate, folder)
    for name, speaker in estimate.speakers.items():
        marks = ", ".join(
            f"{label} at {value:.1f} Hz" if value is not None else f"{label} not reached"
            for label, value in (
                ("-3 dB", speaker.minus_3_db_hz),
                ("-6 dB", speaker.minus_6_db_hz),
                ("-10 dB", speaker.minus_10_db_hz),
            )
        )
        print(f"{name}: {marks} (port weight {speaker.port_weight:.3f})")
    f = estimate.frequencies_hz
    fade = estimate.upper_fade
    print(
        f"common: the fade ends at {estimate.fade_top_hz:.1f} Hz, -3 dB at "
        f"{estimate.target.corner_hz:.1f} Hz; {f[0]:.1f} Hz is {-estimate.common_db[0]:.1f} dB "
        f"down; the speakers differ by up to "
        f"±{numpy.max(estimate.between_speakers_db[fade]):.2f} dB in the fade's top 20 dB; "
        f"±25 % port weight moves it {estimate.area_sensitivity_db:.2f} dB"
    )
    print(f"written: {result}")
    print(f"written: {target}")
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


def export_runtime(fit, folder: Path) -> int:
    """Export the generated `fit` into `folder`, read it back and check it."""
    for path in export_linear(fit.filters, folder, configuration=fit.configuration):
        print(f"written: {path}")
    exported = read_runtime_export(folder)
    filters = exported.filters
    print(f"configuration_id {exported.configuration_id}")
    print(
        f"sample_rate {filters.sample_rate} lookahead {filters.lookahead} "
        f"({filters.lookahead_ms:g} ms) lookback {filters.lookback} ({filters.lookback_ms:g} ms) "
        f"alignment left {filters.alignment[0]} right {filters.alignment[1]}"
    )
    for name in PATHS:
        taps = getattr(filters, name)
        peak = int(numpy.argmax(numpy.abs(taps)))
        print(f"{name}: {taps.size} taps, peak {taps[peak]:+.6f} at tap {peak}")
    held_out = generate_stereo_input(fit.configuration["seed"] + 3, frames=filters.sample_rate)
    same_taps = all(
        numpy.array_equal(getattr(filters, name), getattr(fit.filters, name)) for name in PATHS
    )
    difference = float(
        numpy.abs(apply_linear(held_out, filters) - apply_linear(held_out, fit.filters)).max()
    )
    if not same_taps or difference != 0.0:
        print(
            f"speaker-correction: the export in {folder / MANIFEST} does not read back to the "
            f"fit: taps identical {same_taps}, largest drive difference {difference:.3g}",
            file=sys.stderr,
        )
        return 1
    print("round trip: identical taps and apply_linear output")
    return 0


def speaker_timing(arguments: argparse.Namespace) -> int:
    """The speaker-timing command: measure, write result.json, print the rig keys."""
    # Imported here: reading takes pulls in the audio device module.
    from speaker_correction.speaker_timing import (
        RESULT_FOLDER,
        UnusableReference,
        measure_speaker_timing,
        write_speaker_timing,
    )

    root = _root()
    try:
        timing = measure_speaker_timing(
            arguments.left,
            arguments.right,
            role=arguments.role,
            manifest=arguments.manifest or root / "rig" / "takes.toml",
            data_folder=resolve_data_root(arguments.data_root),
        )
    except UnusableReference as error:
        print(f"speaker-correction: {error}", file=sys.stderr)
        return 1
    path = write_speaker_timing(timing, arguments.output_dir or root / RESULT_FOLDER)
    print(f"result written: {path}")
    print(
        f"nearer: {timing.nearer}; arrivals {timing.left_arrival_samples} and "
        f"{timing.right_arrival_samples} samples after playback "
        f"({timing.left_arrival_seconds * 1000:.3f} and "
        f"{timing.right_arrival_seconds * 1000:.3f} ms)"
    )
    print("for rig/measured.toml:")
    for line in timing.measured_lines():
        print(line)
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
    try:
        holds = pause_holds(root)
    except QuietRefused as error:
        print(f"paused: {error}")
    else:
        for hold in holds:
            print(f"paused by {hold.holder} since {hold.paused_at}")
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
