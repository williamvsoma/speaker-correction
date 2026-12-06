# The job runner

The [job runner](../../GLOSSARY.md#job-runner) runs experiments on the Linux desktop's GPU, outside Sandcastle's sandboxes, and commits each result ([ADR 0004](../adr/0004-recordings-and-training-runs.md)). An agent's issue writes the experiment and proves it on a tiny CPU run. The runner runs it for real and commits the result file that a later issue reads.

It serves the queue, running the pending experiments one at a time ([Serving the queue](#serving-the-queue)). It also runs one experiment you name, and lists the queue with each job's state.

## An experiment

An experiment is a folder `experiments/<name>/` holding:

- `run.py`, called as `run.py --config <file> --output-dir <folder> --device <device>`;
- `config.toml`, its normal configuration.

The script writes into the output folder a `result.json` that is a JSON object with at least `name` (the experiment's name) and `metrics` (an object). It may also write a plot, `plot.png` or `plot.svg`. Anything else it writes, such as a checkpoint, stays in the output folder (`.runs/<name>/` by default, which Git ignores).

`results/<name>/result.json` is the completion file. It is written only when the script exits with status 0 and leaves a complete `result.json`. A failed, killed or incomplete run leaves no completion file and makes no commit.

## Queueing an experiment

An experiment is queued by a third file beside the other two, `experiments/<name>/job.toml`, its queue declaration. It holds an explicit boolean, and for an experiment on recordings the takes it reads ([A recorded-data entry](#a-recorded-data-entry)):

```toml
queued = true
```

The job's name is the folder's name; the file does not repeat it. `queued = false` declares the experiment but keeps it out of the queue. A merged `job.toml` is all it takes to queue an experiment: no second issue is needed for the run ([the ticket-breakdown prompt](ticket-breakdown-prompt.md), "An experiment is three issues").

Each declared job is in one state:

- **pending**: `queued = true`, `results/<name>/result.json` is not committed, and every take it names is in the data folder;
- **complete**: `results/<name>/result.json` is committed;
- **not queued**: `queued = false`;
- **waiting**: pending but for its takes: a take it names has no entry in the take manifest, or its FLAC is not in the data folder or does not match its checksum yet (see [A recorded-data entry](#a-recorded-data-entry));
- **refused**: it names a take in the `locked_test` portion without declaring `opens_locked_test = true`. It is never launched, queued or not;
- **failed**: pending, but its last run failed (see [When a job fails](#when-a-job-fails));
- **running**: the job the runner is running now (`jobs list` shows it);
- **invalid**: the file is not valid TOML, lacks `queued`, gives it a value that is not `true` or `false`, gives `required_takes` or `opens_locked_test` a value of the wrong kind, or has any other key; or `run.py` or `config.toml` is missing; or a result file is there but not committed. `jobs run-one` refuses to launch an invalid job.

An experiment folder without `job.toml` is not in the queue. From anywhere in the checkout:

```sh
uv run speaker-correction jobs list
```

prints the runner owning the checkout, if any, then every declared job in name order with its state, and the reason for an invalid, waiting, refused or failed one. It exits with status 1 if any job is invalid or refused. It looks for takes in `~/data/speaker-correction/`, or in the folder `--data-root <folder>` names. The jobs are found in name order from the folders, so the same checkout always gives the same pending work.

### A minimal generated-data entry

An experiment on generated data needs no recording, so its queue entry is part of the issue that writes it. `experiments/fit-noise/`:

`job.toml`

```toml
queued = true
```

`config.toml`

```toml
taps = 64
samples = 480000
steps = 2000
seed = 1
```

`run.py`

```python
import argparse, json, pathlib, tomllib

import torch

parser = argparse.ArgumentParser()
parser.add_argument("--config", required=True)
parser.add_argument("--output-dir", required=True)
parser.add_argument("--device", required=True)  # cpu, cuda or mps
arguments = parser.parse_args()
config = tomllib.loads(pathlib.Path(arguments.config).read_text())
device = torch.device(arguments.device)

generator = torch.Generator().manual_seed(config["seed"])
noise = torch.randn(config["samples"], generator=generator).to(device)
# ... fit a model to the generated signal on `device` for config["steps"] steps ...
error_db = -40.0  # the held-out error the fit reached

output = pathlib.Path(arguments.output_dir)
output.mkdir(parents=True, exist_ok=True)
(output / "result.json").write_text(
    json.dumps({"name": "fit-noise", "metrics": {"error_db": error_db}})
)
```

### How a script accepts the CPU for its tests

The script never chooses its device itself: it takes `--device` and puts every tensor and model on `torch.device(arguments.device)`. The job runner passes the device it runs on. The issue's test runs the same `run.py` with `--device cpu` and a tiny configuration it writes to a temporary folder (a few hundred samples, a few steps), with `--output-dir` in that folder too, and checks the `result.json` it leaves. Sandboxes and the pull request check have no GPU, and the run takes seconds. Nothing in the script may assume CUDA (`.cuda()`, `device="cuda"`) or a size only the full configuration has. The full configuration stays in `config.toml` for the runner.

### A recorded-data entry

An experiment on recordings names the takes it reads in its `job.toml`, by their IDs in the [take manifest](../../GLOSSARY.md#take-manifest), `rig/takes.toml`:

```toml
queued = true
required_takes = ["2027-01-10-T0-music-01", "2027-01-10-T1-music-01"]
```

Its `run.py` takes one more option, `--data-root <folder>`, the data folder the takes are in, and reads them with `speaker_correction.takes.load_take(take_id, data_folder=Path(arguments.data_root))`. The runner looks for takes in `~/data/speaker-correction/` ([ADR 0004](../adr/0004-recordings-and-training-runs.md)), or in the folder `jobs serve --data-root <folder>` (or `run-one`, `list`) names, and passes the script that same folder, made absolute. `experiment <name>` by hand does the same. A script on generated data, whose `job.toml` names no takes, is not given `--data-root`.

The recordings reach the desktop by `rsync` (`rig/sync-takes.sh DESKTOP to-desktop`, run on the MacBook), so a job can be merged before its takes are there. Before it would launch the job, the runner checks its takes, in two steps:

1. It reads each named take's portion from the manifest, before it opens or hashes any FLAC. A job naming a `locked_test` take is **refused** with the take named, and never launched, unless its `job.toml` declares `opens_locked_test = true`. Only the locked-test evaluation, run once after every choice is frozen, declares it (D-31, [held-out data](../../03-architecture/training.md#held-out-data)).
2. It looks for each take's FLAC files in the data folder and checks each against its SHA-256 checksum in the manifest. While a take has no manifest entry, or a file is absent or does not match its checksum (still being copied, say), the job is **waiting**, with the take and the file named.

A waiting job holds up nothing: `serve` runs the pending jobs after it, and the jobs without `required_takes` run throughout. While no job is pending it logs each waiting or refused job with its reason, and it launches a waiting job once its files and checksums are all there, at its next look. A file's checksum is computed once while its size and modification time stay the same. The runner only reads the data folder: it commits nothing from it, nor anything else but the result.

## One-time setup on the desktop

The runner has a checkout of its own, apart from Sandcastle's (`~/selfhost/sandcastle/speaker-correction`). Sandcastle needs its checkout free of changes, and the runner commits.

```sh
git clone git@github.com:williamvsoma/speaker-correction.git ~/selfhost/job-runner/speaker-correction
cd ~/selfhost/job-runner/speaker-correction
git config user.name "Speaker correction job runner"
git config user.email "<an address of yours>"
uv sync
```

The clone needs credentials that can push to `main`: the SSH key you use for GitHub, or `gh auth login` followed by `gh auth setup-git` for an HTTPS clone. `uv sync` installs the package environment. On Linux it is PyTorch's CPU build (see `pyproject.toml`). GPU runs need the CUDA build, which a later issue adds.

No Sandcastle sandbox needs to be running. The runner is an ordinary process in this checkout.

## Serving the queue

From the runner's checkout, in a terminal that stays open (a `tmux` session survives logging out):

```sh
uv run speaker-correction jobs serve --device cpu
```

It runs the pending jobs in name order, one at a time, until stopped. Before each job it brings the checkout up to date with its tracked branch (`git pull --rebase`), so a job declaration merged to `main` after it started is found without a restart. After each job it commits the result as `jobs run-one` does and pushes it to the tracked branch, where Sandcastle reads it ([How the result reaches Sandcastle](#how-the-result-reaches-sandcastle)). While no job is pending it looks again every 60 seconds (`--interval <seconds>`). The checkout's branch must track the remote one, as a clone's `main` does; otherwise `serve` stops at once and says how to set it. A pull or push that fails (the network, say) is reported and tried again before the next job; a result commit not yet pushed stays in the checkout until then. It pushes only result commits: if any commit `origin/main` lacks is a merge or changes a path outside `results/` (a hand edit in the runner's checkout, say), it pushes nothing and names that commit, every time it looks, until you push or drop the commit by hand. `--device cuda` works once the CUDA build is installed, as for `run-one`.

It prints what it does, with the time:

```text
2026-12-05T01:29:41 serving the queue on cpu, tracking origin/main
2026-12-05T01:29:41 running fit-a
2026-12-05T01:29:45 committed the result of fit-a: 9773ee1…
2026-12-05T01:29:49 no pending job; waiting
```

**One job at a time.** While `serve` runs it owns the checkout, and so does `jobs run-one` for its one job. A second `serve` or `run-one` in the same checkout exits with status 1 and launches nothing: `jobs serve (process 79226) already runs jobs in this checkout; no second job is launched`. The ownership is a lock on `.runs/runner.lock` that goes with the process however it ends, so nothing needs cleaning up after a crash. While the runner is [paused](#pausing-the-runner-for-a-collection-session), or a collection session holds the [quiet reservation](#quiet-during-a-collection-session) in the checkout, `serve` launches nothing and waits. If the session takes it just as a job launches, the experiment refuses to start; `serve` says `<name> stays pending`, records no failure, and runs the job once quiet is released.

**Its state.** From another terminal, anywhere in the checkout:

```sh
uv run speaker-correction jobs list
```

The first line names the runner: `runner: jobs serve on cpu, process 79226, since …, running fit-a` (or `between jobs`), or `runner: none` when nothing owns the checkout. The job it runs is shown `running`; a failed one is shown `failed` with the reason. The runner's own terminal shows its log and the experiment's output.

**Stopping it.** Press Ctrl-C in its terminal, or send it SIGTERM (`kill <process>`, with the process `jobs list` names). The running experiment is stopped with it, the whole process group, nothing of its result is collected or committed, and the job stays pending, so the next `serve` runs it again from the start. A result already committed is never run again.

### Pausing the runner for a collection session

Nothing may train while a take is recorded ([ADR 0004](../adr/0004-recordings-and-training-runs.md)). Before the first take of a session, the collection program pauses the runner over SSH, from the runner's checkout, and resumes it when the session ends:

```sh
ssh desktop 'cd selfhost/job-runner/speaker-correction && uv run speaker-correction jobs pause --holder <id>'
ssh desktop 'cd selfhost/job-runner/speaker-correction && uv run speaker-correction jobs resume --holder <id>'
```

- From the moment `pause` takes its hold, neither `serve` nor `run-one` launches an experiment, and the experiment command refuses to start. A launch racing the pause either is refused or has started, and then the pause stops it.
- A job the runner is running is stopped: its process group gets SIGTERM, and SIGKILL 30 seconds later if it is still there. It stays pending: no failure is recorded and nothing of it is committed. `serve` says `<name> stays pending` and runs it again from the start once the runner is resumed.
- `pause` exits 0 only once no experiment runs in the checkout, that is once nothing can still train. It says `paused for <id>` when this holder paused the runner, or `already paused (paused by <other>; quiet reserved by <session>)` when something else already kept it quiet, then whether it stopped a job and `quiet confirmed`.
- If an experiment still runs after `--timeout` seconds (60 by default), `pause` exits with status 3 and `quiet not confirmed`, naming what runs. That is an experiment started by hand with `experiment <name>`, which the pause does not stop, or one that outlived SIGKILL. The hold stays, so nothing new starts: stop the experiment and pause again, or resume. The collection program asks William, as ADR 0004 says. Any other failure (an empty id, an unreadable pause file) exits 1.
- `resume` releases only this holder's hold, and is safe to repeat: with none held it says `<id> held no pause`. The runner stays paused while any other hold, or the quiet reservation, remains, and says so; otherwise it says `the queue resumes`, and `serve` starts the next pending job at its next look.
- A hold never expires. The holds are in `.runs/runner-pause.json`, which Git ignores, so they outlive the collection program, however it ends, and a restart of the runner. `jobs list` shows each one: `paused by <id> since …`.

### When a job fails

A job whose run fails (its script exits with an error, leaves no complete `result.json`, or its result cannot be committed) commits nothing, and `serve` goes on to the next pending job. The failure is recorded in `.runs/failed/<name>.json` against the version of `experiments/<name>/` committed when it failed, and `jobs list` shows the job `failed` with the reason. `serve` does not run it again, after a restart either, until its experiment folder changes on the tracked branch, which makes it pending again. To run it again unchanged, remove `.runs/failed/<name>.json`, or run it by name with `jobs run-one <name>`.

If the runner dies between collecting a result and committing it, `results/<name>/result.json` is left uncommitted. The job is then invalid, and is neither run again nor pushed: look at the file, and remove `results/<name>/` to run the job again.

## Running one experiment

From the runner's checkout:

```sh
git pull --ff-only
uv run speaker-correction jobs run-one <name> --device cpu
git push origin HEAD:main
```

The checkout has PyTorch's CPU build, so `--device cpu` is the device that works today. `--device cuda` works once the CUDA build is installed, which the later issue adds; before that a PyTorch experiment run with it fails.

`jobs run-one` refuses an experiment that already has a result or whose `job.toml` is invalid, a refused job, and a job whose takes are not all in the data folder yet, and refuses to start while `jobs serve` or another `run-one` runs in the checkout. It does run a failed job. Otherwise it runs the same command you can type by hand:

```sh
uv run speaker-correction experiment <name> --device <device>
```

That command runs `experiments/<name>/run.py` with `--config experiments/<name>/config.toml`, `--output-dir .runs/<name>` and the device, and collects the result into `results/<name>/`. `--config` can be given to the experiment command to run another configuration. With `--output-dir <folder>` the script writes there, and `result.json` and the plot stay there: nothing is collected into `results/<name>/`, so a trial run never passes for the experiment's result. When the run finishes, `jobs run-one` commits `results/<name>/result.json` and the plot beside it, and nothing else, as "Result of experiment `<name>`", and prints the commit's hash. If the run fails, it exits with status 1 and commits nothing.

`--device` is `cpu`, `cuda` or `mps`. The command asks PyTorch first and stops with the reason when this machine lacks the device, for example `device 'cuda' is not available: this PyTorch (2.15.0+cpu) was built without CUDA. Available here: cpu`.

## On the MacBook

William can run the same experiment by hand on the MacBook, from the same script and `config.toml` ([ADR 0004](../adr/0004-recordings-and-training-runs.md)). No queue or runner is involved.

Once, in a checkout of the repository:

```sh
uv sync
```

To start a run, from anywhere in the checkout:

```sh
git pull --ff-only
uv run speaker-correction experiment <name> --device mps
```

It prints the path of the result when it finishes: `results/<name>/result.json`, with the plot beside it. Add `--output-dir <folder>` to keep the result and plot in that folder instead. The command commits nothing. Committing and pushing the result is up to you.

To stop a run, press Ctrl-C in its terminal. The command says `stopped; no result collected` and the experiment counts as ended. A run stopped or failed leaves no `results/<name>/result.json`.

### Quiet during a collection session

Nothing may train on the MacBook while a take is recorded. A collection session holds the MacBook quiet with a quiet reservation in the checkout:

```sh
uv run speaker-correction experiment reserve-quiet --session <id>   # before the first take
uv run speaker-correction experiment release-quiet --session <id>   # when the session ends
```

- `reserve-quiet` fails while an experiment is running in the checkout. Stop the run (Ctrl-C) and reserve again.
- While it is held, `experiment <name>` refuses to start and names the session holding it, and so does `jobs run-one`. A launch at the same moment as the reservation either starts first, and the reservation fails, or is refused.
- The reservation stays until `release-quiet` for the same session. It survives the collection program exiting, crashing or being cancelled, and it never expires. So the collection program releases it however the session ends, and if it could not, release it by hand with the session's id, which the refused launch prints.
- `release-quiet` is safe to repeat: with nothing held it says `no quiet reservation was held`. Another session's id is refused.

The reservation lives in `.runs/quiet-reservation.json`, which Git ignores. It holds the MacBook checkout quiet only. The desktop's job runner and Sandcastle are paused over SSH, as ADR 0004 says: the runner with [`jobs pause`](#pausing-the-runner-for-a-collection-session), Sandcastle with [`collection-control.sh`](sandcastle.md#pausing-for-a-collection-session). The collection program takes both with one command, [`desktop pause`](sandcastle.md#pausing-the-whole-desktop), and releases them with `desktop resume`. `speaker-correction collect --session <id>` takes the reservation and then the desktop pause before its first take ([session admission](../../GLOSSARY.md#session-admission)), and plays nothing until both hold. It releases both when the session ends ([session end](../../GLOSSARY.md#session-end)): itself once the plan is complete, or by `speaker-correction session end --session <id> --outcome cancelled|failed`.

## How the result reaches Sandcastle

Sandcastle builds every ticket from `main` and pulls `origin/main` into its checkout at each cycle. `jobs serve` pushes each result commit there itself; after `jobs run-one`, `git push origin HEAD:main` does. At the next cycle the planner finds `results/<name>/result.json` in the repository and gives the issue that reads it to an agent. A push to `main` does not by itself start a cycle. A Sandcastle with nothing to do waits, and starts a new cycle only when something changes on GitHub: an issue labelled `ready-for-agent` is added or changes, an issue or pull request is closed, `ready-for-human` is removed, or `retry` is added (`.sandcastle/waiting.mts`). So after pushing, comment on the issue that reads the result, for example `gh issue comment <number> --body "Result of experiment <name> is on main."`. That issue is labelled `ready-for-agent`, so the comment changes it and Sandcastle starts a cycle within its look interval. A Sandcastle already running a cycle picks the result up at the next one. If the push is refused because `main` moved, run `git pull --rebase` and push again. The result commit only adds files under `results/<name>/`, so it rebases cleanly.
