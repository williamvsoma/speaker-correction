# The job runner

The [job runner](../../GLOSSARY.md#job-runner) runs experiments on the Linux desktop's GPU, outside Sandcastle's sandboxes, and commits each result ([ADR 0004](../adr/0004-recordings-and-training-runs.md)). An agent's issue writes the experiment and proves it on a tiny CPU run. The runner runs it for real and commits the result file that a later issue reads.

It runs one experiment you name, and lists the experiments queued for it. Serving the queue by itself comes later.

## An experiment

An experiment is a folder `experiments/<name>/` holding:

- `run.py`, called as `run.py --config <file> --output-dir <folder> --device <device>`;
- `config.toml`, its normal configuration.

The script writes into the output folder a `result.json` that is a JSON object with at least `name` (the experiment's name) and `metrics` (an object). It may also write a plot, `plot.png` or `plot.svg`. Anything else it writes, such as a checkpoint, stays in the output folder (`.runs/<name>/` by default, which Git ignores).

`results/<name>/result.json` is the completion file. It is written only when the script exits with status 0 and leaves a complete `result.json`. A failed, killed or incomplete run leaves no completion file and makes no commit.

## Queueing an experiment

An experiment is queued by a third file beside the other two, `experiments/<name>/job.toml`, its queue declaration. It holds one key, an explicit boolean:

```toml
queued = true
```

The job's name is the folder's name; the file does not repeat it. `queued = false` declares the experiment but keeps it out of the queue. A merged `job.toml` is all it takes to queue an experiment: no second issue is needed for the run ([the ticket-breakdown prompt](ticket-breakdown-prompt.md), "An experiment is three issues").

Each declared job is in one state:

- **pending**: `queued = true` and `results/<name>/result.json` is not committed;
- **complete**: `results/<name>/result.json` is committed;
- **not queued**: `queued = false`;
- **invalid**: the file is not valid TOML, lacks `queued`, gives it a value that is not `true` or `false`, or has any other key; or `run.py` or `config.toml` is missing; or a result file is there but not committed. `jobs run-one` refuses to launch an invalid job.

An experiment folder without `job.toml` is not in the queue. From anywhere in the checkout:

```sh
uv run speaker-correction jobs list
```

prints every declared job in name order with its state, and the reason for an invalid one. It exits with status 1 if any job is invalid. The jobs are found in name order from the folders, so the same checkout always gives the same pending work.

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

## Running one experiment

From the runner's checkout:

```sh
git pull --ff-only
uv run speaker-correction jobs run-one <name> --device cpu
git push origin HEAD:main
```

The checkout has PyTorch's CPU build, so `--device cpu` is the device that works today. `--device cuda` works once the CUDA build is installed, which the later issue adds; before that a PyTorch experiment run with it fails.

`jobs run-one` refuses an experiment that already has a result or whose `job.toml` is invalid. Otherwise it runs the same command you can type by hand:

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

The reservation lives in `.runs/quiet-reservation.json`, which Git ignores. It holds the MacBook checkout quiet only. The desktop's job runner and Sandcastle are paused over SSH, as ADR 0004 says.

## How the result reaches Sandcastle

Sandcastle builds every ticket from `main` and pulls `origin/main` into its checkout at each cycle. `git push origin HEAD:main` puts the result commit there. At the next cycle the planner finds `results/<name>/result.json` in the repository and gives the issue that reads it to an agent. A push to `main` does not by itself start a cycle. A Sandcastle with nothing to do waits, and starts a new cycle only when something changes on GitHub: an issue labelled `ready-for-agent` is added or changes, an issue or pull request is closed, `ready-for-human` is removed, or `retry` is added (`.sandcastle/waiting.mts`). So after pushing, comment on the issue that reads the result, for example `gh issue comment <number> --body "Result of experiment <name> is on main."`. That issue is labelled `ready-for-agent`, so the comment changes it and Sandcastle starts a cycle within its look interval. A Sandcastle already running a cycle picks the result up at the next one. If the push is refused because `main` moved, run `git pull --rebase` and push again. The result commit only adds files under `results/<name>/`, so it rebases cleanly.
