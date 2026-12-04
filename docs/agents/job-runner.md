# The job runner

The [job runner](../../GLOSSARY.md#job-runner) runs experiments on the Linux desktop's GPU, outside Sandcastle's sandboxes, and commits each result ([ADR 0004](../adr/0004-recordings-and-training-runs.md)). An agent's issue writes the experiment and proves it on a tiny CPU run. The runner runs it for real and commits the result file that a later issue reads.

This first version runs one experiment you name. Serving a queue comes later.

## An experiment

An experiment is a folder `experiments/<name>/` holding:

- `run.py`, called as `run.py --config <file> --output-dir <folder> --device <device>`;
- `config.toml`, its normal configuration.

The script writes into the output folder a `result.json` that is a JSON object with at least `name` (the experiment's name) and `metrics` (an object). It may also write a plot, `plot.png` or `plot.svg`. Anything else it writes, such as a checkpoint, stays in the output folder (`.runs/<name>/` by default, which Git ignores).

An experiment is **pending** while `results/<name>/result.json` does not exist. That file is the completion file. It is written only when the script exits with status 0 and leaves a complete `result.json`. A failed, killed or incomplete run leaves no completion file and makes no commit.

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

`jobs run-one` refuses an experiment that already has a result. Otherwise it runs the same command you can type by hand:

```sh
uv run speaker-correction experiment <name> --device <device>
```

That command runs `experiments/<name>/run.py` with `--config experiments/<name>/config.toml`, `--output-dir .runs/<name>` and the device, and collects the result into `results/<name>/`. `--config` and `--output-dir` can be given to the experiment command to run another configuration. When the run finishes, `jobs run-one` commits `results/<name>/result.json` and the plot beside it, and nothing else, as "Result of experiment `<name>`", and prints the commit's hash. If the run fails, it exits with status 1 and commits nothing.

On the MacBook, `uv run speaker-correction experiment <name> --device mps` runs the same experiment by hand. It collects the result but does not commit it.

## How the result reaches Sandcastle

Sandcastle builds every ticket from `main` and pulls `origin/main` into its checkout at each cycle. `git push origin HEAD:main` puts the result commit there. At the next cycle the planner finds `results/<name>/result.json` in the repository and gives the issue that reads it to an agent. A push to `main` does not by itself start a cycle. A Sandcastle with nothing to do waits, and starts a new cycle only when something changes on GitHub: an issue labelled `ready-for-agent` is added or changes, an issue or pull request is closed, `ready-for-human` is removed, or `retry` is added (`.sandcastle/waiting.mts`). So after pushing, comment on the issue that reads the result, for example `gh issue comment <number> --body "Result of experiment <name> is on main."`. That issue is labelled `ready-for-agent`, so the comment changes it and Sandcastle starts a cycle within its look interval. A Sandcastle already running a cycle picks the result up at the next one. If the push is refused because `main` moved, run `git pull --rebase` and push again. The result commit only adds files under `results/<name>/`, so it rebases cleanly.
