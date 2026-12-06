# Building with agents

Work is tracked in GitHub issues. Each issue lists the issues it waits for under `## Blocked by`, and an issue an agent can do alone carries the label `ready-for-agent`.

[Sandcastle](https://github.com/mattpocock/sandcastle) runs agents on those issues in sandboxes, in cycles. The loop is the code in `.sandcastle/`, adapted from the one in `williamvsoma/transaction-classifier`; `main.mts` describes it in full at its top.

## A cycle

1. **Land.** Pull requests you have released since the last cycle are merged, and what was stacked on them after it.
2. **Plan.** An agent reads the open issues labelled `ready-for-agent` and the open pull requests, and lists the issues nothing blocks (`plan-prompt.md`). It is given every such issue: in full when GitHub records no open blocker for it, otherwise by number, title and the open issues it waits on. Only a real dependency blocks an issue; changing the same files does not. An issue that names an artifact it is checked against (a recording, a measurement) is left out until the file is in the repository at the path the issue gives.
3. **Build.** Up to `MAX_PARALLEL_TICKETS` issues are worked at once, each in its own sandbox on the branch `sandcastle/issue-<number>`. An implementer writes the change (`implement-prompt.md`). A reviewer checks it against the issue's acceptance criteria and `CODING_STANDARDS.md` and gives a verdict: `approve`, `changes` or `human` (`review-prompt.md`). On `changes` a fixer applies the findings (`fix-prompt.md`) and the reviewer looks again, for at most `MAX_REVIEW_ROUNDS` rounds.
4. **Deliver.** Each branch is pushed and gets a pull request whose description says `Closes #<number>`. An approved one is squash-merged once the check (`.github/workflows/checks.yml`, which runs `npm run check`) has passed on the commit to be merged. A failing check goes to a fixer with its output (`check-fix-prompt.md`). A branch that no longer merges is brought up to date by an agent (`update-prompt.md`).

With nothing to do the run waits, looking at GitHub every few minutes without an agent. With less than 20% of the Claude subscription's 5-hour window or 5% of its weekly window left, it starts no new ticket until enough is left again.

## What is left to you

A sandbox has no audio interface: nothing an agent runs can play or record, and the prompts forbid trying. So:

- A change to what the program computes or does must say under `Tried:` in its commits what was run and what was seen. The pull request repeats it under `Tried`.
- An issue that can only be shown to work on the rig ends with the verdict `human`: the pull request is labelled `ready-for-human`, with the steps to try it under `Needs your input` at its top.
- An approved pull request that lists anything under `Not tried` is held the same way.

Training and simulation runs on the GPU are not done in a sandbox: the [job runner](job-runner.md) runs them in a checkout of its own on the desktop and commits each result.

A held pull request is released by removing `ready-for-human` from it; a running Sandcastle merges it within a few minutes. To send it back for more work an agent can do, say in a comment on its issue what the second try is to do, and label the pull request `retry`. Meanwhile other issues are built on top of it and merged after it.

```sh
gh pr list --label ready-for-human
gh pr view <pr> --json body --jq .body   # the ask, under "Needs your input"
```

## Running it

Sandcastle runs from the branch the work should land on, in a checkout of its own with no uncommitted changes.

```sh
npm install
cp .sandcastle/.env.example .sandcastle/.env   # then fill in the two tokens
npm run sandcastle
```

`.sandcastle/.env` holds `CLAUDE_CODE_OAUTH_TOKEN` (from `claude setup-token`) and `GH_TOKEN`; it is never committed. Pull requests and merges are made on the host with its own `git` and `gh` logins. Everything a run prints is also added to `.sandcastle/logs/run.log`. Stop it with Ctrl+C: it prints why each open pull request is still open.

On the desktop at home the checkout is `~/selfhost/sandcastle/speaker-correction`, and the run is kept in a tmux session:

```sh
~/selfhost/sandcastle/speaker-correction/.sandcastle/at-home.sh   # starts it, or shows the one going; leave with Ctrl-b d
```

### Pausing for a collection session

Nothing may run on the desktop while a take is recorded ([ADR 0004](../adr/0004-recordings-and-training-runs.md)). Before the first take, the collection program pauses Sandcastle over SSH, and resumes it when the session ends. It does so with the job runner's pause, through [one command for the whole desktop](#pausing-the-whole-desktop); Sandcastle's own control is:

```sh
ssh desktop selfhost/sandcastle/speaker-correction/.sandcastle/collection-control.sh pause --wait 600
ssh desktop selfhost/sandcastle/speaker-correction/.sandcastle/collection-control.sh status
ssh desktop selfhost/sandcastle/speaker-correction/.sandcastle/collection-control.sh resume
```

- A paused run starts nothing: it holds before each cycle and again before it plans, and looks every 10 seconds whether it has been resumed. Work it has already started, the tickets being built and their pull requests being delivered, is finished first, which can take an hour.
- The first word printed and the exit status give the state: `paused` (0) once the run holds or waits for work, or no run is alive in the checkout; `pause pending` (3) while it still works; `running` (4, from `status`) with no pause requested; `failed` (1) when the state cannot be read or written; 2 for a command it does not know. `resume` prints `resumed` (0).
- `pause` records the request and says the state at once; with `--wait <seconds>` it waits up to that long for the pause to be confirmed, saying the state every 30 seconds. A pause still pending after the wait is not confirmed, and the collection program asks William, as ADR 0004 says.
- Both are safe to repeat. The request stays in `.sandcastle/pause.json` until `resume`: a run stopped and started again during the pause holds before any ticket work, and a pause with no run alive is confirmed. What the run is doing is in `.sandcastle/activity.json`. Git ignores both.

### Pausing the whole desktop

The collection program does not call the two pauses itself; `speaker-correction collect --session <id>` runs `desktop pause` over SSH before its first take ([session admission](../../GLOSSARY.md#session-admission)), and `desktop resume` when the session ends: `collect` once its plan is complete, `speaker-correction session end --session <id> --outcome cancelled|failed` when the agent ends it otherwise ([session end](../../GLOSSARY.md#session-end)). A mic move or a latched stop keeps the pause. One pair of commands, run in this checkout over SSH, pauses the [job runner](job-runner.md#pausing-the-runner-for-a-collection-session) in its checkout and then Sandcastle here, and resumes them (`src/speaker_correction/desktop.py`):

```sh
ssh desktop 'cd selfhost/sandcastle/speaker-correction && uv run --locked speaker-correction desktop pause --session <id>'
ssh desktop 'cd selfhost/sandcastle/speaker-correction && uv run --locked speaker-correction desktop resume --session <id>'
```

They need nothing started beyond what is running already: the runner's `jobs serve` and Sandcastle from `at-home.sh`. Either may be stopped; a pause with no run alive is confirmed, and a run started during it holds. The runner's checkout is `~/selfhost/job-runner/speaker-correction` and Sandcastle's `~/selfhost/sandcastle/speaker-correction`; `--runner <checkout>` and `--sandcastle <checkout>` name others. An SSH command gets no login shell's PATH: if `uv` is not found, write `~/.local/bin/uv`.

The contract with the collection program:

- `pause` takes the session's hold on the runner's pause, which stops a running job (it stays pending) and waits up to `--timeout` seconds (60) for no experiment to run. It then requests Sandcastle's pause and waits up to `--wait` seconds (600) for the work Sandcastle has started to finish.
- Standard output is one JSON object, whatever the outcome; what the workers said goes to standard error as it is said, then one line per worker:

  ```json
  {"session": "<id>", "command": "pause", "ok": false, "workers": {
    "runner": {"state": "acquired", "held": true, "detail": "paused for <id>; ..."},
    "sandcastle": {"state": "failed", "held": true, "unconfirmed": true, "reason": "not confirmed after 600 s: pause pending: ..."}}}
  ```

  Each worker's `state` is `acquired` (this session paused it), `already_paused` (something else had paused it) or `failed`, with the `reason`. `held` says whether the session holds something on it that `resume` releases. The runner's pause has holders, so the session holds its own hold on it even when it was already paused, and the runner stays paused if the earlier holder resumes first. Sandcastle's pause is one request: the session holds it only when it made it. Its `resume` clears that request even if someone asked for a pause after it, since the request has no holders.
- Exit 0: both are confirmed paused, and no work of either is running. Exit 3: each pause asked for stands, but one is not confirmed yet (a job or a ticket still runs). Exit 1: anything else failed, a worker or the command (a bad session id, say). Then the collection program asks William, as ADR 0004 says.
- Nothing is rolled back. A worker paused before the other failed stays paused until `resume`.
- What the session holds is also kept here, in `.runs/desktop-sessions/<id>.json`, which Git ignores, written before each worker is asked and again after. The command ignores the hangup of a dropped SSH connection and goes on to the end. So the pause stays held when the connection drops, the collection program fails or the session is cancelled, and `resume` finds what to release though the reply never reached the MacBook.
- `resume` releases only what the session holds, and prints the same kind of JSON object: each worker `resumed`, `left_paused` (paused by something else, and left so), `not_held`, or `failed` with the reason. It exits 1 when a worker failed to resume, naming it; run it again once that is fixed. It is safe to repeat: a second `resume` releases nothing more, and leaves alone a pause someone else asked for since. A worker whose pause the session had, but no longer has (its hold released by hand, say), is `not_held`.
- A `resume` may come while the session's `pause` still waits on a worker, after the collection program gave up on it or the connection dropped. The two never run at once: each holds the session's lock, `.runs/desktop-sessions/<id>.lock`. The resume ends the waiting pause, which asks no further worker and replies `failed` for what it did not finish, then releases everything the pause took. Afterwards nothing stays paused for the session, and it is over: a later `pause --session <id>` pauses nothing and exits 1, so a new session uses a new id.
- Where this checkout has no record of the session, `resume --state -` reads the pause's reply on standard input: `ssh desktop '... desktop resume --session <id> --state -' < pause-reply.json`. Where the record exists, it wins.

### More than one machine

Runs on several machines can work the issues side by side, each on a Claude subscription of its own, so each has its own usage windows. A run claims an issue on GitHub with its own label, `building:<runner>`, before it builds the issue or lands its pull request, and takes the label off once the pull request is merged or waits for you. Every run leaves alone an issue that carries another run's label. When two runs claim the same issue at once, the label GitHub recorded first wins and the other run takes its own off (`.sandcastle/claims.mts`).

`<runner>` is the machine's host name, or what `SANDCASTLE_RUNNER` says in the environment. A run that is stopped takes its labels off; one that is killed leaves them, and takes them off when it is started again. A label left by a machine that will not run again is removed by hand:

```sh
gh issue list --label building:<runner>
gh issue edit <issue> --remove-label building:<runner>
```

Every run has to have this code: a run from before it claims nothing and builds what the others hold.

A change to the loop's own code (`.sandcastle/*.mts`) takes effect only after a restart; the run says so when a pull brings one. The prompts and the coding standards are read fresh for each agent.

## Checks

`npm run check` is the one check: the links between the Markdown files (`dev/links.mts`), the Sandcastle, dev and Python tests (`uv run pytest`), the Rust workspace's tests (`cargo test` in `runtime/`), the Python linter (`uv run ruff check`), the Rust format and lint (`cargo fmt --check`, `cargo clippy --deny warnings`), and the type check. The cloud check runs the same command on Linux. The Rust is the one `runtime/rust-toolchain.toml` names: `runtime/install-rust.sh` installs it, in each ticket's sandbox when it is set up, in the cloud check, and once by hand on a machine that runs the check itself. A change that brings a new kind of check (the first Python tests, a linter) adds it to `npm run check`.
