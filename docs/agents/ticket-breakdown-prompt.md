# Prompt: break the specification into issues

Hand this file to a fresh agent session in a checkout of the repository. It was agreed with William on 2026-12-04.

---

## The job

Turn this repository's specification into GitHub issues, so that when every issue you create is closed, the project is finished: the corrector is trained, evaluated, and running on William's MacBook behind a menu-bar icon. Cover every roadmap stage, 0 to 7, in full. Nothing is built yet.

The specification is detailed and settled. Your work is cutting it well, not designing it. Where it leaves a choice open, create an issue for the choice; do not make it yourself.

You are done when the issues exist, are linked, and pass the checks under [Verify](#verify).

## Keep your own context small

The documents come to about 2,500 long lines, and you will write well over a hundred issues. An agent that holds all of that at once works badly. So you are the coordinator: you hold the decisions in this file, the stage map and the dependencies between issues. Subagents do the reading and the drafting.

- Read yourself only the files under [Read first](#read-first).
- Give each roadmap stage, and each foundation area, to one subagent. It reads that stage's documents and drafts the issues for it. Size the job so the subagent also finishes with room to spare: split a stage in two when it would draft more than about twenty issues.
- A subagent starts knowing nothing. Give it this file's path, its stage, the documents to read, and the issues from other stages that its issues may need to be blocked by. Ask for its drafts as files in a scratch folder, and for a short reply: one line per issue with title, label and blockers.
- Read the one-line lists, not the drafts. Open a draft only to settle a dependency or a doubt.

## Read first

- `README.md`, `05-plan/roadmap.md`, `05-plan/build-checklist.md`, `05-plan/at-home-checklist.md`
- `docs/adr/0001` to `0004`: the decisions that shape the issues
- `docs/agents/sandcastle.md`, `docs/agents/issue-tracker.md`, `docs/agents/triage-labels.md`
- `.sandcastle/plan-prompt.md`: how Sandcastle decides which issue to start. Your issues are its input.
- `.sandcastle/CODING_STANDARDS.md`

Leave the rest (`01-idea/`, `03-architecture/`, `04-decisions/`, `06-research/`, `GLOSSARY.md`, `docs/adr/decisions.md`) to the subagents that need them.

## What is decided

**Who does an issue** (ADR 0003). Anything that needs nothing from William is done by an agent.

| Label | Who | Use it for |
|---|---|---|
| `ready-for-agent` | Sandcastle, in a sandbox on the Linux desktop | Code, tests, documents, experiment scripts, reading results. The default. |
| `ready-for-mac-agent` | An agent session on the MacBook | Code that builds only on macOS: the Core Audio layer and the Swift app. No sound plays. |
| `ready-for-human` | William | Anything that plays or records, needs hands on the rig, or needs ears. |
| `tracker` | Nobody | One per roadmap stage. |

A sandbox has no audio device, no GPU and no macOS toolchain. Only the MacBook plays and records. Data collection needs William for the mics; the agent runs the takes in between.

**The stack** (ADRs 0001, 0002). The offline system is one Python package with `uv`, PyTorch, NumPy, SciPy and `soundfile`; `pytest` and `ruff` join `npm run check`. The corrector that runs while music plays is Rust, tested sample for sample against the Python system's output. A Swift menu-bar app switches it on and off. BlackHole is the virtual audio device. The Rust arithmetic builds on Linux; only the Core Audio layer and the Swift app are `ready-for-mac-agent`.

**Recordings and training** (ADR 0004). Recordings are FLAC in `~/data/speaker-correction/` on both machines, copied with `rsync`, listed in a take manifest in the repository. A job runner on the Linux host runs experiments on the GPU and commits the results. Nothing trains while a take is recorded.

**Numbers from the rig** (ADR 0003). A rig issue commits what it measured to `rig/measured.toml`. An issue that needs a number is blocked by the issue that produces it and names the key it reads. Never write an issue around a guessed value.

## Trackers

Create one `tracker` issue per roadmap stage, 0 to 7. Its body is the stage's exit test, copied from the roadmap, and a line on what the stage is for. Every other issue is a sub-issue of exactly one tracker. A tracker carries no triage label, so neither Sandcastle nor William's queue picks it up.

Work that serves every stage belongs under the stage that first needs it. That includes the Python package and its check, the job runner, the data folder mount and `rsync` command, the take manifest, and `rig/measured.toml` with its reader.

## How to cut

**Size.** Sandcastle works each `ready-for-agent` issue with Claude Opus 5.5 at medium effort, in one session. Cut for that reader: one behaviour or one module, a handful of files, a result it can prove with a test. If describing the issue takes more than a screen, or it has more than about six acceptance criteria, split it. When unsure, cut smaller.

**Thin slices first** (ADR 0001). Stage 1 starts with the package and its check, then one end-to-end path: a simulated room, a linear fit, one held-out error number. Later issues widen that path: the simulated distortion, the neural candidates, the effort penalty, the cross-feed cap, the error weightings, the controls. Prefer an issue that adds one thing to a running pipeline over one that builds a layer nothing uses yet.

**Independent work stays unblocked.** Only a real dependency blocks an issue: code or a decision the other issue creates. Touching the same files does not. The playback pre-check in `03-architecture/level-limits.md` needs no hardware and nothing else, so it can start on day one.

**An experiment is three issues.**

1. `ready-for-agent`: write the experiment script and its configuration, and prove it on a tiny CPU run in a test.
2. The run itself. On generated data the job runner does it, so this is the queue entry made in step 1, not an issue. On real recordings it follows the collection issue that produces them.
3. `ready-for-agent`: read the result file and write the note that answers the question, updating the decision or open question it settles. This issue names the result file's path under `results/`, so Sandcastle holds it until the file exists.

No issue asks an agent to wait on a training run. An agent that prints nothing for ten minutes is stopped.

**Rig work is cut by sitting.** Group William's tasks by what he can do in one visit to the room, not one issue per checklist line. Each gives numbered steps, the safety rules that apply, and exactly what to commit: which keys in `rig/measured.toml`, which takes in the manifest. Where an agent can prepare something first (a script that plays the pink noise and reads the level, a form to fill in), make that a separate `ready-for-agent` issue that blocks the sitting.

**Code for the rig is written before the rig is used.** The measurement program is written by agents with the audio device behind an interface, and tested against a fake device. Sandcastle will hold such a pull request for William to try on the rig. Say in the issue what he should try.

**Open choices become issues.** Examples: the headroom choice in Q-06, which room-correction tool stage 7 compares against (Q-12), and the items under "On the table" in `docs/adr/decisions.md` that wait for an experiment. Label each by who can settle it, and block it by the experiment it waits for.

## What every issue says

Write for a reader who has seen nothing but the issue and the repository.

```markdown
## What to build
One short paragraph: the behaviour, and why the project needs it.

## Read first
The two to five files or sections that hold the detail, with the decision IDs that bind the work (D-14, P-27, ADR 0002).

## Acceptance criteria
- [ ] Checkable statements. For code: what a test shows. For a rig task: what is committed, and where.

## Blocked by
- #123 (what it provides)
None when nothing blocks it.
```

- Use the terms in `GLOSSARY.md`. Cite decisions by ID and do not restate them at length: link to the section.
- An issue that is checked against a file gives the file's path in the repository. Sandcastle skips an issue whose file is missing.
- No test plays or records. Code that produces a signal for playback checks it against `03-architecture/level-limits.md` first. Say so in every issue this touches.
- If an issue would contradict a decision, do not write it. Report the conflict to William.
- Titles say what will be true when the issue is closed: "The pre-check refuses a file above full scale".

Record each blocker three ways, as `docs/agents/issue-tracker.md` describes: the `## Blocked by` section, GitHub's native dependency, and the sub-issue link to the tracker.

## Coverage

The cut is complete when each of these maps to at least one issue:

- every bullet and exit test in `05-plan/roadmap.md`
- every box in `05-plan/build-checklist.md` and every open box in `05-plan/at-home-checklist.md`
- every question under "Choices to make" and "Answered by experiment" in `04-decisions/open-questions.md`
- every check in `04-decisions/assumptions.md` and every response in `05-plan/risks.md`
- every item under "On the table" in `docs/adr/decisions.md`
- every consequence in ADRs 0001 to 0004: the Rust port, the menu-bar app, BlackHole, the job runner, the data folder and manifest, the pause before recording

Have each subagent return this mapping for its stage.

## Steps

1. **Plan.** Run the subagents. Assemble their lists into `docs/agents/issue-plan.md`: per stage, every issue with its title, label and blockers, then the coverage mapping and the list of anything you could not place. Commit it and stop. Ask William to approve the plan. Create nothing on GitHub before he does.
2. **Create.** Create the labels `tracker` and `ready-for-mac-agent`. Create the trackers, then the issues in dependency order so each blocker has a number before it is cited. Link sub-issues and dependencies. Give creation to subagents by stage too, each working from the approved drafts.
3. **Verify.** Then delete `docs/agents/issue-plan.md`, since the tracker now holds the plan, and commit.

## Verify

- Every issue has exactly one of the three `ready-for-…` labels or is a tracker, and is a sub-issue of one tracker.
- Every number cited under `## Blocked by` exists and has a matching native dependency. No cycles.
- At least five `ready-for-agent` issues have no blockers, so Sandcastle has work on its first cycle.
- No `ready-for-agent` issue requires sound, a GPU inside the sandbox, macOS, a recording that is absent from the repository, or a number that no issue produces.
- Report to William: the count per label and per stage, the unblocked issues, and anything in the specification you left without an issue and why.
