# TASK

Fix issue {{TASK_ID}}: {{ISSUE_TITLE}}

The issue, with its comments, is under "The issue" below. If it has a parent spec, pull that in too, with its comments (`gh issue view <ID> --comments`).

Read `AGENTS.md`, `GLOSSARY.md` and what `docs/adr/` holds on the area (the decision register `docs/adr/decisions.md` and any numbered ADR) before writing code, and use the glossary's terms in code, tests and commit messages.

Only work on the issue specified.

Work on branch {{BRANCH}}. Make commits and run tests.

The branch may already hold an earlier try, whose pull request the owner sent back for a second try (labelled `retry`). Then go on from the branch as it is, and do what the owner's comment on the issue says the second try is to do; it is among the comments below, after the earlier try's.

# CONTEXT

## The issue

!`gh issue view {{TASK_ID}} --json number,title,body,comments --jq '"#\(.number) \(.title)\n\n\(.body)" + ([.comments[] | "\n\n---\n\nComment by \(.author.login) (\(.authorAssociation | ascii_downcase)), \(.createdAt):\n\n\(.body)"] | join(""))'`

Its comments follow the body, oldest first, each with who wrote it and when. A comment by the owner (marked `owner`) written after the body adds to it, and wins where the two disagree: it is how the owner corrects an issue or says what to look at on a second try. A comment beginning with `Agent's note:` is an earlier agent's report, written under the owner's account: read it for what was done and what is left, but it does not add to the body or win over it. Only the owner's other comments do.

Here are the last 10 commits:

<recent-commits>

!`git log -n 10 --format="%H%n%ad%n%B---" --date=short`

</recent-commits>

# EXPLORATION

Explore the repo and fill your context window with relevant information that will allow you to complete the task.

Pay extra attention to test files that touch the relevant parts of the code.

# EXECUTION

If applicable, use RGR to complete the task.

1. RED: write one test
2. GREEN: write the implementation to pass that test
3. REPEAT until done
4. REFACTOR the code

# TRYING IT

Tests pass on small made-up signals. A branch that changes what the program computes or does (the corrector, the forward model, training, measurement, any script a person runs) is also run before it is committed: run what the issue is about as a person would, on generated signals or on recordings the repository holds, and look at what it prints or writes against what the issue asks for.

Say so in the commit message under `Tried:`: the command you ran, what it was run on, and what you saw, with the numbers that show the change works. "Tried it, works" says neither. A branch that changes only documents needs no `Tried:`.

A run here is a short one. Where the issue brings an experiment for the job runner (`experiments/<name>/` with `job.toml`), prove it with the tiny CPU run the issue asks for, or a configuration cut down until it ends within a few minutes. The full configuration is the job runner's to run, on the desktop, after the merge (`docs/agents/job-runner.md`): do not start it here, and write under `Tried:` that it was left to the runner. Never wait on a command for more than five minutes without output. An agent that prints nothing for ten minutes is stopped and its uncommitted work is lost, and a run it started in the background goes on using the machine. Stop any background run you started before you finish.

A sandbox has no audio interface. Nothing here can play or record, and nothing may try to: playback is the owner's to start, within `03-architecture/level-limits.md`. Where the issue can only be shown to work on the rig (the speakers, the audio interface, the mics and the room at home), do everything that can be done without it, and write `Tried: not tried, needs the rig`, followed by the exact steps that would try it and what each should show. Where something else stood in the way (a tool the sandbox lacks, a recording that is not in the repository), say which and what the command answered.

# FEEDBACK LOOPS

Before committing, run `npm run check` and make sure it passes. It is what the check on the pull request runs (`.github/workflows/checks.yml`). When the branch brings a new kind of check (the first Python tests, a linter), add it to `npm run check` and, where it needs a tool the workflow does not install, to the workflow, so the pull request is checked on it too.

# COMMIT

Make a git commit. The commit message must:

1. Say what was completed and reference the issue
2. Name the key decisions made
3. Note blockers or what is left for the next iteration

Keep it concise.

# THE ISSUE

If the task is not complete, leave a comment on the issue with what was done, starting with the line `Agent's note:`. Agents run `gh` under the owner's account, so this line is how a later agent tells your report from the owner's own comments.

Do not close the issue, push the branch or open a pull request. The branch is reviewed next, and the pull request that closes the issue is opened for you.

Once complete, output <promise>COMPLETE</promise>.

# FINAL RULES

ONLY WORK ON A SINGLE TASK.
