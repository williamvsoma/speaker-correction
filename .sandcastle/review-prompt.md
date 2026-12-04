# TASK

Review the work on branch `{{BRANCH}}` for issue {{TASK_ID}}: {{ISSUE_TITLE}}. This is review round {{ROUND}} of at most {{MAX_ROUNDS}}.

You report. You do not change code: another agent applies your findings, and you see its result in the next round.

# CONTEXT

## The issue

!`gh issue view {{TASK_ID}} --json number,title,body,comments --jq '"#\(.number) \(.title)\n\n\(.body)" + ([.comments[] | "\n\n---\n\nComment by \(.author.login) (\(.authorAssociation | ascii_downcase)), \(.createdAt):\n\n\(.body)"] | join(""))'`

Its comments follow the body, oldest first, each with who wrote it and when. A comment by the owner (marked `owner`) written after the body adds to it, and wins where the two disagree: it is how the owner corrects an issue or says what to look at on a second try. A comment beginning with `Agent's note:` is an earlier agent's report, written under the owner's account: read it for what was done and what is left, but it does not add to the body or win over it. Only the owner's other comments do.

## Branch diff

!`git diff {{BASE_BRANCH}}...{{BRANCH}}`

## Commits on this branch

!`git log {{BASE_BRANCH}}..{{BRANCH}} --format='%h %s%n%n%b'`

# REVIEW

Review along two axes, and keep them apart in your findings.

1. **Spec.** Take each acceptance criterion in the issue in turn and decide whether the branch meets it, from the code and its tests. A criterion that is not met, or met only in part, is a finding. So is work the issue did not ask for.
2. **Standards.** Check the change against @.sandcastle/CODING_STANDARDS.md, the terms in `GLOSSARY.md` and what `docs/adr/` holds on the area (the decision register `docs/adr/decisions.md` and any numbered ADR). Look for defects: wrong behaviour, unhandled edge cases, behaviour with no test, security problems, needless complexity.
3. **Tried.** A branch that changes what the program computes or does (the corrector, the forward model, training, measurement, any script a person runs) must show it was run, not only tested: tests pass on small made-up signals. Look for `Tried:` in the branch's commit messages: it has to say what was run, on what, and what was seen, concretely enough that the owner could check it. A statement that is missing or vague ("tried it, works") is a finding: the branch has to be run and the commit has to say so. Run it yourself as well, and report what you saw. A sandbox has no audio interface, so nothing here can play or record, and nothing may try to. A statement that says plainly it was not tried because it needs the rig (the speakers, the audio interface, the mics and the room at home) is not vague; see VERDICT. A branch that changes only documents needs no `Tried:`.

Run the checks yourself: `npm run check`. A failing check is a finding. So is a check the branch brings (Python tests, a linter) that `npm run check` does not run: the pull request is then not checked on it.

A finding is something that must change before this can merge. Leave out matters of taste and anything you would not hold the merge for. Each finding names the file and says what is wrong and what right looks like, so the other agent can act on it without asking.

# VERDICT

Choose one:

- `approve`: every acceptance criterion is met, the checks pass, and you have no findings.
- `changes`: there are findings another agent can fix from your description.
- `human`: you need one specific thing from the owner that no agent can supply, and you can say exactly what it is. That is a decision the issue, the glossary and the ADRs leave open or answer in two ways, or a check that cannot be made in this sandbox because it needs the rig, a recording the repository does not hold, credentials or a judgement about how something sounds.

A branch whose issue can only be shown to work on the rig is not approved on tests alone: when an agent has nothing else to fix, the verdict is `human`, `humanReason` says it is to be tried on the rig, and `steps` gives the exact steps to try it (the setup, the command, the level, what to listen or look for), each one you could not do yourself marked `"seen": false` with what it should show. Every step that plays sound stays within `03-architecture/level-limits.md` and says the level.

Asking the owner stops the work until they answer, so it is the last resort. Anything an agent can fix is `changes`, also when the same finding has come back unfixed: describe it more exactly this time. Do not use `human` because the change is large, touches a sensitive area or leaves you unsure; review it more closely and give `approve` or `changes`.

# OUTPUT

End with your verdict as a JSON object wrapped in `<review>` tags, and nothing after it:

<review>
{"verdict": "changes", "summary": "One or two sentences on the state of the branch.", "findings": ["src/corrector/effort.py: the effort penalty is applied to the cross paths only; apply it to all four linear filters."], "humanReason": "", "steps": [], "tried": "Ran the simulated training for 200 steps on generated noise: the error at the mic fell from -6.1 dB to -31.4 dB, and the largest boost stayed at the 6 dB cap.", "notTried": [{"what": "the first recordings", "why": "the issue names recordings/2026-12-10/, and no such folder is in the repository"}]}
</review>

`findings` is empty for `approve`. For `human`, `humanReason` is the ask itself, written to the owner: the question to answer or the check to make, with the files and the options it concerns. The owner reads it at the top of the pull request without having seen this review, so it has to stand alone. "Please take a look" is not an ask. For the other verdicts it is an empty string.

`steps` are, for `human`, the steps the owner is to do, in order; the pull request lists them under the ask, the seen ones and the unseen ones apart. Leave them out of `humanReason`. Every step you ask of the owner that has `"seen": true` is a command you have run yourself, here, with the result you give. A step you could not do yourself (it needs the rig, or a recording that is not here) has `"seen": false`, with `expect`, what the owner should find when they get there, and `otherwise`, what to do if what they find differs from that. For example:

```json
"steps": [
  {"step": "Run npm run check on the branch.", "seen": true},
  {"step": "With the gain as in the setup guide, play the level check up to the chosen ceiling.", "seen": false, "expect": "The level at the mic rises in step with the input at every step, and the run ends at the ceiling.", "otherwise": "If it stops early and reports limiting, lower the ceiling as D-22 says and say so on the pull request."}
]
```

For the other verdicts, and for a `human` ask with nothing to run or set up, `steps` is empty.

`tried` is, for a branch that changes what the program computes or does, what was run and what was seen, as the commit messages or your own run show it, written for the owner; it goes into the pull request under "Tried". When it was not run, say so and why. For a branch that changes only documents it is an empty string.

`notTried` lists what could not be tried, by you or in the commit messages: each entry has `what` (the rig, a recording, a tool the sandbox lacks, or something else you name) and `why` (what the command answered, or what stood in the way). It opens the pull request, ahead of everything else, because it is the first thing the owner needs: "generated signals stood in for the recordings" deep in `tried` is easily missed. It is empty when everything was tried or there was nothing to try. An approved branch whose `notTried` lists anything is not merged: it is held for the owner, so list every one and give a `why` that names what stood in the way.
