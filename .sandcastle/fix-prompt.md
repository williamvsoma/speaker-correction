# TASK

A reviewer looked at branch `{{BRANCH}}` for issue {{TASK_ID}}: {{ISSUE_TITLE}} and asked for changes. Make them.

# THE ISSUE

!`gh issue view {{TASK_ID}} --json number,title,body,comments --jq '"#\(.number) \(.title)\n\n\(.body)" + ([.comments[] | "\n\n---\n\nComment by \(.author.login) (\(.authorAssociation | ascii_downcase)), \(.createdAt):\n\n\(.body)"] | join(""))'`

Its comments follow the body, oldest first, each with who wrote it and when. A comment by the owner (marked `owner`) written after the body adds to it, and wins where the two disagree: it is how the owner corrects an issue or says what to look at on a second try. A comment beginning with `Agent's note:` is an earlier agent's report, written under the owner's account: read it for what was done and what is left, but it does not add to the body or win over it. Only the owner's other comments do.

# THE REVIEWER'S FINDINGS

{{FINDINGS}}

# EXECUTION

Address every finding. If you believe one is wrong, do not silently skip it: say so in your commit message with the reason.

The issue above gives its acceptance criteria. Use the terms in `GLOSSARY.md`.

Where a finding is about behaviour, write or fix the test first, then the code.

A finding that the branch was not tried is addressed by trying it: run what the issue is about as a person would, on generated signals or on recordings the repository holds, and say under `Tried:` in the commit message the command you ran, what it was run on and what you saw. A sandbox has no audio interface, so nothing here can play or record, and nothing may try to. Where it can only be tried on the rig, write `Tried: not tried, needs the rig`, followed by the exact steps that would try it and what each should show.

Change only what the findings need. Do not start other work on the issue.

# FEEDBACK LOOPS

Before committing, run `npm run check` and make sure it passes.

# COMMIT

Commit on branch {{BRANCH}}. The message says which findings were addressed.

Once complete, output <promise>COMPLETE</promise>.
