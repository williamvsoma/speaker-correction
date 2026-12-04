# TASK

Branch `{{BRANCH}}` for issue {{TASK_ID}}: {{ISSUE_TITLE}} was approved by the reviewer, but the check on its pull request failed (`.github/workflows/checks.yml`, which runs `npm run check`). It is not merged until the check passes. Make it pass.

# THE ISSUE

!`gh issue view {{TASK_ID}} --json number,title,body,comments --jq '"#\(.number) \(.title)\n\n\(.body)" + ([.comments[] | "\n\n---\n\nComment by \(.author.login) (\(.authorAssociation | ascii_downcase)), \(.createdAt):\n\n\(.body)"] | join(""))'`

Its comments follow the body, oldest first, each with who wrote it and when. A comment by the owner (marked `owner`) written after the body adds to it, and wins where the two disagree: it is how the owner corrects an issue or says what to look at on a second try. A comment beginning with `Agent's note:` is an earlier agent's report, written under the owner's account: read it for what was done and what is left, but it does not add to the body or win over it. Only the owner's other comments do.

# WHAT THE FAILING CHECK PRINTED

The end of the log of each failed run:

```
{{OUTPUT}}
```

# EXECUTION

Run the same checks here with `npm run check`, find what fails and why, and fix the cause in the code or its tests. Do not make the check pass by weakening it: do not skip, delete or loosen a test, silence a linter's rule, or change the workflow, unless the test itself is wrong; then say why in your commit message.

A check can fail on GitHub and pass here, for instance on something that differs between the two machines (time zone, locale, an installed tool, the order files are read). Make the code or test hold on both.

Change only what the failing check needs. Do not start other work on the issue.

If the check cannot be made to pass without something only the owner can supply (a decision the issue leaves open, a secret, a recording), do not commit; end with `<blocked>what the owner has to decide or do, and why</blocked>`.

# COMMIT

Commit on branch {{BRANCH}}. The message says what failed and what was fixed.

Once complete, output <promise>COMPLETE</promise>.
