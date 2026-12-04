# ISSUES

Here are the open issues labelled for agents that GitHub records no open blocker for:

<issues-json>

!`gh issue list --state open --label ready-for-agent --limit 1000 --json number,title,body,labels,comments,blockedBy --jq '[.[] | select([.blockedBy.nodes[] | select(.state == "OPEN")] | length == 0) | {number, title, body, labels: [.labels[].name], comments: [.comments[].body]}]'`

</issues-json>

The list above has already been filtered to issues ready for work.

Here are the other open issues labelled for agents, without their text. Each is recorded on GitHub as blocked by the open issues in its `blocked_by`:

<waiting-issues-json>

!`gh issue list --state open --label ready-for-agent --limit 1000 --json number,title,blockedBy --jq '[.[] | {number, title, blocked_by: [.blockedBy.nodes[] | select(.state == "OPEN") | .number]} | select(.blocked_by | length > 0)]'`

</waiting-issues-json>

A waiting issue stays out of the plan and out of `left`, with one exception. When every issue in its `blocked_by` is built, as described below, nothing blocks it any more: read it with `gh issue view <number> --json number,title,body,labels,comments` and treat it as an issue from the first list.

Here are the open pull requests:

<pull-requests-json>

!`gh pr list --state open --limit 100 --json number,title,headRefName,baseRefName,labels --jq '[.[] | {number, title, branch: .headRefName, into: .baseRefName, labels: [.labels[].name]}]'`

</pull-requests-json>

An open pull request from a branch named `sandcastle/issue-{id}` waits for the owner, or goes `into` the branch of one that does because it was built on it. Its work is not on the base branch yet.

An issue whose branch `sandcastle/issue-{id}` already has an open pull request is built. Leave it out of the plan. It no longer blocks the issues that wait on it, also when its pull request is labelled `ready-for-human`: such an issue is built on that pull request's branch (see `on` below).

An open pull request labelled `retry` was sent back by the owner for a second try, and its issue is not built. The run plans that issue again itself, on its own branch, so leave it out of `issues` too. Until the second try is delivered (the label is then gone), it blocks the issues that wait on it, as an open issue with no pull request does.

# TASK

Analyze the open issues and build a dependency graph. For each issue, determine whether it **blocks** or **is blocked by** any other open issue.

An issue B is **blocked by** issue A if:

- B requires code or infrastructure that A introduces
- B's requirements depend on a decision, interface or API shape that A will establish
- B names A under `## Blocked by`

Touching the same files or modules is not a reason to block an issue. Two issues that change the same module and do not depend on each other are both unblocked and are built side by side in the same cycle. When the second of them no longer merges, an agent brings its branch up to date and resolves the conflicts; the owner is asked only when the two changes truly contradict each other.

Each issue lists the issues it waits for under a `## Blocked by` heading. Treat every issue named there that is still open and has no open pull request as blocking, including ones missing from the list above because they are not labelled for agents.

An issue is **unblocked** if it has zero blocking dependencies on other open issues.

An issue **needs information** when one of its acceptance criteria names an artifact the work is checked against (a recording, a measurement, an export, figures from a file) and the implementer could not open it. Such material has to be in the repository. The issue must give the artifact's path, and the file must be there: check with `ls`. When the issue gives no path, or no file is at the path it gives, leave the issue out, however unblocked it is otherwise: an implementer who cannot read the artifact builds from a guess, and the owner finds out at the pull request.

For each unblocked issue, say what it is built `on`:

- `""` when it needs nothing from an open pull request. It is then built from the base branch and merged as soon as it is approved. This is the usual case.
- The branch of an open pull request (`sandcastle/issue-{id}`) only when the issue cannot be built without the work in it: it is blocked by that pull request's issue, or it needs code that exists only there. Its own pull request then waits until the owner has released that one, so never choose this for an issue that could be built from the base branch. Touching the same files is not a reason: a conflict is resolved when the pull request lands.
- When it needs the work in several open pull requests, name the one that holds the others (follow `into` down from it). If none holds them all, the issue is blocked: leave it out.

For each unblocked issue, assign a branch name using the exact format `sandcastle/issue-{id}` (no slug or other suffix). This must be deterministic so that re-planning the same issue always produces the same branch name and accumulated progress is preserved.

# OUTPUT

Output your plan as a JSON object wrapped in `<plan>` tags:

<plan>
{"issues": [{"id": "42", "title": "Fix auth bug", "branch": "sandcastle/issue-42", "on": ""}, {"id": "43", "title": "Show the auth error", "branch": "sandcastle/issue-43", "on": "sandcastle/issue-40"}], "left": [{"id": "44", "title": "Log the auth error", "reason": "Blocked by #42, open with no pull request."}, {"id": "41", "title": "Rename the login page", "reason": "Built: pull request #120 is open."}, {"id": "45", "title": "The forward model fits the first recordings", "reason": "Needs information: names the first recordings without a path, and none are in the repository."}]}
</plan>

List under `left` every issue from the first issue list, and every waiting issue you read, that is not under `issues`, with the reason in one short sentence: which open issues block it, the pull requests none of which holds the others, the open pull request that already builds it, or the artifact it needs information about (begin that reason with `Needs information:` and name the artifact and the path that was missing or empty). A person reads these reasons when the run stops.

Include only unblocked issues, ordered by which should start first: the ones built `on` an open pull request's branch come first, because their work already waits for the owner, and after them the ones that unblock the most other issues. Only the first few are started in one cycle. If every issue is blocked, the plan is empty: never include a blocked issue, however close to unblocked it looks. An issue waiting on one labelled `ready-for-human` that has no pull request stays waiting until that one is closed.

Always emit the `<plan>` tags, even when there is nothing to do. If there are no issues to work on at all, output `<plan>{"issues": [], "left": []}</plan>`; if every one of them is blocked, `issues` is empty and `left` lists them, so the run can wait for more work.
