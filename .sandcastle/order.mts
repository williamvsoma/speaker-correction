// Which issues start, and which first. Only the first few are started in one
// cycle, so the order decides what waits for the next one.

import type { Issue, PullRequest } from "./landing.mts";

// An issue built on an open pull request is about work that already waits for
// the owner (trying it on the rig, or what comes after it), so it goes before
// the issues built from the base branch. So does a second try, whose work
// waits in its own pull request. Within each group the planner's order stands.
export const openPullRequestsFirst = <T extends Pick<Issue, "on" | "secondTry">>(
  issues: T[],
): T[] => {
  const first = (issue: T) => issue.on !== "" || issue.secondTry === true;
  return [...issues.filter(first), ...issues.filter((issue) => !first(issue))];
};

// The planner's issues, with the issue of each open pull request the owner has
// sent back for a second try (labelled retry) planned again: on its own
// branch, built on what its pull request goes into, lowest pull request
// first. The planner leaves those issues out, as they have an open pull
// request; should it list one anyway, it is planned once.
export const withSecondTries = (
  planned: Issue[],
  pullRequests: PullRequest[],
  { base, branchPrefix }: { base: string; branchPrefix: string },
): Issue[] => {
  const secondTries: Issue[] = pullRequests
    .filter((pr) => pr.sentBack === true && pr.branch.startsWith(branchPrefix))
    .sort((a, b) => a.number - b.number)
    .map((pr) => ({
      id: pr.branch.slice(branchPrefix.length),
      title: pr.title,
      branch: pr.branch,
      on: pr.into === base ? "" : pr.into,
      secondTry: true,
    }));
  const again = new Set(secondTries.map((issue) => issue.id));
  return openPullRequestsFirst([
    ...secondTries,
    ...planned.filter((issue) => !again.has(issue.id)),
  ]);
};
