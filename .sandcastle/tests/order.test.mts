// Only the first few unblocked issues are started in a cycle. The ones about
// an open pull request go first, so work that waits for the owner is not kept
// waiting behind new work.

import { describe, expect, test } from "vitest";
import type { PullRequest } from "../landing.mts";
import { openPullRequestsFirst, withSecondTries } from "../order.mts";

const issue = (id: string, on = "") => ({
  id,
  title: `Title of ${id}`,
  branch: `sandcastle/issue-${id}`,
  on,
});

test("issues built on an open pull request start before those built from the base branch", () => {
  const ordered = openPullRequestsFirst([
    issue("185"),
    issue("180", "sandcastle/issue-159"),
    issue("186"),
    issue("181", "sandcastle/issue-158"),
  ]);

  expect(ordered.map((i) => i.id)).toEqual(["180", "181", "185", "186"]);
});

test("the planner's order stands when no issue is built on a pull request", () => {
  const planned = [issue("3"), issue("1"), issue("2")];

  expect(openPullRequestsFirst(planned)).toEqual(planned);
});

describe("a pull request sent back for a second try", () => {
  const open = (n: number, into: string, sentBack: boolean): PullRequest => ({
    number: n,
    url: `https://github.invalid/pull/${n}`,
    title: `Title of ${n - 100}`,
    body: "",
    branch: `sandcastle/issue-${n - 100}`,
    into,
    waiting: true,
    sentBack,
  });
  const names = { base: "main", branchPrefix: "sandcastle/issue-" };

  test("has its issue planned again on its own branch, built on what the pull request goes into, with the issues built on an open pull request", () => {
    const issues = withSecondTries(
      [issue("185"), issue("180", "sandcastle/issue-159")],
      [open(259, "main", false), open(258, "sandcastle/issue-159", true), open(250, "main", true)],
      names,
    );

    expect(issues).toEqual([
      { ...issue("150"), secondTry: true },
      { ...issue("158", "sandcastle/issue-159"), secondTry: true },
      issue("180", "sandcastle/issue-159"),
      issue("185"),
    ]);
  });

  test("has its issue planned once, also when the planner lists it", () => {
    const issues = withSecondTries([issue("150"), issue("185")], [open(250, "main", true)], names);

    expect(issues.map((i) => [i.id, i.secondTry ?? false])).toEqual([
      ["150", true],
      ["185", false],
    ]);
  });
});
