// A run ends with why each of its pull requests is still open, and which
// issues for agents it did not start and why.

import { expect, test } from "vitest";
import { notTriedSection, untriedAsk, withAsk } from "../description.mts";
import type { PullRequest } from "../landing.mts";
import { summary } from "../summary.mts";

const pr = (
  number: number,
  into: string,
  waiting: boolean,
  body = `Closes #${number - 100}\n\nWhat was done.`,
): PullRequest => ({
  number,
  url: `https://github.com/o/r/pull/${number}`,
  title: `Title ${number}`,
  body,
  branch: `sandcastle/issue-${number - 100}`,
  into,
  waiting,
});

const asking = (ask: string) =>
  `## Needs your input\n\n${ask}\n\nCloses #1\n\nWhat was done.`;

test("a pull request waiting for a person is shown with the first line of its ask", () => {
  const lines = summary({
    base: "main",
    pullRequests: [
      pr(110, "main", true, asking("Decide whether the rate is yearly.\nMore detail here.")),
    ],
    left: [],
  });
  expect(lines).toContain(
    "  #110 Title 110: waits for you: Decide whether the rate is yearly. Released when you remove ready-for-human from it.",
  );
});

test("an approved pull request held because something was not tried says so, and what", () => {
  const notTried = [{ what: "the rig", why: "a sandbox has no audio interface" }];
  const body = withAsk(`${notTriedSection(notTried)}Closes #17\n\nWhat was done.`, untriedAsk(notTried));
  const lines = summary({ base: "main", pullRequests: [pr(117, "main", true, body)], left: [] });
  expect(lines).toContain(
    "  #117 Title 117: waits for you: This is approved, but held because something was not tried. Released when you remove ready-for-human from it. Not tried: the rig.",
  );
});

test("a waiting pull request with no ask in its description says so", () => {
  const lines = summary({ base: "main", pullRequests: [pr(115, "main", true)], left: [] });
  expect(lines).toContain(
    "  #115 Title 115: waits for you: (no ask in its description). Released when you remove ready-for-human from it.",
  );
});

test("a stacked pull request says what it waits behind and what releases it", () => {
  const lines = summary({
    base: "main",
    pullRequests: [
      pr(110, "main", true, asking("Try it on the rig.")),
      pr(111, "sandcastle/issue-10", false),
      pr(112, "sandcastle/issue-11", true, asking("Pick a name.")),
    ],
    left: [],
  });
  expect(lines).toContain(
    "  #111 Title 111: approved, stacked on #110. Released when you release #110.",
  );
  expect(lines).toContain(
    "  #112 Title 112: waits for you: Pick a name. Stacked on #111. Released when you remove ready-for-human from it and release #110.",
  );
});

test("a pull request sent back for a second try says so, whatever else it waits for", () => {
  const lines = summary({
    base: "main",
    pullRequests: [{ ...pr(116, "main", true, asking("Try it on the rig.")), sentBack: true }],
    left: [],
  });
  expect(lines).toContain(
    "  #116 Title 116: sent back for a second try. A cycle builds it again and delivers it into this pull request.",
  );
});

test("an approved pull request into the base branch is merged by the next cycle", () => {
  const lines = summary({ base: "main", pullRequests: [pr(113, "main", false)], left: [] });
  expect(lines).toContain("  #113 Title 113: approved. Released: the next cycle merges it.");
});

test("a pull request into a branch with no open pull request says so", () => {
  const lines = summary({
    base: "main",
    pullRequests: [pr(114, "sandcastle/issue-99", false)],
    left: [],
  });
  expect(lines).toContain(
    "  #114 Title 114: approved, goes into sandcastle/issue-99, which has no open pull request. Released when you move it onto main or close it.",
  );
});

test("issues the planner left out are listed with its reason", () => {
  const lines = summary({
    base: "main",
    pullRequests: [],
    left: [{ id: "42", title: "Show the rate", reason: "Blocked by #41, still open." }],
  });
  expect(lines).toContain("Open pull requests: none.");
  expect(lines).toContain("Issues for agents not started:");
  expect(lines).toContain("  #42 Show the rate: Blocked by #41, still open.");
});

test("a pull request names what was not tried", () => {
  const notTried =
    "## Not tried\n\n- **the rig**: a sandbox has no audio interface\n- **the recordings**: generated signals stood in for them\n\n";
  const lines = summary({
    base: "main",
    pullRequests: [
      pr(116, "main", true, `${notTried}${asking("Try it on the rig.")}`),
      pr(117, "main", false, `${notTried}Closes #17\n\nWhat was done.`),
    ],
    left: [],
  });
  expect(lines).toContain(
    "  #116 Title 116: waits for you: Try it on the rig. Released when you remove ready-for-human from it. Not tried: the rig, the recordings.",
  );
  expect(lines).toContain(
    "  #117 Title 117: approved. Released: the next cycle merges it. Not tried: the rig, the recordings.",
  );
});

test("with nothing open the summary says so", () => {
  expect(summary({ base: "main", pullRequests: [], left: [] })).toEqual([
    "Summary",
    "Open pull requests: none.",
    "Issues for agents not started: none.",
  ]);
});
