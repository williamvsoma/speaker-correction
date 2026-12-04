// What the planner is told blocks an issue. Only a real dependency does:
// touching the same files or modules is left to the agents that bring a
// branch up to date when it no longer merges.

import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, test } from "vitest";

const prompt = readFileSync(join(import.meta.dirname, "..", "plan-prompt.md"), "utf8");

// The bullet points under "An issue B is **blocked by** issue A if:".
const blockedIf = (): string[] => {
  const after = prompt.split("is **blocked by** issue A if:")[1];
  if (after === undefined) throw new Error("plan-prompt.md no longer says when an issue is blocked");
  const lines = after.trimStart().split("\n");
  const end = lines.findIndex((line) => !line.startsWith("- "));
  return lines.slice(0, end === -1 ? undefined : end);
};

describe("the planner's instructions", () => {
  test("block an issue for code, an interface or a decision another open issue introduces", () => {
    const reasons = blockedIf().join("\n");

    expect(reasons).toMatch(/code/);
    expect(reasons).toMatch(/decision/);
  });

  test("do not block an issue for changing the same files or modules as another", () => {
    const reasons = blockedIf();

    expect(reasons.length).toBeGreaterThan(0);
    for (const reason of reasons) {
      expect(reason).not.toMatch(/overlapping|same files|merge conflict/i);
    }
    expect(prompt).toMatch(/same files or modules is not a reason/i);
  });

  // An implementer that cannot open what the work is checked against builds
  // from a guess.
  test("hold an issue whose acceptance criterion names an artifact that cannot be found", () => {
    const rule = prompt.split("\n").find((line) => line.startsWith("An issue **needs information**"));

    expect(rule).toBeDefined();
    expect(rule).toMatch(/acceptance criteria names an artifact/);
    expect(rule).toMatch(/must give the artifact's path/);
    expect(rule).toMatch(/in the repository/);
    expect(rule).toMatch(/leave the issue out/);
    expect(prompt).toMatch(/begin that reason with `Needs information:`/);
  });

  test("keep the rule for a built issue whole", () => {
    const built = prompt
      .split("\n")
      .find((line) =>
        line.startsWith("An issue whose branch `sandcastle/issue-{id}` already has an open pull request is built."),
      );

    expect(built).toBeDefined();
    expect(built).toContain("Leave it out of the plan");
    expect(built).toContain("It no longer blocks the issues that wait on it");
  });

  // The run plans the second try itself (order.mts); the planner must not
  // plan it twice, nor build on a branch about to change.
  test("leave out an issue whose pull request is sent back with retry, and hold what waits on it", () => {
    const rule = prompt.split("\n").find((line) => line.startsWith("An open pull request labelled `retry`"));

    expect(rule).toBeDefined();
    expect(rule).toMatch(/leave it out of `issues`/);
    expect(rule).toMatch(/blocks the issues that wait on it/);
    expect(prompt).toContain("labels: [.labels[].name]");
  });
});
