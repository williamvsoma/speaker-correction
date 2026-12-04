// What the agents that build, review, fix or update an issue's branch are
// given of the issue: its body and its comments, as the planner is.
// A comment is where the owner corrects an issue or says what to look at on a
// second try, so an agent that reads the body alone builds the wrong thing.

import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, test } from "vitest";

const read = (name: string): string => readFileSync(join(import.meta.dirname, "..", name), "utf8");

const PROMPTS = {
  implementer: "implement-prompt.md",
  reviewer: "review-prompt.md",
  fixer: "fix-prompt.md",
  "check fixer": "check-fix-prompt.md",
  updater: "update-prompt.md",
};

// The first line of every comment an agent leaves on an issue.
const AGENT_MARKER = "Agent's note:";

// The command that fills in the issue, from the line it stands on.
const issueCommand = (prompt: string): string | undefined =>
  prompt
    .split("\n")
    .find((line) => line.startsWith("!`gh issue view {{TASK_ID}}"));

describe.each(Object.entries(PROMPTS))("the %s's prompt", (_agent, file) => {
  const prompt = read(file);

  test("is filled in with the issue's body and its comments", () => {
    const command = issueCommand(prompt);

    expect(command).toBeDefined();
    expect(command).toMatch(/--json [^ ]*\bbody\b/);
    expect(command).toMatch(/--json [^ ]*\bcomments\b/);
    expect(command).toContain(".comments[]");
    expect(command).toContain(".author.login");
    expect(command).toContain(".authorAssociation");
    expect(command).toContain(".createdAt");
  });

  test("says a comment by the owner after the body adds to it, and wins where they disagree", () => {
    expect(prompt).toMatch(/comment by the owner[^.]*after the body adds to it[^.]*wins where the two disagree/i);
  });

  // Agents run `gh` as the owner, so an agent's report on the issue is shown as
  // the owner's comment. It must not be taken for the owner's correction.
  test("says a comment beginning with the agent's marker is an earlier agent's report and does not win", () => {
    expect(prompt).toContain(`comment beginning with \`${AGENT_MARKER}\``);
    expect(prompt).toMatch(/earlier agent's report, written under the owner's account/);
    expect(prompt).toMatch(/does not add to the body or win over it/);
  });
});

test("every prompt shows the issue and its comments the same way", () => {
  const commands = new Set(Object.values(PROMPTS).map((file) => issueCommand(read(file))));

  expect(commands.size).toBe(1);
});

test("the implementer starts any comment it leaves on the issue with the agent's marker", () => {
  const commentLines = read("implement-prompt.md")
    .split("\n")
    .filter((line) => /leave a comment on the issue/i.test(line));

  expect(commentLines.length).toBeGreaterThan(0);
  for (const line of commentLines) {
    expect(line).toContain(`starting with the line \`${AGENT_MARKER}\``);
  }
});

// A pull request sent back with retry is built again on its own branch.
test("the implementer goes on from a branch sent back for a second try, with the owner's comment", () => {
  const prompt = read("implement-prompt.md");

  expect(prompt).toMatch(/sent back for a second try \(labelled `retry`\)/);
  expect(prompt).toMatch(/go on from the branch as it is/);
  expect(prompt).toMatch(/do what the owner's comment on the issue says the second try is to do/);
});

test("the implementer is not told to read the issue in a way that leaves its comments out", () => {
  expect(read("implement-prompt.md")).not.toMatch(/Pull in the issue using `gh issue view <ID>`/);
});
