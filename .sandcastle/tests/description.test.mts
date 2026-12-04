// A pull request's description opens with what could not be tried in the
// app, and keeps it first when it is handed to a person.

import { expect, test } from "vitest";
import { notTriedOf, notTriedSection, withAsk } from "../description.mts";

const notTried = [
  { what: "the rig", why: "a sandbox has no audio interface" },
  { what: "the recordings", why: "none are in the repository yet" },
];
const section =
  "## Not tried\n\n- **the rig**: a sandbox has no audio interface\n- **the recordings**: none are in the repository yet\n\n";

test("the section names each thing not tried, with why", () => {
  expect(notTriedSection(notTried)).toBe(section);
});

test("there is no section when everything was tried", () => {
  expect(notTriedSection([])).toBe("");
});

test("what was not tried is read back from the description", () => {
  expect(notTriedOf(`${section}Closes #1\n\nDone.`)).toEqual(["the rig", "the recordings"]);
});

test("a description that does not open with it has nothing not tried", () => {
  expect(notTriedOf("Closes #1\n\nDone.\n\n## Not tried\n\n- **x**: y\n")).toEqual([]);
});

test("handed to a person, the description keeps what was not tried first, then the ask", () => {
  expect(withAsk(`${section}Closes #1\n\nDone.`, "Try it.")).toBe(
    `${section}## Needs your input\n\nTry it.\n\nCloses #1\n\nDone.`,
  );
});

test("a new ask takes the place of an earlier one", () => {
  const asked = withAsk(`${section}Closes #1\n\nDone.`, "Try it.");
  expect(withAsk(asked, "Pick a name.")).toBe(
    `${section}## Needs your input\n\nPick a name.\n\nCloses #1\n\nDone.`,
  );
});

test("without anything not tried, the ask goes first", () => {
  expect(withAsk("Closes #1\n\nDone.", "Try it.")).toBe("## Needs your input\n\nTry it.\n\nCloses #1\n\nDone.");
});
