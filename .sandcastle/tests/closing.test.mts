// Tickets built side by side keep their sandboxes until the last is done: on
// Linux a sandbox closed earlier takes a folder the others have mounted with
// it, and fails them.

import { expect, test } from "vitest";
import { closingTogether } from "../closing.mts";

test("no sandbox is closed while another is still open", async () => {
  const closing = closingTogether();
  const closed: string[] = [];
  const close = (name: string) => async () => void closed.push(name);

  closing.opening();
  closing.opening();
  closing.opening();
  await closing.done(close("first"));
  await closing.done(close("second"));
  expect(closed).toEqual([]);

  await closing.done(close("third"));
  expect(closed).toEqual(["first", "second", "third"]);
});

test("a sandbox that is alone is closed at once", async () => {
  const closing = closingTogether();
  const closed: string[] = [];

  for (const name of ["one", "two"]) {
    closing.opening();
    await closing.done(async () => void closed.push(name));
    expect(closed.at(-1)).toBe(name);
  }
});

test("one that fails to close is said, and the others are closed", async () => {
  const said: string[] = [];
  const closing = closingTogether((line) => said.push(line));
  const closed: string[] = [];

  closing.opening();
  closing.opening();
  await closing.done(async () => {
    throw new Error("worktree is busy");
  });
  await closing.done(async () => void closed.push("second"));

  expect(closed).toEqual(["second"]);
  expect(said).toEqual(["  A sandbox could not be closed: Error: worktree is busy"]);
});
