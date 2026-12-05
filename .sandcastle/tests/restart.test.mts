// A run keeps the code it started with. When a pull brings a change to it,
// the run says that it must be restarted to use it, naming the commits; a
// change only to what is read fresh for each agent (the prompts) needs no
// restart and is not reported.

import { mkdirSync, writeFileSync } from "node:fs";
import { afterEach, beforeEach, expect, test } from "vitest";
import { codeChangedSince, isRunCode, restartNote } from "../restart.mts";
import { git, repository, type Repository } from "./repository.mts";

let repo: Repository;

beforeEach(() => {
  repo = repository();
  mkdirSync(".sandcastle/tests", { recursive: true });
});

afterEach(() => repo.close());

const commit = (file: string, subject: string): string => {
  writeFileSync(file, `${subject}\n`);
  git(["add", file]);
  git(["commit", "--quiet", "-m", subject]);
  return git(["rev-parse", "--short", "HEAD"]);
};

test("the run's code is Sandcastle's modules and what main.mts reads once", () => {
  expect(isRunCode(".sandcastle/main.mts")).toBe(true);
  expect(isRunCode(".sandcastle/waiting.mts")).toBe(true);
  expect(isRunCode(".sandcastle/sandboxes.mts")).toBe(true);
  expect(isRunCode(".sandcastle/implement-prompt.md")).toBe(false);
  expect(isRunCode(".sandcastle/CODING_STANDARDS.md")).toBe(false);
  expect(isRunCode(".sandcastle/tests/waiting.test.mts")).toBe(false);
  expect(isRunCode(".sandcastle/vitest.config.mts")).toBe(false);
  expect(isRunCode(".sandcastle/tsconfig.json")).toBe(false);
  expect(isRunCode(".sandcastle/.env.example")).toBe(false);
  // The pause the run reads is its code; the command that sets it is not.
  expect(isRunCode(".sandcastle/pausing.mts")).toBe(true);
  expect(isRunCode(".sandcastle/control.mts")).toBe(false);
  expect(isRunCode(".sandcastle/collection-control.sh")).toBe(false);
  expect(isRunCode(".sandcastle/at-home.sh")).toBe(false);
  expect(isRunCode("src/corrector.py")).toBe(false);
  expect(isRunCode("README.md")).toBe(false);
});

test("commits that change the run's code since it started are named, oldest first", async () => {
  const started = git(["rev-parse", "HEAD"]);
  const first = commit(".sandcastle/main.mts", "The run waits longer");
  commit(".sandcastle/implement-prompt.md", "The implementer reads more");
  commit("a.txt", "An app change");
  const second = commit(".sandcastle/sandboxes.mts", "Trying says more");

  const changed = await codeChangedSince(started);
  expect(changed).toEqual([
    { hash: first, subject: "The run waits longer" },
    { hash: second, subject: "Trying says more" },
  ]);
  const note = restartNote(changed)!;
  expect(note).toContain("restart");
  expect(note).toContain(`${first} The run waits longer`);
  expect(note).toContain(`${second} Trying says more`);
});

test("a pull that changes only the prompts and the rest of the repository says nothing", async () => {
  const started = git(["rev-parse", "HEAD"]);
  commit(".sandcastle/review-prompt.md", "The reviewer reads more");
  commit(".sandcastle/tests/x.test.mts", "A test");
  commit("b.txt", "An app change");

  const changed = await codeChangedSince(started);
  expect(changed).toEqual([]);
  expect(restartNote(changed)).toBeUndefined();
});
