// A branch stacked on a squash-merged pull request taking in the squash
// commit (adopt), against throwaway repositories.

import { afterEach, beforeEach, expect, test } from "vitest";
import { adopt } from "../stack.mts";
import {
  commitOn,
  git,
  repository,
  StandInGitHub,
  succeeds,
  type Repository,
} from "./repository.mts";

let repo: Repository;
let github: StandInGitHub;

beforeEach(() => {
  repo = repository();
  github = new StandInGitHub(repo.origin);
});

afterEach(() => repo.close());

// "below" changes a.txt from 1 to 2, "above" is stacked on it and changes the
// same line to 3. Both are on origin, and below goes into main.
const stack = () => {
  commitOn("below", "main", "a.txt", "2\n");
  commitOn("above", "below", "a.txt", "3\n");
  git(["push", "--quiet", "origin", "below", "above"]);
  return github.open("below", "main");
};

const squashMerge = async (pr: { url: string }) => {
  expect((await github.merge(pr.url)).ok).toBe(true);
  git(["fetch", "--quiet", "origin", "main"]);
};

test("a squash commit holding what the branch has is taken in as it stands", async () => {
  await squashMerge(stack());
  const before = git(["rev-parse", "above"]);
  // Merged the ordinary way, the squash commit conflicts with the branch.
  expect(succeeds(["merge-tree", "--write-tree", "above", "origin/main"])).toBe(false);

  expect(await adopt("above", "main")).toBe(true);

  // A merge commit that keeps the branch's own files.
  expect(git(["rev-parse", "above^1"])).toBe(before);
  expect(git(["rev-parse", "above^2"])).toBe(git(["rev-parse", "origin/main"]));
  expect(git(["rev-parse", "above^{tree}"])).toBe(git(["rev-parse", `${before}^{tree}`]));
  // Into main it now merges cleanly, with the branch's change on top.
  const merged = git(["merge-tree", "--write-tree", "origin/main", "above"]);
  expect(git(["show", `${merged}:a.txt`])).toBe("3");
});

test("several pull requests squash-merged in a row are taken in together", async () => {
  // below, then middle on it, then above on middle; below and middle are
  // squash-merged in turn, middle having taken in below's squash commit.
  commitOn("below", "main", "a.txt", "2\n");
  commitOn("middle", "below", "b.txt", "2\n");
  commitOn("above", "middle", "a.txt", "3\n");
  git(["push", "--quiet", "origin", "below", "middle", "above"]);
  await squashMerge(github.open("below", "main"));
  expect(await adopt("middle", "main")).toBe(true);
  git(["push", "--quiet", "origin", "middle"]);
  await squashMerge(github.open("middle", "main"));

  expect(await adopt("above", "main")).toBe(true);

  expect(git(["rev-parse", "above^2"])).toBe(git(["rev-parse", "origin/main"]));
  expect(succeeds(["merge-tree", "--write-tree", "origin/main", "above"])).toBe(true);
});

test("a squash commit that holds more than the branch has is not taken in", async () => {
  const below = stack();
  // The base branch moved on after below was built, and below was merged
  // without being brought up to date: its squash commit holds both.
  commitOn("main", "main", "b.txt", "2\n");
  git(["push", "--quiet", "origin", "main"]);
  await squashMerge(below);
  const before = git(["rev-parse", "above"]);

  expect(await adopt("above", "main")).toBe(false);

  expect(git(["rev-parse", "above"])).toBe(before);
});

test("a branch with nothing new on the base branch has nothing to take in", async () => {
  stack();
  git(["fetch", "--quiet", "origin", "main"]);

  expect(await adopt("above", "main")).toBe(false);
});
