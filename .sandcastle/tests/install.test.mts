// A pull that changes the lockfile has the run install the packages before
// the next sandbox is made; a pull that leaves it alone installs nothing. The
// install is a stand-in npm on PATH, as gh is in retry.test.mts, that logs
// each call and fails while told to.

import { chmodSync, existsSync, readFileSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { afterEach, beforeEach, expect, test } from "vitest";
import { installer } from "../install.mts";
import { git, repository, syncMain, type Repository } from "./repository.mts";

let repo: Repository;
let path: string | undefined;
let calls: string;
let failing: string;

beforeEach(() => {
  repo = repository();
  writeFileSync("package-lock.json", '{"lockfileVersion": 3}\n');
  git(["add", "package-lock.json"]);
  git(["commit", "--quiet", "-m", "A lockfile"]);
  git(["push", "--quiet", "origin", "main"]);
  calls = join(repo.dir, "npm-calls");
  failing = join(repo.dir, "npm-fails");
  writeFileSync(
    join(repo.dir, "npm"),
    `#!/bin/sh
echo "$(pwd -P) $*" >> "${calls}"
if [ -e "${failing}" ]; then
  echo "npm warn something first" >&2
  echo "npm error code ENOTFOUND" >&2
  echo "npm error network request to https://registry.npmjs.org/typescript failed" >&2
  exit 1
fi
echo "added 1 package"
`,
  );
  chmodSync(join(repo.dir, "npm"), 0o755);
  path = process.env.PATH;
  process.env.PATH = `${repo.dir}:${path}`;
});

afterEach(() => {
  process.env.PATH = path;
  repo.close();
});

const npmCalls = (): string[] =>
  existsSync(calls) ? readFileSync(calls, "utf8").trim().split("\n") : [];

// Another clone merges a commit into origin's main, as a merged pull request
// does.
const merged = (file: string, content: string): void => {
  const other = join(repo.dir, `other-${Math.random().toString(36).slice(2)}`);
  git(["clone", "--quiet", repo.origin, other], repo.dir);
  writeFileSync(join(other, file), content);
  git(["add", file], other);
  git(["commit", "--quiet", "-m", `Change ${file}`], other);
  git(["push", "--quiet", "origin", "main"], other);
};

test("a pull that changes the lockfile installs the packages and says so in one line", async () => {
  const installIfChanged = await installer();
  merged("package-lock.json", '{"lockfileVersion": 3, "packages": {"typescript": {}}}\n');
  syncMain();

  const said = await installIfChanged();

  expect(npmCalls()).toEqual([`${realpathSync(repo.checkout)} install`]);
  expect(said).toBeDefined();
  expect(said!.split("\n")).toHaveLength(1);
  expect(said).toContain("package-lock.json");
  expect(said).toContain("npm install");
});

test("a pull that leaves the lockfile alone installs nothing", async () => {
  const installIfChanged = await installer();
  merged("a.txt", "2\n");
  syncMain();

  expect(await installIfChanged()).toBeUndefined();
  expect(npmCalls()).toEqual([]);
});

test("once installed, the same lockfile is not installed again", async () => {
  const installIfChanged = await installer();
  merged("package-lock.json", '{"lockfileVersion": 3, "packages": {}}\n');
  syncMain();
  await installIfChanged();
  merged("a.txt", "2\n");
  syncMain();

  expect(await installIfChanged()).toBeUndefined();
  expect(npmCalls()).toHaveLength(1);
});

test("an install that fails is thrown with its last line, and tried again on the next call", async () => {
  const installIfChanged = await installer();
  merged("package-lock.json", '{"lockfileVersion": 3, "packages": {}}\n');
  syncMain();
  writeFileSync(failing, "");

  const error = await installIfChanged().then(
    () => undefined,
    (e: unknown) => e as Error,
  );
  expect(error).toBeInstanceOf(Error);
  expect(error!.message).toContain("npm install");
  expect(error!.message).toContain(
    "npm error network request to https://registry.npmjs.org/typescript failed",
  );
  expect(error!.message).not.toContain("npm warn something first");

  // The next cycle pulls nothing new, and still installs what the last one
  // could not.
  rmSync(failing);
  const said = await installIfChanged();
  expect(said).toContain("npm install");
  expect(npmCalls()).toHaveLength(2);
});
