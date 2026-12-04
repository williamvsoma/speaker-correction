// Throwaway repositories and stand-ins for the tests: a bare repository as
// origin, a clone of it as the checkout Sandcastle runs in, GitHub as an
// in-memory list of pull requests that squash-merges inside origin, and an
// agent that brings a branch up to date with a plain git merge. No agent or
// model is called, and nothing leaves the temporary directory.

import { execFileSync } from "node:child_process";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { Built, Check, GitHub, Issue, PullRequest } from "../landing.mts";
import type { Outcome } from "../stack.mts";

// Git as the tests use it: in the checkout unless told otherwise, with no
// global or system settings, so a signing key or hook of your own plays no
// part.
Object.assign(process.env, {
  GIT_CONFIG_GLOBAL: "/dev/null",
  GIT_CONFIG_NOSYSTEM: "1",
  GIT_AUTHOR_NAME: "Sandcastle test",
  GIT_AUTHOR_EMAIL: "sandcastle@example.invalid",
  GIT_COMMITTER_NAME: "Sandcastle test",
  GIT_COMMITTER_EMAIL: "sandcastle@example.invalid",
});

export const git = (args: string[], cwd = process.cwd()): string =>
  execFileSync("git", args, { cwd, encoding: "utf8", stdio: "pipe" }).trim();

export const succeeds = (args: string[], cwd = process.cwd()): boolean => {
  try {
    git(args, cwd);
    return true;
  } catch {
    return false;
  }
};

export type Repository = { dir: string; origin: string; checkout: string; close(): void };

// origin with main holding one commit, and a checkout of it on main, which
// becomes the working directory until close().
export const repository = (): Repository => {
  const dir = mkdtempSync(join(tmpdir(), "sandcastle-test-"));
  const origin = join(dir, "origin.git");
  const checkout = join(dir, "checkout");
  git(["init", "--quiet", "--bare", "--initial-branch", "main", origin], dir);
  git(["clone", "--quiet", origin, checkout], dir);
  git(["checkout", "--quiet", "-b", "main"], checkout);
  writeFileSync(join(checkout, "a.txt"), "1\n");
  writeFileSync(join(checkout, "b.txt"), "1\n");
  git(["add", "."], checkout);
  git(["commit", "--quiet", "-m", "Start"], checkout);
  git(["push", "--quiet", "-u", "origin", "main"], checkout);
  const before = process.cwd();
  process.chdir(checkout);
  return {
    dir,
    origin,
    checkout,
    close: () => {
      process.chdir(before);
      rmSync(dir, { recursive: true, force: true });
    },
  };
};

// What an implementer does: a branch from `parent` with one commit that
// writes `file`. The checkout is left on main.
export const commitOn = (branch: string, parent: string, file: string, content: string): void => {
  if (succeeds(["rev-parse", "--verify", "--quiet", `refs/heads/${branch}`])) {
    git(["checkout", "--quiet", branch]);
  } else {
    git(["checkout", "--quiet", "-b", branch, parent]);
  }
  writeFileSync(file, content);
  git(["add", file]);
  git(["commit", "--quiet", "-m", `${file}: ${content.trim()}`]);
  git(["checkout", "--quiet", "main"]);
};

// What the main loop does after each cycle: the checkout's main is origin's.
export const syncMain = (): void => {
  git(["pull", "--quiet", "--ff-only", "origin", "main"]);
};

// The file as it is on a branch on origin.
export const onOrigin = (repo: Repository, branch: string, file: string): string =>
  git(["show", `refs/heads/${branch}:${file}`], repo.origin);

export const approved = (issue: Issue): Built => ({
  issue,
  decision: "approve",
  ask: "",
  summary: `Built ${issue.title}.`,
  findings: [],
  tried: "",
  notTried: [],
  rounds: 1,
});

export const issue = (id: string, on = ""): Issue => ({
  id,
  title: `Issue ${id}`,
  branch: `sandcastle/issue-${id}`,
  on,
});

type Opened = PullRequest & { open: boolean };

// GitHub as Sandcastle sees it. A merge squashes the pull request onto the
// branch it goes into, in origin, as GitHub does: one new commit holding the
// two branches merged, refused when they conflict. A pull request into a
// branch that no longer exists on origin is closed, as on GitHub.
export class StandInGitHub implements GitHub {
  pulls: Opened[] = [];
  // The squash commit each merged pull request became, by number.
  squashes = new Map<number, string>();
  asks: { number: number; ask: string }[] = [];
  // What the check on each pull request comes to, in turn; once these run
  // out, it passes. As on GitHub, no check runs on a pull request that
  // conflicts with the branch it goes into: none is ever reported. Every
  // check asked for: the pull request, the commit it was asked on and what
  // was merged by then.
  checks: Check[] = [];
  checked: { number: number; commit: string; merged: number[] }[] = [];

  constructor(private origin: string) {}

  open(branch: string, into: string, waiting = false): PullRequest {
    const number = this.pulls.length + 1;
    const pr: Opened = {
      number,
      url: `https://github.invalid/pull/${number}`,
      title: `Pull request ${number}`,
      body: "",
      branch,
      into,
      waiting,
      sentBack: false,
      open: true,
    };
    this.pulls.push(pr);
    return pr;
  }

  of(branch: string): Opened {
    const pr = this.pulls.find((p) => p.branch === branch);
    if (pr === undefined) throw new Error(`no pull request from ${branch}`);
    return pr;
  }

  private byUrl(url: string): Opened {
    const pr = this.pulls.find((p) => p.url === url);
    if (pr === undefined) throw new Error(`no pull request at ${url}`);
    return pr;
  }

  private exists(branch: string): boolean {
    return succeeds(["rev-parse", "--verify", "--quiet", `refs/heads/${branch}`], this.origin);
  }

  private closeOrphans(): void {
    for (const pr of this.pulls) {
      if (pr.open && !this.exists(pr.into)) pr.open = false;
    }
  }

  async openPullRequests(): Promise<PullRequest[]> {
    this.closeOrphans();
    return this.pulls.filter((pr) => pr.open).map(({ open: _, ...pr }) => ({ ...pr }));
  }

  async openPullRequestOf(branch: string): Promise<string | undefined> {
    return this.pulls.find((pr) => pr.open && pr.branch === branch)?.url;
  }

  async create(pr: { into: string; branch: string; title: string; body: string }): Promise<string> {
    const opened = this.open(pr.branch, pr.into);
    opened.title = pr.title;
    opened.body = pr.body;
    return opened.url;
  }

  async check(url: string, commit: string): Promise<Check> {
    const pr = this.byUrl(url);
    this.checked.push({ number: pr.number, commit, merged: this.merged() });
    if (this.conflicts(pr)) {
      return { result: "unfinished", reason: "No check was reported within 30 minutes." };
    }
    return this.checks.shift() ?? { result: "passed" };
  }

  // Whether the pull request's branch does not merge cleanly into the branch
  // it goes into.
  private conflicts(pr: Opened): boolean {
    return !succeeds(
      ["merge-tree", "--write-tree", `refs/heads/${pr.into}`, `refs/heads/${pr.branch}`],
      this.origin,
    );
  }

  async merge(url: string): Promise<Outcome> {
    const pr = this.byUrl(url);
    const into = `refs/heads/${pr.into}`;
    let tree: string;
    try {
      tree = git(["merge-tree", "--write-tree", into, `refs/heads/${pr.branch}`], this.origin)
        .split("\n")[0]!;
    } catch {
      return { ok: false, stdout: "", stderr: "Pull request is not mergeable: the merge commit cannot be cleanly created." };
    }
    const squash = git(
      ["commit-tree", tree, "-p", into, "-m", `${pr.title} (#${pr.number})`],
      this.origin,
    );
    git(["update-ref", into, squash], this.origin);
    pr.open = false;
    this.squashes.set(pr.number, squash);
    return { ok: true, stdout: "", stderr: "" };
  }

  async retarget(url: string, into: string): Promise<void> {
    this.closeOrphans();
    const pr = this.byUrl(url);
    if (!pr.open) throw new Error(`${url} is closed`);
    pr.into = into;
  }

  async renew(url: string, body: string): Promise<void> {
    const pr = this.byUrl(url);
    pr.body = body;
    pr.sentBack = false;
    pr.waiting = false;
  }

  async handToHuman(_issue: Issue, url: string, ask: string): Promise<void> {
    const pr = this.byUrl(url);
    pr.waiting = true;
    this.asks.push({ number: pr.number, ask });
  }

  merged(): number[] {
    return [...this.squashes.keys()];
  }
}

// How the agent settles one conflicted file: the content to keep, given this
// branch's version and the one coming in, or undefined when the two truly
// contradict each other.
export type Resolve = (file: string, ours: string, theirs: string) => string | undefined;

// The agent that brings a branch up to date: an ordinary merge in a worktree
// of its own. A conflict is settled file by file with `resolve`; without one,
// or when it finds a contradiction, the merge is given up and a person asked.
export const mergingAgent = (dir: string, resolve?: Resolve) => {
  const calls: { id: string; ref: string }[] = [];
  const bringUpToDate = async (issue: Issue, ref: string): Promise<string> => {
    calls.push({ id: issue.id, ref });
    const worktree = join(dir, `update-${calls.length}`);
    git(["worktree", "add", "--quiet", worktree, issue.branch]);
    try {
      if (succeeds(["merge", "--quiet", "--no-edit", ref], worktree)) return "";
      const conflicted = git(["diff", "--name-only", "--diff-filter=U"], worktree)
        .split("\n")
        .filter(Boolean);
      for (const file of conflicted) {
        const kept = resolve?.(
          file,
          git(["show", `:2:${file}`], worktree),
          git(["show", `:3:${file}`], worktree),
        );
        if (kept === undefined) {
          git(["merge", "--abort"], worktree);
          return `${ref} conflicts with ${issue.branch} in ${file}.`;
        }
        writeFileSync(join(worktree, file), kept);
        git(["add", file], worktree);
      }
      git(["commit", "--quiet", "--no-edit"], worktree);
      return "";
    } finally {
      git(["worktree", "remove", "--force", worktree]);
    }
  };
  return { calls, bringUpToDate };
};

// The fixer given a failing check: a commit on the branch that writes `file`,
// in a worktree of its own, or else `ask`, what it hands to a person.
export const fixingAgent = (dir: string, file = "fixed.txt", ask = "") => {
  const calls: { id: string; output: string }[] = [];
  const fixCheck = async (issue: Issue, output: string): Promise<string> => {
    calls.push({ id: issue.id, output });
    if (ask !== "") return ask;
    const worktree = join(dir, `fix-${calls.length}`);
    git(["worktree", "add", "--quiet", worktree, issue.branch]);
    try {
      writeFileSync(join(worktree, file), `fix ${calls.length}\n`);
      git(["add", file], worktree);
      git(["commit", "--quiet", "-m", `Fix the check (${calls.length})`], worktree);
      return "";
    } finally {
      git(["worktree", "remove", "--force", worktree]);
    }
  };
  return { calls, fixCheck };
};
