// The git side of the stack: host commands, and keeping stacked branches
// mergeable when the pull request below them is squash-merged.
//
// These run on the host, with your own git login, not in a sandbox.

import { execFile } from "node:child_process";
import { setTimeout as sleep } from "node:timers/promises";
import { promisify } from "node:util";
import { firstLine, GITHUB_RETRY, passesByItself, type Retry } from "./retry.mts";

const exec = promisify(execFile);

// `attempts` is how many times the command was run.
export type Outcome = { ok: boolean; stdout: string; stderr: string; attempts?: number };

const once = async (command: string, args: string[]): Promise<Outcome> => {
  try {
    const { stdout, stderr } = await exec(command, args, {
      maxBuffer: 16 * 1024 * 1024,
    });
    return { ok: true, stdout: stdout.trim(), stderr: stderr.trim() };
  } catch (error) {
    const e = error as { stdout?: string; stderr?: string; message: string };
    return {
      ok: false,
      stdout: (e.stdout ?? "").trim(),
      stderr: (e.stderr ?? e.message).trim(),
    };
  }
};

// Runs a command on the host. One that fails because GitHub answered with a
// server error or a timeout (gh, or git talking to origin) is run again after
// a pause; any other failure is returned at once.
export const host = async (
  command: string,
  args: string[],
  retry: Retry = GITHUB_RETRY,
): Promise<Outcome> => {
  for (let attempt = 1; ; attempt++) {
    const result = await once(command, args);
    if (result.ok || !passesByItself(result.stderr) || attempt >= retry.attempts) {
      return { ...result, attempts: attempt };
    }
    console.log(
      `  GitHub failed on ${command} ${args.slice(0, 2).join(" ")} (${firstLine(result.stderr)}); trying again, attempt ${attempt + 1}/${retry.attempts}`,
    );
    await sleep(retry.pauseMs);
  }
};

export const must = async (
  command: string,
  args: string[],
  retry: Retry = GITHUB_RETRY,
): Promise<string> => {
  const result = await host(command, args, retry);
  if (!result.ok) throw failure(command, args, result);
  return result.stdout;
};

const failure = (command: string, args: string[], result: Outcome): Error => {
  const tried = (result.attempts ?? 1) > 1 ? ` after ${result.attempts} attempts` : "";
  return new Error(`${command} ${args.join(" ")} failed${tried}: ${result.stderr}`);
};

// A server error or a timeout does not mean GitHub ignored the request: it may
// have done it and failed only to answer. So when a request that changes
// something was tried again and the retry is refused, GitHub is asked whether
// the first attempt went through, and if it did, that counts as success.

export const openPullRequestOf = async (branch: string): Promise<string | undefined> => {
  const existing = await host("gh", [
    "pr",
    "view",
    branch,
    "--json",
    "url,state",
    "--jq",
    'select(.state == "OPEN") | .url',
  ]);
  return existing.ok && existing.stdout !== "" ? existing.stdout : undefined;
};

export const createPullRequest = async (
  { into, branch, title, body }: { into: string; branch: string; title: string; body: string },
  retry: Retry = GITHUB_RETRY,
): Promise<string> => {
  const args = ["pr", "create", "--base", into, "--head", branch, "--title", title, "--body", body];
  const result = await host("gh", args, retry);
  if (result.ok) return result.stdout;
  if ((result.attempts ?? 1) > 1 && result.stderr.includes("already exists")) {
    const url = await openPullRequestOf(branch);
    if (url !== undefined) return url;
  }
  throw failure("gh", args, result);
};

export const mergePullRequest = async (
  pr: string,
  retry: Retry = GITHUB_RETRY,
): Promise<Outcome> => {
  const result = await host("gh", ["pr", "merge", pr, "--squash"], retry);
  if (result.ok || (result.attempts ?? 1) <= 1) return result;
  const state = await host("gh", ["pr", "view", pr, "--json", "state", "--jq", ".state"]);
  return state.ok && state.stdout === "MERGED" ? { ...result, ok: true } : result;
};

export const isAheadOf = async (base: string, branch: string): Promise<boolean> => {
  const count = await host("git", ["rev-list", "--count", `${base}..${branch}`]);
  return count.ok && Number(count.stdout) > 0;
};

// Whether everything in `ancestor` is already in `ref`.
export const contains = async (ref: string, ancestor: string): Promise<boolean> =>
  (await host("git", ["merge-base", "--is-ancestor", ancestor, ref])).ok;

// Whether `branch` and `ref` change the same lines, so that the one does not
// merge cleanly into the other. Asked without `--quiet`: with it, git 2.56
// answered that d28f574 (issue 56) merges into 22e8d6e though one file
// conflicts, and the pull request waited for a check GitHub never started.
export const conflicts = async (branch: string, ref: string): Promise<boolean> =>
  !(await host("git", ["merge-tree", "--write-tree", ref, branch])).ok;

const lines = (text: string): string[] => text.split("\n").filter(Boolean);

// Make the local branch match the one on GitHub, which is what its pull
// request shows and which a person may have pushed to. A local branch with
// commits GitHub lacks is left as it is.
export const syncLocal = async (branch: string): Promise<void> => {
  await must("git", ["fetch", "origin", branch]);
  const local = `refs/heads/${branch}`;
  const remote = `refs/remotes/origin/${branch}`;
  const exists = await host("git", ["rev-parse", "--verify", "--quiet", local]);
  if (!exists.ok || (await contains(remote, local))) {
    await must("git", ["update-ref", local, remote]);
  }
};

// A squash merge puts a pull request on the base branch as one new commit.
// Git does not recognise that commit in the branches stacked on the pull
// request, and merging the base branch into them the ordinary way conflicts
// wherever they changed the same lines further. But the squash commit holds
// exactly what the branch already has from the pull request below it, so the
// branch can take it in as it stands: a merge commit that keeps the branch's
// own files. Returns whether there was such a commit to take in.
export const adopt = async (branch: string, base: string): Promise<boolean> => {
  const upstream = `origin/${base}`;
  // The branch's own history, by the files each commit holds.
  const own = new Map<string, string>();
  for (const line of lines(
    await must("git", ["log", "--format=%T %H", `${upstream}..${branch}`]),
  )) {
    const [tree, commit] = line.split(" ") as [string, string];
    if (!own.has(tree)) own.set(tree, commit);
  }
  const news = lines(
    await must("git", [
      "log",
      "--first-parent",
      "--reverse",
      "--format=%T %H %P",
      `${branch}..${upstream}`,
    ]),
  );
  // Oldest first. A commit can be taken in as it stands when it holds the
  // same files as a commit of the branch, its twin, and what came before it on
  // the base branch is in the twin too: either as it is, or as the commit
  // before, taken in the same way. Several pull requests merged in a row give
  // such a run of commits; the last of the run covers the ones before it.
  let last: { commit: string; twin: string } | undefined;
  for (const line of news) {
    const [tree, commit, before] = line.split(" ");
    const twin = own.get(tree!);
    if (twin === undefined || before === undefined) break;
    const follows =
      (await contains(twin, before)) ||
      (last?.commit === before && (await contains(twin, last.twin)));
    if (!follows) break;
    last = { commit: commit!, twin };
  }
  if (last === undefined) return false;
  const merge = await must("git", [
    "commit-tree",
    `${branch}^{tree}`,
    "-p",
    branch,
    "-p",
    last.commit,
    "-m",
    `Merge ${base} into ${branch}\n\n${base} holds the work this branch was built on, squashed.`,
  ]);
  await must("git", ["update-ref", `refs/heads/${branch}`, merge]);
  return true;
};
