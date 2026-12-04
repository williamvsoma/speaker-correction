// A GitHub error that passes by itself (a server error or a timeout) is tried
// again; any other error is reported at once. Host commands run a stand-in gh
// on PATH; the planner is a stand-in that throws what Sandcastle throws when a
// prompt cannot be filled in.

import { chmodSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { restarting } from "../retry.mts";
import { createPullRequest, host, mergePullRequest, must } from "../stack.mts";

const fast = { attempts: 3, pauseMs: 0 };

let dir: string;
let path: string | undefined;

beforeEach(() => {
  vi.spyOn(console, "log").mockImplementation(() => {});
  dir = mkdtempSync(join(tmpdir(), "sandcastle-retry-"));
  path = process.env.PATH;
  process.env.PATH = `${dir}:${path}`;
});

afterEach(() => {
  process.env.PATH = path;
  rmSync(dir, { recursive: true, force: true });
});

// A gh that answers `answer` on stderr and fails the first `failures` times
// it is called, then prints "ok". Returns how many times it was called.
const standInGh = (failures: number, answer: string): (() => number) => {
  const count = join(dir, "count");
  writeFileSync(count, "0");
  writeFileSync(
    join(dir, "gh"),
    `#!/bin/sh
n=$(($(cat "${count}") + 1))
echo $n > "${count}"
if [ $n -le ${failures} ]; then
  echo '${answer}' >&2
  exit 1
fi
echo ok
`,
  );
  chmodSync(join(dir, "gh"), 0o755);
  return () => Number(readFileSync(count, "utf8"));
};

test("a host command that GitHub answers with a 5xx is tried again, and goes on when it succeeds", async () => {
  const calls = standInGh(2, "HTTP 504: 504 Gateway Timeout (https://api.github.com/graphql)");

  const result = await host("gh", ["pr", "list"], fast);

  expect(result).toMatchObject({ ok: true, stdout: "ok" });
  expect(calls()).toBe(3);
});

test("a host command that times out is tried again", async () => {
  const calls = standInGh(1, "Post \"https://api.github.com/graphql\": net/http: TLS handshake timeout");

  expect(await must("gh", ["pr", "list"], fast)).toBe("ok");
  expect(calls()).toBe(2);
});

test("git's answer of a 5xx from GitHub is tried again", async () => {
  // The same check applies to every host command: git push and fetch talk to
  // GitHub too.
  const calls = standInGh(
    1,
    "fatal: unable to access 'https://github.com/o/r.git/': The requested URL returned error: 502",
  );

  expect(await must("gh", ["push"], fast)).toBe("ok");
  expect(calls()).toBe(2);
});

test.each([
  ["not found", "GraphQL: Could not resolve to a PullRequest with the number of 9. (repository.pullRequest)"],
  ["not allowed", "HTTP 403: Resource not accessible by integration (https://api.github.com/repos/o/r/pulls)"],
  ["a refused merge", "X Pull request o/r#9 is not mergeable: the merge commit cannot be cleanly created."],
])("an error that is not a server error (%s) is not tried again", async (_, answer) => {
  const calls = standInGh(5, answer);

  const result = await host("gh", ["pr", "merge", "9"], fast);

  expect(result.ok).toBe(false);
  expect(result.stderr).toBe(answer);
  expect(calls()).toBe(1);
});

test("when every attempt fails, the message names the command and GitHub's answer", async () => {
  const calls = standInGh(5, "HTTP 502: Bad Gateway (https://api.github.com/graphql)");

  await expect(must("gh", ["pr", "list", "--state", "open"], fast)).rejects.toThrow(
    "gh pr list --state open failed after 3 attempts: HTTP 502: Bad Gateway (https://api.github.com/graphql)",
  );
  expect(calls()).toBe(3);
});

// A gh that gives the answers in turn, one per call: on stdout and exiting 0
// when `ok`, on stderr and exiting 1 otherwise.
const standInGhAnswering = (answers: { ok: boolean; text: string }[]): (() => number) => {
  const count = join(dir, "count");
  writeFileSync(count, "0");
  const cases = answers
    .map(({ ok, text }, i) => `  ${i + 1}) printf '%s\\n' '${text}' ${ok ? "" : ">&2"}; exit ${ok ? 0 : 1} ;;`)
    .join("\n");
  writeFileSync(
    join(dir, "gh"),
    `#!/bin/sh
n=$(($(cat "${count}") + 1))
echo $n > "${count}"
case $n in
${cases}
esac
echo 'no more answers' >&2
exit 1
`,
  );
  chmodSync(join(dir, "gh"), 0o755);
  return () => Number(readFileSync(count, "utf8"));
};

const gatewayTimeout = { ok: false, text: "HTTP 504: 504 Gateway Timeout (https://api.github.com/graphql)" };
const newPullRequest = { into: "main", branch: "sandcastle/issue-9", title: "t", body: "b" };

test("a pull request GitHub created before answering a 5xx counts as created when the retry finds it already exists", async () => {
  const url = "https://github.com/o/r/pull/9";
  const calls = standInGhAnswering([
    gatewayTimeout,
    { ok: false, text: `a pull request for branch "sandcastle/issue-9" into branch "main" already exists: ${url}` },
    { ok: true, text: url },
  ]);

  expect(await createPullRequest(newPullRequest, fast)).toBe(url);
  expect(calls()).toBe(3);
});

test("a pull request that already exists at the first attempt is still an error", async () => {
  standInGhAnswering([
    { ok: false, text: 'a pull request for branch "sandcastle/issue-9" into branch "main" already exists:' },
    { ok: true, text: "https://github.com/o/r/pull/9" },
  ]);

  await expect(createPullRequest(newPullRequest, fast)).rejects.toThrow("already exists");
});

test("a merge GitHub made before answering a 5xx counts as merged when the retry is refused", async () => {
  const calls = standInGhAnswering([
    gatewayTimeout,
    { ok: false, text: "X Pull request o/r#9 was already merged" },
    { ok: true, text: "MERGED" },
  ]);

  expect((await mergePullRequest("https://github.com/o/r/pull/9", fast)).ok).toBe(true);
  expect(calls()).toBe(3);
});

test("a merge refused after a 5xx, of a pull request still open, is still refused", async () => {
  const refused = "X Pull request o/r#9 is not mergeable: the merge commit cannot be cleanly created.";
  standInGhAnswering([gatewayTimeout, { ok: false, text: refused }, { ok: true, text: "OPEN" }]);

  const merged = await mergePullRequest("https://github.com/o/r/pull/9", fast);

  expect(merged).toMatchObject({ ok: false, stderr: refused });
});

// What sandcastle.run throws when a command in the prompt fails or hangs.
const promptNotFilled = (answer: string) =>
  new Error(`Command \`gh issue list --state open\` exited with code 1: ${answer}`);

test("a planner whose prompt could not be filled in because GitHub failed is started again", async () => {
  const run = vi
    .fn<() => Promise<string>>()
    .mockRejectedValueOnce(promptNotFilled("HTTP 504: 504 Gateway Timeout (https://api.github.com/graphql)"))
    .mockRejectedValueOnce(new Error("Shell expression `gh pr list` timed out after 30004ms"))
    .mockResolvedValue("plan");

  expect(await restarting("planner", run, fast)).toBe("plan");
  expect(run).toHaveBeenCalledTimes(3);
});

test("a planner that failed for another reason is not started again", async () => {
  const notFound = promptNotFilled("HTTP 404: Not Found (https://api.github.com/repos/o/r/issues)");
  const run = vi.fn<() => Promise<string>>().mockRejectedValue(notFound);

  await expect(restarting("planner", run, fast)).rejects.toBe(notFound);
  expect(run).toHaveBeenCalledTimes(1);
});

test("an agent that failed with a server error of its own is not started again", async () => {
  // Only a prompt GitHub kept from being filled in is started again: the
  // agent itself has not run then.
  const failed = new Error("Agent invocation failed: API Error: 500 Internal Server Error");
  const run = vi.fn<() => Promise<string>>().mockRejectedValue(failed);

  await expect(restarting("planner", run, fast)).rejects.toBe(failed);
  expect(run).toHaveBeenCalledTimes(1);
});

test("a planner whose prompt GitHub kept from being filled in every time names the command and GitHub's answer", async () => {
  const run = vi
    .fn<() => Promise<string>>()
    .mockRejectedValue(promptNotFilled("HTTP 503: Service Unavailable"));

  await expect(restarting("planner", run, fast)).rejects.toThrow(
    "planner: started 3 times, and GitHub failed each time: Command `gh issue list --state open` exited with code 1: HTTP 503: Service Unavailable",
  );
});
