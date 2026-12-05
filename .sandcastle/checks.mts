// The check on a pull request (.github/workflows/checks.yml), as Sandcastle
// waits for it before a merge: read from what `gh pr view --json
// headRefOid,statusCheckRollup` answers, asked again until it has finished on
// the commit that would be merged, or the time is up. GitHub, the log of a
// failed run and the pause are passed in, so the tests can stand in for them;
// main.mts passes the real ones.

import type { Check } from "./landing.mts";

export type Run = {
  name: string;
  // A run that was cancelled never finishes; one skipped or neutral passes.
  outcome: "passed" | "failed" | "running";
  // Where it is shown on GitHub. For a GitHub Actions job its id is in it.
  link: string;
};

// What GitHub shows for a pull request: the commit at its head, and the runs
// of the check on that commit.
export type Reading = { head: string; runs: Run[] };

type Rolled = {
  __typename?: string;
  name?: string;
  status?: string;
  conclusion?: string;
  detailsUrl?: string;
  context?: string;
  state?: string;
  targetUrl?: string;
};

const PASSED = new Set(["SUCCESS", "NEUTRAL", "SKIPPED"]);
const FAILED = new Set(["FAILURE", "TIMED_OUT", "ACTION_REQUIRED", "STARTUP_FAILURE", "ERROR"]);

const outcomeOf = (done: boolean, conclusion: string): Run["outcome"] =>
  !done ? "running" : PASSED.has(conclusion) ? "passed" : FAILED.has(conclusion) ? "failed" : "running";

const cancelled = (rolled: Rolled): boolean =>
  rolled.__typename !== "StatusContext" && rolled.conclusion === "CANCELLED";

// The workflow cancels a run that a newer one of the same check overtakes
// (its concurrency group), as when Sandcastle edits the pull request's
// description while the first run is going. GitHub goes on showing both on
// the commit. The cancelled one is left out when another run of the same
// name is there: that one says how the check went.
const notOvertaken = (rolled: Rolled, _: number, all: Rolled[]): boolean =>
  !cancelled(rolled) ||
  !all.some(
    (other) =>
      other.__typename !== "StatusContext" && other.name === rolled.name && !cancelled(other),
  );

export const readingOf = (answer: {
  headRefOid: string;
  statusCheckRollup?: Rolled[] | null;
}): Reading => ({
  head: answer.headRefOid,
  runs: (answer.statusCheckRollup ?? []).filter(notOvertaken).map((rolled) =>
    rolled.__typename === "StatusContext"
      ? {
          name: rolled.context ?? "",
          outcome: outcomeOf(rolled.state !== "PENDING" && rolled.state !== "EXPECTED", rolled.state ?? ""),
          link: rolled.targetUrl ?? "",
        }
      : {
          name: rolled.name ?? "",
          outcome: outcomeOf(rolled.status === "COMPLETED", rolled.conclusion ?? ""),
          link: rolled.detailsUrl ?? "",
        },
  ),
});

export type State =
  | { state: "passed" }
  | { state: "failed"; failed: Run[] }
  | { state: "waiting" };

// Where the check on `commit` stands. Until GitHub shows the commit at the
// pull request's head, with at least one run, it has not started.
export const stateOf = (reading: Reading, commit: string): State => {
  if (reading.head !== commit || reading.runs.length === 0) return { state: "waiting" };
  const failed = reading.runs.filter((run) => run.outcome === "failed");
  if (failed.length > 0) return { state: "failed", failed };
  if (reading.runs.every((run) => run.outcome === "passed")) return { state: "passed" };
  return { state: "waiting" };
};

// How many lines of a failed run's log the fixer and the person get: the end
// of it, where the failing steps say why.
const LOG_LINES = 150;

export const tail = (text: string, lines: number): string =>
  text.trimEnd().split("\n").slice(-lines).join("\n");

const duration = (ms: number): string =>
  ms < 60_000 ? `${Math.round(ms / 1000)} seconds` : `${Math.round(ms / 60_000)} minutes`;

// Asks GitHub every `everyMs` until the check on `commit` has finished, or
// `timeoutMs` has gone by. A reading GitHub could not give (undefined) counts
// as not finished. A failed check comes with the end of each failed run's log
// (`logOf`, undefined when it could not be read).
export const awaitCheck = async ({
  commit,
  read,
  logOf,
  pause,
  everyMs,
  timeoutMs,
}: {
  commit: string;
  read: () => Promise<Reading | undefined>;
  logOf: (run: Run) => Promise<string | undefined>;
  pause: (ms: number) => Promise<void>;
  everyMs: number;
  timeoutMs: number;
}): Promise<Check> => {
  let last: Reading | undefined;
  for (let waited = 0; ; waited += everyMs) {
    const reading = await read();
    if (reading !== undefined) {
      const state = stateOf(reading, commit);
      if (state.state === "passed") return { result: "passed" };
      if (state.state === "failed") {
        const parts: string[] = [];
        for (const run of state.failed) {
          const log = await logOf(run);
          parts.push(
            `${run.name} failed: ${run.link}\n${log === undefined ? "(its log could not be read)" : tail(log, LOG_LINES)}`,
          );
        }
        return { result: "failed", output: parts.join("\n\n") };
      }
      if (reading.head === commit) last = reading;
    }
    if (waited >= timeoutMs) break;
    await pause(everyMs);
  }
  const short = commit.slice(0, 7);
  const running = (last?.runs ?? []).filter((run) => run.outcome === "running");
  return {
    result: "unfinished",
    reason:
      running.length === 0
        ? `No check was reported on ${short} within ${duration(timeoutMs)}.`
        : `${running.map((run) => run.name).join(", ")} had not finished on ${short} after ${duration(timeoutMs)}.`,
  };
};

// The id of the GitHub Actions job a run links to, for `gh run view --job`.
export const jobOf = (run: Run): string | undefined => run.link.match(/\/job\/(\d+)/)?.[1];
