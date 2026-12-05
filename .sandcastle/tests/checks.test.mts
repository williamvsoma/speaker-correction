// Reading the check on a pull request from what gh answers, and waiting for
// it to finish. GitHub is a stand-in that answers in turn.

import { describe, expect, test } from "vitest";
import { awaitCheck, jobOf, readingOf, stateOf, tail, type Reading } from "../checks.mts";

const COMMIT = "abc1234def5678";

const checkRun = (status: string, conclusion: string, name = "Tests, type check and ruff") => ({
  __typename: "CheckRun",
  name,
  status,
  conclusion,
  detailsUrl: "https://github.com/o/r/actions/runs/11/job/22",
});

describe("readingOf", () => {
  test("reads the head commit and each check run and status", () => {
    const reading = readingOf({
      headRefOid: COMMIT,
      statusCheckRollup: [
        checkRun("COMPLETED", "FAILURE"),
        checkRun("IN_PROGRESS", ""),
        { __typename: "StatusContext", context: "ci/other", state: "SUCCESS", targetUrl: "https://ci.invalid/1" },
        { __typename: "StatusContext", context: "ci/pending", state: "PENDING", targetUrl: "" },
      ],
    });

    expect(reading).toEqual({
      head: COMMIT,
      runs: [
        { name: "Tests, type check and ruff", outcome: "failed", link: "https://github.com/o/r/actions/runs/11/job/22" },
        { name: "Tests, type check and ruff", outcome: "running", link: "https://github.com/o/r/actions/runs/11/job/22" },
        { name: "ci/other", outcome: "passed", link: "https://ci.invalid/1" },
        { name: "ci/pending", outcome: "running", link: "" },
      ],
    });
  });

  test("a skipped or neutral run passes; a cancelled one has not finished", () => {
    const { runs } = readingOf({
      headRefOid: COMMIT,
      statusCheckRollup: [
        checkRun("COMPLETED", "SKIPPED", "one"),
        checkRun("COMPLETED", "NEUTRAL", "two"),
        checkRun("COMPLETED", "CANCELLED", "three"),
        checkRun("COMPLETED", "TIMED_OUT", "four"),
      ],
    });

    expect(runs.map((r) => r.outcome)).toEqual(["passed", "passed", "running", "failed"]);
  });

  test("a cancelled run is left out when a newer run of the same check overtook it", () => {
    const { runs } = readingOf({
      headRefOid: COMMIT,
      statusCheckRollup: [checkRun("COMPLETED", "CANCELLED"), checkRun("COMPLETED", "SUCCESS")],
    });

    expect(runs.map((r) => r.outcome)).toEqual(["passed"]);
  });

  test("a cancelled run stays when the only other runs of the check were cancelled too", () => {
    const { runs } = readingOf({
      headRefOid: COMMIT,
      statusCheckRollup: [checkRun("COMPLETED", "CANCELLED"), checkRun("COMPLETED", "CANCELLED")],
    });

    expect(runs.map((r) => r.outcome)).toEqual(["running", "running"]);
  });
});

describe("stateOf", () => {
  const reading = (head: string, ...outcomes: ("passed" | "failed" | "running")[]): Reading => ({
    head,
    runs: outcomes.map((outcome, i) => ({ name: `check ${i}`, outcome, link: "" })),
  });

  test("passes when every run on the commit has passed", () => {
    expect(stateOf(reading(COMMIT, "passed", "passed"), COMMIT)).toEqual({ state: "passed" });
  });

  test("fails as soon as one run has failed", () => {
    expect(stateOf(reading(COMMIT, "running", "failed"), COMMIT)).toEqual({
      state: "failed",
      failed: [{ name: "check 1", outcome: "failed", link: "" }],
    });
  });

  test("waits while a run is going, none is reported, or GitHub still shows another commit", () => {
    expect(stateOf(reading(COMMIT, "passed", "running"), COMMIT).state).toBe("waiting");
    expect(stateOf(reading(COMMIT), COMMIT).state).toBe("waiting");
    expect(stateOf(reading("0ld0000", "passed"), COMMIT).state).toBe("waiting");
  });
});

describe("awaitCheck", () => {
  // GitHub answering with each reading in turn, the last one ever after.
  const answers = (...readings: (Reading | undefined)[]) => {
    let asked = 0;
    return {
      read: async () => readings[Math.min(asked++, readings.length - 1)],
      asked: () => asked,
    };
  };
  const pauses: number[] = [];
  const pause = async (ms: number) => {
    pauses.push(ms);
  };
  const run = (outcome: "passed" | "failed" | "running", name = "Tests") => ({
    name,
    outcome,
    link: "https://github.com/o/r/actions/runs/11/job/22",
  });
  const options = { commit: COMMIT, pause, everyMs: 1000, timeoutMs: 5000 };

  test("waits for the check to finish and passes", async () => {
    const github = answers(
      undefined,
      { head: "0ld0000", runs: [run("passed")] },
      { head: COMMIT, runs: [run("running")] },
      { head: COMMIT, runs: [run("passed")] },
    );

    const check = await awaitCheck({ ...options, read: github.read, logOf: async () => "" });

    expect(check).toEqual({ result: "passed" });
    expect(github.asked()).toBe(4);
  });

  test("a failed check gives the name, the link and the end of each failing log", async () => {
    const github = answers({ head: COMMIT, runs: [run("passed", "Other"), run("failed")] });
    const log = Array.from({ length: 300 }, (_, i) => `line ${i + 1}`).join("\n");

    const check = await awaitCheck({ ...options, read: github.read, logOf: async () => log });

    expect(check.result).toBe("failed");
    const output = check.result === "failed" ? check.output : "";
    expect(output.split("\n")[0]).toBe("Tests failed: https://github.com/o/r/actions/runs/11/job/22");
    expect(output).toContain("line 300");
    expect(output).not.toContain("line 1\n");
    expect(output).not.toContain("Other");
  });

  test("a failed check whose log cannot be read still says which one failed", async () => {
    const github = answers({ head: COMMIT, runs: [run("failed")] });

    const check = await awaitCheck({ ...options, read: github.read, logOf: async () => undefined });

    expect(check).toEqual({
      result: "failed",
      output: "Tests failed: https://github.com/o/r/actions/runs/11/job/22\n(its log could not be read)",
    });
  });

  test("a check that is still going at the timeout is unfinished, saying which", async () => {
    pauses.length = 0;
    const github = answers({ head: COMMIT, runs: [run("passed", "Other"), run("running")] });

    const check = await awaitCheck({ ...options, read: github.read, logOf: async () => "" });

    expect(check).toEqual({
      result: "unfinished",
      reason: "Tests had not finished on abc1234 after 5 seconds.",
    });
    expect(pauses).toEqual([1000, 1000, 1000, 1000, 1000]);
  });

  test("no check reported by the timeout is unfinished, saying so", async () => {
    const github = answers({ head: COMMIT, runs: [] });

    const check = await awaitCheck({
      ...options,
      timeoutMs: 30 * 60_000,
      everyMs: 60_000,
      read: github.read,
      logOf: async () => "",
    });

    expect(check).toEqual({
      result: "unfinished",
      reason: "No check was reported on abc1234 within 30 minutes.",
    });
  });
});

describe("jobOf", () => {
  test("reads the job id from a GitHub Actions link", () => {
    expect(jobOf({ name: "Tests", outcome: "failed", link: "https://github.com/o/r/actions/runs/11/job/22" })).toBe("22");
    expect(jobOf({ name: "ci/other", outcome: "failed", link: "https://ci.invalid/1" })).toBeUndefined();
  });
});

describe("tail", () => {
  test("keeps the last lines", () => {
    expect(tail("a\nb\nc\n", 2)).toBe("b\nc");
    expect(tail("a", 2)).toBe("a");
  });
});
