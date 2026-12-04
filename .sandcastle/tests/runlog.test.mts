// Everything a run prints is also kept in one log file, which each run adds
// to under the time it started.

import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, expect, test } from "vitest";
import { keepRunLog } from "../runlog.mts";

let dir: string;

beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), "sandcastle-runlog-"));
});

afterEach(() => {
  rmSync(dir, { recursive: true, force: true });
});

const terminal = () => {
  const printed: string[] = [];
  return {
    printed,
    write: ((chunk: string | Uint8Array) => {
      printed.push(String(chunk));
      return true;
    }) as NodeJS.WriteStream["write"],
  };
};

test("what a run prints goes to the terminal and to the log, after what earlier runs left", () => {
  const log = join(dir, "logs", "run.log");
  const stdout = terminal();
  const stderr = terminal();
  keepRunLog(log, new Date("2026-11-29T14:02:00Z"), { stdout, stderr });
  stdout.write("=== Cycle 1 ===\n");
  stderr.write("\u001b[31m  ✗ 42 failed\u001b[0m\n");

  expect(stdout.printed).toEqual(["=== Cycle 1 ===\n"]);
  expect(stderr.printed).toEqual(["\u001b[31m  ✗ 42 failed\u001b[0m\n"]);
  // The next run.
  const next = terminal();
  keepRunLog(log, new Date("2026-11-30T08:00:00Z"), { stdout: next, stderr: terminal() });
  next.write("=== Cycle 1 ===\n");

  expect(readFileSync(log, "utf8")).toBe(
    "\n##### Run started 2026-11-29T14:02:00.000Z #####\n" +
      "=== Cycle 1 ===\n" +
      "  ✗ 42 failed\n" +
      "\n##### Run started 2026-11-30T08:00:00.000Z #####\n" +
      "=== Cycle 1 ===\n",
  );
});
