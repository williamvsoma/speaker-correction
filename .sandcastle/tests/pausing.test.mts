// The collection program pauses Sandcastle before a take (ADR 0004). A pause
// is confirmed only when the run has stopped starting work and holds no
// ticket work; until then it is pending.

import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, expect, test } from "vitest";
import {
  clearPause,
  pauseRequested,
  requestPause,
  sayActivity,
  statusOf,
} from "../pausing.mts";

let dir: string;

beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), "sandcastle-pause-"));
});

afterEach(() => {
  rmSync(dir, { recursive: true, force: true });
});

const RUN = 4242;
// A run holding the lock as process RUN, alive.
const runAlive = () => writeFileSync(join(dir, "run.lock"), String(RUN));
const alive = (pid: number) => pid === RUN;
const status = () => statusOf(dir, alive);

test("with no pause requested the status is running", () => {
  runAlive();
  sayActivity(dir, "working", RUN);
  expect(pauseRequested(dir)).toBe(false);
  expect(status().state).toBe("running");
});

test("a pause request is pending while the run works, and confirmed once it holds", () => {
  runAlive();
  sayActivity(dir, "working", RUN);
  requestPause(dir);
  expect(pauseRequested(dir)).toBe(true);

  const pending = status();
  expect(pending.state).toBe("pending");
  expect(pending.detail).toContain(`process ${RUN}`);

  sayActivity(dir, "held", RUN);
  expect(status().state).toBe("paused");
});

test("a run waiting for work starts nothing while a pause stands, so it counts as paused", () => {
  runAlive();
  sayActivity(dir, "waiting", RUN);
  requestPause(dir);
  expect(status().state).toBe("paused");
});

test("a run that has not said what it does since it started is pending", () => {
  runAlive();
  // Left by an earlier run, process 7, no longer alive.
  sayActivity(dir, "held", 7);
  requestPause(dir);
  const pending = status();
  expect(pending.state).toBe("pending");
  expect(pending.detail).toContain("not said");
});

test("with no run alive in the checkout a requested pause is confirmed", () => {
  requestPause(dir);
  expect(status().state).toBe("paused");
  // A lock left by a run that was killed.
  writeFileSync(join(dir, "run.lock"), "7");
  sayActivity(dir, "working", 7);
  expect(status().state).toBe("paused");
});

test("pause and resume are safe to repeat", () => {
  expect(requestPause(dir)).toBe("requested");
  const first = status().requestedAt;
  expect(requestPause(dir)).toBe("already");
  // The first request's time stays.
  expect(status().requestedAt).toBe(first);

  expect(clearPause(dir)).toBe("cleared");
  expect(clearPause(dir)).toBe("none");
  expect(pauseRequested(dir)).toBe(false);
  expect(status().state).toBe("running");
});

test("a pause file that cannot be read fails the status but still holds the run", () => {
  writeFileSync(join(dir, "pause.json"), "{not json");
  expect(() => status()).toThrow(/pause\.json/);
  expect(pauseRequested(dir)).toBe(true);
  // A new request replaces it.
  expect(requestPause(dir)).toBe("requested");
  expect(status().state).toBe("paused");
});
