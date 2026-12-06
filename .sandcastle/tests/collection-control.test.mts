// collection-control.sh as the collection program runs it over SSH: its first
// word and its exit status tell a confirmed pause from a pending one and from
// a failure. The run is stood in for by this test's own process, which holds
// the run lock and says what it is doing.

import { spawn, spawnSync } from "node:child_process";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, expect, test } from "vitest";
import { sayActivity } from "../pausing.mts";

const SCRIPT = join(import.meta.dirname, "..", "collection-control.sh");

let dir: string;

beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), "sandcastle-control-"));
  writeFileSync(join(dir, "run.lock"), String(process.pid));
  sayActivity(dir, "working");
});

afterEach(() => {
  rmSync(dir, { recursive: true, force: true });
});

const control = (...args: string[]) => {
  const ran = spawnSync(SCRIPT, args, {
    env: { ...process.env, SANDCASTLE_STATE_DIR: dir },
    encoding: "utf8",
  });
  return { code: ran.status, out: `${ran.stdout}${ran.stderr}` };
};

test("pause is pending while the run works, and confirmed once it holds", () => {
  expect(control("status")).toMatchObject({ code: 4, out: expect.stringMatching(/^running: /) });

  const asked = control("pause");
  expect(asked.code).toBe(3);
  expect(asked.out).toMatch(/^pause pending: the run \(process \d+\) has been working/);
  expect(control("status").code).toBe(3);

  sayActivity(dir, "held");
  const confirmed = control("status");
  expect(confirmed.code).toBe(0);
  expect(confirmed.out).toMatch(/^paused: the run \(process \d+\) is held/);

  // Asking again changes nothing.
  const again = control("pause");
  expect(again.code).toBe(0);
  expect(again.out).toContain("already requested");
});

test("pause --wait waits for the run to hold", async () => {
  const waiting = spawn(SCRIPT, ["pause", "--wait", "20"], {
    env: { ...process.env, SANDCASTLE_STATE_DIR: dir },
  });
  let out = "";
  waiting.stdout.on("data", (data: Buffer) => {
    out += data.toString();
    if (out.includes("pause pending")) sayActivity(dir, "held");
  });
  const code = await new Promise((resolve) => waiting.on("exit", resolve));
  expect(code).toBe(0);
  expect(out).toMatch(/pause pending: [^\n]*\n/);
  expect(out).toMatch(/\npaused: /);
});

test("pause --wait that runs out says pending, not paused", () => {
  const ran = control("pause", "--wait", "1");
  expect(ran.code).toBe(3);
  expect(ran.out.trim().split("\n").at(-1)).toMatch(/^pause pending: /);
});

test("resume clears the pause and is safe to repeat", () => {
  control("pause");
  sayActivity(dir, "held");

  const resumed = control("resume");
  expect(resumed.code).toBe(0);
  expect(resumed.out).toMatch(/^resumed: the pause is cleared; .*still held and goes on/);
  expect(control("status").code).toBe(4);

  const again = control("resume");
  expect(again.code).toBe(0);
  expect(again.out).toMatch(/^resumed: no pause was requested/);
});

test("a state that cannot be read fails, distinctly", () => {
  writeFileSync(join(dir, "pause.json"), "{not json");
  const ran = control("status");
  expect(ran.code).toBe(1);
  expect(ran.out).toMatch(/^failed: .*pause\.json cannot be read/);
});

test("a command it does not know is refused with its usage", () => {
  expect(control("stop")).toMatchObject({ code: 2, out: expect.stringContaining("usage:") });
  expect(control("pause", "--wait", "soon").code).toBe(2);
});
