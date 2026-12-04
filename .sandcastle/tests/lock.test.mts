// A run keeps going until it is stopped, so stopping it must leave the run
// lock free for the next one.

import { spawn } from "node:child_process";
import { existsSync, mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, expect, test } from "vitest";

let dir: string;

beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), "sandcastle-lock-"));
});

afterEach(() => {
  rmSync(dir, { recursive: true, force: true });
});

test("stopping a waiting run with Ctrl+C releases the run lock", async () => {
  const lock = join(dir, "run.lock");
  const lockModule = join(import.meta.dirname, "..", "lock.mts");
  const tsx = join(import.meta.dirname, "..", "..", "node_modules", ".bin", "tsx");
  const run = spawn(
    tsx,
    [
      "-e",
      `import { takeRunLock } from ${JSON.stringify(lockModule)};
       takeRunLock(${JSON.stringify(lock)});
       console.log("waiting");
       setInterval(() => {}, 60_000);`,
    ],
    { stdio: ["ignore", "pipe", "inherit"] },
  );
  await new Promise<void>((resolve) =>
    run.stdout.on("data", (data: Buffer) => {
      if (data.toString().includes("waiting")) resolve();
    }),
  );
  expect(existsSync(lock)).toBe(true);

  const exited = new Promise((resolve) => run.on("exit", resolve));
  run.kill("SIGINT");
  await exited;

  expect(existsSync(lock)).toBe(false);
});

test("a run stopped with Ctrl+C says its last word before it exits", async () => {
  const lock = join(dir, "run.lock");
  const lockModule = join(import.meta.dirname, "..", "lock.mts");
  const tsx = join(import.meta.dirname, "..", "..", "node_modules", ".bin", "tsx");
  const run = spawn(
    tsx,
    [
      "-e",
      `import { takeRunLock } from ${JSON.stringify(lockModule)};
       takeRunLock(${JSON.stringify(lock)}, async () => {
         await new Promise((resolve) => setTimeout(resolve, 200));
         console.log("summary");
       });
       console.log("waiting");
       setInterval(() => {}, 60_000);`,
    ],
    { stdio: ["ignore", "pipe", "inherit"] },
  );
  let printed = "";
  await new Promise<void>((resolve) =>
    run.stdout.on("data", (data: Buffer) => {
      printed += data.toString();
      if (printed.includes("waiting")) resolve();
    }),
  );

  const exited = new Promise((resolve) => run.on("exit", resolve));
  run.kill("SIGINT");
  await exited;

  expect(printed).toContain("summary");
  expect(existsSync(lock)).toBe(false);
});

// Starts a run that takes the lock with the given last word and timeout, and
// waits until it is waiting for work.
const startRun = async (lock: string, lastWord: string, lastWordMs?: number) => {
  const lockModule = join(import.meta.dirname, "..", "lock.mts");
  const tsx = join(import.meta.dirname, "..", "..", "node_modules", ".bin", "tsx");
  const timeout = lastWordMs === undefined ? "" : `, ${lastWordMs}`;
  const run = spawn(
    tsx,
    [
      "-e",
      `import { takeRunLock } from ${JSON.stringify(lockModule)};
       takeRunLock(${JSON.stringify(lock)}, ${lastWord}${timeout});
       console.log("waiting");
       setInterval(() => {}, 60_000);`,
    ],
    { stdio: ["ignore", "pipe", "pipe"] },
  );
  const output = { stdout: "", stderr: "" };
  run.stderr.on("data", (data: Buffer) => {
    output.stderr += data.toString();
  });
  run.stdout.on("data", (data: Buffer) => {
    output.stdout += data.toString();
  });
  const exited = new Promise<void>((resolve) => run.on("exit", () => resolve()));
  await printed(run, output, "waiting");
  return { run, output, exited };
};

const printed = (
  run: ReturnType<typeof spawn>,
  output: { stdout: string },
  text: string,
) =>
  new Promise<void>((resolve) => {
    if (output.stdout.includes(text)) return resolve();
    run.stdout!.on("data", () => {
      if (output.stdout.includes(text)) resolve();
    });
  });

test("a last word that never finishes is given up after lastWordMs", async () => {
  const lock = join(dir, "run.lock");
  const { run, exited } = await startRun(lock, "() => new Promise(() => {})", 200);

  const started = Date.now();
  run.kill("SIGINT");
  await exited;

  expect(Date.now() - started).toBeLessThan(3_000);
  expect(existsSync(lock)).toBe(false);
});

test("a last word that fails is reported and the run still exits", async () => {
  const lock = join(dir, "run.lock");
  const { run, output, exited } = await startRun(
    lock,
    `async () => { throw new Error("no network"); }`,
  );

  run.kill("SIGINT");
  await exited;

  expect(output.stderr).toContain("Could not say the last word");
  expect(existsSync(lock)).toBe(false);
});

test("a second Ctrl+C exits at once without waiting for the last word", async () => {
  const lock = join(dir, "run.lock");
  const { run, output, exited } = await startRun(
    lock,
    `async () => {
       console.log("saying");
       await new Promise((resolve) => setTimeout(resolve, 30_000));
       console.log("summary");
     }`,
  );

  run.kill("SIGINT");
  await printed(run, output, "saying");
  const started = Date.now();
  run.kill("SIGINT");
  await exited;

  expect(Date.now() - started).toBeLessThan(3_000);
  expect(output.stdout).not.toContain("summary");
  expect(existsSync(lock)).toBe(false);
});
