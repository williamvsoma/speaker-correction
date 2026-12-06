// Lets only one Sandcastle run work in a checkout at a time. Two runs at once
// pick the same tickets and fight over the same worktrees and branches.

import { readFileSync, rmSync, writeFileSync } from "node:fs";

export const isRunning = (pid: number): boolean => {
  try {
    process.kill(pid, 0);
    return true;
  } catch (error) {
    // EPERM means the process exists but belongs to someone else.
    return (error as NodeJS.ErrnoException).code === "EPERM";
  }
};

// Takes the lock, or throws naming the run that holds it. A lock left by a run
// that is no longer alive is taken over. The lock is released when this
// process exits, however it exits.
//
// `lastWord` runs when the run is stopped (Ctrl+C, SIGTERM or SIGHUP), before
// it exits; one that fails or takes longer than `lastWordMs` is given up. A
// second Ctrl+C exits at once.
export const takeRunLock = (
  path = ".sandcastle/run.lock",
  lastWord: () => Promise<void> = async () => {},
  lastWordMs = 60_000,
): void => {
  for (let attempt = 0; attempt < 2; attempt++) {
    try {
      writeFileSync(path, String(process.pid), { flag: "wx" });
      const release = () => {
        try {
          if (readFileSync(path, "utf8") === String(process.pid)) rmSync(path);
        } catch {
          // Already gone.
        }
      };
      process.on("exit", release);
      let stopping = false;
      const stop = async () => {
        if (stopping) process.exit(130);
        stopping = true;
        try {
          await Promise.race([
            lastWord(),
            new Promise((resolve) => setTimeout(resolve, lastWordMs).unref()),
          ]);
        } catch (error) {
          console.error(`  Could not say the last word: ${String(error)}`);
        }
        process.exit(130);
      };
      for (const signal of ["SIGINT", "SIGTERM", "SIGHUP"] as const) {
        process.on(signal, () => void stop());
      }
      return;
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code !== "EEXIST") throw error;
      const holder = Number(readFileSync(path, "utf8"));
      if (Number.isInteger(holder) && holder > 0 && isRunning(holder)) {
        throw new Error(
          `Sandcastle is already running in this checkout (process ${holder}). Wait for it to finish, or stop it, before starting another run.`,
        );
      }
      rmSync(path, { force: true });
    }
  }
  throw new Error(`Could not take the run lock at ${path}.`);
};
