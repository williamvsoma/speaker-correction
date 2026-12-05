// Pausing Sandcastle for a collection session (ADR 0004): nothing may run on
// the desktop while a take is recorded. The collection program asks for a
// pause over SSH with collection-control.sh, and goes on only once the pause
// is confirmed.
//
// Two files in .sandcastle/, which Git ignores, hold the state:
//
//   pause.json     the pause request, from `pause` until `resume`. It
//                  survives the run being stopped or restarted, so a run
//                  started during a pause holds before any ticket work.
//   activity.json  what the run in the checkout is doing, with its process:
//                  working (a cycle: landing, planning, building, delivering),
//                  waiting (for work or for usage) or held (paused).
//
// The run holds before each cycle and before it plans (waiting.mts); work it
// has started is finished first. So a pause is confirmed when it is requested
// and either no run is alive in the checkout, or the run has said since it
// started that it is waiting or held: from then on it starts nothing. While
// the run works, the pause is pending.

import { readFileSync, renameSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { isRunning } from "./lock.mts";

export type Activity = "working" | "waiting" | "held";

const PAUSE_FILE = "pause.json";
const ACTIVITY_FILE = "activity.json";
const RUN_LOCK = "run.lock";

// Written whole and then moved into place, so a reader never sees half.
const writeWhole = (path: string, value: unknown) => {
  const part = `${path}.${process.pid}.part`;
  writeFileSync(part, `${JSON.stringify(value)}\n`);
  renameSync(part, path);
};

// The file's text, or undefined when there is none.
const readIfThere = (path: string): string | undefined => {
  try {
    return readFileSync(path, "utf8");
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === "ENOENT") return undefined;
    throw error;
  }
};

type Request = { requestedAt: string };

// The pause request, undefined when there is none. Throws, naming the file,
// when it cannot be read.
const readRequest = (dir: string): Request | undefined => {
  const path = join(dir, PAUSE_FILE);
  const text = readIfThere(path);
  if (text === undefined) return undefined;
  try {
    const request = JSON.parse(text) as Request;
    if (typeof request.requestedAt !== "string") throw new Error("no requestedAt");
    return request;
  } catch (error) {
    throw new Error(`${path} cannot be read: ${String(error)}`);
  }
};

// Whether the run is to hold. A request that cannot be read still holds it:
// a run that cannot tell starts nothing.
export const pauseRequested = (dir: string): boolean => {
  try {
    return readRequest(dir) !== undefined;
  } catch {
    return true;
  }
};

// Records a pause request. A request already standing is kept with its time.
export const requestPause = (dir: string, now = new Date()): "requested" | "already" => {
  try {
    if (readRequest(dir) !== undefined) return "already";
  } catch {
    // Unreadable: replaced below.
  }
  writeWhole(join(dir, PAUSE_FILE), { requestedAt: now.toISOString() } satisfies Request);
  return "requested";
};

// Clears the pause request; "none" when there was none.
export const clearPause = (dir: string): "cleared" | "none" => {
  const path = join(dir, PAUSE_FILE);
  if (readIfThere(path) === undefined) return "none";
  rmSync(path, { force: true });
  return "cleared";
};

type Said = { pid: number; activity: Activity; since: string };

// Said by the run each time it starts working, waiting or holding.
export const sayActivity = (
  dir: string,
  activity: Activity,
  pid = process.pid,
  now = new Date(),
): void => {
  writeWhole(join(dir, ACTIVITY_FILE), { pid, activity, since: now.toISOString() } satisfies Said);
};

export type Status = {
  // running: no pause is requested. pending: requested, but the run may still
  // start or be doing work. paused: requested and confirmed.
  state: "running" | "pending" | "paused";
  detail: string;
  // When the standing pause was requested.
  requestedAt?: string;
};

// The run alive in the checkout, by its run lock; undefined when none.
const runningRun = (dir: string, alive: (pid: number) => boolean): number | undefined => {
  const text = readIfThere(join(dir, RUN_LOCK));
  const pid = Number(text);
  return text !== undefined && Number.isInteger(pid) && pid > 0 && alive(pid) ? pid : undefined;
};

const readSaid = (dir: string): Said | undefined => {
  try {
    const text = readIfThere(join(dir, ACTIVITY_FILE));
    return text === undefined ? undefined : (JSON.parse(text) as Said);
  } catch {
    // Half a file cannot be: it is written whole. Anything else unreadable
    // says nothing about the run.
    return undefined;
  }
};

// The pause's status in the checkout whose .sandcastle/ is `dir`. Throws when
// the request cannot be read.
export const statusOf = (dir: string, alive: (pid: number) => boolean = isRunning): Status => {
  const request = readRequest(dir);
  const run = runningRun(dir, alive);
  const said = readSaid(dir);
  if (request === undefined) {
    const holding = run !== undefined && said?.pid === run && said.activity === "held";
    return {
      state: "running",
      detail: holding
        ? `no pause is requested; the run (process ${run}) is still held and goes on when it next looks, within seconds.`
        : "no pause is requested.",
    };
  }
  const { requestedAt } = request;
  if (run === undefined) {
    return {
      state: "paused",
      requestedAt,
      detail: `no Sandcastle run is alive in this checkout, so no ticket work runs; a run started now holds before any. Requested at ${requestedAt}.`,
    };
  }
  if (said === undefined || said.pid !== run) {
    return {
      state: "pending",
      requestedAt,
      detail: `the run (process ${run}) has not said what it is doing since it started. Requested at ${requestedAt}.`,
    };
  }
  if (said.activity === "working") {
    return {
      state: "pending",
      requestedAt,
      detail: `the run (process ${run}) has been working since ${said.since}; it holds once the work it has started is done. Requested at ${requestedAt}.`,
    };
  }
  return {
    state: "paused",
    requestedAt,
    detail: `the run (process ${run}) is ${said.activity === "held" ? "held" : "waiting for work"} since ${said.since} and starts no ticket work while the pause stands. Requested at ${requestedAt}.`,
  };
};
