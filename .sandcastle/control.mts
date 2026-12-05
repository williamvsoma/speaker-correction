// pause, status and resume for the collection program, over SSH
// (collection-control.sh; pausing.mts says what each state means).
//
// The first word printed is the state, and the exit status says the same:
//
//   0  paused         (pause, status) the pause is confirmed;
//                     (resume) no pause is requested any more
//   3  pause pending  requested, not confirmed: the run still works
//   4  running        (status) no pause is requested
//   1  failed         the state could not be read or written
//   2  usage          the command was not understood
//
// `pause --wait <seconds>` waits that long for the pause to be confirmed.

import { clearPause, requestPause, statusOf, type Status } from "./pausing.mts";

const USAGE = "usage: collection-control.sh pause [--wait <seconds>] | status | resume";
// While `pause --wait` waits, the status is read this often, and said again
// at least this often so that a waiting SSH session shows it is alive.
const LOOK_EVERY_MS = 2000;
const SAY_EVERY_MS = 30_000;

const EXIT = { paused: 0, resumed: 0, failed: 1, usage: 2, pending: 3, running: 4 } as const;

// The checkout's .sandcastle/, or for the tests another folder.
const dir = process.env.SANDCASTLE_STATE_DIR ?? import.meta.dirname;

const line = (status: Status): string =>
  `${status.state === "pending" ? "pause pending" : status.state}: ${status.detail}`;

const finish = (code: number, text: string): never => {
  (code === EXIT.failed || code === EXIT.usage ? console.error : console.log)(text);
  process.exit(code);
};

const pause = async (waitMs: number): Promise<never> => {
  const asked = requestPause(dir);
  if (asked === "already") console.log("A pause was already requested; it stands.");
  const until = Date.now() + waitMs;
  let saidAt = 0;
  let said = "";
  for (;;) {
    const status = statusOf(dir);
    if (status.state === "paused") return finish(EXIT.paused, line(status));
    if (status.state === "running") {
      return finish(EXIT.failed, "failed: the pause request was cleared while waiting for it to be confirmed.");
    }
    if (Date.now() >= until) return finish(EXIT.pending, line(status));
    if (line(status) !== said || Date.now() - saidAt >= SAY_EVERY_MS) {
      said = line(status);
      saidAt = Date.now();
      console.log(`${said} Waiting until ${new Date(until).toISOString()}.`);
    }
    await new Promise((resolve) => setTimeout(resolve, Math.min(LOOK_EVERY_MS, until - Date.now())));
  }
};

const status = (): never => {
  const now = statusOf(dir);
  return finish(EXIT[now.state], line(now));
};

const resume = (): never => {
  const cleared = clearPause(dir);
  const now = statusOf(dir);
  if (now.state !== "running") return finish(EXIT.failed, `failed: the pause is still requested: ${now.detail}`);
  // What the status adds after its "no pause is requested", if anything.
  const more = now.detail.replace(/^no pause is requested[.;] ?/, "");
  return finish(
    EXIT.resumed,
    `resumed: ${cleared === "none" ? "no pause was requested" : "the pause is cleared"}${more ? `; ${more}` : "."}`,
  );
};

const main = async (args: string[]): Promise<never> => {
  const [command, ...rest] = args;
  if (command === "pause") {
    if (rest.length === 0) return pause(0);
    const seconds = Number(rest[1]);
    if (rest.length === 2 && rest[0] === "--wait" && Number.isFinite(seconds) && seconds >= 0) {
      return pause(seconds * 1000);
    }
  }
  if (command === "status" && rest.length === 0) return status();
  if (command === "resume" && rest.length === 0) return resume();
  return finish(EXIT.usage, USAGE);
};

try {
  await main(process.argv.slice(2));
} catch (error) {
  finish(EXIT.failed, `failed: ${error instanceof Error ? error.message : String(error)} (in ${dir})`);
}
