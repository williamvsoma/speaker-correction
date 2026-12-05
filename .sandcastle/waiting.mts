// A run keeps going until the owner stops it. With nothing to do it waits,
// looking at GitHub now and then with plain requests and no agent, so waiting
// spends nothing of the Claude subscription. It starts a new cycle when
// something has changed there that could give it work:
//
//   - an issue has been labelled ready-for-agent, or one so labelled changed,
//   - an issue or a pull request has been closed,
//   - ready-for-human has been removed from a pull request,
//   - a pull request has been sent back for a second try (labelled retry).
//
// With too little of the subscription left it waits until enough is left
// again.
//
// The owner, or the collection program over SSH, can pause it
// (collection-control.sh, pausing.mts). A run asked to pause starts nothing
// more: before each cycle and before it plans, it holds until the pause is
// cleared. Work it has started (tickets being built and delivered) is
// finished first. It says what it is doing, working, waiting or held, so that
// the pause can be confirmed only once nothing runs.
//
// GitHub, the usage check, the planner, the work and the pause request are
// passed in, so the tests can stand in for them; main.mts passes the real
// ones.

import type { Issue } from "./landing.mts";
import type { Activity } from "./pausing.mts";
import type { UsageVerdict } from "./usage.mts";

// The open issues and pull requests, as gh lists them.
export type OnGitHub = {
  issues: { number: number; updatedAt: string; labels: { name: string }[] }[];
  pullRequests: { number: number; labels: { name: string }[] }[];
};

// What a run sees on GitHub, as one string: two looks give the same string
// unless something changed that could give it work. Every open issue counts
// by its number, as closing any of them may unblock another; one labelled for
// agents also by when it last changed. A pull request counts by its number,
// whether it waits for a person and whether it was sent back for a second try.
export const lookAt = (
  state: OnGitHub,
  labels: { agent: string; human: string; retry: string },
): string => {
  const has = (item: { labels: { name: string }[] }, label: string) =>
    item.labels.some((l) => l.name === label);
  const issues = state.issues
    .map((i) => (has(i, labels.agent) ? `#${i.number}@${i.updatedAt}` : `#${i.number}`))
    .sort();
  const pullRequests = state.pullRequests
    .map(
      (pr) =>
        `!${pr.number}${has(pr, labels.human) ? ":waiting" : ""}${has(pr, labels.retry) ? ":retry" : ""}`,
    )
    .sort();
  return [...issues, ...pullRequests].join(" ");
};

export type Cycles = {
  // Brings the checkout up to date and merges what a person has released.
  land(): Promise<void>;
  // What the run sees on GitHub now (lookAt).
  look(): Promise<string>;
  usage(): Promise<UsageVerdict>;
  // The issues nothing blocks, in the order they should start.
  plan(): Promise<Issue[]>;
  // Builds and delivers the issues.
  work(issues: Issue[]): Promise<void>;
  pause(ms: number): Promise<void>;
  say(line: string): void;
  // Says what the run leaves open, each time it starts waiting for work.
  report?(): Promise<void>;
  // Whether a pause is requested now (pausing.mts). Without it the run is
  // never paused.
  pauseRequested?(): boolean;
  // Said whenever the run starts working, waiting or holding.
  activity?(activity: Activity): void;
  // How often a held run looks whether the pause has been cleared.
  holdEveryMs?: number;
  maxParallel: number;
  // How often GitHub is looked at while nothing has changed.
  lookEveryMs: number;
  // How often the usage is checked while too little is left. Each check is a
  // request of one token.
  usageEveryMs: number;
};

const minutes = (ms: number) => {
  const m = Math.round(ms / 60_000);
  return m === 1 ? "minute" : `${m} minutes`;
};

// Runs cycles until the process is stopped; it never returns.
export const keepGoing = async (c: Cycles): Promise<never> => {
  const doing = (activity: Activity) => c.activity?.(activity);
  const requested = () => c.pauseRequested?.() ?? false;

  // Said to be working before the request is read, so that a pause asked for
  // at the same moment is either seen here or finds the run working, never
  // waiting while it starts work.
  const unlessPaused = async () => {
    doing("working");
    if (!requested()) return;
    doing("held");
    c.say(
      "Paused: a pause is requested, and no ticket work runs. Resume with .sandcastle/collection-control.sh resume.",
    );
    do {
      await c.pause(c.holdEveryMs ?? c.lookEveryMs);
    } while (requested());
    doing("working");
    c.say("Resumed.");
  };

  const look = async (): Promise<string | undefined> => {
    try {
      return await c.look();
    } catch (error) {
      c.say(`  Could not look at GitHub: ${String(error)}`);
      return undefined;
    }
  };

  // Waits until what is on GitHub differs from what the last plan was made
  // from. A look that fails is taken as no change.
  const untilChanged = async (planned: string | undefined) => {
    try {
      await c.report?.();
    } catch (error) {
      c.say(`  Could not report: ${String(error)}`);
    }
    doing("waiting");
    c.say(
      `Waiting for work: nothing has changed on GitHub since the last plan. Looking every ${minutes(c.lookEveryMs)} for an issue labelled ready-for-agent or changed, an issue or pull request closed, ready-for-human removed from a pull request, or retry put on one. Stop with Ctrl+C.`,
    );
    for (;;) {
      await c.pause(c.lookEveryMs);
      const now = await look();
      if (now !== undefined && now !== planned) return;
    }
  };

  const untilUsage = async (reason: string) => {
    doing("waiting");
    c.say(
      `Waiting for usage: ${reason}. Checking every ${minutes(c.usageEveryMs)} until enough is left again. Stop with Ctrl+C.`,
    );
    for (;;) {
      await c.pause(c.usageEveryMs);
      if ((await c.usage()).ok) return;
    }
  };

  // What GitHub showed when the last plan was made. Undefined until a plan,
  // and after one that left unblocked issues for the next cycle.
  let planned: string | undefined;
  for (let cycle = 1; ; cycle++) {
    c.say(`\n=== Cycle ${cycle} ===\n`);
    // A land, plan or work that fails ends only this cycle: the next one
    // starts after a pause and lands again. planned is left as it is, so a
    // plan that failed is not tried again until GitHub changes.
    const failed = async (error: unknown) => {
      const wait = minutes(c.lookEveryMs);
      doing("waiting");
      c.say(
        `  Cycle ${cycle} failed: ${String(error)}; trying again in ${wait === "minute" ? "1 minute" : wait}.`,
      );
      await c.pause(c.lookEveryMs);
    };
    await unlessPaused();
    try {
      await c.land();
    } catch (error) {
      await failed(error);
      continue;
    }
    // Landing may take long; a pause asked for meanwhile holds the run
    // before it plans and starts tickets.
    await unlessPaused();

    // No agent is started on what has been planned already.
    const now = await look();
    if (now === undefined || now === planned) {
      await untilChanged(planned);
      continue;
    }

    // Checked before the planner runs, so a cycle that may not start a
    // ticket spends nothing on planning either.
    const usage = await c.usage();
    if (!usage.ok) {
      await untilUsage(usage.reason);
      continue;
    }
    c.say(`Usage: ${usage.reason}.`);

    planned = now;
    let unblocked: Issue[];
    try {
      unblocked = await c.plan();
    } catch (error) {
      await failed(error);
      continue;
    }
    const issues = unblocked.slice(0, c.maxParallel);
    if (issues.length === 0) {
      c.say("No unblocked issues to work on.");
      continue;
    }
    if (unblocked.length > issues.length) {
      c.say(
        `${unblocked.length} issues are unblocked; taking ${issues.length} now, the rest next cycle.`,
      );
      planned = undefined;
    }
    try {
      await c.work(issues);
    } catch (error) {
      await failed(error);
    }
  }
};
