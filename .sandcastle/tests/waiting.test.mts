// A run keeps going until it is stopped. With nothing to do it waits and looks
// at GitHub now and then, and starts a cycle when something there has changed
// that could give it work. GitHub, the usage check, the planner and the work
// are stand-ins; the run is stopped by a pause that throws.

import { expect, test } from "vitest";
import type { Issue } from "../landing.mts";
import type { UsageVerdict } from "../usage.mts";
import { keepGoing, lookAt, type OnGitHub } from "../waiting.mts";

const labels = { agent: "ready-for-agent", human: "ready-for-human", retry: "retry" };

const issue = (number: number, updatedAt: string, ...names: string[]) => ({
  number,
  updatedAt,
  labels: names.map((name) => ({ name })),
});
const pr = (number: number, ...names: string[]) => ({
  number,
  labels: names.map((name) => ({ name })),
});

const seen = (state: OnGitHub) => lookAt(state, labels);

const quiet: OnGitHub = {
  issues: [issue(1, "t1", "ready-for-agent"), issue(2, "t1")],
  pullRequests: [pr(10, "ready-for-human")],
};

test("what wakes a run changes what it sees on GitHub", () => {
  const before = seen(quiet);
  // An issue labelled for agents.
  expect(
    seen({ ...quiet, issues: [quiet.issues[0]!, issue(2, "t2", "ready-for-agent")] }),
  ).not.toBe(before);
  // An issue for agents changed.
  expect(
    seen({ ...quiet, issues: [issue(1, "t2", "ready-for-agent"), quiet.issues[1]!] }),
  ).not.toBe(before);
  // An issue closed, also one not for agents (it may block one that is).
  expect(seen({ ...quiet, issues: [quiet.issues[0]!] })).not.toBe(before);
  // A pull request closed.
  expect(seen({ ...quiet, pullRequests: [] })).not.toBe(before);
  // ready-for-human removed from a pull request.
  expect(seen({ ...quiet, pullRequests: [pr(10)] })).not.toBe(before);
  // A pull request sent back for a second try.
  expect(seen({ ...quiet, pullRequests: [pr(10, "ready-for-human", "retry")] })).not.toBe(
    before,
  );
});

test("what does not give work leaves what a run sees alone", () => {
  const before = seen(quiet);
  // An issue not for agents commented on.
  expect(
    seen({ ...quiet, issues: [quiet.issues[0]!, issue(2, "t2")] }),
  ).toBe(before);
  // Another label on a pull request.
  expect(seen({ ...quiet, pullRequests: [pr(10, "ready-for-human", "bug")] })).toBe(
    before,
  );
  // The same, listed in another order.
  expect(
    seen({ issues: [...quiet.issues].reverse(), pullRequests: quiet.pullRequests }),
  ).toBe(before);
});

class Stopped extends Error {}

const ticket = (id: string): Issue => ({
  id,
  title: `Issue ${id}`,
  branch: `sandcastle/issue-${id}`,
  on: "",
});

// A run whose GitHub shows `views` one after another (the last stays), whose
// usage check answers `usages` one after another (the last stays), and whose
// planner answers `plans` one after another. It is stopped at the
// `stopAfter`th pause.
const run = async (options: {
  views: string[];
  plans: Issue[][];
  usages?: UsageVerdict[];
  stopAfter: number;
  maxParallel?: number;
  lookFails?: boolean;
  // Which calls of land and of the planner (counted from 1) throw.
  landFailsAt?: number[];
  planFailsAt?: number[];
  // Given, the run reports when it starts waiting; "fails" throws.
  report?: "works" | "fails";
  // Given, whether a pause is requested, answered one after another (the
  // last stays); the run's activity is then among the events.
  pauseRequests?: boolean[];
}) => {
  const said: string[] = [];
  const events: string[] = [];
  let views = 0;
  let usages = 0;
  let plans = 0;
  let pauses = 0;
  let lands = 0;
  let asked = 0;
  const usageAnswers = options.usages ?? [{ ok: true, reason: "plenty left" }];
  await expect(
    keepGoing({
      land: async () => {
        events.push("land");
        if (options.landFailsAt?.includes(++lands)) {
          throw new Error("Could not resolve host");
        }
      },
      look: async () => {
        const view = options.views[Math.min(views++, options.views.length - 1)]!;
        if (options.lookFails && views > 1 && views < 4) throw new Error("HTTP 502");
        return view;
      },
      usage: async () => {
        events.push("usage");
        return usageAnswers[Math.min(usages++, usageAnswers.length - 1)]!;
      },
      plan: async () => {
        events.push("plan");
        const answer = options.plans[plans++] ?? [];
        if (options.planFailsAt?.includes(plans)) throw new Error("no <plan>");
        return answer;
      },
      work: async (issues) => {
        events.push(`work ${issues.map((i) => i.id).join(",")}`);
      },
      pause: async (ms) => {
        events.push(`pause ${ms}`);
        if (++pauses >= options.stopAfter) throw new Stopped();
      },
      say: (line) => said.push(line),
      ...(options.report === undefined
        ? {}
        : {
            report: async () => {
              events.push("report");
              if (options.report === "fails") throw new Error("HTTP 502");
            },
          }),
      ...(options.pauseRequests === undefined
        ? {}
        : {
            pauseRequested: () => {
              const answers = options.pauseRequests!;
              return answers[Math.min(asked++, answers.length - 1)]!;
            },
            activity: (activity: string) => {
              events.push(`activity ${activity}`);
            },
            holdEveryMs: 10_000,
          }),
      maxParallel: options.maxParallel ?? 3,
      lookEveryMs: 60_000,
      usageEveryMs: 600_000,
    }),
  ).rejects.toBeInstanceOf(Stopped);
  return { said, events };
};

test("with no unblocked issue the run waits instead of exiting, and says so once", async () => {
  const { said, events } = await run({ views: ["a"], plans: [[]], stopAfter: 5 });

  expect(events.filter((e) => e === "plan")).toHaveLength(1);
  expect(events.filter((e) => e === "pause 60000")).toHaveLength(5);
  const waiting = said.filter((line) => line.startsWith("Waiting"));
  expect(waiting).toHaveLength(1);
  expect(waiting[0]).toContain("ready-for-agent");
  expect(waiting[0]).toContain("ready-for-human");
});

test("no agent is started while nothing has changed since the last plan", async () => {
  const { events } = await run({
    views: ["a"],
    plans: [[ticket("1")]],
    stopAfter: 4,
  });

  // The work itself changes nothing here, so after it the run only waits.
  expect(events.filter((e) => e === "plan")).toHaveLength(1);
  expect(events.filter((e) => e.startsWith("work"))).toEqual(["work 1"]);
});

test("a change on GitHub starts a new cycle that lands and plans again", async () => {
  // Planned at "a"; nothing changes for two looks; then an issue is labelled.
  const { events } = await run({
    views: ["a", "a", "a", "a", "b"],
    plans: [[], [ticket("7")]],
    stopAfter: 5,
  });

  expect(events).toEqual([
    "land",
    "usage",
    "plan",
    "land",
    "pause 60000",
    "pause 60000",
    "pause 60000",
    "land",
    "usage",
    "plan",
    "work 7",
    "land",
    "pause 60000",
    "pause 60000",
  ]);
});

test("unblocked issues left for the next cycle are planned again without a change", async () => {
  const { events } = await run({
    views: ["a"],
    plans: [[ticket("1"), ticket("2")], [ticket("2")]],
    maxParallel: 1,
    stopAfter: 1,
  });

  expect(events.filter((e) => e.startsWith("work"))).toEqual(["work 1", "work 2"]);
});

test("GitHub failing while the run waits does not end it", async () => {
  const { events } = await run({
    views: ["a", "a", "a", "a", "b"],
    plans: [[], [ticket("7")]],
    lookFails: true,
    stopAfter: 6,
  });

  expect(events).toContain("work 7");
});

test("with too little usage left the run waits, and carries on when enough is left again", async () => {
  const low = { ok: false, reason: "5-hour window 10% left" };
  const { said, events } = await run({
    views: ["a"],
    usages: [low, low, { ok: true, reason: "5-hour window 90% left" }],
    plans: [[ticket("3")]],
    stopAfter: 3,
  });

  expect(events).toEqual([
    "land",
    "usage",
    "pause 600000",
    "usage",
    "pause 600000",
    "usage",
    "land",
    "usage",
    "plan",
    "work 3",
    "land",
    "pause 60000",
  ]);
  const waiting = said.filter((line) => line.startsWith("Waiting"));
  expect(waiting[0]).toContain("5-hour window 10% left");
  expect(waiting).toHaveLength(2);
});

test("a land that fails does not end the run, and the next cycle lands again", async () => {
  const { said, events } = await run({
    views: ["a"],
    plans: [[ticket("4")]],
    landFailsAt: [1],
    stopAfter: 2,
  });

  expect(events).toEqual([
    "land",
    "pause 60000",
    "land",
    "usage",
    "plan",
    "work 4",
    "land",
    "pause 60000",
  ]);
  expect(said.filter((line) => line.includes("failed"))).toEqual([
    "  Cycle 1 failed: Error: Could not resolve host; trying again in 1 minute.",
  ]);
});

test("a plan that fails does not end the run, nor starts the planner again until GitHub changes", async () => {
  // Planned at "a" when the planner fails; nothing changes for three looks;
  // then an issue is labelled.
  const { events } = await run({
    views: ["a", "a", "a", "a", "b"],
    plans: [[], [ticket("8")]],
    planFailsAt: [1],
    stopAfter: 6,
  });

  expect(events).toEqual([
    "land",
    "usage",
    "plan",
    "pause 60000",
    "land",
    "pause 60000",
    "pause 60000",
    "pause 60000",
    "land",
    "usage",
    "plan",
    "work 8",
    "land",
    "pause 60000",
    "pause 60000",
  ]);
});

test("a run that starts waiting for work reports first, once", async () => {
  const { events } = await run({
    views: ["a"],
    plans: [[ticket("5")]],
    report: "works",
    stopAfter: 3,
  });

  expect(events).toEqual([
    "land",
    "usage",
    "plan",
    "work 5",
    "land",
    "report",
    "pause 60000",
    "pause 60000",
    "pause 60000",
  ]);
});

test("a report that fails does not end the run", async () => {
  const { said, events } = await run({
    views: ["a", "a", "b"],
    plans: [[], [ticket("6")]],
    report: "fails",
    stopAfter: 3,
  });

  expect(events).toContain("work 6");
  expect(said).toContain("  Could not report: Error: HTTP 502");
});

test("a run asked to pause before a cycle starts no work until it is resumed", async () => {
  // Asked at the first and second look; resumed at the third.
  const { said, events } = await run({
    views: ["a"],
    plans: [[ticket("9")]],
    pauseRequests: [true, true, false],
    stopAfter: 3,
  });

  expect(events).toEqual([
    "activity working",
    "activity held",
    "pause 10000",
    "pause 10000",
    "activity working",
    "land",
    "activity working",
    "usage",
    "plan",
    "work 9",
    "activity working",
    "land",
    "activity working",
    "activity waiting",
    "pause 60000",
  ]);
  expect(said.some((line) => line.startsWith("Paused"))).toBe(true);
  expect(said).toContain("Resumed.");
});

test("a pause asked for while the run lands holds it before the planner", async () => {
  const { events } = await run({
    views: ["a"],
    plans: [[ticket("9")]],
    pauseRequests: [false, true],
    stopAfter: 2,
  });

  expect(events).toEqual([
    "activity working",
    "land",
    "activity working",
    "activity held",
    "pause 10000",
    "pause 10000",
  ]);
});

test("a run restarted while a pause is recorded starts no ticket work", async () => {
  const { events } = await run({
    views: ["a"],
    plans: [[ticket("9")]],
    pauseRequests: [true],
    stopAfter: 5,
  });

  expect(events.filter((e) => /^(land|usage|plan|work)/.test(e))).toEqual([]);
  expect(events.at(-1)).toBe("pause 10000");
});

test("a run waiting for work says it is waiting, and holds when it wakes to a pause", async () => {
  // Planned at "a"; GitHub changes at the fourth look, but a pause came first.
  const { events } = await run({
    views: ["a", "a", "a", "b"],
    plans: [[]],
    pauseRequests: [false, false, false, false, true],
    stopAfter: 4,
  });

  expect(events).toEqual([
    "activity working",
    "land",
    "activity working",
    "usage",
    "plan",
    "activity working",
    "land",
    "activity working",
    "activity waiting",
    "pause 60000",
    "pause 60000",
    "activity working",
    "activity held",
    "pause 10000",
    "pause 10000",
  ]);
});
