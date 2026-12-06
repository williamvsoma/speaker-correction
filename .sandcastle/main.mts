// Plan, implement, review in rounds, open a pull request and merge it. A
// person is asked only for something concrete that the agents cannot supply,
// and the work goes on while a pull request waits for them: an issue that
// needs its work is built on top of it, and every other issue is built from
// the base branch and merged once it is approved and its check has passed.
//
// Each cycle:
//   1. Land:      pull requests a person has released since the last cycle
//                 are merged, and what was stacked on them after it.
//   2. Plan:      an agent reads the open issues labelled ready-for-agent and
//                 the open pull requests, and lists the issues nothing blocks.
//                 An issue with an open pull request no longer blocks: what
//                 waits on it is built on that pull request's branch, and
//                 starts before the issues built from the base branch.
//                 An open pull request the owner labelled retry has its
//                 issue planned again, as a second try on its own branch,
//                 with the issues built on an open pull request.
//   3. Build:     up to MAX_PARALLEL_TICKETS issues are worked at once, each in
//                 its own sandbox on its own branch. An implementer writes the
//                 change. A reviewer then checks it against the issue and the
//                 coding standards and gives a verdict; on "changes" a fixer
//                 applies the findings and the reviewer looks again, for at
//                 most MAX_REVIEW_ROUNDS rounds.
//   4. Deliver:   one at a time, each branch is pushed and gets a pull
//                 request. An approved one is merged once its check has
//                 passed, unless something could not be tried: then it
//                 is held for the owner, as below; a failing check goes to a fixer with its output,
//                 and the check may fail MAX_REVIEW_ROUNDS times before a
//                 person is asked. A pull request
//                 is labelled ready-for-human only when there is a specific
//                 thing a person must decide or do; that ask is written at the
//                 top of its description and as a comment. It is not merged.
//                 A ticket built on its branch gets a pull request into that
//                 branch, and is merged after it. Every other ticket goes
//                 into the base branch and does not wait for it. A second
//                 try goes into its own pull request, which is described
//                 anew and loses its retry label.
//
// The cycle repeats so that issues unblocked by a merge or by the stack are
// picked up. The run keeps going until it is stopped with Ctrl+C. With nothing
// to do it waits, looking at GitHub now and then without an agent, and starts
// a cycle when something there could give it work; with too little usage left
// it waits until enough is left again (waiting.mts). Paused for a collection
// session (collection-control.sh), it starts nothing until resumed
// (pausing.mts).
//
// Run it from the branch the work should land on:
//   npm run sandcastle

import { hostname } from "node:os";
import { setTimeout as sleep } from "node:timers/promises";
import * as sandcastle from "@ai-hero/sandcastle";
import { z } from "zod";
import { CLAIM_PREFIX, claims, runnerName, type ClaimEvent } from "./claims.mts";
import { withAsk } from "./description.mts";
import { takeRunLock } from "./lock.mts";
import { pauseRequested, sayActivity } from "./pausing.mts";
import { withSecondTries } from "./order.mts";
import { keepRunLog } from "./runlog.mts";
import { restarting } from "./retry.mts";
import { closingTogether } from "./closing.mts";
import { CLAUDE_TMPDIR, setUpSandboxes } from "./sandboxes.mts";
import { codeChangedSince, restartNote } from "./restart.mts";
import { installer } from "./install.mts";
import { ownersAsk, parseReview, type Review } from "./review.mts";
import {
  landing,
  type Built,
  type GitHub,
  type Issue,
  type PullRequest,
} from "./landing.mts";
import {
  contains,
  createPullRequest,
  host,
  isAheadOf,
  mergePullRequest,
  must,
  openPullRequestOf,
  syncLocal,
  type Outcome,
} from "./stack.mts";
import { summary, type LeftOut } from "./summary.mts";
import { awaitCheck, jobOf, readingOf } from "./checks.mts";
import { checkUsage } from "./usage.mts";
import { keepGoing, lookAt, type OnGitHub } from "./waiting.mts";

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

// With nothing to do, the run looks at GitHub this often for something that
// could give it work (waiting.mts). Plain requests, no agent.
const LOOK_EVERY_MS = 2 * 60_000;

// With too little usage left, the run checks the usage this often. Each check
// is a request of one token to the smallest model.
const USAGE_EVERY_MS = 15 * 60_000;

// At most this many tickets are worked on at the same time. Unblocked tickets
// beyond it wait for the next cycle.
const MAX_PARALLEL_TICKETS = 3;

// No new ticket is picked up when less than this fraction of the Claude
// subscription's 5-hour window or weekly window is left. Tickets already
// running are allowed to finish.
const MIN_USAGE_REMAINING = { "5-hour": 0.2, weekly: 0.05 };

// How many times a reviewer looks at one ticket. A ticket that still has
// findings after the last round goes to a human, who decides on each finding.
const MAX_REVIEW_ROUNDS = 3;

// How many times an agent brings an approved branch up to date with the base
// branch when it does not merge. Each attempt is followed by a new merge.
const MAX_UPDATE_ATTEMPTS = 3;

// An approved pull request is merged only once its check has passed
// (checks.mts). GitHub is asked this often while it runs, and a check that has
// not finished after CHECK_TIMEOUT_MS is handed to a person. The check itself
// stops after 15 minutes (.github/workflows/checks.yml); the rest is for its
// wait in GitHub's queue. A failing check goes to the fixer; the check may
// fail MAX_REVIEW_ROUNDS times before a person is asked.
const CHECK_EVERY_MS = 30_000;
const CHECK_TIMEOUT_MS = 30 * 60_000;

// The branches Sandcastle builds on. The planner names them the same way.
const BRANCH_PREFIX = "sandcastle/issue-";

// GitHub refuses a merge for a moment after the base branch or the pull
// request's branch has moved. Such a refusal is retried this many times, with
// this pause in between, before an agent is asked to update the branch.
const MERGE_ATTEMPTS = 5;
const MERGE_RETRY_MS = 5000;

// Everything a run prints is also added to this file, beside the agents' logs
// (runlog.mts).
const RUN_LOG = ".sandcastle/logs/run.log";
const RUN_LOCK = ".sandcastle/run.lock";
// Where the pause request and the run's activity are kept (pausing.mts); the
// run lock above must be in the same folder.
const PAUSE_STATE = ".sandcastle";
// A paused run looks this often whether it has been resumed.
const HOLD_EVERY_MS = 10_000;

// One model for every phase; change it here.
const MODEL = "claude-opus-5-5";

// The labels this repo uses (docs/agents/triage-labels.md).
const AGENT_LABEL = "ready-for-agent";
const HUMAN_LABEL = "ready-for-human";
// On a pull request: the owner sent it back for a second try.
const RETRY_LABEL = "retry";

const agent = () =>
  sandcastle.claudeCode(MODEL, { env: CLAUDE_TMPDIR ? { CLAUDE_CODE_TMPDIR: CLAUDE_TMPDIR } : {} });

// ---------------------------------------------------------------------------
// GitHub
//
// Pull requests and merging are done on the host, with your own git and gh
// logins, not by an agent in a sandbox. What Sandcastle decides about them,
// the stack included, is in landing.mts; the git side of it is in stack.mts.
// ---------------------------------------------------------------------------

const openPullRequests = async (): Promise<PullRequest[]> => {
  const listed = JSON.parse(
    await must("gh", [
      "pr",
      "list",
      "--state",
      "open",
      "--limit",
      "200",
      "--json",
      "number,url,title,body,headRefName,baseRefName,labels",
    ]),
  ) as {
    number: number;
    url: string;
    title: string;
    body: string;
    headRefName: string;
    baseRefName: string;
    labels: { name: string }[];
  }[];
  return listed
    .filter((pr) => pr.headRefName.startsWith(BRANCH_PREFIX))
    .map((pr) => ({
      number: pr.number,
      url: pr.url,
      title: pr.title,
      body: pr.body,
      branch: pr.headRefName,
      into: pr.baseRefName,
      waiting: pr.labels.some((label) => label.name === HUMAN_LABEL),
      sentBack: pr.labels.some((label) => label.name === RETRY_LABEL),
    }))
    .sort((a, b) => a.number - b.number);
};

// Claims on issues, so that runs on other machines leave alone what this one
// builds or lands (claims.mts). The run's name is in its label; set
// SANDCASTLE_RUNNER to choose it, or it is the machine's host name.
const claimsOnGitHub = {
  createLabel: async (label: string) => {
    await must("gh", [
      "label",
      "create",
      label,
      "--force",
      "--color",
      "fbca04",
      "--description",
      "A Sandcastle run is building this issue or landing its pull request",
    ]);
  },
  addLabel: async (issue: string, label: string) => {
    await must("gh", ["issue", "edit", issue, "--add-label", label]);
  },
  removeLabel: async (issue: string, label: string) => {
    await host("gh", ["issue", "edit", issue, "--remove-label", label]);
  },
  claimEvents: async (issue: string): Promise<ClaimEvent[]> => {
    const lines = await must("gh", [
      "api",
      "--paginate",
      `repos/{owner}/{repo}/issues/${issue}/events`,
      "--jq",
      `.[] | select(.event == "labeled" or .event == "unlabeled") | select(.label.name | startswith("${CLAIM_PREFIX}")) | {event, label: .label.name} | @json`,
    ]);
    return lines
      .split("\n")
      .filter((line) => line.trim() !== "")
      .map((line) => JSON.parse(line) as ClaimEvent);
  },
  issuesWith: async (label: string): Promise<string[]> => {
    const listed = await must("gh", [
      "issue",
      "list",
      "--state",
      "open",
      "--label",
      label,
      "--limit",
      "1000",
      "--json",
      "number",
      "--jq",
      ".[].number",
    ]);
    return listed.split("\n").filter((line) => line.trim() !== "");
  },
};

// ---------------------------------------------------------------------------
// Review verdicts
// ---------------------------------------------------------------------------

const planSchema = z.object({
  issues: z.array(
    z.object({
      id: z.string(),
      title: z.string(),
      branch: z.string(),
      // The branch of the open pull request whose work the issue needs, or ""
      // when it needs none and is built from the base branch.
      on: z.string().default(""),
    }),
  ),
  // Every issue for agents left out of `issues`, with why.
  left: z
    .array(z.object({ id: z.string(), title: z.string(), reason: z.string() }))
    .default([]),
}) satisfies z.ZodType<{ issues: Issue[]; left: LeftOut[] }>;

// ---------------------------------------------------------------------------
// Build one ticket: implement, then review in rounds
// ---------------------------------------------------------------------------

type Ticket = Awaited<ReturnType<typeof sandcastle.createSandbox>>;

// The sandboxes of the tickets being built now.
const sandboxes = closingTogether();

// Runs an agent in the ticket's sandbox. Its prompt is filled in by commands
// that ask GitHub; when GitHub fails there, the agent is started again.
const runIn = (ticket: Ticket, options: Parameters<Ticket["run"]>[0]) =>
  restarting(options.name ?? "agent", () => ticket.run(options));

// Have an agent merge `ref` into the ticket's branch, in the ticket's sandbox.
// Returns "" when the branch holds `ref` and is committed, or else what the
// agent needs a person to decide.
const update = async (
  ticket: Ticket,
  issue: Issue,
  ref: string,
): Promise<string> => {
  const updated = await runIn(ticket, {
    name: "updater",
    maxIterations: 1,
    agent: agent(),
    promptFile: "./.sandcastle/update-prompt.md",
    promptArgs: { TASK_ID: issue.id, BRANCH: issue.branch, MERGE_REF: ref },
  });
  if (updated.completionSignal !== undefined) return "";
  const blocked = [
    ...updated.stdout.matchAll(/<blocked>([\s\S]*?)<\/blocked>/g),
  ].at(-1)?.[1];
  return (
    blocked?.trim() ||
    `An agent could not merge ${ref} into ${issue.branch} and did not say why. Merge it by hand and resolve the conflicts.`
  );
};

// `parent` is the branch the ticket is forked from: the base branch, or the
// branch of the open pull request whose work the issue needs.
const build = async (issue: Issue, parent: string): Promise<Built> => {
  // Tickets are built side by side, and their sandboxes are closed together
  // when the last is done (closing.mts).
  sandboxes.opening();
  let ticket: Ticket;
  try {
    ticket = await sandcastle.createSandbox({
      branch: issue.branch,
      baseBranch: parent,
      sandbox: sandbox(),
      hooks: installHooks,
      copyToWorktree,
    });
  } catch (error) {
    await sandboxes.done(async () => {});
    throw error;
  }
  const promptArgs = {
    TASK_ID: issue.id,
    ISSUE_TITLE: issue.title,
    BRANCH: issue.branch,
    BASE_BRANCH: parent,
  };

  try {
    // A branch left by an earlier, failed build was forked from an older
    // parent. Bring in what the parent has got since.
    if (!(await contains(issue.branch, parent))) {
      const blocked = await update(ticket, issue, parent);
      if (blocked !== "") throw new Error(blocked);
    }

    // A second try's branch holds the first try already; it has to get
    // commits of its own.
    const from = issue.secondTry ? await must("git", ["rev-parse", issue.branch]) : parent;

    await runIn(ticket, {
      name: "implementer",
      maxIterations: 100,
      agent: agent(),
      promptFile: "./.sandcastle/implement-prompt.md",
      promptArgs,
    });

    // Nothing to review and nothing to ask a person about. The build fails
    // and the issue stays with the agents.
    if (!(await isAheadOf(from, issue.branch))) {
      throw new Error("the implementer made no commits");
    }

    let review: Review | undefined;
    for (let round = 1; round <= MAX_REVIEW_ROUNDS; round++) {
      const reviewed = await runIn(ticket, {
        name: `reviewer-${round}`,
        maxIterations: 1,
        agent: agent(),
        promptFile: "./.sandcastle/review-prompt.md",
        promptArgs: {
          ...promptArgs,
          ROUND: String(round),
          MAX_ROUNDS: String(MAX_REVIEW_ROUNDS),
        },
      });
      const read = parseReview(reviewed.stdout);
      if (read === undefined) {
        // Not a question for a person: the reviewer looks again.
        console.log(
          `  ${issue.id}: review round ${round} gave no usable verdict; reviewing again`,
        );
        continue;
      }
      review = read;
      console.log(
        `  ${issue.id}: review round ${round} → ${review.verdict} (${review.findings.length} finding(s))`,
      );

      if (review.verdict === "approve") {
        return {
          issue,
          decision: "approve",
          ask: "",
          summary: review.summary,
          findings: [],
          tried: review.tried,
          notTried: review.notTried,
          rounds: round,
        };
      }
      if (review.verdict === "human") {
        return {
          issue,
          decision: "human",
          ask: ownersAsk(review),
          summary: review.summary,
          findings: review.findings,
          tried: review.tried,
          notTried: review.notTried,
          rounds: round,
        };
      }
      if (round === MAX_REVIEW_ROUNDS) break;

      await runIn(ticket, {
        name: `fixer-${round}`,
        maxIterations: 20,
        agent: agent(),
        promptFile: "./.sandcastle/fix-prompt.md",
        promptArgs: {
          ...promptArgs,
          FINDINGS: review.findings.map((f) => `- ${f}`).join("\n"),
        },
      });
    }

    if (review === undefined) {
      throw new Error(
        `the reviewer gave no usable verdict in ${MAX_REVIEW_ROUNDS} rounds`,
      );
    }
    return {
      issue,
      decision: "human",
      ask: `The reviewer still had findings after ${MAX_REVIEW_ROUNDS} rounds, and the fixer did not clear them. They are listed below. Decide for each one whether it has to be fixed before this merges or can be accepted as it is.`,
      summary: review.summary,
      findings: review.findings,
      tried: review.tried,
      notTried: review.notTried,
      rounds: MAX_REVIEW_ROUNDS,
    };
  } finally {
    await sandboxes.done(() => ticket.close());
  }
};

// ---------------------------------------------------------------------------
// Handing a pull request to a person
// ---------------------------------------------------------------------------

// `ask` is what the person has to decide or do. It goes at the top of the pull
// request's description, after only what could not be tried, so it
// is among the first things they read when they open it.
const handToHuman = async (issue: Issue, pr: string, ask: string) => {
  console.log(`  ${issue.id}: needs your input → ${pr} (${ask})`);
  const body = await must("gh", ["pr", "view", pr, "--json", "body", "--jq", ".body"]);
  await host("gh", [
    "pr",
    "edit",
    pr,
    "--add-label",
    HUMAN_LABEL,
    "--body",
    withAsk(body, ask),
  ]);
  await host("gh", [
    "pr",
    "comment",
    pr,
    "--body",
    `Sandcastle will not merge this before it has your input:\n\n${ask}\n\nWhen that is settled, remove the \`${HUMAN_LABEL}\` label and a running Sandcastle merges it within a few minutes. If it needs more work an agent can do, say in a comment on the issue what the second try is to do and label this \`${RETRY_LABEL}\`. Until then, other issues are built on top of this pull request and merged after it.`,
  ]);
  // Move the issue out of the agents' queue so it is not planned again.
  await host("gh", [
    "issue",
    "edit",
    issue.id,
    "--add-label",
    HUMAN_LABEL,
    "--remove-label",
    AGENT_LABEL,
  ]);
};

// ---------------------------------------------------------------------------
// Merging, and bringing a branch up to date
// ---------------------------------------------------------------------------

const merge = (pr: string) => mergePullRequest(pr);

// Whether the pull request conflicts with the branch it goes into. GitHub
// works this out anew after every push to either branch, and until it has, it
// refuses a merge with the same "not mergeable" it gives for a conflict. So
// the refusal alone says nothing: GitHub is asked, and asked again while it
// answers UNKNOWN. Still unknown at the end counts as no conflict, which has
// the merge tried again.
const conflicts = async (pr: string): Promise<boolean> => {
  for (let attempt = 1; ; attempt++) {
    const state = await host("gh", [
      "pr",
      "view",
      pr,
      "--json",
      "mergeable",
      "--jq",
      ".mergeable",
    ]);
    if (state.ok && state.stdout !== "UNKNOWN") {
      return state.stdout === "CONFLICTING";
    }
    if (attempt === MERGE_ATTEMPTS) return false;
    await sleep(MERGE_RETRY_MS);
  }
};

// Merge, trying again while GitHub refuses for a reason that passes by
// itself. A conflict does not pass by itself, so it is returned at once.
const mergeWhenReady = async (pr: string): Promise<Outcome> => {
  let merged = await merge(pr);
  for (let attempt = 1; attempt < MERGE_ATTEMPTS; attempt++) {
    if (merged.ok || (await conflicts(pr))) break;
    await sleep(MERGE_RETRY_MS);
    merged = await merge(pr);
  }
  return merged;
};

// Have an agent merge `ref` into a branch that has no sandbox open.
const bringUpToDate = async (issue: Issue, ref: string): Promise<string> => {
  const ticket = await sandcastle.createSandbox({
    branch: issue.branch,
    sandbox: sandbox(),
    hooks: installHooks,
    copyToWorktree,
  });
  try {
    return await update(ticket, issue, ref);
  } finally {
    await ticket.close();
  }
};

// Have the fixer make a failing check pass on a branch that has no sandbox
// open. Returns "" when it committed a fix, or else what a person has to
// decide or do.
const fixCheck = async (issue: Issue, output: string): Promise<string> => {
  const before = await must("git", ["rev-parse", issue.branch]);
  const ticket = await sandcastle.createSandbox({
    branch: issue.branch,
    sandbox: sandbox(),
    hooks: installHooks,
    copyToWorktree,
  });
  try {
    const fixed = await runIn(ticket, {
      name: "check-fixer",
      maxIterations: 20,
      agent: agent(),
      promptFile: "./.sandcastle/check-fix-prompt.md",
      promptArgs: {
        TASK_ID: issue.id,
        ISSUE_TITLE: issue.title,
        BRANCH: issue.branch,
        OUTPUT: output,
      },
    });
    const blocked = [
      ...fixed.stdout.matchAll(/<blocked>([\s\S]*?)<\/blocked>/g),
    ].at(-1)?.[1];
    if (blocked?.trim()) return blocked.trim();
    if (!(await isAheadOf(before, issue.branch))) {
      return `The check on this pull request fails, and the fixer made no commits to make it pass. What the failing steps printed:\n\n\`\`\`\n${output}\n\`\`\``;
    }
    return "";
  } finally {
    await ticket.close();
  }
};

// What GitHub shows for the check on the pull request; undefined when it
// could not answer, which counts as not finished.
const readCheck = async (pr: string) => {
  const viewed = await host("gh", [
    "pr",
    "view",
    pr,
    "--json",
    "headRefOid,statusCheckRollup",
  ]);
  return viewed.ok ? readingOf(JSON.parse(viewed.stdout)) : undefined;
};

const github: GitHub = {
  openPullRequests,
  openPullRequestOf,
  create: (pr) => createPullRequest(pr),
  check: (pr, commit) =>
    awaitCheck({
      commit,
      read: () => readCheck(pr),
      // The failed steps of a GitHub Actions job; another kind of check has
      // only its link.
      logOf: async (run) => {
        const job = jobOf(run);
        if (job === undefined) return undefined;
        const log = await host("gh", ["run", "view", "--job", job, "--log-failed"]);
        return log.ok ? log.stdout : undefined;
      },
      pause: (ms) => sleep(ms),
      everyMs: CHECK_EVERY_MS,
      timeoutMs: CHECK_TIMEOUT_MS,
    }),
  merge: mergeWhenReady,
  retarget: async (url, into) => {
    await must("gh", ["pr", "edit", url, "--base", into]);
  },
  renew: async (url, body) => {
    await must("gh", [
      "pr",
      "edit",
      url,
      "--body",
      body,
      "--remove-label",
      RETRY_LABEL,
      "--remove-label",
      HUMAN_LABEL,
    ]);
  },
  handToHuman,
};

// ---------------------------------------------------------------------------
// Main loop
// ---------------------------------------------------------------------------

// Said when the run is stopped, before it exits: the summary, once the run
// knows its base branch.
let lastWord = async () => {};
takeRunLock(RUN_LOCK, () => lastWord());
const claim = claims({
  runner: runnerName(process.env.SANDCASTLE_RUNNER, hostname()),
  github: claimsOnGitHub,
  pause: (ms) => sleep(ms),
});
keepRunLog(RUN_LOG, new Date());
// How each ticket's sandbox is set up (sandboxes.mts).
const { sandbox, installHooks, copyToWorktree } = setUpSandboxes();

const base = await must("git", ["rev-parse", "--abbrev-ref", "HEAD"]);
// Untracked files do not count: the pull leaves them alone, and tickets are
// built from what is committed.
const uncommitted = await must("git", [
  "status",
  "--porcelain",
  "--untracked-files=no",
]);
if (uncommitted !== "") {
  throw new Error(
    `The checkout has uncommitted changes. Commit or stash them first: merged work is pulled into ${base} after each cycle.\n${uncommitted}`,
  );
}

// The commit the run's code was loaded from. A pull that changes that code
// takes effect only after a restart, which the run says (restart.mts).
const started = await must("git", ["rev-parse", "HEAD"]);
// How many of the commits changing the run's code it has said after a pull.
let changesSaid = 0;

// Installs the checkout's packages when a pull has changed the lockfile
// (install.mts): a sandbox mounts some of them from the checkout.
const installIfChanged = await installer();

// The checkout and the base branch on the remote must match: tickets are
// forked from the one and merged into the other. What a pull changed in the
// checkout's packages is installed before the next sandbox is made; an
// install that fails fails the cycle, and the next one tries again.
const syncBase = async () => {
  await must("git", ["pull", "--ff-only", "origin", base]);
  await must("git", ["push", "origin", base]);
  const installed = await installIfChanged();
  if (installed) console.log(installed);
};

// Labels this run left on issues when it was last stopped are taken off:
// nothing is being built by it yet.
{
  const left = await claim.start();
  console.log(
    `Claiming issues as ${claim.label}${left.length > 0 ? `; took it off ${left.map((id) => `#${id}`).join(", ")}, left from an earlier run` : ""}.`,
  );
}

const { parentOf, land, deliver } = landing({
  base,
  branchPrefix: BRANCH_PREFIX,
  github,
  bringUpToDate,
  maxUpdateAttempts: MAX_UPDATE_ATTEMPTS,
  fixCheck,
  maxCheckRounds: MAX_REVIEW_ROUNDS,
  claim,
});

// Phase 3 and 4: build the planned issues side by side, then deliver them.
const work = async (issues: Issue[]) => {
  // Each ticket is forked from the base branch, or from the pull request
  // whose work it needs while that one waits for a person.
  const parents: string[] = [];
  for (const issue of issues) {
    const parent = await parentOf(issue);
    if (parent !== base) await syncLocal(parent);
    // A second try goes on from the branch as its pull request shows it.
    if (issue.secondTry) await syncLocal(issue.branch);
    parents.push(parent);
    console.log(
      `  ${issue.id}: ${issue.title} → ${issue.branch} ${issue.secondTry ? "again, on" : "from"} ${parent}`,
    );
  }

  // Build the tickets side by side. One failing does not stop the others.
  const settled = await Promise.allSettled(
    issues.map((issue, i) => build(issue, parents[i]!)),
  );

  // Deliver one at a time, so each merge sees the ones before it. The claim
  // on an issue is held until it is merged or waits for a person.
  for (const [i, outcome] of settled.entries()) {
    const issue = issues[i]!;
    try {
      if (outcome.status === "rejected") {
        console.error(`  ✗ ${issue.id} (${issue.branch}) failed: ${outcome.reason}`);
        continue;
      }
      await deliver(outcome.value);
    } catch (error) {
      console.error(`  ✗ ${issue.id} could not be delivered: ${String(error)}`);
    } finally {
      await claim.release(issue.id);
    }
  }
};

// What the run sees on GitHub: plain requests, no agent.
const lookOnGitHub = async (): Promise<string> => {
  const issues = JSON.parse(
    await must("gh", [
      "issue",
      "list",
      "--state",
      "open",
      "--limit",
      "1000",
      "--json",
      "number,updatedAt,labels",
    ]),
  ) as OnGitHub["issues"];
  const pullRequests = JSON.parse(
    await must("gh", [
      "pr",
      "list",
      "--state",
      "open",
      "--limit",
      "200",
      "--json",
      "number,labels",
    ]),
  ) as OnGitHub["pullRequests"];
  return lookAt(
    { issues, pullRequests },
    { agent: AGENT_LABEL, human: HUMAN_LABEL, retry: RETRY_LABEL },
  );
};

// The issues for agents the last plan did not start, with why.
let left: LeftOut[] = [];

// Why each of Sandcastle's open pull requests is still open, and which issues
// for agents were not started.
const report = async () => {
  const lines = summary({ base, pullRequests: await openPullRequests(), left });
  const restart = restartNote(await codeChangedSince(started));
  if (restart) lines.push(restart);
  console.log(`\n${lines.join("\n")}\n`);
};
lastWord = async () => {
  try {
    await claim.releaseAll();
  } finally {
    await report();
  }
};

// Runs until it is stopped (Ctrl+C), which prints the summary and releases
// the run lock.
await keepGoing({
  // Phase 1: land what a person has released since the last cycle, and bring
  // it into the checkout.
  land: async () => {
    await syncBase();
    await land();
    await syncBase();
    const changes = await codeChangedSince(started);
    if (changes.length > changesSaid) {
      changesSaid = changes.length;
      console.log(restartNote(changes));
    }
  },
  look: lookOnGitHub,
  usage: () => checkUsage(MIN_USAGE_REMAINING),
  // Phase 2: plan. The planner's prompt is filled in from GitHub; when GitHub
  // fails there, the planner is started again rather than ending the run.
  plan: async () => {
    const plan = await restarting("planner", () =>
      sandcastle.run({
        sandbox: sandbox(),
        name: "planner",
        // Structured output requires a single iteration.
        maxIterations: 1,
        agent: agent(),
        promptFile: "./.sandcastle/plan-prompt.md",
        output: sandcastle.Output.object({ tag: "plan", schema: planSchema }),
      }),
    );
    const { left: blocked } = plan.output;
    // A pull request the owner sent back for a second try has its issue
    // planned again here, whatever the planner made of it.
    const issues = withSecondTries(plan.output.issues, await openPullRequests(), {
      base,
      branchPrefix: BRANCH_PREFIX,
    });
    const again = new Set(issues.filter((issue) => issue.secondTry).map((issue) => issue.id));
    // Each issue is claimed before it is built; one another run holds is
    // left to it.
    const claimed: Issue[] = [];
    const elsewhere: LeftOut[] = [];
    let at = 0;
    try {
      for (; at < issues.length && claimed.length < MAX_PARALLEL_TICKETS; at++) {
        const issue = issues[at]!;
        const taken = await claim.take(issue.id);
        if (taken.ok) claimed.push(issue);
        else elsewhere.push({ id: issue.id, title: issue.title, reason: `being built by the run on ${taken.by}.` });
      }
    } catch (error) {
      // Nothing is built this cycle, so nothing claimed is kept.
      for (const issue of claimed) await claim.release(issue.id);
      throw error;
    }
    const later = issues.slice(at);
    left = [
      ...blocked.filter((issue) => !again.has(issue.id)),
      ...elsewhere,
      ...later.map((issue) => ({
        id: issue.id,
        title: issue.title,
        reason: `unblocked; waits for one of the ${MAX_PARALLEL_TICKETS} tickets of this cycle to finish.`,
      })),
    ];
    for (const issue of elsewhere) console.log(`  ${issue.id}: ${issue.reason}`);
    return [...claimed, ...later];
  },
  work,
  pauseRequested: () => pauseRequested(PAUSE_STATE),
  activity: (activity) => {
    try {
      sayActivity(PAUSE_STATE, activity);
    } catch (error) {
      // The pause then stays pending, which the collection program reports.
      console.error(`  Could not say the run is ${activity}: ${String(error)}`);
    }
  },
  holdEveryMs: HOLD_EVERY_MS,
  pause: (ms) => sleep(ms),
  say: (line) => console.log(line),
  report,
  maxParallel: MAX_PARALLEL_TICKETS,
  lookEveryMs: LOOK_EVERY_MS,
  usageEveryMs: USAGE_EVERY_MS,
});
