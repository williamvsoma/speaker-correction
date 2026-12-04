// What Sandcastle decides about pull requests: which branch a ticket is built
// on and delivered onto, which open pull requests a run merges, and how the
// ones stacked on a merged pull request are moved onto the base branch.
//
// There is a stack only while a pull request waits for a person and an issue
// needs the work in it. That issue's pull request goes into the waiting one's
// branch instead of the base branch, and cannot be merged before it. A ticket
// that needs nothing from a waiting pull request is never stacked: stacked, it
// would hold work a person has yet to accept, and could not be merged either.
// Nothing about the stack is stored here: it is read from GitHub every time,
// from the branch each open pull request goes into.
//
// Git runs on the host, in the current directory (stack.mts). GitHub and the
// agent that brings a branch up to date are passed in, so the tests can stand
// in for them; main.mts passes the real ones.

import { notTriedSection, untriedAsk, type NotTried } from "./description.mts";
import { adopt, conflicts, contains, host, must, syncLocal, type Outcome } from "./stack.mts";
import type { Claim } from "./claims.mts";

export type Issue = {
  id: string;
  title: string;
  branch: string;
  // The branch of the open pull request whose work the issue needs, or ""
  // when it needs none and is built from the base branch.
  on: string;
  // Its open pull request was sent back for a second try: the branch is built
  // on as it is, and delivered into the same pull request.
  secondTry?: boolean;
};

export type PullRequest = {
  number: number;
  url: string;
  title: string;
  body: string;
  branch: string;
  // The branch it merges into.
  into: string;
  // Labelled ready-for-human: it waits for a person, and is not merged.
  waiting: boolean;
  // Labelled retry: the owner sent it back for a second try. Its issue is
  // planned again, and it is not merged before the second try is delivered.
  sentBack?: boolean;
};

// What building one ticket came to.
export type Built = {
  issue: Issue;
  // "approve" merges, unless something was not tried: then it is held for
  // the owner as "human" is. "human" is handed over with `ask`: the specific
  // thing the person has to decide or do.
  decision: "approve" | "human";
  ask: string;
  summary: string;
  findings: string[];
  // What was run and what was seen, for a change to what the program does;
  // empty when nothing was tried.
  tried: string;
  // What could not be tried, each with why; the description
  // opens with it. Empty when everything was tried. An approved pull request
  // with anything here is held, not merged.
  notTried: NotTried[];
  rounds: number;
};

// What the check on one commit of a pull request came to, once it was waited
// for: passed; failed, with what the failing steps printed; or unfinished,
// with why it was given up on (none was reported, or it ran too long).
export type Check =
  | { result: "passed" }
  | { result: "failed"; output: string }
  | { result: "unfinished"; reason: string };

export type GitHub = {
  // Waits for the check on the pull request's commit `commit` to finish.
  check(url: string, commit: string): Promise<Check>;
  // Open pull requests from Sandcastle's branches, lowest number first.
  openPullRequests(): Promise<PullRequest[]>;
  // The url of the branch's open pull request, or undefined.
  openPullRequestOf(branch: string): Promise<string | undefined>;
  // Opens a pull request and returns its url.
  create(pr: { into: string; branch: string; title: string; body: string }): Promise<string>;
  // A squash merge, tried again while GitHub refuses for a reason that
  // passes by itself.
  merge(url: string): Promise<Outcome>;
  retarget(url: string, into: string): Promise<void>;
  // Gives a pull request built again (a second try) the description written
  // from the new review, and takes retry and ready-for-human off it: what it
  // waits for now is decided by this try alone.
  renew(url: string, body: string): Promise<void>;
  // Labels the pull request ready-for-human with `ask`, the specific thing a
  // person has to decide or do, and takes the issue out of the agents' queue.
  handToHuman(issue: Issue, url: string, ask: string): Promise<void>;
};

// Has an agent merge `ref` into the issue's branch. Returns "" when the branch
// holds `ref` and is committed, or else what a person has to decide.
export type BringUpToDate = (issue: Issue, ref: string) => Promise<string>;

// Has the fixer make a failing check pass on the issue's branch, given what
// the check printed. Returns "" when the fix is committed, or else what a
// person has to decide or do.
export type FixCheck = (issue: Issue, output: string) => Promise<string>;

export type Landing = {
  parentOf(issue: Issue): Promise<string>;
  land(): Promise<void>;
  deliver(built: Built): Promise<void>;
};

export const landing = ({
  base,
  branchPrefix,
  github,
  bringUpToDate,
  maxUpdateAttempts,
  fixCheck,
  maxCheckRounds,
  claim = { take: async () => ({ ok: true }), release: async () => {} },
}: {
  base: string;
  branchPrefix: string;
  github: GitHub;
  bringUpToDate: BringUpToDate;
  // How many times an agent brings an approved branch up to date with the
  // base branch when it does not merge. Each attempt is followed by a new
  // merge.
  maxUpdateAttempts: number;
  fixCheck: FixCheck;
  // How many times the check may fail on one pull request before a person
  // is asked. Each failure before the last goes to the fixer.
  maxCheckRounds: number;
  // Claims a pull request's issue before it is landed (claims.mts), so that
  // another run does not land it at the same time. A pull request whose issue
  // another run holds is left to that run.
  claim?: { take(issue: string): Promise<Claim>; release(issue: string): Promise<void> };
}): Landing => {
  const upstream = `origin/${base}`;

  const issueOf = (pr: PullRequest): Issue => ({
    id: pr.branch.slice(branchPrefix.length),
    title: pr.title,
    branch: pr.branch,
    on: pr.into,
  });

  // The branch a ticket is built from and delivered onto: the one the planner
  // named, while that branch still has an open pull request, or else the base
  // branch. A pull request merged since the plan was made has put its work on
  // the base branch.
  const parentOf = async (issue: Issue): Promise<string> =>
    (await github.openPullRequests()).some((pr) => pr.branch === issue.on)
      ? issue.on
      : base;

  // Merge a pull request that goes into the base branch, then put the ones
  // stacked on it on the base branch in its place.
  const landOne = async (pr: PullRequest, stackedOnIt: PullRequest[]): Promise<void> => {
    const issue = issueOf(pr);
    await syncLocal(pr.branch);

    // Waits for the check on the branch as it is on GitHub. Returns true once
    // it has passed; a failing one goes to the fixer, whose fix is pushed and
    // checked again. False when the pull request was handed to a person.
    let failures = 0;
    const checkPasses = async (): Promise<boolean> => {
      for (;;) {
        const commit = await must("git", ["rev-parse", pr.branch]);
        console.log(`  ${issue.id}: waiting for the check on ${commit.slice(0, 7)}`);
        const check = await github.check(pr.url, commit);
        if (check.result === "passed") return true;
        if (check.result === "unfinished") {
          await github.handToHuman(
            issue,
            pr.url,
            `This is approved, but its check did not finish: ${check.reason} Look at the check on the pull request: run it again, or merge by hand once you are sure of it.`,
          );
          return false;
        }
        failures++;
        if (failures === maxCheckRounds) {
          await github.handToHuman(
            issue,
            pr.url,
            `The check still fails after ${maxCheckRounds} rounds, and the fixer did not make it pass. Decide whether to fix it by hand or change what the check asks. What the failing steps printed last:\n\n\`\`\`\n${check.output}\n\`\`\``,
          );
          return false;
        }
        console.log(
          `  ${issue.id}: the check failed; the fixer looks at it, round ${failures}/${maxCheckRounds - 1}`,
        );
        const blocked = await fixCheck(issue, check.output);
        if (blocked !== "") {
          await github.handToHuman(issue, pr.url, blocked);
          return false;
        }
        await must("git", ["push", "origin", pr.branch]);
      }
    };

    let merged: Outcome | undefined;
    for (let updates = 0; ; ) {
      // Fetched here, with the host's login; the sandbox has none.
      await must("git", ["fetch", "origin", base]);
      let behind = !(await contains(pr.branch, upstream));
      if (behind && (await adopt(pr.branch, base))) {
        await must("git", ["push", "origin", pr.branch]);
        behind = !(await contains(pr.branch, upstream));
      }
      // GitHub merges a branch that is behind when nothing conflicts, so an
      // agent brings it up to date only once a merge has failed, or when it
      // conflicts with the base branch: GitHub runs no check on a pull request
      // that conflicts, so there would be none to wait for. With pull
      // requests stacked on it the branch has to hold the base branch first:
      // they can take in the squash commit only when it holds what they hold.
      if (
        behind &&
        (merged !== undefined ||
          stackedOnIt.length > 0 ||
          (await conflicts(pr.branch, upstream)))
      ) {
        if (updates === maxUpdateAttempts) break;
        updates++;
        // Most likely another ticket merged first and the two touch the same
        // files. By the time this one is up to date yet another may have
        // landed, hence the loop.
        console.log(
          `  ${issue.id}: bringing ${pr.branch} up to date with ${base}, attempt ${updates}/${maxUpdateAttempts}`,
        );
        const blocked = await bringUpToDate(issue, upstream);
        if (blocked !== "") {
          await github.handToHuman(issue, pr.url, blocked);
          return;
        }
        await must("git", ["push", "origin", pr.branch]);
      } else if (merged !== undefined) {
        // Up to date and still refused: trying again changes nothing.
        break;
      }
      // Only what passed the check is merged. A fix moves the branch, so it
      // may then be behind the base branch again; GitHub says so on merge.
      if (!(await checkPasses())) return;
      merged = await github.merge(pr.url);
      if (merged.ok) break;
      console.log(`  ${issue.id}: did not merge (${merged.stderr.split("\n")[0]})`);
    }
    if (!merged?.ok) {
      await github.handToHuman(
        issue,
        pr.url,
        `This is approved, but GitHub refuses the merge into ${base}: ${merged?.stderr.split("\n")[0] ?? "the branch could not be brought up to date."} Merge it by hand, or remove what blocks the merge.`,
      );
      return;
    }
    console.log(`  ${issue.id}: merged ${pr.url}`);

    // What was stacked on it now belongs on the base branch. Each takes in the
    // squash commit as it stands, so that it merges cleanly when its turn
    // comes.
    const landed = await must("git", ["rev-parse", pr.branch]);
    await must("git", ["fetch", "origin", base]);
    for (const above of stackedOnIt) {
      await syncLocal(above.branch);
      let blocked = "";
      if (!(await contains(above.branch, landed))) {
        // The landed branch got commits after this one was built on it, a
        // person's fixes say. Those come in first, by an ordinary merge.
        blocked = await bringUpToDate(issueOf(above), landed);
      }
      if (blocked === "") await adopt(above.branch, base);
      await must("git", ["push", "origin", above.branch]);
      await github.retarget(above.url, base);
      if (blocked !== "") await github.handToHuman(issueOf(above), above.url, blocked);
    }

    // Only now: deleting a branch pull requests still target would close them.
    await host("git", ["push", "origin", "--delete", pr.branch]);
    await host("git", ["branch", "-D", pr.branch]);
  };

  // Merge every pull request that goes into the base branch and is not
  // waiting for a person, lowest first; merging one brings the ones stacked on
  // it down to the base branch. Whatever is stacked on one that waits stays
  // where it is. One that could not be landed is not tried again in this run.
  const notLanded = new Set<number>();
  const land = async (): Promise<void> => {
    // Held by another run in this land: that run lands them.
    const elsewhere = new Set<number>();
    for (;;) {
      const open = await github.openPullRequests();
      const next = open.find(
        (pr) =>
          pr.into === base &&
          !pr.waiting &&
          !pr.sentBack &&
          !notLanded.has(pr.number) &&
          !elsewhere.has(pr.number),
      );
      if (next === undefined) return;
      const id = issueOf(next).id;
      const claimed = await claim.take(id);
      if (!claimed.ok) {
        elsewhere.add(next.number);
        continue;
      }
      try {
        await landOne(
          next,
          open.filter((pr) => pr.into === next.branch),
        );
      } catch (error) {
        notLanded.add(next.number);
        console.error(`  ✗ ${next.url} could not be landed: ${String(error)}`);
      } finally {
        await claim.release(id);
      }
    }
  };

  // The pull request goes into the branch the ticket was built on. Into the
  // base branch, it is merged at once if it is approved and nothing was left
  // untried.
  const deliver = async (built: Built): Promise<void> => {
    const { issue } = built;
    const top = await parentOf(issue);
    // Approved with something not tried, it is held: what stopped it being
    // tried is a problem of its own, which merging would hide.
    let ask =
      built.decision === "approve" && built.notTried.length > 0
        ? untriedAsk(built.notTried)
        : built.ask;
    if (top !== base) {
      await syncLocal(top);
      if (!(await contains(issue.branch, top))) {
        // The pull request it is stacked on got commits while this was built,
        // a person's fixes say. It goes on top of it, so it has to hold them.
        console.log(`  ${issue.id}: taking in ${top}, which it is stacked on`);
        const blocked = await bringUpToDate(issue, top);
        ask = [ask, blocked].filter(Boolean).join("\n\n");
      }
    }
    await must("git", ["push", "--force-with-lease", "-u", "origin", issue.branch]);

    // A branch has one pull request: a second try goes into the one it was
    // sent back from, which is described anew.
    const body = pullRequestBody(built);
    const existing = await github.openPullRequestOf(issue.branch);
    if (existing !== undefined) await github.renew(existing, body);
    const pr =
      existing ??
      (await github.create({ into: top, branch: issue.branch, title: issue.title, body }));
    console.log(
      `  ${issue.id}: pull request ${pr}${existing === undefined ? "" : " (built again)"}${top === base ? "" : `, stacked on ${top}`}`,
    );

    if (ask !== "") await github.handToHuman(issue, pr, ask);
    // Merges it when it is approved and nothing below it waits for a person.
    await land();
  };

  return { parentOf, land, deliver };
};

const pullRequestBody = (built: Built): string => {
  const lines = [
    `${notTriedSection(built.notTried)}Closes #${built.issue.id}`,
    "",
    built.summary,
    "",
    `Built and reviewed by Sandcastle: ${built.rounds} review round(s), verdict **${built.decision === "approve" ? "approved" : "needs your input"}**.`,
  ];
  if (built.tried.trim() !== "") {
    lines.push("", "## Tried", "", built.tried);
  }
  if (built.findings.length > 0) {
    lines.push("", "Open findings from the last review:", "");
    lines.push(...built.findings.map((f) => `- ${f}`));
  }
  return lines.join("\n");
};
