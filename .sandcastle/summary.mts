// What a run says when it stops: one line per open pull request from
// Sandcastle's branches, saying whether it waits for a person or is
// approved, which pull request it is stacked on, what releases it and what
// could not be tried; then
// the issues for agents the planner left out, with the reason it gave.

import { notTriedOf } from "./description.mts";
import type { PullRequest } from "./landing.mts";

// An issue for agents the planner did not plan, and why.
export type LeftOut = { id: string; title: string; reason: string };

// The first line of what a waiting pull request asks: the first non-empty
// line under "Needs your input" at the top of its description (main.mts's
// handToHuman writes it there).
export const askOf = (body: string): string | undefined => {
  const heading = body.match(/^## Needs your input\s*$/m);
  if (heading?.index === undefined) return undefined;
  const after = body.slice(heading.index + heading[0].length).split("\n");
  for (const line of after) {
    if (line.startsWith("Closes #") || line.startsWith("## ")) return undefined;
    if (line.trim() !== "") return line.trim();
  }
  return undefined;
};

const describe = (pr: PullRequest, base: string, open: PullRequest[]): string => {
  if (pr.sentBack) {
    return "sent back for a second try. A cycle builds it again and delivers it into this pull request.";
  }
  const below = open.find((other) => other.branch === pr.into);
  // The waiting pull requests further down the stack: each must be released
  // before this one can be merged.
  const waitingBelow: number[] = [];
  const seen = new Set<number>([pr.number]);
  for (let at = below; at !== undefined && !seen.has(at.number); ) {
    seen.add(at.number);
    if (at.waiting) waitingBelow.unshift(at.number);
    const into = at.into;
    at = open.find((other) => other.branch === into);
  }

  const state = pr.waiting
    ? `waits for you: ${(askOf(pr.body) ?? "(no ask in its description)").replace(/[.:]$/, "")}.`
    : "approved";
  const stacked =
    pr.into === base
      ? ""
      : below === undefined
        ? `goes into ${pr.into}, which has no open pull request`
        : `stacked on #${below.number}`;
  const head = pr.waiting
    ? `${state}${stacked === "" ? "" : ` ${stacked[0]!.toUpperCase()}${stacked.slice(1)}.`}`
    : `${state}${stacked === "" ? "" : `, ${stacked}`}.`;

  const others = waitingBelow.map((n) => `#${n}`).join(", ");
  const released =
    pr.into !== base && below === undefined
      ? `Released when you move it onto ${base} or close it.`
      : !pr.waiting && waitingBelow.length === 0
        ? "Released: the next cycle merges it."
        : `Released when ${
            pr.waiting
              ? `you remove ready-for-human from it${others === "" ? "" : ` and release ${others}`}`
              : `you release ${others}`
          }.`;
  const notTried = notTriedOf(pr.body);
  return `${head} ${released}${notTried.length === 0 ? "" : ` Not tried: ${notTried.join(", ")}.`}`;
};

export const summary = ({
  base,
  pullRequests,
  left,
}: {
  // The branch the run lands work on.
  base: string;
  // Open pull requests from Sandcastle's branches.
  pullRequests: PullRequest[];
  // The issues for agents the last plan left out.
  left: LeftOut[];
}): string[] => {
  const lines = ["Summary"];
  if (pullRequests.length === 0) lines.push("Open pull requests: none.");
  else {
    lines.push("Open pull requests:");
    for (const pr of [...pullRequests].sort((a, b) => a.number - b.number)) {
      lines.push(`  #${pr.number} ${pr.title}: ${describe(pr, base, pullRequests)}`);
    }
  }
  if (left.length === 0) lines.push("Issues for agents not started: none.");
  else {
    lines.push("Issues for agents not started:");
    for (const issue of left) lines.push(`  #${issue.id} ${issue.title}: ${issue.reason}`);
  }
  return lines;
};
