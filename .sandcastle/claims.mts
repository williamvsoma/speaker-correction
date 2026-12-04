// Lets several Sandcastle runs, on different machines, work the same
// repository without building or landing the same issue twice. The run lock
// (lock.mts) keeps out a second run in the same checkout; this is for runs in
// checkouts of their own, such as one on the desktop at home and one on a
// laptop, each on its own Claude subscription.
//
// A run claims an issue on GitHub by putting its own label on it,
// `building:<runner>`, before it builds it or lands its pull request, and
// takes the label off when that is done. An issue that carries another run's
// label is left alone. Two runs that claim the same issue at the same moment
// both put their label on; then the label GitHub recorded first wins, and the
// other run takes its own off again. Both read the same order of events from
// GitHub, so they agree on who won.
//
// A run that is stopped while it holds a claim leaves its label behind. It
// takes its own labels off when it starts again; a run that is not started
// again leaves them until a person removes them.
//
// GitHub is passed in, so the tests can stand in for it; main.mts passes the
// real one.

export const CLAIM_PREFIX = "building:";

// What the claims need from GitHub.
export type ClaimsGitHub = {
  // Makes sure the label exists on the repository.
  createLabel(label: string): Promise<void>;
  addLabel(issue: string, label: string): Promise<void>;
  removeLabel(issue: string, label: string): Promise<void>;
  // The issue's labelled and unlabelled events for claim labels, oldest first.
  claimEvents(issue: string): Promise<ClaimEvent[]>;
  // The open issues that carry the label.
  issuesWith(label: string): Promise<string[]>;
};

export type ClaimEvent = { event: "labeled" | "unlabeled"; label: string };

// The claim labels on an issue now, the one put on first leading. A label put
// on, taken off and put on again counts from the last time it was put on.
export const claimOrder = (events: ClaimEvent[]): string[] => {
  const order: string[] = [];
  for (const { event, label } of events) {
    if (!label.startsWith(CLAIM_PREFIX)) continue;
    const at = order.indexOf(label);
    if (at !== -1) order.splice(at, 1);
    if (event === "labeled") order.push(label);
  }
  return order;
};

// A runner's name as a label can carry it: what the owner set in
// SANDCASTLE_RUNNER, or the machine's host name, in lower case and without
// its domain.
export const runnerName = (set: string | undefined, hostname: string): string => {
  const name = (set?.trim() || hostname.split(".")[0] || "sandcastle")
    .toLowerCase()
    .replace(/[^a-z0-9_-]+/g, "-")
    .replace(/^-+|-+$/g, "");
  return name || "sandcastle";
};

export type Claim = { ok: true } | { ok: false; by: string };

export const claims = ({
  runner,
  github,
  pause,
  // How many times GitHub is read again when it does not show the label just
  // put on yet.
  reads = 5,
  readEveryMs = 2000,
}: {
  runner: string;
  github: ClaimsGitHub;
  pause: (ms: number) => Promise<void>;
  reads?: number;
  readEveryMs?: number;
}) => {
  const label = `${CLAIM_PREFIX}${runner}`;
  const held = new Set<string>();

  // Takes the run's labels off the issues it holds from before it started:
  // nothing is being built by it yet.
  const start = async (): Promise<string[]> => {
    await github.createLabel(label);
    const left = await github.issuesWith(label);
    for (const issue of left) await github.removeLabel(issue, label);
    return left;
  };

  const take = async (issue: string): Promise<Claim> => {
    if (held.has(issue)) return { ok: true };
    // An issue another run holds is left alone without putting a label on it,
    // so the other run sees no change.
    const before = claimOrder(await github.claimEvents(issue));
    const other = before.find((l) => l !== label);
    if (other !== undefined) return { ok: false, by: other.slice(CLAIM_PREFIX.length) };

    await github.addLabel(issue, label);
    let order: string[] = [];
    for (let read = 1; read <= reads; read++) {
      order = claimOrder(await github.claimEvents(issue));
      if (order.includes(label)) break;
      if (read < reads) await pause(readEveryMs);
    }
    if (order[0] === label || order.length === 0) {
      held.add(issue);
      return { ok: true };
    }
    await github.removeLabel(issue, label);
    const first = order.find((l) => l !== label) ?? order[0]!;
    return { ok: false, by: first.slice(CLAIM_PREFIX.length) };
  };

  const release = async (issue: string): Promise<void> => {
    if (!held.delete(issue)) return;
    await github.removeLabel(issue, label);
  };

  // Takes the run's label off every issue it holds, when it is stopped.
  const releaseAll = async (): Promise<void> => {
    for (const issue of [...held]) await release(issue);
  };

  return { label, start, take, release, releaseAll };
};

export type Claims = ReturnType<typeof claims>;
