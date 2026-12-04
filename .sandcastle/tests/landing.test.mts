// Which branch a ticket is built on and delivered onto, which open pull
// requests a run merges, and how the ones stacked on a merged pull request
// are moved onto the base branch. Git runs against throwaway repositories;
// GitHub and the agent are stand-ins.

import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { untriedAsk } from "../description.mts";
import { landing, type Landing } from "../landing.mts";
import {
  approved,
  commitOn,
  fixingAgent,
  git,
  issue,
  mergingAgent,
  onOrigin,
  repository,
  type Resolve,
  StandInGitHub,
  succeeds,
  syncMain,
  type Repository,
} from "./repository.mts";

let repo: Repository;
let github: StandInGitHub;
let agent: ReturnType<typeof mergingAgent>;
let fixer: ReturnType<typeof fixingAgent>;
let run: Landing;

const start = (): Landing =>
  landing({
    base: "main",
    branchPrefix: "sandcastle/issue-",
    github,
    bringUpToDate: agent.bringUpToDate,
    maxUpdateAttempts: 3,
    fixCheck: fixer.fixCheck,
    maxCheckRounds: 3,
  });

beforeEach(() => {
  vi.spyOn(console, "log").mockImplementation(() => {});
  repo = repository();
  github = new StandInGitHub(repo.origin);
  agent = mergingAgent(repo.dir);
  fixer = fixingAgent(repo.dir);
  run = start();
});

afterEach(() => {
  repo.close();
  vi.restoreAllMocks();
});

// A pull request from issue 10 waiting for a person: it changes a.txt from 1
// to 2.
const waitingPullRequest = () => {
  commitOn("sandcastle/issue-10", "main", "a.txt", "2\n");
  git(["push", "--quiet", "origin", "sandcastle/issue-10"]);
  return github.open("sandcastle/issue-10", "main", true);
};

// What the main loop does with a planned ticket: build it from the branch
// parentOf names, then deliver it.
const buildAndDeliver = async (
  planned: ReturnType<typeof issue>,
  file: string,
  content: string,
): Promise<string> => {
  const parent = await run.parentOf(planned);
  commitOn(planned.branch, parent, file, content);
  await run.deliver(approved(planned));
  return parent;
};

describe("with a pull request waiting for a person", () => {
  test("a ticket that needs nothing from it is built from the base branch and merged when approved", async () => {
    // The case from 29 November.
    const waiting = waitingPullRequest();

    const parent = await buildAndDeliver(issue("11"), "c.txt", "eleven\n");

    expect(parent).toBe("main");
    const eleven = github.of("sandcastle/issue-11");
    expect(eleven.into).toBe("main");
    expect(github.merged()).toEqual([eleven.number]);
    expect(onOrigin(repo, "main", "c.txt")).toBe("eleven");
    // The waiting one is neither merged nor taken in.
    expect(onOrigin(repo, "main", "a.txt")).toBe("1");
    expect(github.of(waiting.branch)).toMatchObject({ open: true, waiting: true });
    expect(agent.calls).toEqual([]);
  });

  test("a ticket that needs it is built on its branch, delivered into it, and not merged before it", async () => {
    const waiting = waitingPullRequest();

    const parent = await buildAndDeliver(issue("12", waiting.branch), "a.txt", "3\n");

    expect(parent).toBe(waiting.branch);
    expect(succeeds(["merge-base", "--is-ancestor", waiting.branch, "sandcastle/issue-12"])).toBe(true);
    expect(github.of("sandcastle/issue-12")).toMatchObject({ into: waiting.branch, open: true });
    expect(github.merged()).toEqual([]);
    expect(onOrigin(repo, "main", "a.txt")).toBe("1");
  });

  test("a ticket planned on a pull request merged since is built from the base branch", async () => {
    // The planner named a branch whose pull request is no longer open.
    const parent = await run.parentOf(issue("12", "sandcastle/issue-10"));

    expect(parent).toBe("main");
  });
});

describe("two tickets built side by side that change the same file", () => {
  // Issues 11 and 12 do not depend on each other; each adds its own line to
  // a.txt, so whichever merges second no longer merges.
  const sideBySide = async (resolve: Resolve) => {
    agent = mergingAgent(repo.dir, resolve);
    run = start();
    const eleven = issue("11");
    const twelve = issue("12");
    // Both are built in the same cycle, from the base branch.
    const parents = [await run.parentOf(eleven), await run.parentOf(twelve)];
    commitOn(eleven.branch, parents[0]!, "a.txt", "1\neleven\n");
    commitOn(twelve.branch, parents[1]!, "a.txt", "1\ntwelve\n");
    await run.deliver(approved(eleven));
    await run.deliver(approved(twelve));
    return parents;
  };

  test("the second is brought up to date by the agent and merged, without the owner", async () => {
    // The agent keeps the behaviour of both sides.
    const keepBoth: Resolve = (_file, ours, theirs) =>
      [...new Set([...theirs.split("\n"), ...ours.split("\n")])].join("\n") + "\n";

    const parents = await sideBySide(keepBoth);

    expect(parents).toEqual(["main", "main"]);
    expect(agent.calls).toEqual([{ id: "12", ref: "origin/main" }]);
    expect(github.merged()).toEqual([
      github.of("sandcastle/issue-11").number,
      github.of("sandcastle/issue-12").number,
    ]);
    expect(onOrigin(repo, "main", "a.txt")).toBe("1\neleven\ntwelve");
    expect(github.asks).toEqual([]);
  });

  test("the owner is asked only when the two changes truly contradict each other", async () => {
    const contradiction: Resolve = () => undefined;

    await sideBySide(contradiction);

    const twelve = github.of("sandcastle/issue-12");
    expect(github.merged()).toEqual([github.of("sandcastle/issue-11").number]);
    expect(twelve).toMatchObject({ open: true, waiting: true });
    expect(github.asks).toEqual([
      { number: twelve.number, ask: "origin/main conflicts with sandcastle/issue-12 in a.txt." },
    ]);
  });
});

describe("a released pull request", () => {
  test("is merged, and the ones stacked on it are moved onto the base branch", async () => {
    const waiting = waitingPullRequest();
    // Stacked on it: one approved that changes the same line further, and one
    // that waits for a person itself.
    await buildAndDeliver(issue("12", waiting.branch), "a.txt", "3\n");
    const twelve = github.of("sandcastle/issue-12");
    commitOn("sandcastle/issue-13", waiting.branch, "d.txt", "thirteen\n");
    git(["push", "--quiet", "origin", "sandcastle/issue-13"]);
    const thirteen = github.open("sandcastle/issue-13", waiting.branch, true);
    // Meanwhile a ticket that needs nothing from it is merged, so the
    // released one is behind the base branch.
    await buildAndDeliver(issue("11"), "c.txt", "eleven\n");
    syncMain();
    expect(github.merged()).toEqual([github.of("sandcastle/issue-11").number]);

    // A person removes the label; the next run lands.
    github.of(waiting.branch).waiting = false;
    await run.land();

    // The released one is brought up to date first, as things are stacked on
    // it, and merged; the approved one stacked on it is merged after it.
    expect(agent.calls).toContainEqual({ id: "10", ref: "origin/main" });
    expect(github.merged().slice(1)).toEqual([waiting.number, twelve.number]);
    expect(onOrigin(repo, "main", "a.txt")).toBe("3");
    expect(onOrigin(repo, "main", "c.txt")).toBe("eleven");
    // The one that waits now goes into the base branch, holds the squash
    // commit of the one it was stacked on, and is not merged.
    expect(github.of(thirteen.branch)).toMatchObject({ into: "main", open: true, waiting: true });
    const squash = github.squashes.get(waiting.number)!;
    expect(succeeds(["merge-base", "--is-ancestor", squash, `refs/heads/${thirteen.branch}`], repo.origin)).toBe(true);
    expect(succeeds(["merge-tree", "--write-tree", "refs/heads/main", `refs/heads/${thirteen.branch}`], repo.origin)).toBe(true);
    // Its branch is deleted only after nothing goes into it.
    expect(succeeds(["rev-parse", "--verify", "--quiet", `refs/heads/${waiting.branch}`], repo.origin)).toBe(false);
  });

  // Another run, on another machine, holds the issue (claims.mts): it is
  // landing the pull request itself.
  test("is left alone while another run holds its issue, and landed once it lets go", async () => {
    const waiting = waitingPullRequest();
    github.of(waiting.branch).waiting = false;
    const held = new Set(["10"]);
    const released: string[] = [];
    const claimed = landing({
      base: "main",
      branchPrefix: "sandcastle/issue-",
      github,
      bringUpToDate: agent.bringUpToDate,
      maxUpdateAttempts: 3,
      fixCheck: fixer.fixCheck,
      maxCheckRounds: 3,
      claim: {
        take: async (id) => (held.has(id) ? { ok: false, by: "big_boy" } : { ok: true }),
        release: async (id) => {
          released.push(id);
        },
      },
    });

    await claimed.land();
    expect(github.merged()).toEqual([]);
    expect(released).toEqual([]);

    held.clear();
    await claimed.land();
    expect(github.merged()).toEqual([waiting.number]);
    expect(released).toEqual(["10"]);
  });

  test("a pull request still waiting holds back what is stacked on it", async () => {
    const waiting = waitingPullRequest();
    await buildAndDeliver(issue("12", waiting.branch), "a.txt", "3\n");

    await run.land();

    expect(github.merged()).toEqual([]);
    expect(github.of("sandcastle/issue-12")).toMatchObject({ into: waiting.branch, open: true });
  });
});

describe("an approved pull request and its check", () => {
  const head = (branch: string) => git(["rev-parse", `refs/heads/${branch}`], repo.origin);

  test("is merged only after its check has passed, on the commit that is merged", async () => {
    const eleven = issue("11");
    commitOn(eleven.branch, "main", "c.txt", "eleven\n");
    const built = git(["rev-parse", eleven.branch]);
    await run.deliver(approved(eleven));

    const pr = github.of(eleven.branch);
    expect(github.checked).toEqual([{ number: pr.number, commit: built, merged: [] }]);
    expect(github.merged()).toEqual([pr.number]);
    expect(onOrigin(repo, "main", "c.txt")).toBe("eleven");
    expect(fixer.calls).toEqual([]);
  });

  test("conflicting with the base branch, it is brought up to date before its check is waited for", async () => {
    // GitHub runs no check on a pull request that conflicts; waiting for one
    // on the commit as built would only end at the timeout.
    const keepBoth: Resolve = (_file, ours, theirs) =>
      [...new Set([...theirs.split("\n"), ...ours.split("\n")])].join("\n") + "\n";
    agent = mergingAgent(repo.dir, keepBoth);
    run = start();
    commitOn("sandcastle/issue-11", "main", "a.txt", "1\neleven\n");
    commitOn("sandcastle/issue-12", "main", "a.txt", "1\ntwelve\n");
    const built = git(["rev-parse", "sandcastle/issue-12"]);
    await run.deliver(approved(issue("11")));
    await run.deliver(approved(issue("12")));

    const eleven = github.of("sandcastle/issue-11");
    const twelve = github.of("sandcastle/issue-12");
    const checks = github.checked.filter((c) => c.number === twelve.number);
    expect(checks).toHaveLength(1);
    expect(checks[0]!.commit).not.toBe(built);
    // The brought-up-to-date commit: it holds the first one's squash commit.
    expect(
      succeeds(
        ["merge-base", "--is-ancestor", github.squashes.get(eleven.number)!, checks[0]!.commit],
        repo.origin,
      ),
    ).toBe(true);
    expect(github.merged()).toEqual([eleven.number, twelve.number]);
    expect(github.asks).toEqual([]);
  });

  test("a failing check goes to the fixer with its output, and the fix is merged once it passes", async () => {
    github.checks = [{ result: "failed", output: "FAILED tests/test_a.py::test_one" }];

    await buildAndDeliver(issue("11"), "c.txt", "eleven\n");

    const eleven = github.of("sandcastle/issue-11");
    expect(fixer.calls).toEqual([{ id: "11", output: "FAILED tests/test_a.py::test_one" }]);
    // The check is asked again on the fixed commit, pushed, before the merge.
    expect(github.checked).toHaveLength(2);
    expect(github.checked[1]!.commit).not.toBe(github.checked[0]!.commit);
    expect(github.checked[1]!.merged).toEqual([]);
    expect(github.merged()).toEqual([eleven.number]);
    expect(onOrigin(repo, "main", "fixed.txt")).toBe("fix 1");
    expect(github.asks).toEqual([]);
  });

  test("a check that still fails after the usual number of rounds waits for you, with its output", async () => {
    github.checks = [1, 2, 3].map((n) => ({ result: "failed", output: `failure ${n}` }) as const);

    await buildAndDeliver(issue("11"), "c.txt", "eleven\n");

    const eleven = github.of("sandcastle/issue-11");
    expect(fixer.calls.map((c) => c.output)).toEqual(["failure 1", "failure 2"]);
    expect(github.merged()).toEqual([]);
    expect(eleven).toMatchObject({ open: true, waiting: true });
    expect(github.asks).toHaveLength(1);
    expect(github.asks[0]!.ask).toMatch(/^The check still fails after 3 rounds/);
    expect(github.asks[0]!.ask).toContain("failure 3");
    // The last fix is on the pull request for you to see.
    expect(onOrigin(repo, eleven.branch, "fixed.txt")).toBe("fix 2");
    expect(head(eleven.branch)).toBe(github.checked[2]!.commit);
  });

  test("a fixer that needs a person hands the pull request over with its ask", async () => {
    fixer = fixingAgent(repo.dir, "fixed.txt", "The test needs the bank's real answer.");
    run = start();
    github.checks = [{ result: "failed", output: "failure" }];

    await buildAndDeliver(issue("11"), "c.txt", "eleven\n");

    expect(github.merged()).toEqual([]);
    expect(github.asks).toEqual([
      { number: github.of("sandcastle/issue-11").number, ask: "The test needs the bank's real answer." },
    ]);
  });

  test("a check that never finishes ends as needs your input, saying so", async () => {
    github.checks = [{ result: "unfinished", reason: "No check finished on abc1234 within 30 minutes." }];

    await buildAndDeliver(issue("11"), "c.txt", "eleven\n");

    expect(fixer.calls).toEqual([]);
    expect(github.merged()).toEqual([]);
    expect(github.of("sandcastle/issue-11")).toMatchObject({ open: true, waiting: true });
    expect(github.asks).toHaveLength(1);
    expect(github.asks[0]!.ask).toMatch(/^This is approved, but its check did not finish: No check finished on abc1234 within 30 minutes\./);
  });

  test("a released pull request is not merged while its check fails", async () => {
    const waiting = waitingPullRequest();
    github.checks = [1, 2, 3].map((n) => ({ result: "failed", output: `failure ${n}` }) as const);

    github.of(waiting.branch).waiting = false;
    await run.land();

    expect(github.merged()).toEqual([]);
    expect(github.of(waiting.branch)).toMatchObject({ open: true, waiting: true });
  });
});

describe("a pull request's description", () => {
  const tried = "Ran the simulated training on generated noise: the error at the mic fell to -31.4 dB.";

  test("states what was tried and what was seen", async () => {
    commitOn("sandcastle/issue-11", "main", "c.txt", "eleven\n");
    await run.deliver({ ...approved(issue("11")), tried });

    expect(github.of("sandcastle/issue-11").body).toContain(`## Tried\n\n${tried}`);
  });

  test("says nothing of a try when nothing was tried", async () => {
    commitOn("sandcastle/issue-11", "main", "c.txt", "eleven\n");
    await run.deliver(approved(issue("11")));

    expect(github.of("sandcastle/issue-11").body).not.toContain("Tried");
  });

  test("opens with what was not tried, each with why, before anything else", async () => {
    commitOn("sandcastle/issue-11", "main", "c.txt", "eleven\n");
    await run.deliver({
      ...approved(issue("11")),
      tried,
      notTried: [
        { what: "the rig", why: "a sandbox has no audio interface" },
        { what: "the recordings", why: "generated signals stood in for them" },
      ],
    });

    expect(github.of("sandcastle/issue-11").body).toMatch(
      new RegExp(
        "^## Not tried\n\n" +
          "- \\*\\*the rig\\*\\*: a sandbox has no audio interface\n" +
          "- \\*\\*the recordings\\*\\*: generated signals stood in for them\n\n" +
          "Closes #11\n",
      ),
    );
  });

  test("says nothing of what was not tried when everything was tried", async () => {
    commitOn("sandcastle/issue-11", "main", "c.txt", "eleven\n");
    await run.deliver({ ...approved(issue("11")), tried });

    const body = github.of("sandcastle/issue-11").body;
    expect(body).toMatch(/^Closes #11\n/);
    expect(body).not.toContain("Not tried");
  });
});

describe("a pull request sent back for a second try", () => {
  // Issue 10's pull request was handed to the owner, who labelled it retry.
  const sentBack = () => {
    const pr = github.of(waitingPullRequest().branch);
    pr.body = "## Needs your input\n\nTry it on the rig.\n\nCloses #10\n\nThe first try.";
    pr.sentBack = true;
    return pr;
  };
  const secondTry = { ...issue("10"), secondTry: true };

  test("is not merged before its second try, also with ready-for-human taken off", async () => {
    const pr = sentBack();
    pr.waiting = false;

    await run.land();

    expect(github.merged()).toEqual([]);
    expect(github.of(pr.branch)).toMatchObject({ open: true, sentBack: true });
  });

  test("gets the second try in the same pull request, with its description written anew", async () => {
    const pr = sentBack();

    const parent = await run.parentOf(secondTry);
    commitOn(secondTry.branch, pr.branch, "a.txt", "2 again\n");
    await run.deliver({ ...approved(secondTry), summary: "The second try." });

    expect(parent).toBe("main");
    expect(github.pulls.filter((p) => p.branch === pr.branch)).toHaveLength(1);
    expect(github.of(pr.branch)).toMatchObject({ sentBack: false, waiting: false });
    expect(github.of(pr.branch).body).toMatch(/^Closes #10\n\nThe second try\./);
    // Approved, it is merged as a first try would be.
    expect(github.merged()).toEqual([pr.number]);
    expect(onOrigin(repo, "main", "a.txt")).toBe("2 again");
  });

  test("that ends with the owner being asked keeps the pull request, with the new ask and no retry label", async () => {
    const pr = sentBack();

    commitOn(secondTry.branch, pr.branch, "a.txt", "2 again\n");
    await run.deliver({
      ...approved(secondTry),
      decision: "human",
      ask: "Decide whether the rate is yearly.",
    });

    expect(github.pulls.filter((p) => p.branch === pr.branch)).toHaveLength(1);
    expect(github.merged()).toEqual([]);
    expect(github.of(pr.branch)).toMatchObject({ open: true, waiting: true, sentBack: false });
    expect(github.asks).toEqual([{ number: pr.number, ask: "Decide whether the rate is yearly." }]);
    expect(github.of(pr.branch).body).not.toContain("Try it on the rig.");
  });
});

describe("an approved pull request with something not tried", () => {
  const notTried = [
    { what: "the rig", why: "a sandbox has no audio interface" },
    { what: "the recordings", why: "none are in the repository yet" },
  ];

  test("waits for you and is not merged, its ask naming each entry with why and the two ways on", async () => {
    commitOn("sandcastle/issue-11", "main", "c.txt", "eleven\n");
    await run.deliver({ ...approved(issue("11")), notTried });

    const pr = github.of("sandcastle/issue-11");
    expect(github.merged()).toEqual([]);
    expect(github.checked).toEqual([]);
    expect(pr).toMatchObject({ open: true, waiting: true });
    expect(github.asks).toEqual([{ number: pr.number, ask: untriedAsk(notTried) }]);
    const ask = github.asks[0]!.ask;
    expect(ask).toMatch(/^This is approved, but held because something was not tried:\n/);
    expect(ask).toContain("- **the rig**: a sandbox has no audio interface");
    expect(ask).toContain("- **the recordings**: none are in the repository yet");
    expect(ask).toContain("open an issue");
    expect(ask).toContain("label this pull request `retry`");
    expect(ask).toContain("remove `ready-for-human`");
  });

  test("with an empty list is merged as before", async () => {
    commitOn("sandcastle/issue-11", "main", "c.txt", "eleven\n");
    await run.deliver({ ...approved(issue("11")), notTried: [] });

    expect(github.merged()).toEqual([github.of("sandcastle/issue-11").number]);
    expect(github.asks).toEqual([]);
  });

  test("is merged once you remove ready-for-human", async () => {
    commitOn("sandcastle/issue-11", "main", "c.txt", "eleven\n");
    await run.deliver({ ...approved(issue("11")), notTried });

    const pr = github.of("sandcastle/issue-11");
    pr.waiting = false;
    await run.land();

    expect(github.merged()).toEqual([pr.number]);
    expect(onOrigin(repo, "main", "c.txt")).toBe("eleven");
  });

  test("on a second try that still has something not tried, is held again with the new list", async () => {
    commitOn("sandcastle/issue-11", "main", "c.txt", "eleven\n");
    await run.deliver({ ...approved(issue("11")), notTried });
    const pr = github.of("sandcastle/issue-11");
    pr.sentBack = true;

    const again = { ...issue("11"), secondTry: true };
    commitOn(again.branch, pr.branch, "c.txt", "eleven again\n");
    const still = [{ what: "the recordings", why: "none are in the repository yet" }];
    await run.deliver({ ...approved(again), notTried: still });

    expect(github.pulls.filter((p) => p.branch === pr.branch)).toHaveLength(1);
    expect(github.merged()).toEqual([]);
    expect(github.of(pr.branch)).toMatchObject({ open: true, waiting: true, sentBack: false });
    expect(github.asks.at(-1)).toEqual({ number: pr.number, ask: untriedAsk(still) });
    expect(github.of(pr.branch).body).toMatch(/^## Not tried\n\n- \*\*the recordings\*\*/);
  });

  test("on a second try with nothing not tried, is merged", async () => {
    commitOn("sandcastle/issue-11", "main", "c.txt", "eleven\n");
    await run.deliver({ ...approved(issue("11")), notTried });
    const pr = github.of("sandcastle/issue-11");
    pr.sentBack = true;

    const again = { ...issue("11"), secondTry: true };
    commitOn(again.branch, pr.branch, "c.txt", "eleven again\n");
    await run.deliver(approved(again));

    expect(github.merged()).toEqual([pr.number]);
    expect(onOrigin(repo, "main", "c.txt")).toBe("eleven again");
  });

  test("stacked on a waiting pull request, is held with both asks", async () => {
    // Taking in the waiting one's fixes gave an ask of its own.
    const waiting = waitingPullRequest();
    agent = mergingAgent(repo.dir, () => undefined);
    run = start();
    const twelve = issue("12", waiting.branch);
    const parent = await run.parentOf(twelve);
    commitOn(twelve.branch, parent, "a.txt", "3\n");
    commitOn(waiting.branch, waiting.branch, "a.txt", "4\n");
    git(["push", "--quiet", "origin", waiting.branch]);
    await run.deliver({ ...approved(twelve), notTried });

    expect(github.asks).toHaveLength(1);
    expect(github.asks[0]!.ask).toMatch(/^This is approved, but held because something was not tried:/);
    expect(github.asks[0]!.ask).toContain("conflicts with sandcastle/issue-12");
  });
});
