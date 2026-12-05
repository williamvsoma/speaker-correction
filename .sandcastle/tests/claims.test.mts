// Two runs on different machines work the same repository. Each claims an
// issue with its own label before building or landing it, and leaves alone
// an issue another run holds. GitHub is a stand-in that records label events
// in the order they happen, as GitHub does.

import { describe, expect, test } from "vitest";
import { claimOrder, claims, runnerName, type ClaimEvent, type ClaimsGitHub } from "../claims.mts";

class StandInGitHub implements ClaimsGitHub {
  labels = new Map<string, Set<string>>();
  events = new Map<string, ClaimEvent[]>();
  created = new Set<string>();
  private on(issue: string) {
    if (!this.labels.has(issue)) this.labels.set(issue, new Set());
    if (!this.events.has(issue)) this.events.set(issue, []);
    return { labels: this.labels.get(issue)!, events: this.events.get(issue)! };
  }
  async createLabel(label: string) {
    this.created.add(label);
  }
  async addLabel(issue: string, label: string) {
    const { labels, events } = this.on(issue);
    if (labels.has(label)) return;
    labels.add(label);
    events.push({ event: "labeled", label });
  }
  async removeLabel(issue: string, label: string) {
    const { labels, events } = this.on(issue);
    if (!labels.delete(label)) return;
    events.push({ event: "unlabeled", label });
  }
  async claimEvents(issue: string) {
    return [...this.on(issue).events];
  }
  async issuesWith(label: string) {
    return [...this.labels].filter(([, labels]) => labels.has(label)).map(([issue]) => issue);
  }
}

const run = (runner: string, github: StandInGitHub) =>
  claims({ runner, github, pause: async () => {}, reads: 2 });

describe("claimOrder", () => {
  test("lists the claim labels on an issue, the one put on first leading", () => {
    expect(
      claimOrder([
        { event: "labeled", label: "building:mac" },
        { event: "labeled", label: "building:big_boy" },
        { event: "labeled", label: "ready-for-agent" },
      ]),
    ).toEqual(["building:mac", "building:big_boy"]);
  });

  test("counts a label put on again from the last time", () => {
    expect(
      claimOrder([
        { event: "labeled", label: "building:mac" },
        { event: "labeled", label: "building:big_boy" },
        { event: "unlabeled", label: "building:mac" },
        { event: "labeled", label: "building:mac" },
      ]),
    ).toEqual(["building:big_boy", "building:mac"]);
  });
});

describe("runnerName", () => {
  test("is the host name without its domain, as a label can carry it", () => {
    expect(runnerName(undefined, "Mac.lan")).toBe("mac");
    expect(runnerName("", "big_boy")).toBe("big_boy");
    expect(runnerName("William's laptop", "x")).toBe("william-s-laptop");
  });
});

describe("a claim", () => {
  test("is taken on a free issue and released afterwards", async () => {
    const github = new StandInGitHub();
    const mac = run("mac", github);

    expect(await mac.take("12")).toEqual({ ok: true });
    expect(github.labels.get("12")).toEqual(new Set(["building:mac"]));

    await mac.release("12");
    expect(github.labels.get("12")).toEqual(new Set());
  });

  test("is refused on an issue another run holds, without touching its labels", async () => {
    const github = new StandInGitHub();
    await run("big_boy", github).take("12");

    expect(await run("mac", github).take("12")).toEqual({ ok: false, by: "big_boy" });
    expect(github.events.get("12")).toHaveLength(1);
  });

  test("taken by two runs at the same moment goes to the one GitHub recorded first", async () => {
    const github = new StandInGitHub();
    // big_boy's label lands between mac's first look and mac's own label.
    const add = github.addLabel.bind(github);
    github.addLabel = async (issue, label) => {
      if (label === "building:mac") await add(issue, "building:big_boy");
      await add(issue, label);
    };

    expect(await run("mac", github).take("12")).toEqual({ ok: false, by: "big_boy" });
    expect(github.labels.get("12")).toEqual(new Set(["building:big_boy"]));
    // big_boy reads the same order and keeps it.
    github.addLabel = add;
    expect(claimOrder(await github.claimEvents("12"))[0]).toBe("building:big_boy");
  });

  test("labels a run left behind are taken off when it starts again", async () => {
    const github = new StandInGitHub();
    await github.addLabel("7", "building:mac");
    await github.addLabel("8", "building:big_boy");

    expect(await run("mac", github).start()).toEqual(["7"]);
    expect(github.labels.get("7")).toEqual(new Set());
    expect(github.labels.get("8")).toEqual(new Set(["building:big_boy"]));
    expect(github.created).toContain("building:mac");
  });

  test("are all released when the run is stopped", async () => {
    const github = new StandInGitHub();
    const mac = run("mac", github);
    await mac.take("1");
    await mac.take("2");

    await mac.releaseAll();
    expect(await github.issuesWith("building:mac")).toEqual([]);
  });
});
