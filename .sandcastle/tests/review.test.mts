// What the reviewer says was tried, and what the reviewer and the implementer
// are told about a change to what the program computes or does.

import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, test } from "vitest";
import { ownersAsk, parseReview } from "../review.mts";

const read = (name: string): string => readFileSync(join(import.meta.dirname, "..", name), "utf8");

const printed =(review: object): string => `Looked at it.\n<review>\n${JSON.stringify(review)}\n</review>`;

describe("the reviewer's verdict", () => {
  test("carries what was tried in the app and what was seen", () => {
    const review = parseReview(
      printed({
        verdict: "approve",
        summary: "Done.",
        findings: [],
        humanReason: "",
        tried: "Ran the simulated training on generated noise: the error at the mic fell to -31.4 dB.",
      }),
    );

    expect(review?.tried).toBe("Ran the simulated training on generated noise: the error at the mic fell to -31.4 dB.");
  });

  test("has nothing tried when the reviewer says nothing of it", () => {
    const review = parseReview(printed({ verdict: "approve", summary: "Done.", findings: [], humanReason: "" }));

    expect(review?.tried).toBe("");
  });

  test("lists what was not tried, each with why", () => {
    const review = parseReview(
      printed({
        verdict: "human",
        summary: "Done.",
        findings: [],
        humanReason: "Try it.",
        tried: "Not tried.",
        notTried: [
          { what: "the rig", why: "a sandbox has no audio interface" },
          { what: "the recordings", why: "generated signals stood in for them" },
        ],
      }),
    );

    expect(review?.notTried).toEqual([
      { what: "the rig", why: "a sandbox has no audio interface" },
      { what: "the recordings", why: "generated signals stood in for them" },
    ]);
  });

  test("reads a verdict without the list of what was not tried as nothing left untried", () => {
    const review = parseReview(printed({ verdict: "approve", summary: "Done.", findings: [], humanReason: "" }));

    expect(review?.verdict).toBe("approve");
    expect(review?.notTried).toEqual([]);
  });
});

describe("the reviewer's ask of the owner", () => {
  const asked = (steps: object[]): string | undefined => {
    const review = parseReview(
      printed({ verdict: "human", summary: "Done.", findings: [], humanReason: "Try the level check on the rig.", steps }),
    );
    return review === undefined ? undefined : ownersAsk(review);
  };

  test("lists the steps the reviewer saw, numbered, under the ask", () => {
    expect(
      asked([
        { step: "Run npm run check on the branch.", seen: true },
        { step: "Run the simulated training.", seen: true },
      ]),
    ).toBe(
      "Try the level check on the rig.\n\n" +
        "Steps the reviewer did itself:\n\n" +
        "- **1.** Run npm run check on the branch.\n" +
        "- **2.** Run the simulated training.",
    );
  });

  test("shows a step it could not see as unseen, apart from the others, with what to expect and what to do otherwise", () => {
    expect(
      asked([
        { step: "Run npm run check on the branch.", seen: true },
        {
          step: "Play the level check up to the ceiling.",
          seen: false,
          expect: "The level at the mic rises in step with the input.",
          otherwise: "It stops early and reports limiting: lower the ceiling and say so on the pull request.",
        },
        { step: "Read the report it wrote.", seen: true },
      ]),
    ).toBe(
      "Try the level check on the rig.\n\n" +
        "Steps the reviewer did itself:\n\n" +
        "- **1.** Run npm run check on the branch.\n" +
        "- **3.** Read the report it wrote.\n\n" +
        "Steps the reviewer could not do itself; what you find may differ:\n\n" +
        "- **2.** (unseen) Play the level check up to the ceiling.\n" +
        "  - Expect: The level at the mic rises in step with the input.\n" +
        "  - If it is not there: It stops early and reports limiting: lower the ceiling and say so on the pull request.",
    );
  });

  test("is the ask alone when it has no steps", () => {
    expect(asked([])).toBe("Try the level check on the rig.");
  });

  test("is no usable verdict when an unseen step leaves out what to expect or what to do otherwise", () => {
    expect(asked([{ step: "Play the level check.", seen: false, expect: "", otherwise: "Say so." }])).toBeUndefined();
    expect(asked([{ step: "Play the level check.", seen: false, expect: "A button." }])).toBeUndefined();
  });
});

describe("the reviewer's instructions", () => {
  const prompt = read("review-prompt.md");

  test("ask for evidence that a change to what the program does was run, not only tested", () => {
    expect(prompt).toMatch(/changes what the program computes or does/i);
    expect(prompt).toMatch(/`Tried:`/);
    expect(prompt).toMatch(/not only tested/i);
  });

  test("say that an approved branch with something not tried is held, not merged", () => {
    expect(prompt).toMatch(/approved branch whose `notTried` lists anything is not merged/);
  });

  test("count a missing or vague statement of what was tried as a finding", () => {
    expect(prompt).toMatch(/missing or vague[^.]*is a finding/i);
  });

  test("end as human, with the steps to try, when the issue can only be shown to work on the rig", () => {
    expect(prompt).toMatch(/only be shown to work on the rig[^.]*`human`/i);
    expect(prompt).toMatch(/steps/i);
  });

  test("let nothing play or record from a sandbox", () => {
    expect(prompt).toMatch(/nothing here can play or record, and nothing may try to/i);
  });

  test("keep every step that plays sound within the level limits", () => {
    expect(prompt).toMatch(/step that plays sound stays within `03-architecture\/level-limits\.md`/);
  });

  test("ask for what was tried in the verdict", () => {
    expect(prompt).toMatch(/"tried":/);
  });

  test("ask for what was not tried, each with what it is and why, in the verdict", () => {
    expect(prompt).toMatch(/"notTried":/);
    expect(prompt).toMatch(/"what":/);
    expect(prompt).toMatch(/"why":/);
    expect(prompt).toMatch(/`notTried`[^]*the rig[^]*a recording/);
  });

  test("hold each seen step asked of the owner to commands the reviewer ran", () => {
    expect(prompt).toMatch(/every step[^.]*`"seen": true`[^.]*command you have run/i);
  });

  test("mark a step the reviewer could not do as unseen, with what to expect and what to do otherwise", () => {
    expect(prompt).toMatch(/"steps":/);
    expect(prompt).toMatch(/"seen": false/);
    expect(prompt).toMatch(/"expect":/);
    expect(prompt).toMatch(/"otherwise":/);
    expect(prompt).toMatch(/could not do yourself[^.]*`"seen": false`/i);
  });

  test("show each commit's full message, where the statement of what was tried is written", () => {
    expect(prompt).not.toMatch(/git log[^\n]*--oneline/);
    expect(prompt).toMatch(/git log[^\n]*%b/);
  });

  test("run the one check a pull request is checked on", () => {
    expect(prompt).toMatch(/`npm run check`/);
  });
});

describe.each(["implement-prompt.md", "fix-prompt.md"])("the instructions in %s", (file) => {
  const prompt = read(file);

  test("ask for what was run and what was seen", () => {
    expect(prompt).toMatch(/`Tried:`/);
    expect(prompt).toMatch(/what you saw/i);
  });

  test("let nothing play or record from a sandbox", () => {
    expect(prompt).toMatch(/nothing here can play or record, and nothing may try to/i);
  });

  test("say what to write when it can only be tried on the rig", () => {
    expect(prompt).toMatch(/`Tried: not tried, needs the rig`/);
  });

  test("run the one check a pull request is checked on", () => {
    expect(prompt).toMatch(/`npm run check`/);
  });
});
