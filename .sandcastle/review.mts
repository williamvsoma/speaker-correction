// The reviewer's verdict on one ticket, read from what the reviewer printed.

import { z } from "zod";

const reviewSchema = z.object({
  verdict: z.enum(["approve", "changes", "human"]),
  summary: z.string(),
  findings: z.array(z.string()).default([]),
  humanReason: z.string().default(""),
  // For a change to what the program computes or does: what was run and
  // what was seen. Empty when the branch changes none of that.
  tried: z.string().default(""),
  // What could not be tried, each with why: the rig, a recording, a tool the
  // sandbox lacks, or something else. Empty when everything was tried or
  // there was nothing to try, and when the reviewer left it out.
  notTried: z.array(z.object({ what: z.string(), why: z.string() })).default([]),
  // For `human`, the steps the owner is to do, in order. A seen step names
  // only commands the reviewer ran itself. An unseen one, such as a step on
  // the rig, says what the owner should find (`expect`) and what to do when
  // it is not there (`otherwise`).
  steps: z
    .array(
      z.object({
        step: z.string(),
        seen: z.boolean(),
        expect: z.string().default(""),
        otherwise: z.string().default(""),
      }),
    )
    .default([]),
});
export type Review = z.infer<typeof reviewSchema>;

// The reviewer ends with <review>{...}</review>. Returns undefined when there
// is no usable verdict: none was printed, it was malformed, or it asked for a
// human without saying what the person has to decide or do. The caller has
// the reviewer look again. An unusable verdict is never an approval.
export const parseReview = (stdout: string): Review | undefined => {
  const matches = [...stdout.matchAll(/<review>([\s\S]*?)<\/review>/g)];
  const last = matches.at(-1)?.[1];
  if (last === undefined) return undefined;
  let review: Review;
  try {
    review = reviewSchema.parse(JSON.parse(last));
  } catch {
    return undefined;
  }
  if (review.verdict === "human" && review.humanReason.trim() === "") {
    return undefined;
  }
  // An unseen step without what to find and what to do otherwise would leave
  // the owner with a step that cannot be followed and no way on.
  if (review.steps.some((s) => !s.seen && (s.expect.trim() === "" || s.otherwise.trim() === ""))) {
    return undefined;
  }
  return review;
};

// What the owner is asked on the pull request: the reviewer's ask, then the
// steps it did itself and, apart from them, those it could not see. Each step
// keeps its number in the order the owner does them.
export const ownersAsk = (review: Review): string => {
  const numbered = review.steps.map((s, i) => ({ ...s, number: i + 1 }));
  const seen = numbered.filter((s) => s.seen);
  const unseen = numbered.filter((s) => !s.seen);
  const parts = [review.humanReason.trim()];
  if (seen.length > 0) {
    parts.push(
      "Steps the reviewer did itself:",
      seen.map((s) => `- **${s.number}.** ${s.step}`).join("\n"),
    );
  }
  if (unseen.length > 0) {
    parts.push(
      "Steps the reviewer could not do itself; what you find may differ:",
      unseen
        .map(
          (s) =>
            `- **${s.number}.** (unseen) ${s.step}\n  - Expect: ${s.expect}\n  - If it is not there: ${s.otherwise}`,
        )
        .join("\n"),
    );
  }
  return parts.join("\n\n");
};
