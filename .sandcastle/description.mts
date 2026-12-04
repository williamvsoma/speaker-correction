// The top of a pull request's description: what could not be tried,
// then what a person has to decide or do. What could not be tried is the
// first thing the owner needs from such a pull request, so it opens
// the description, ahead of the ask; landing.mts writes it, main.mts's
// handToHuman keeps it on top, and summary.mts reads it back.

// One thing the reviewer could not try, and why: the rig, a recording, a tool
// the sandbox lacks, or something else it names.
export type NotTried = { what: string; why: string };

const HEADING = "## Not tried";
const ASK_HEADING = "## Needs your input";

// "" when everything was tried; else the section, ending in a blank line.
export const notTriedSection = (notTried: NotTried[]): string =>
  notTried.length === 0
    ? ""
    : `${HEADING}\n\n${notTried.map(({ what, why }) => `- **${what}**: ${why}`).join("\n")}\n\n`;

// The section at the top of `body`, with its blank line, or "".
const leadingSection = (body: string): string => {
  if (!body.startsWith(`${HEADING}\n`)) return "";
  const next = body.slice(HEADING.length).search(/\n(?=## |Closes #)/);
  return next === -1 ? body : body.slice(0, HEADING.length + next + 1);
};

// What was not tried, as named at the top of the description.
export const notTriedOf = (body: string): string[] =>
  [...leadingSection(body).matchAll(/^- \*\*(.+?)\*\*:/gm)].map((match) => match[1]!);

// The description with `ask` under "Needs your input", after what was not
// tried and before the description proper, which starts at "Closes #". An
// earlier ask is left out.
export const withAsk = (body: string, ask: string): string => {
  const notTried = leadingSection(body);
  const rest = body.slice(notTried.length);
  const start = rest.indexOf("Closes #");
  return `${notTried}${ASK_HEADING}\n\n${ask}\n\n${start === -1 ? rest : rest.slice(start)}`;
};

// What the owner is asked about an approved pull request held because
// something was not tried: each entry with why, and the two ways on.
// Something untried usually points at a problem underneath, which merging
// would hide. Its first line is what a run's summary says it waits for.
export const untriedAsk = (notTried: NotTried[]): string =>
  [
    "This is approved, but held because something was not tried:",
    "",
    ...notTried.map(({ what, why }) => `- **${what}**: ${why}`),
    "",
    "Something not tried usually points at a problem underneath: the sandbox lacks a tool, a recording is not in the repository, or the step needs the rig. Either:",
    "",
    "- open an issue for what stopped each entry being tried, and once those are fixed, label this pull request `retry` so an agent tries it again; or",
    "- remove `ready-for-human` to let it through as it is.",
  ].join("\n");
