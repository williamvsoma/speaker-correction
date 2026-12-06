// A run keeps the Sandcastle code it started with: Node has loaded its
// modules. A pull that brings a change
// to them changes nothing until the run is restarted, so the run says so,
// naming the commits. The prompts are read fresh for each agent, and the
// coding standards by the reviewer in its sandbox, so a change to those alone
// takes effect at once and is not reported.

import { must } from "./stack.mts";

// What in .sandcastle/ the run does not load: read fresh for each agent, or
// not read by the run at all.
const NOT_LOADED = [
  /^\.sandcastle\/[^/]*-prompt\.md$/,
  /^\.sandcastle\/CODING_STANDARDS\.md$/,
  /^\.sandcastle\/tests\//,
  /^\.sandcastle\/vitest\.config\.mts$/,
  /^\.sandcastle\/tsconfig\.json$/,
  /^\.sandcastle\/\.env\.example$/,
  /^\.sandcastle\/control\.mts$/,
  /^\.sandcastle\/[^/]*\.sh$/,
];

// Whether a change to the file (a path from the repository's root) takes
// effect only after the run is restarted.
export const isRunCode = (path: string): boolean =>
  path.startsWith(".sandcastle/") && !NOT_LOADED.some((p) => p.test(path));

export type Change = { hash: string; subject: string };

// The commits since `started` (the commit the run started on) that change the
// run's code, oldest first.
export const codeChangedSince = async (started: string): Promise<Change[]> => {
  const log = await must("git", [
    "log",
    "--reverse",
    "--format=%x1e%h%x1f%s",
    "--name-only",
    `${started}..HEAD`,
    "--",
    ".sandcastle",
  ]);
  const changes: Change[] = [];
  for (const entry of log.split("\x1e")) {
    if (entry.trim() === "") continue;
    const [head, ...files] = entry.split("\n");
    const [hash, subject] = head!.split("\x1f");
    if (files.some((file) => isRunCode(file.trim()))) {
      changes.push({ hash: hash!, subject: subject ?? "" });
    }
  }
  return changes;
};

// What the run says while it runs on older code than its checkout holds, or
// undefined when it runs on the code it has.
export const restartNote = (changes: Change[]): string | undefined => {
  if (changes.length === 0) return undefined;
  return [
    "Sandcastle's own code has changed since this run started. The change takes effect only after a restart: stop the run (Ctrl+C) and start it again with npm run sandcastle. Changed in:",
    ...changes.map((c) => `  ${c.hash} ${c.subject}`),
  ].join("\n");
};
