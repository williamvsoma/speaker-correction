// Checks the links between the repository's Markdown files: a link to a file
// that is not there, or to a heading the file does not have, fails the check.
// The specification is held together by such links (GLOSSARY.md#sum-test,
// docs/adr/decisions.md), so a renamed heading or a moved file is found here.
//
//   npm run check:links

import { execFileSync } from "node:child_process";
import { existsSync, readFileSync } from "node:fs";
import { dirname, join, normalize } from "node:path";
import { fileURLToPath } from "node:url";

// A file's lines outside fenced code blocks; the others are left empty, so
// line numbers hold.
const prose = (text: string): string[] => {
  let fenced = false;
  return text.split("\n").map((line) => {
    if (/^\s*(```|~~~)/.test(line)) {
      fenced = !fenced;
      return "";
    }
    return fenced ? "" : line;
  });
};

// The anchor GitHub gives a heading: lower case, punctuation dropped, spaces
// to hyphens.
export const anchorOf = (heading: string): string =>
  heading
    .replace(/\[([^\]]*)\]\([^)]*\)/g, "$1")
    .replace(/[`*]/g, "")
    .trim()
    .toLowerCase()
    .replace(/[^\p{L}\p{N}\s_-]/gu, "")
    .replace(/\s/g, "-");

// Every anchor of a file. A heading repeated gets -1, -2 and so on.
export const anchorsOf = (text: string): Set<string> => {
  const seen = new Map<string, number>();
  const anchors = new Set<string>();
  for (const line of prose(text)) {
    const heading = line.match(/^#{1,6}\s+(.*?)\s*#*$/)?.[1];
    if (heading === undefined) continue;
    const anchor = anchorOf(heading);
    const count = seen.get(anchor) ?? 0;
    seen.set(anchor, count + 1);
    anchors.add(count === 0 ? anchor : `${anchor}-${count}`);
  }
  return anchors;
};

export type Link = { line: number; target: string };

// The links of a file that point inside the repository.
export const linksOf = (text: string): Link[] =>
  prose(text).flatMap((line, i) =>
    [...line.replace(/`[^`]*`/g, "").matchAll(/\]\(\s*<?([^)\s>]+)>?[^)]*\)/g)]
      .map((match) => match[1]!)
      .filter((target) => !/^[a-z][a-z0-9+.-]*:/i.test(target))
      .map((target) => ({ line: i + 1, target })),
  );

// One line per broken link in the files (paths from `root`), in order.
export const brokenLinks = (root: string, files: string[]): string[] => {
  const anchors = new Map<string, Set<string>>();
  const anchorsIn = (path: string): Set<string> => {
    if (!anchors.has(path)) anchors.set(path, anchorsOf(readFileSync(join(root, path), "utf8")));
    return anchors.get(path)!;
  };
  const broken: string[] = [];
  for (const file of files) {
    for (const { line, target } of linksOf(readFileSync(join(root, file), "utf8"))) {
      const [path = "", anchor] = target.split("#");
      const to = path === "" ? file : normalize(join(dirname(file), decodeURIComponent(path)));
      if (!existsSync(join(root, to))) {
        broken.push(`${file}:${line}: ${target}: no file ${to}`);
      } else if (anchor && to.endsWith(".md") && !anchorsIn(to).has(decodeURIComponent(anchor).toLowerCase())) {
        broken.push(`${file}:${line}: ${target}: no heading #${anchor} in ${to}`);
      }
    }
  }
  return broken;
};

// The Markdown files git knows or would add: nothing ignored (node_modules,
// a ticket's worktree). The agents' prompts are left out: what looks like a
// link in them is an example of what an agent is to write.
export const markdownFiles = (root: string): string[] =>
  execFileSync("git", ["ls-files", "--cached", "--others", "--exclude-standard", "--", "*.md"], {
    cwd: root,
    encoding: "utf8",
  })
    .split("\n")
    .filter((path) => path !== "" && existsSync(join(root, path)) && !/^\.sandcastle\/[^/]*-prompt\.md$/.test(path));

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const root = process.cwd();
  const files = markdownFiles(root);
  const broken = brokenLinks(root, files);
  for (const line of broken) console.error(line);
  console.log(
    broken.length === 0
      ? `Every link in ${files.length} Markdown files resolves.`
      : `${broken.length} broken link(s) in ${files.length} Markdown files.`,
  );
  process.exit(broken.length === 0 ? 0 : 1);
}
