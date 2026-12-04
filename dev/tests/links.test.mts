import { mkdirSync, mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, test } from "vitest";
import { anchorOf, anchorsOf, brokenLinks } from "../links.mts";

const repository = (files: Record<string, string>): string => {
  const root = mkdtempSync(join(tmpdir(), "links-"));
  for (const [path, text] of Object.entries(files)) {
    mkdirSync(join(root, path, ".."), { recursive: true });
    writeFileSync(join(root, path), text);
  }
  return root;
};

test("a heading's anchor is what GitHub gives it", () => {
  expect(anchorOf("Sum test")).toBe("sum-test");
  expect(anchorOf("Stimuli (D-08)")).toBe("stimuli-d-08");
  expect(anchorOf("Level check and hearing safety (D-22, D-24)")).toBe(
    "level-check-and-hearing-safety-d-22-d-24",
  );
  expect(anchorOf("Why stop near 514 Hz?")).toBe("why-stop-near-514-hz");
  expect(anchorOf("The `Tried:` line")).toBe("the-tried-line");
});

test("a heading repeated gets a number, and one inside a code block is no heading", () => {
  const anchors = anchorsOf("# Notes\n\n## Notes\n\n```\n## Not this\n```\n");

  expect([...anchors]).toEqual(["notes", "notes-1"]);
});

test("links to files and headings that are there pass", () => {
  const root = repository({
    "README.md": "See the [sum test](GLOSSARY.md#sum-test), [here](#top) and [the plan](docs/plan.md).\n\n# Top\n",
    "GLOSSARY.md": "# Glossary\n\n## Sum test\n\nSee [the plan](docs/plan.md#stages).\n",
    "docs/plan.md": "# Plan\n\n## Stages\n\nBack to the [glossary](../GLOSSARY.md) and <https://example.com>, [out](https://example.com/x.md#y).\n",
  });

  expect(brokenLinks(root, ["README.md", "GLOSSARY.md", "docs/plan.md"])).toEqual([]);
});

test("a link to a missing file or a missing heading is named with its line", () => {
  const root = repository({
    "README.md": "# Read me\n\n[gone](docs/gone.md)\n[renamed](GLOSSARY.md#sum-check)\n`[code](nowhere.md)`\n",
    "GLOSSARY.md": "## Sum test\n",
  });

  expect(brokenLinks(root, ["README.md"])).toEqual([
    "README.md:3: docs/gone.md: no file docs/gone.md",
    "README.md:4: GLOSSARY.md#sum-check: no heading #sum-check in GLOSSARY.md",
  ]);
});
