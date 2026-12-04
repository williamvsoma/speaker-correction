# Domain Docs

How the engineering skills should consume this repo's domain documentation when exploring the project.

## Layout

Single-context:

```
/
├── GLOSSARY.md                 ← every project term
├── docs/adr/
│   ├── decisions.md            ← the decision register (D-xx, P-xx, R-xx)
│   └── 0001-<slug>.md          ← numbered ADRs, added from here on
└── 04-decisions/               ← open questions (Q-xx), assumptions (A-xx), not yet considered (N-xx), spec review
```

## Before exploring, read these

- **`GLOSSARY.md`** at the repo root.
- **`docs/adr/decisions.md`**: every decision made before the numbered ADRs began. An item's status is the section it sits in: Agreed, On the table or Rejected. Read the items that touch the area you're about to work in.
- **`docs/adr/NNNN-<slug>.md`**: numbered ADRs. If none exist yet, proceed silently.

## Use the glossary's vocabulary

When your output names a domain concept (in an issue title, a refactor proposal, a hypothesis, a test name), use the term as defined in `GLOSSARY.md`. Don't drift to synonyms the glossary explicitly avoids.

If the concept you need isn't in the glossary yet, that's a signal: either you're inventing language the project doesn't use (reconsider) or there's a real gap (note it for `/domain-modeling`).

Each term in `GLOSSARY.md` is a `##` heading, because other files link to terms by anchor (`GLOSSARY.md#sum-test`). Add new terms as `##` headings and never rename an existing heading without updating the links to it.

## Recording decisions

- A new decision becomes a numbered ADR in `docs/adr/`, starting at `0001`. Cite the register items it builds on by ID.
- A change to an existing register item (amending it, moving it between Agreed, On the table and Rejected) is made in `docs/adr/decisions.md`, with an entry under its Changes section. Never renumber or reuse an ID: other files cite them.
- After either, update the file that describes the design.

## Flag conflicts

If your output contradicts a register item or an ADR, surface it explicitly rather than silently overriding:

> _Contradicts D-14 (linear filters first, one neural stage per speaker), but worth reopening because…_
