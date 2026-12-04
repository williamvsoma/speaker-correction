# Coding Standards

## Language

- Use the terms in `GLOSSARY.md` for every domain concept in code, tests, commit messages and documents.
- A change that contradicts an item in `docs/adr/decisions.md` or a numbered ADR in `docs/adr/` is a defect unless the same change amends that item or ADR (`docs/agents/domain.md`). Cite items by ID (`D-14`).
- Code, comments and documentation are English.

## Documents

- Every link between the repository's Markdown files resolves, headings included (`npm run check:links`).
- An ID (`D-xx`, `P-xx`, `R-xx`, `Q-xx`, `A-xx`, `N-xx`) is never renumbered or reused, and a glossary heading is never renamed without updating the links to it.
- A change to the design updates the decision first, then the file that describes the design.

## Testing

- Test behaviour through a module's public interface, not its internals.
- No test plays or records audio through a device. Tests run on generated signals or on small recordings kept in the repository.
- Every check that guards the code is run by `npm run check`, which is what the check on a pull request runs.

## Safety

- Nothing plays to an audio device from a test, a check or an agent's sandbox. Playback is the owner's to start.
- Code that produces a signal for playback checks it against `03-architecture/level-limits.md` before it plays.
