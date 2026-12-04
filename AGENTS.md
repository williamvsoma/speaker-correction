# Speaker correction

Start with [README.md](README.md): it describes the project and where each file lives.

`AGENTS.md` is the source of truth for agent instructions; `CLAUDE.md` is a symlink to it. Project skills live in `.agents/skills/`; `.claude/skills` is a symlink to that directory. Edit the real files, never the symlinks.

## Agent skills

### Issue tracker

Issues live in GitHub Issues for `williamvsoma/speaker-correction` (use the `gh` CLI). See `docs/agents/issue-tracker.md`.

### Triage labels

The five default triage labels, each named after its role. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: `GLOSSARY.md` at the repo root and ADRs in `docs/adr/`. See `docs/agents/domain.md`.
