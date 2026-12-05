# Speaker correction

Start with [README.md](README.md): it describes the project and where each file lives.

`AGENTS.md` is the source of truth for agent instructions; `CLAUDE.md` is a symlink to it. Project skills live in `.agents/skills/`; `.claude/skills` is a symlink to that directory. Edit the real files, never the symlinks.

## Checks

Run `npm run check` before committing: the links between the Markdown files, the Sandcastle, dev, Python (`pytest`) and Rust (`cargo test`) tests, the Python linter (`ruff`), the Rust format and lint (`cargo fmt --check`, `cargo clippy`), and the type check. The Python side needs `uv`: `uv run --locked` builds the environment from `pyproject.toml` and `uv.lock`. The Rust workspace in `runtime/` needs the Rust that `runtime/rust-toolchain.toml` names; `runtime/install-rust.sh` installs it (and rustup, into `~/.cargo`, when missing). The check on a pull request runs the same command. A change that brings a new kind of check adds it there.

Nothing plays to an audio device from a test, a check or an agent's sandbox. Playback is the owner's to start, within `03-architecture/level-limits.md`.

## Building with agents

Sandcastle works the issues labelled `ready-for-agent` in sandboxes and merges what passes review and the check. How it runs, and what it leaves to the owner: `docs/agents/sandcastle.md`. Its code and prompts are in `.sandcastle/`.

## Agent skills

### Issue tracker

Issues live in GitHub Issues for `williamvsoma/speaker-correction` (use the `gh` CLI). See `docs/agents/issue-tracker.md`.

### Triage labels

The five default triage labels, each named after its role. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: `GLOSSARY.md` at the repo root and ADRs in `docs/adr/`. See `docs/agents/domain.md`.
