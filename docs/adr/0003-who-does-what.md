# 0003: Who does what, and how issues wait for the rig

Date: 2026-12-04. Status: agreed by William.

## Context

Sandcastle works issues in sandboxes on the Linux desktop. A sandbox has no audio device and cannot build macOS code. The speakers, the interface and the mics are connected to the MacBook only.

## Decision

Anything that needs nothing from William is done by an agent. William does only what an agent cannot.

| Label | Who | What |
|---|---|---|
| `ready-for-agent` | Sandcastle on the Linux desktop | Code, tests, documents, experiment scripts and the reading of results. Proven on generated signals or on files in the repository. |
| `ready-for-mac-agent` | An agent session on the MacBook | Code that builds only on macOS: the Core Audio layer and the Swift app ([0002](0002-rust-corrector-with-a-menu-bar-toggle.md)). No sound is played. |
| `ready-for-human` | William | Anything that plays or records, needs hands on the rig, or needs ears: placing and moving mics, the at-home checks, data collection, listening tests. |
| `tracker` | Nobody | One issue per roadmap stage. Its body is the stage's exit test. The stage's issues are its sub-issues. It carries no triage label. |

Only the MacBook plays through the speakers and records the mics. Data collection needs William: he sets up and moves the mics, and the agent runs the takes in between (P-25).

**Numbers from the rig.** A rig issue ends by committing what it measured to `rig/measured.toml`: the ceiling, the repeatability floor, the cube and speaker distances, the sustained limits. Code reads the numbers from that file. An issue that needs a number names, under `## Blocked by`, the issue that produces it, and names the key it reads. Sandcastle leaves such an issue alone until the blocker is closed and the file holds the key.

**Results.** An experiment ends by committing a result note under `results/`, with its numbers and plots. A later issue that depends on the outcome names that file.

## Consequences

- Every stage can be cut into issues now, without guessing values nobody has measured.
- A pull request that can only be shown to work on the rig is still held for William, as `docs/agents/sandcastle.md` describes.
