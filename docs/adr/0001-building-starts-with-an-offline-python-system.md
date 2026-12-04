# 0001: Building starts, with an offline system in Python

Date: 2026-12-04. Status: agreed by William.

## Context

D-10 held building back until the plan was settled. The independent review found the plan ready to break into issues, and the eighteenth round settled the rest.

## Decision

Building starts. This amends D-10.

The offline system is one Python package managed with `uv`, using PyTorch, NumPy, SciPy and `soundfile`. It covers everything that does not run while music plays: the simulator (P-09), the forward model and its fit (P-03), the linear fit, joint training (P-05), the playback pre-check (P-27), the measurement program, and the analysis of results. `pytest` and `ruff` join `npm run check`.

The roadmap is cut into issues in full, stage 0 to stage 7, so that closing every issue gives the finished product. An issue is sized for one agent session at medium effort. The first issues are a thin end-to-end slice: the package and its check, then a simulated room, a linear fit and one held-out error number. Later issues widen it.

If part of the offline system proves too slow, profile it first and move only that part to a faster language.

## Consequences

- Speed at listening time is a separate matter: see [0002](0002-rust-corrector-with-a-menu-bar-toggle.md).
- Who does each issue, and how issues depend on numbers from the rig: see [0003](0003-who-does-what.md).
- Where recordings live and where training runs: see [0004](0004-recordings-and-training-runs.md).
