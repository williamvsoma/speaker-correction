# 0002: The listening-time corrector is Rust, with a menu-bar toggle

Date: 2026-12-04. Status: agreed by William.

## Context

D-11 puts the corrector on the connected computer. Stage 6 of the roadmap runs it in real time. William wants the program he listens through to be as light as possible, and needs only one control: switch the correction on and off.

## Decision

The corrector that runs while music plays is written in Rust. It holds only what runs at listening time: the four linear filters, the chosen network, the output check (P-22) and bypass. The true-peak pre-check on the live path is proposed as P-42 ([decisions](decisions.md#waiting-for-discussion)) and built in the core pending William's confirmation. Training and fitting stay in Python ([0001](0001-building-starts-with-an-offline-python-system.md)).

Each Rust part is tested against files of the Python system's output for the same input, sample for sample, within a stated tolerance. The Python system stays the reference.

On macOS the corrector is wrapped in a small Swift app that lives in the menu bar. Its icon switches the correction on and off. Off means bypass, not silence.

Music programs play to BlackHole, an existing virtual audio device. The corrector reads from it and plays to the interface with exclusive access (D-28). We do not write our own audio driver. This keeps P-24's rule that the corrector and the virtual device are separate programs.

William had no preference between Rust and C. Claude chose Rust because its core builds and tests on Linux, where the agents work, and because it rules out a class of memory faults in a program that plays to speakers.

## Consequences

- The arithmetic on samples builds on any machine. The layer that talks to Core Audio and the Swift app build only on macOS, so those issues go to an agent on the MacBook ([0003](0003-who-does-what.md)).
- The research comparison still runs on files processed ahead of time by the Python system (P-24). The Rust corrector is for stage 6.
- A later physical box (Q-07) can reuse the Rust core.
