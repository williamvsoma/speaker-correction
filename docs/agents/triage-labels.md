# Triage Labels

The skills speak in terms of five canonical triage roles. This file maps those roles to the actual label strings used in this repo's issue tracker.

| Label in mattpocock/skills | Label in our tracker | Meaning                                  |
| -------------------------- | -------------------- | ---------------------------------------- |
| `needs-triage`             | `needs-triage`       | Maintainer needs to evaluate this issue  |
| `needs-info`               | `needs-info`         | Waiting on reporter for more information |
| `ready-for-agent`          | `ready-for-agent`    | Fully specified, ready for an AFK agent  |
| `ready-for-human`          | `ready-for-human`    | Requires human implementation            |
| `wontfix`                  | `wontfix`            | Will not be actioned                     |

When a skill mentions a role (e.g. "apply the AFK-ready triage label"), use the corresponding label string from this table.

Edit the "Label in our tracker" column to match whatever vocabulary you actually use.

## Labels added by this project

From [ADR 0003](../adr/0003-who-does-what.md):

| Label                 | Meaning                                                                                              |
| --------------------- | ---------------------------------------------------------------------------------------------------- |
| `ready-for-mac-agent` | Fully specified, for an agent session on the MacBook: code that builds only on macOS. No sound plays |
| `tracker`             | One per roadmap stage. Holds the stage's exit test and its sub-issues. Carries no triage label       |

`ready-for-human` on an issue means it needs William's hands or ears, or plays or records.

## On a pull request

Sandcastle's pull requests use two labels (`docs/agents/sandcastle.md`):

| Label             | Set by     | Meaning                                                                                          |
| ----------------- | ---------- | ------------------------------------------------------------------------------------------------ |
| `ready-for-human` | Sandcastle | Built, and its merge waits for the owner's answer to the ask at its top. Removing it releases it |
| `retry`           | the owner  | Sent back for a second try by an agent. Sandcastle removes it when the second try is delivered   |
