// How a ticket's sandbox is set up. Each agent works in the sandbox the
// machine has: Seatbelt on macOS, Bubblewrap on Linux. Both give an agent the
// host's toolchain read-only, a private home and the host's network, and take
// the same options.
//
// A sandbox has no audio interface, speakers or mics: nothing an agent runs
// can play or record. What needs the rig is left to the owner, as the prompts
// say.

import { mkdirSync } from "node:fs";
import { bwrap } from "@ai-hero/sandcastle/sandboxes/bwrap";
import { seatbelt } from "@ai-hero/sandcastle/sandboxes/seatbelt";

const nativeSandbox = process.platform === "linux" ? bwrap : seatbelt;

// Claude Code keeps working files in /tmp/claude-<uid>, which Seatbelt does
// not let it open. Give it a directory of its own instead, and let the
// sandbox write there. It is separate from the directory your own Claude Code
// sessions use, so the agents cannot see those. Undefined on Linux, where
// Bubblewrap gives each sandbox a /tmp of its own and nothing is needed.
export const CLAUDE_TMPDIR =
  process.platform === "darwin" ? `/private/tmp/sandcastle-claude-${process.getuid?.() ?? ""}` : undefined;
if (CLAUDE_TMPDIR) mkdirSync(CLAUDE_TMPDIR, { recursive: true, mode: 0o700 });

export const setUpSandboxes = () => {
  const sandbox = () =>
    nativeSandbox({
      mounts: CLAUDE_TMPDIR ? [{ hostPath: CLAUDE_TMPDIR, sandboxPath: CLAUDE_TMPDIR }] : [],
    });

  // Set up each ticket's checkout. node_modules is copied from the host for
  // speed and `npm install` covers what the copy misses. Once the project has
  // a pyproject.toml, its Python environment is built with `uv sync`, afresh
  // every time: a .venv holds absolute paths, and one from an earlier sandbox
  // points at a Python inside that sandbox's private home, which no longer
  // exists.
  const installHooks = {
    sandbox: {
      onSandboxReady: [
        { command: "npm install" },
        { command: "if [ -f pyproject.toml ]; then rm -rf .venv && uv sync; fi" },
      ],
    },
  };
  const copyToWorktree = ["node_modules"];

  return { sandbox, installHooks, copyToWorktree };
};
