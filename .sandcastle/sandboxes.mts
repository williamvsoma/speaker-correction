// How a ticket's sandbox is set up. Each agent works in the sandbox the
// machine has: Seatbelt on macOS, Bubblewrap on Linux. Both give an agent the
// host's toolchain read-only, a private home and the host's network, and take
// the same options.
//
// A sandbox has no audio interface, speakers or mics: nothing an agent runs
// can play or record. What needs the rig is left to the owner, as the prompts
// say.

import { mkdirSync } from "node:fs";
import { join } from "node:path";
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

// A ticket's checkout is a worktree inside the run's checkout
// (.sandcastle/worktrees/<branch>). uv looks for a workspace in the folders
// above a project and reads each pyproject.toml it finds there, so it reads
// the run's own. Seatbelt hides that file, and uv then stops with "Operation
// not permitted" instead of going on, so every `uv sync` and `uv run` in a
// ticket fails. The file is let through for reading. Bubblewrap needs
// nothing: there the folders above the worktree are empty.
export const macMounts = (checkout: string, claudeTmpdir: string) => [
  { hostPath: claudeTmpdir, sandboxPath: claudeTmpdir },
  {
    hostPath: join(checkout, "pyproject.toml"),
    sandboxPath: join(checkout, "pyproject.toml"),
    readonly: true,
  },
];

// Several tickets are built at once, and each runs the check. Left alone,
// every Python process starts one numeric thread per core (OpenMP in PyTorch,
// OpenBLAS in NumPy), so three checks on eight cores ask for three times the
// machine and the threads spend their time waiting on each other: two test
// files that take 10 s took 22 minutes on the desktop that way. Two threads
// per process keeps a check as fast as it is alone.
export const numericThreads = {
  OMP_NUM_THREADS: "2",
  OPENBLAS_NUM_THREADS: "2",
  MKL_NUM_THREADS: "2",
};

// What every sandbox is started with. Kept apart from starting one, so a test
// can read it: on macOS a Seatbelt sandbox cannot be made inside another, and
// the check runs inside a ticket's sandbox.
export const sandboxOptions = () => ({
  env: numericThreads,
  mounts: CLAUDE_TMPDIR ? macMounts(join(import.meta.dirname, ".."), CLAUDE_TMPDIR) : [],
});

// Installs the Rust a ticket's checkout names. Where the host has a rustup of
// its own on the PATH (the desktop), the sandbox runs that one, and its folder
// is read-only there. A rustup that sees a newer rustup updates itself after
// installing a toolchain, cannot write its own folder, and fails the whole
// setup: "Read-only file system ... .cargo/bin/updtest". So it is told not to,
// in the sandbox's private settings, before the checkout's script runs. That
// covers branches whose script is from before it said so itself.
export const installRust =
  "if [ -f runtime/install-rust.sh ]; then " +
  "if command -v rustup >/dev/null 2>&1; then rustup set auto-self-update disable; fi; " +
  "sh runtime/install-rust.sh; fi";

export const setUpSandboxes = () => {
  const sandbox = () => nativeSandbox(sandboxOptions());

  // Set up each ticket's checkout. node_modules is copied from the host for
  // speed and `npm install` covers what the copy misses. Once the project has
  // a pyproject.toml, its Python environment is built with `uv sync`, afresh
  // every time: a .venv holds absolute paths, and one from an earlier sandbox
  // points at a Python inside that sandbox's private home, which no longer
  // exists. Once the project has the Rust workspace, the Rust it names is
  // installed into the sandbox's private home (rustup included, which the
  // host's read-only toolchain may lack), so `npm run check` can build it.
  const installHooks = {
    sandbox: {
      onSandboxReady: [
        { command: "npm install" },
        { command: "if [ -f pyproject.toml ]; then rm -rf .venv && uv sync; fi" },
        { command: installRust },
      ],
    },
  };
  const copyToWorktree = ["node_modules"];

  return { sandbox, installHooks, copyToWorktree };
};
