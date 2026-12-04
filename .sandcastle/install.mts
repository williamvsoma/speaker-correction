// A run pulls merged work into its checkout, and a sandbox mounts packages
// from the checkout's node_modules. When a pull
// changes the lockfile, what the checkout's packages should be has changed,
// so the run installs them on the host before the next sandbox is made.
//
// The lockfile is compared with the one last installed, not with the one
// before the pull: an install that failed is tried again in the next cycle,
// though that cycle's pull brings nothing new. The checkout is taken to be
// installed for the lockfile it holds when the run starts, as it must be for
// the run to have started at all.

import { firstLine } from "./retry.mts";
import { host } from "./stack.mts";

export const LOCKFILE = "package-lock.json";

const INSTALL = ["npm", "install"] as const;

// Run once: an install is not a request to GitHub, so not tried again here.
const ONCE = { attempts: 1, pauseMs: 0 };

// The lockfile's blob at HEAD, or "" when there is none.
const lockfile = async (): Promise<string> => {
  const result = await host("git", ["rev-parse", "--verify", "--quiet", `HEAD:${LOCKFILE}`], ONCE);
  return result.ok ? result.stdout : "";
};

const lastLine = (text: string): string =>
  firstLine(
    text
      .split("\n")
      .map((line) => line.trim())
      .filter(Boolean)
      .reverse()
      .join("\n"),
  );

// Returns what to call after each pull: it installs the packages when the
// checkout's lockfile differs from the one last installed, and returns the
// line that says so, or undefined when nothing was installed. An install that
// fails throws, with npm's last line, so the cycle fails as landing does.
export const installer = async (): Promise<() => Promise<string | undefined>> => {
  let installed = await lockfile();
  return async () => {
    const now = await lockfile();
    if (now === installed) return undefined;
    const [command, ...args] = INSTALL;
    const result = await host(command, args, ONCE);
    if (!result.ok) {
      throw new Error(
        `${LOCKFILE} changed, and ${INSTALL.join(" ")} failed: ${lastLine(result.stderr) || lastLine(result.stdout)}`,
      );
    }
    installed = now;
    return `  ${LOCKFILE} changed with the pull: installed the checkout's packages (${INSTALL.join(" ")}): ${lastLine(result.stdout) || "done"}.`;
  };
};
