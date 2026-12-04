// GitHub sometimes answers with a server error or not at all, and a moment
// later answers as usual. Such an answer is tried again wherever Sandcastle
// talks to GitHub: in the commands it runs on the host (stack.mts), and in the
// commands that fill in an agent's prompt (restarting, below). Any other
// error (not found, not allowed, a refused merge) is reported at once.

import { setTimeout as sleep } from "node:timers/promises";

export type Retry = { attempts: number; pauseMs: number };

// How many times a request to GitHub is made in all, and the pause between.
export const GITHUB_RETRY: Retry = { attempts: 5, pauseMs: 10_000 };

// Whether GitHub's answer is a server error (5xx) or a timeout, as gh, git
// and Sandcastle's prompt expansion word them.
export const passesByItself = (answer: string): boolean =>
  /\b(?:HTTP|status code:?|returned error:)\s*5\d\d\b/i.test(answer) ||
  /\b5\d\d (?:Internal Server Error|Bad Gateway|Service Unavailable|Gateway Time-?out)\b/i.test(answer) ||
  /timed out|timeout|deadline exceeded|ETIMEDOUT|ECONNRESET/i.test(answer);

export const firstLine = (text: string): string => text.split("\n")[0] ?? "";

// Sandcastle fills in an agent's prompt before the agent starts, by running
// the commands written in it. When one fails or hangs, the run throws one of
// these, and the agent has done nothing.
const promptNotFilledByGitHub = (message: string): boolean =>
  /Shell expression `[^`]*` timed out/.test(message) ||
  (/Command `[^`]*` exited with code/.test(message) && passesByItself(message));

// Runs an agent, and starts it again while its prompt could not be filled in
// because GitHub failed.
export const restarting = async <T,>(
  name: string,
  run: () => Promise<T>,
  retry: Retry = GITHUB_RETRY,
): Promise<T> => {
  for (let attempt = 1; ; attempt++) {
    try {
      return await run();
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      if (!promptNotFilledByGitHub(message)) throw error;
      if (attempt >= retry.attempts) {
        throw new Error(
          `${name}: started ${attempt} times, and GitHub failed each time: ${message}`,
          { cause: error },
        );
      }
      console.log(
        `  ${name}: GitHub failed while filling in the prompt (${firstLine(message)}); starting again, attempt ${attempt + 1}/${retry.attempts}`,
      );
      await sleep(retry.pauseMs);
    }
  }
};
