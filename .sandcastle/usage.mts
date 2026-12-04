// Reads how much of the Claude subscription's 5-hour and weekly windows is
// left, so the main loop can stop picking up tickets before they run dry.
//
// Anthropic reports both windows in the rate-limit headers of every response,
// so this sends one single-token request to the smallest model and reads them.

import { readFileSync } from "node:fs";
import { parseEnv } from "node:util";

const PROBE_MODEL = "claude-haiku-5-5";
const WINDOWS = { "5h": "5-hour", "7d": "weekly" } as const;

export type UsageVerdict = { ok: boolean; reason: string };

// The least that must be left of each window, as a fraction (0.2 for 20%).
export type MinRemaining = Record<(typeof WINDOWS)[keyof typeof WINDOWS], number>;

// The fraction of each window still unused, read from response headers.
// Returns undefined for a window the response does not report.
export const remainingByWindow = (
  headers: Headers,
): Record<string, { remaining: number; resetsAt: Date | undefined }> => {
  const result: Record<string, { remaining: number; resetsAt: Date | undefined }> = {};
  for (const [key, name] of Object.entries(WINDOWS)) {
    const used = Number(headers.get(`anthropic-ratelimit-unified-${key}-utilization`) ?? NaN);
    if (Number.isNaN(used)) continue;
    const reset = Number(headers.get(`anthropic-ratelimit-unified-${key}-reset`) ?? NaN);
    result[name] = {
      remaining: 1 - used,
      resetsAt: Number.isNaN(reset) ? undefined : new Date(reset * 1000),
    };
  }
  return result;
};

// Whether a new ticket may start: each window must have at least its own
// `minRemaining` left. Anything that stops the windows from being read counts
// as "no", so a ticket never starts blind.
export const checkUsage = async (
  minRemaining: MinRemaining,
  envFile = ".sandcastle/.env",
): Promise<UsageVerdict> => {
  let token: string | undefined;
  try {
    token = parseEnv(readFileSync(envFile, "utf8")).CLAUDE_CODE_OAUTH_TOKEN;
  } catch {
    return { ok: false, reason: `could not read ${envFile}` };
  }
  if (!token) {
    return { ok: false, reason: `no CLAUDE_CODE_OAUTH_TOKEN in ${envFile}, so the subscription's windows cannot be read` };
  }

  let response: Response;
  try {
    response = await fetch("https://api.anthropic.com/v1/messages", {
      method: "POST",
      headers: {
        Authorization: `Bearer ${token}`,
        "anthropic-beta": "oauth-2025-04-20",
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
      },
      body: JSON.stringify({
        model: PROBE_MODEL,
        max_tokens: 1,
        system: "You are Claude Code, Anthropic's official CLI for Claude.",
        messages: [{ role: "user", content: "hi" }],
      }),
    });
  } catch (error) {
    return { ok: false, reason: `usage check failed: ${String(error)}` };
  }

  const windows = remainingByWindow(response.headers);
  const missing = Object.values(WINDOWS).filter((name) => !(name in windows));
  if (missing.length > 0) {
    return { ok: false, reason: `usage check got HTTP ${response.status} without the ${missing.join(" and ")} window` };
  }

  const percent = (fraction: number) => `${Math.round(fraction * 100)}%`;
  const summary = Object.entries(windows)
    .map(([name, w]) => `${name} window ${percent(w.remaining)} left`)
    .join(", ");
  const minimum = (name: string) => minRemaining[name as keyof MinRemaining];
  const low = Object.entries(windows).filter(([name, w]) => w.remaining < minimum(name));
  if (low.length === 0) return { ok: true, reason: summary };

  const resets = low
    .map(
      ([name, w]) =>
        `${name} under ${percent(minimum(name))}, resets ${w.resetsAt?.toLocaleString() ?? "at an unknown time"}`,
    )
    .join(", ");
  return { ok: false, reason: `${summary}; ${resets}` };
};
