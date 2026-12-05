import { expect, test } from "vitest";
import { macMounts } from "../sandboxes.mts";

test("on macOS a sandbox can read the run's own pyproject.toml but not write it", () => {
  const mounts = macMounts("/run/checkout", "/private/tmp/sandcastle-claude-501");

  expect(mounts).toContainEqual({
    hostPath: "/run/checkout/pyproject.toml",
    sandboxPath: "/run/checkout/pyproject.toml",
    readonly: true,
  });
});

test("on macOS a sandbox can write Claude Code's working directory", () => {
  const mounts = macMounts("/run/checkout", "/private/tmp/sandcastle-claude-501");

  expect(mounts).toContainEqual({
    hostPath: "/private/tmp/sandcastle-claude-501",
    sandboxPath: "/private/tmp/sandcastle-claude-501",
  });
});
