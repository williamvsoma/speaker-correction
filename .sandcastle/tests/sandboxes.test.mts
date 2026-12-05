import { expect, test } from "vitest";
import { macMounts, setUpSandboxes } from "../sandboxes.mts";

test("a sandbox installs the Rust that the Rust workspace names, once the project has one", () => {
  const commands = setUpSandboxes().installHooks.sandbox.onSandboxReady.map((hook) => hook.command);

  expect(commands).toContain("if [ -f runtime/install-rust.sh ]; then sh runtime/install-rust.sh; fi");
});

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
