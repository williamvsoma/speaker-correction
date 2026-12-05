import { expect, test } from "vitest";
import { installRust, macMounts, numericThreads, sandboxOptions, setUpSandboxes } from "../sandboxes.mts";

test("a sandbox installs the Rust that the Rust workspace names, once the project has one", () => {
  const commands = setUpSandboxes().installHooks.sandbox.onSandboxReady.map((hook) => hook.command);

  expect(commands).toContain(installRust);
  expect(installRust).toContain("if [ -f runtime/install-rust.sh ]; then ");
  expect(installRust).toContain("sh runtime/install-rust.sh; fi");
});

test("a host's rustup is told not to update itself before it installs a toolchain in a sandbox", () => {
  const disable = installRust.indexOf("rustup set auto-self-update disable");

  expect(disable).toBeGreaterThan(-1);
  expect(disable).toBeLessThan(installRust.indexOf("sh runtime/install-rust.sh"));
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

test("a sandbox's numeric libraries use two threads per process, so checks side by side do not starve each other", () => {
  expect(numericThreads).toEqual({ OMP_NUM_THREADS: "2", OPENBLAS_NUM_THREADS: "2", MKL_NUM_THREADS: "2" });
  expect(sandboxOptions().env).toEqual(numericThreads);
});
