import { defineConfig } from "vitest/config";

export default defineConfig({
  test: {
    root: import.meta.dirname,
    include: ["tests/**/*.test.mts"],
    // The tests run git in throwaway repositories by changing the working
    // directory, which worker threads may not do; child processes may.
    pool: "forks",
    testTimeout: 30_000,
  },
});
