// Closes the sandboxes of tickets built side by side together, when the last
// of them is done.
//
// Closing a sandbox removes its ticket's worktree, and with it the worktree's
// folder under .git/worktrees. A sandbox made while that folder was there has
// it among its mounts, and on Linux Bubblewrap starts no command in a sandbox
// one of whose mounts is gone: the first ticket to finish would fail every
// ticket still being built ("bwrap: Can't find source path"). Seatbelt on
// macOS does not mind. So no sandbox is closed while another is open.

export type Closing = {
  // A sandbox is about to be made. Said before it is made, since it is made
  // with the mounts of that moment.
  opening(): void;
  // The sandbox is done with (or could not be made: then `close` does
  // nothing). Closes it, and those that waited, once no other is open; until
  // then it only waits. Resolves when it is closed or left waiting.
  done(close: () => Promise<unknown>): Promise<void>;
};

export const closingTogether = (
  say: (line: string) => void = console.error,
): Closing => {
  let open = 0;
  const waiting: (() => Promise<unknown>)[] = [];
  return {
    opening() {
      open += 1;
    },
    async done(close) {
      waiting.push(close);
      open -= 1;
      if (open > 0) return;
      // One that fails to close does not keep the others open.
      for (const next of waiting.splice(0)) {
        try {
          await next();
        } catch (error) {
          say(`  A sandbox could not be closed: ${String(error)}`);
        }
      }
    },
  };
};
