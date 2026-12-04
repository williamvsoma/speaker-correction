// Everything a run prints is also kept in one log file beside the agents'
// logs, so it survives the run. Each run adds to the same file, under a line
// with the time it started. Colours and other terminal escapes are left out
// of the file.

import { appendFileSync, mkdirSync } from "node:fs";
import { dirname } from "node:path";

type Printer = { write: NodeJS.WriteStream["write"] };

const ESCAPES = /\u001b\[[0-?]*[ -/]*[@-~]|\u001b\][^\u0007]*\u0007/g;

// From now on, what is written to stdout and stderr is also appended to
// `path`. Written synchronously, so nothing printed is lost when the run
// stops.
export const keepRunLog = (
  path: string,
  startedAt: Date,
  printers: { stdout: Printer; stderr: Printer } = process,
): void => {
  mkdirSync(dirname(path), { recursive: true });
  appendFileSync(path, `\n##### Run started ${startedAt.toISOString()} #####\n`);
  for (const printer of [printers.stdout, printers.stderr]) {
    const write = printer.write.bind(printer);
    printer.write = ((chunk: string | Uint8Array, ...rest: unknown[]) => {
      try {
        appendFileSync(path, String(typeof chunk === "string" ? chunk : Buffer.from(chunk)).replace(ESCAPES, ""));
      } catch {
        // A log that cannot be written does not stop the run.
      }
      return (write as (...args: unknown[]) => boolean)(chunk, ...rest);
    }) as NodeJS.WriteStream["write"];
  }
};
