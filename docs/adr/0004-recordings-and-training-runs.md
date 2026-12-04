# 0004: Where recordings live and where training runs

Date: 2026-12-04. Status: agreed by William.

## Context

Recordings are hours of 48 kHz audio and do not fit in the repository. Both the MacBook and the Linux desktop need all of them. The desktop has an RTX 4090. The MacBook is an M5 Max with 128 GB of memory.

A test on the desktop showed that a process inside a Sandcastle sandbox cannot use the GPU. The sandbox gets a fresh `/dev` without the GPU's device files, and binding them in by hand still failed. An agent that prints nothing for ten minutes is also stopped, and its processes end with its ticket.

Training and recording cannot overlap: the fans of either machine would spoil a take.

## Decision

**Recordings.** Store every take as lossless FLAC, so both machines hold the same samples bit for bit. Keep them in `~/data/speaker-correction/` on each machine, outside the repository. Copy between the machines with `rsync` over SSH. A [take manifest](../../GLOSSARY.md#take-manifest) in the repository lists every take with its checksum, mic position, level, day, stimulus and portion: training, validation or locked test (D-31). The data folder is mounted read-only into the sandboxes.

**Training runs.** A [job runner](../../GLOSSARY.md#job-runner) on the Linux host owns the GPU. An agent's issue writes the experiment script and its configuration, proves it on a tiny CPU run, and ends. The runner executes the queued experiment outside the sandbox and commits the result file. The issue that reads the result names that file, and Sandcastle holds it until the file exists. The runner starts with one job at a time. An early issue measures how much GPU memory a run uses, and the limit is raised from that.

William can start the same experiment by hand on the MacBook with the same command.

**Quiet.** Nothing trains on either machine while a take is recorded. Before the first take of a session, the collection program pauses the job runner and Sandcastle on the desktop over SSH, and resumes them when the session ends. If it cannot confirm the pause, it asks William, who is there for the session anyway. There is no check on recorded silence for now. The repeatability floor will show whether background noise needs one.

## Consequences

- No agent waits on a training run.
- Sharing the GPU is one setting in the runner.
- No issue an agent works depends on a file that is missing from the repository: recordings are named through the manifest, results through `results/`.
