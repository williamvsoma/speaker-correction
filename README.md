# Speaker correction

Status: building starts. The specification is being broken into issues ([ADR 0001](docs/adr/0001-building-starts-with-an-offline-python-system.md)).

Last updated 2026-12-04, twenty-first round

## The idea

For the proof of concept, the corrector runs on the connected computer. It changes the digital signal before it reaches the audio interface, so that what arrives at the listener's head matches the original signal as closely as the speakers and the room allow. A physical box can come later.

The correction is learned from recordings. We play audio, record it with a measurement mic at the listening position, and minimise the sample-by-sample error between what was sent and what arrived.

## Design in brief

- The project asks whether neural networks can improve correction beyond what a linear system achieves. The linear corrector is the baseline.
- Four linear filters correct the room first. A neural stage then corrects each speaker from its full signal, cross-feed included. Both speakers pass separately through the same network. A [sum test](GLOSSARY.md#sum-test) on real recordings decides whether to add William's joint module.
- The linear filters handle everything a speaker and a room do that is linear: frequency response, phase, group delay, reflections and time alignment.
- The neural stages handle distortion that depends on the signal and level at each speaker.
- Run in simulation first. Then train through a model of the speakers and room fitted to real recordings. The loss compares samples at several mic positions inside the volume where the listener will sit.
- An [effort penalty](GLOSSARY.md#effort-penalty) caps boost and leaves nulls alone. Reserve headroom and check each processed file before it plays.
- The proof of concept processes files ahead of time and starts with 250 ms of lookahead. Set the real-time limit when real-time playback is built.
- Listener preference is a separate equaliser placed before the corrector.
- The offline system is Python. The corrector that runs while music plays is Rust, with a menu-bar icon on macOS that switches it on and off.
- Agents do everything that needs nothing from William. Only the MacBook plays and records.

## Where things are

| File | What it holds |
|---|---|
| [01-idea/goal.md](01-idea/goal.md) | The goal, what success means, scope |
| [01-idea/signal-chain.md](01-idea/signal-chain.md) | The signal path and the names used for each signal |
| [GLOSSARY.md](GLOSSARY.md) | FIR filter, taps, linear and nonlinear, lookahead, and other terms |
| [03-architecture/corrector.md](03-architecture/corrector.md) | The linear and neural parts, and the model choice |
| [03-architecture/cross-feed-cap.md](03-architecture/cross-feed-cap.md) | How the limit on cross-feed is set, enforced and tested |
| [03-architecture/level-limits.md](03-architecture/level-limits.md) | The limits every signal is checked against before it plays, and where their values come from |
| [03-architecture/training.md](03-architecture/training.md) | Target, loss, boost cap, and how to get a gradient through the room |
| [03-architecture/measurement.md](03-architecture/measurement.md) | Rig, mic positions, stimuli, and the repeatability floor |
| [03-architecture/runtime.md](03-architecture/runtime.md) | Latency, compute, hardware and safety |
| [03-architecture/freeze-bundle.md](03-architecture/freeze-bundle.md) | The [freeze bundle](GLOSSARY.md#freeze-bundle): the frozen corrector and its linear comparator as files with their checksums, and `load_frozen_corrector`, the one reference inference path for Stage 6 and Stage 7 |
| [runtime/](runtime/) | The listening-time corrector's Rust workspace ([ADR 0002](docs/adr/0002-rust-corrector-with-a-menu-bar-toggle.md)): `core`, the arithmetic on samples, builds and tests anywhere with no audio device or macOS SDK. `install-rust.sh` installs the Rust that `rust-toolchain.toml` names |
| [runtime/export-format.md](runtime/export-format.md) | The versioned format in which Python hands fitted filters to the Rust corrector, and how to write one (`uv run speaker-correction export-runtime`) |
| [runtime/reference/linear/](runtime/reference/linear/README.md) | The Python system's output that the Rust linear filters are tested against, sample for sample, and how to regenerate it (`uv run speaker-correction runtime-reference`) |
| [runtime/reference/timing/](runtime/reference/timing/README.md) | The same for the lookahead and the time alignment: cases with zero and positive lookahead and each speaker delayed in turn, the delay, startup and valid span each speaker's drive has, written by the same command |
| [runtime/reference/streaming/](runtime/reference/streaming/README.md) | The same for block processing: one input through four paths of unequal length, impulses on both sides of block boundaries, and the whole-file output of it and its tail, for the core fed by a device callback |
| [runtime/reference/speaker-gain/](runtime/reference/speaker-gain/README.md) | The same for the [speaker gains](GLOSSARY.md#speaker-gain) (P-30): the corrector's output with unequal gains around a stand-in residual, so where the multiplication and the division sit shows, and the linear drive a zero residual must leave |
| [runtime/reference/bypass/](runtime/reference/bypass/README.md) | The same for the on and off control: one volume-adjusted input, its corrected and uncorrected (bypass) output, and a stream switched off and on again at block boundaries |
| [runtime/reference/recent-power/](runtime/reference/recent-power/README.md) | The same for the power history: an input whose two channels differ, each speaker's [running average](GLOSSARY.md#running-average) of recent power as the Python corrector passes it to the residual, and the output of a stand-in residual that uses it |
| [runtime/reference/precheck/sustained/](runtime/reference/precheck/sustained/README.md) | The same for the sustained part of the [pre-check](03-architecture/level-limits.md#the-check): candidate spans whose two speakers' signals differ, with rests between them, and the Python playback check's verdict, maxima and [playback history](GLOSSARY.md#playback-history) after each, against fixture limits |
| [runtime/reference/output-check/nonfinite/](runtime/reference/output-check/nonfinite/README.md) | The same for the output check's nonfinite branch (P-22): a stand-in residual that turns NaN, +inf or -inf on either speaker, and the checked stream, each faulted block uncorrected and the corrector rerun from its reset state after it |
| [runtime/reference/precheck/true-peak/](runtime/reference/precheck/true-peak/README.md) | The same for the [true-peak](GLOSSARY.md#true-peak) pre-check on the live stream (P-35): a safe signal, a stored sample above full scale, an overshoot between the frames either side of a block boundary and a loud tone refused where a cut to silence would overshoot, with Python's true peak and verdict per channel, which the Rust `TruePeakCheck` must match over any partition into blocks while holding the stream back 64 frames and letting out nothing, cut included, above full scale |
| [runtime/reference/export-linear/](runtime/reference/export-linear/README.md) | The same for a loaded export: the generated Stage 1 linear fit as `export-runtime` writes it, a held-out input and Python's output, which the Rust loader (`LinearExport`) must reproduce in blocks after every check of the format |
| [results/runtime-output-check/](results/runtime-output-check/proposal.md) | The runaway branch of the output check (P-22): the proposed ratio, duration and quiet-input handling, pending William's approval, their evidence on generated signals (`result.json`, written by `uv run speaker-correction runaway-evidence`) and `policy.toml`, the file the Rust check loads once approved |
| [rig/README.md](rig/README.md) | What each file in `rig/` is for, and the table of every key in `rig/measured.toml` with its unit, meaning, how it is measured and the issue that commits it: the names code reads ([ADR 0003](docs/adr/0003-who-does-what.md)) |
| [rig/measured.toml](rig/measured.toml) | Numbers measured on the rig, each committed by the issue that measures it ([ADR 0003](docs/adr/0003-who-does-what.md)) |
| [rig/stop-rule.md](rig/stop-rule.md) | The stop rule's level measures, window, expected ranges, reaction time and trials (D-29, P-35), with `rig/stop-rule-evidence.py`, which prints its generated evidence. Pending until William approves it |
| [rig/first-tests.md](rig/first-tests.md) | A log of the first tests on the rig (2026-12-05 and 2026-12-06), made with scratch scripts before the macOS audio device exists: levels at the seat, the full-scale estimate, timing and what is still unsettled. It commits no key to `rig/measured.toml` |
| [rig/takes.toml](rig/takes.toml) | The [take manifest](GLOSSARY.md#take-manifest): every take's ID, FLAC path in `~/data/speaker-correction/`, checksum, position, level, day, stimulus and portion ([ADR 0004](docs/adr/0004-recordings-and-training-runs.md)) |
| [rig/sync-takes.sh](rig/sync-takes.sh) | Copies `~/data/speaker-correction/` between the MacBook and the desktop with `rsync` over SSH, either way (`rig/sync-takes.sh DESKTOP to-desktop` or `to-macbook`); deletes nothing and leaves `rig/takes.toml` to Git ([ADR 0004](docs/adr/0004-recordings-and-training-runs.md)) |
| [docs/agents/job-runner.md](docs/agents/job-runner.md) | How an experiment is queued (`experiments/<name>/job.toml`), how the job runner on the desktop serves the queue one job at a time and commits each result, how to start and stop it and see its state, how William runs one by hand on the MacBook, and how a collection session pauses it and holds the MacBook quiet ([ADR 0004](docs/adr/0004-recordings-and-training-runs.md)) |
| [docs/adr/decisions.md](docs/adr/decisions.md) | Agreed, on the table and rejected |
| [docs/adr/](docs/adr/) | Numbered ADRs: decisions made from the twenty-first round on |
| [04-decisions/open-questions.md](04-decisions/open-questions.md) | Questions that still need an answer, and how each gets one |
| [04-decisions/assumptions.md](04-decisions/assumptions.md) | What the design takes as true without having checked |
| [04-decisions/not-yet-considered.md](04-decisions/not-yet-considered.md) | Topics we have not discussed |
| [04-decisions/spec-review.md](04-decisions/spec-review.md) | The independent review and Claude's view of each finding |
| [05-plan/roadmap.md](05-plan/roadmap.md) | Stages, each with an exit test |
| [05-plan/risks.md](05-plan/risks.md) | What could make this fail |
| [05-plan/at-home-checklist.md](05-plan/at-home-checklist.md) | Things to check on the rig at home |
| [05-plan/build-checklist.md](05-plan/build-checklist.md) | Things to do and check when building |
| [05-plan/experiment-design/](05-plan/experiment-design/) | The experiment design, fixed before any tuning: [portions](05-plan/experiment-design/portions.md) of training, validation and locked test data, the [target and error measure](05-plan/experiment-design/target.md) every method is scored with, and the [recording plan](05-plan/experiment-design/recording-plan.md) of mic positions, takes and days |
| [05-plan/setup-guide.md](05-plan/setup-guide.md) | How to set up speakers, interface, mics and room for measuring |
| [06-research/](06-research/) | Background research with sources; written by a research agent |

## Identifiers

Items are numbered so files can refer to each other.

- `D-xx` and `P-xx` are labels. Each item’s current status is the section it sits in in [decisions.md](docs/adr/decisions.md).
- `R-xx`: considered and rejected.
- `Q-xx`: question, including closed questions kept for reference.
- `A-xx`: assumption.
- `N-xx`: not yet considered.
- `H1` to `H4`: hypotheses to test.

When something changes, update [docs/adr/decisions.md](docs/adr/decisions.md) first, then the file that describes the design.

## Changes

- Twenty-first round, 2026-12-04. Building starts. Agreed the Python offline system, the Rust corrector with a menu-bar toggle, who does which issue, where recordings live and how training runs ([ADRs 0001 to 0004](docs/adr/)).
- Twentieth round, 2026-12-04. William confirmed the AudioBox iTwo and M7 and reported no audible increase in hiss at maximum interface output. Agreed the knob positions and 250 ms starting lookahead. Measuring SPL at the seat is the main at-home step left.
- Nineteenth round, 2026-12-04. Retired three dormant proposals and agreed four procedure proposals. Sorted the rest as waiting for an experiment or the rig. Agreed to allow generous lookahead for the proof of concept.
- Eighteenth round, 2026-12-04. William accepted the remaining proposals from the review as a package. The specification is ready to break into issues, starting with the experiment design and checks on what the rig can resolve.
- Seventeenth round, 2026-12-04. Proposed setting the boost cap from measured headroom and running once with a large allowed boost to see whether the cap matters. That proposal was still on the table. Agreed to follow the speakers’ own bass roll-off in the target, measured from close-up recordings of each woofer and port.
- Sixteenth round, 2026-12-04. The different-day test reflects the goal. Agreed to reject files above full scale, train with sounds that distinguish left and right, judge neural gain by statistical significance, and strengthen the linear baseline. Agreed on the stereo target and how to count and report the gain. Measure the separate driver paths before deciding whether to change the model.
- Fifteenth round, 2026-12-04. Agreed the split test with a control, the per-speaker gain number and how data is held out. An independent review found the spec ready to break into issues and raised fifteen points. The [review note](04-decisions/spec-review.md) records each with Claude's view.
- Fourteenth round, 2026-12-04. Agreed on linear room correction first, a shared network run separately for each speaker, and the sum test for adding a joint module. Agreed to train through a model fitted to recordings and use headroom and file peak checks in the proof of concept.
- Thirteenth round, 2026-12-04. Agreed the starting level limits until measurements on William's own music replace them. Gathered the at-home and build-time to-dos into two checklists.
- Twelfth round, 2026-12-04. Agreed that the playback function checks every signal before it plays: its peak against full scale, and its sustained level against what the loudest music reaches. Added a [level limits](03-architecture/level-limits.md) note with the exact check and starting values, which William had yet to read at that round. Kept the mic-based stop rule alongside the new check. Agreed on Remote Control for reaching William.
- Eleventh round, 2026-12-04. Agreed that an [agent](GLOSSARY.md#agent) runs data collection with William out of the room, that the computer's own speakers are muted during collection, and a stop rule on mic level. Dropped the fixed list of test sounds. Kept one open proposal for a limit on sustained level.
- Tenth round, 2026-12-04. Agreed to run the comparison on pre-processed files and keep the corrector and virtual device separate. Recorded William's plan for an [agent](GLOSSARY.md#agent) to run data collection unattended, with Claude's proposals to isolate the interface and fix the list of test sounds.
- Ninth round, 2026-12-04. Agreed the output check. Proposed running the comparison on files processed ahead of time. Explained how reflections affect the cross-feed limit and what is parked about its lower edge.
- Eighth round, 2026-12-04. Added a setup guide for the room. Agreed that the gain setting is the guard against an accidental full-scale signal and that only the corrector plays to the interface; rejected a separate software ceiling. Narrowed the remaining guard proposal to an output check. Agreed that cross paths are not built above the limit and accepted the short listening test if needed. Parked the room-based lower edge and recorded the level discussion.
- Seventh round, 2026-12-04. Added an at-home checklist and proposed guards against an accidental full-scale signal. Replaced the limiter threshold search with a level check up to a chosen ceiling and agreed a hearing-safety rule. Agreed the cross-feed upper limit and to run the sensitivity check before any listening test, which is now a five-minute version.
- Sixth round, 2026-12-04. Set the proof-of-concept runtime, gain, limiter and sample rate. Updated cross-feed, drift and mic phase plans and kept measurement to the upright seat.

- Fifth round, 2026-12-04. Recorded the hardware on hand and the agreements on cross-feed, mic timing and the masking experiment. Added proposals for gain and the two chair settings.
- Fourth round, 2026-12-04. Clarified what the corrector does and recorded the new training, level and measurement proposals.
- Third round, 2026-12-04. Updated decision status, architecture options, measurement, training and evaluation.
