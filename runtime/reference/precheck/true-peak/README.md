# Reference files: the true-peak pre-check on the block path

The Rust core's `TruePeakCheck` is tested against these files ([ADR 0002](../../../../docs/adr/0002-rust-corrector-with-a-menu-bar-toggle.md#decision)). They hold Python's [true peak](../../../../GLOSSARY.md#true-peak) and verdict for each channel of three signals, so the check that runs on the live stream, block by block, gives the answer the [pre-check](../../../../03-architecture/level-limits.md#the-check) gives a whole file (P-27, P-35). Applying it on the live path is proposed as P-42 ([decisions](../../../../docs/adr/decisions.md#waiting-for-discussion)). The Python system wrote the files and stays the reference (`speaker_correction.runtime_true_peak`, `speaker_correction.true_peak`). They are for tests and are never played: two of the three fail the pre-check on purpose.

## Why the stream is held back

A converter does not play the stored samples as steps. It reconstructs a smooth waveform through them, and that waveform can rise between two samples above both. The waveform between frame n and frame n + 1 depends on the samples on both sides, up to 64 frames later in Python's reconstruction. An overshoot just before a block boundary is therefore not in the block alone: the next block decides it.

So the check holds each channel back by 64 frames (1.3 ms at 48 kHz). When frame n + 64 has arrived, the waveform up to frame n + 1 is final, whatever comes later, and is read as `true_peak` reads it: at the stored sample and at each sixteenth between it and the next. Frame n is then **verified**. It **passes** if no point read up to there, on either channel, is above full scale or not a number. Only a passed frame leaves the check, unchanged. From the first refused frame on, both channels leave as silence until the check is reset. The 64 frames add to the runtime latency ([runtime.md](../../../../03-architecture/runtime.md#latency)).

## What is fixed

- 2,400 frames at 48 kHz, 32-bit floats, full scale 1.0, interleaved frames left then right.
- Seeded noise of RMS 0.01 on both channels.
- A pulse on each channel: a sinc whose crest falls half-way between frames 1,199 and 1,200, under a cos² taper reaching 32 frames each side. Frame 1,200 is a block boundary of most partitions the tests use, so the crest is between the last frame of one block and the first of the next.

## The scenarios

| File | Left | Right |
|---|---|---|
| `safe.f32` | pulse of 0.9: true peak 0.870, samples up to 0.577. Plays | the same: 0.865, samples up to 0.566. Plays |
| `sample-overshoot.f32` | as safe. Plays | as safe, with frame 1,700 set to 1.06: a stored sample above full scale. Refused from frame 1,699, where the waveform rising to it passes full scale |
| `intersample-overshoot.f32` | pulse of 1.3: true peak 1.261 between frames 1,199 and 1,200, while every stored sample stays below 0.832. Refused from frame 1,199 | as safe. Plays |

`metadata.json` holds, for each scenario and channel, Python's `true_peak`, the sample peak, the verdict, the first refused frame, and the frames that pass once the scenario and 128 frames of silence after it (the tail) have been fed. The generator checks the verdicts against the pre-check (`precheck`): the safe scenario must pass, and each overshoot must be refused on its full-scale limits only, on its own channel. Every true peak is at least 0.001 from full scale. If any of that fails, nothing is written.

## How Rust matches

The scenario and its tail are fed in blocks of 1, 7, 64, 240, 256, 1,200 and the whole stream, and in the changing partitions 1, 63, 240, 997 and 1,199, 2, 500. For every partition:

- each channel's peak estimate is within 1e-9 of Python's true peak, absolute;
- each channel's verdict and first refused frame are Python's, exactly, and so are the frames that pass;
- after every block, the verified span is 64 frames behind what has arrived, and the passed span is never past it;
- every output frame is the input 64 frames earlier, bit for bit, while it has passed, and silence before the stream and from the first refused frame on.

Each half of the intersample scenario, either side of frame 1,200, passes on its own: the overshoot is in neither block alone.

## Regenerate

```
uv run speaker-correction runtime-reference
```

It writes every file here except this one, and the other references. `tests/test_runtime_true_peak.py`, part of `npm run check`, generates the files afresh and fails if any committed one is stale. The Rust test is `runtime/core/tests/reference_true_peak.rs`.

## Not covered here

The sustained limits on the live path: the check here is the true peak (and so the sample peak) only. What plays in place of a refused stream, and how a refusal is shown and cleared, is the Core Audio layer's, which is not built.
