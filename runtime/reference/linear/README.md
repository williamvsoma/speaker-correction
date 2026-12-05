# Reference files: the linear filters

The Rust corrector is tested against these files, sample for sample ([ADR 0002](../../../docs/adr/0002-rust-corrector-with-a-menu-bar-toggle.md#decision)). The Python system wrote them and stays the reference. They are for tests and are never played.

## The fixtures

Each fixture is one folder of the same files, for one set of active paths of the four linear filters (D-14).

| Folder | Active paths | Input | What it shows |
|---|---|---|---|
| this folder | `left_to_left` | stereo | The direct left path. The right input is noise, so a leak from a path that should be zero would show. |
| `left_to_right/` | `left_to_right` | left only, the right silent | The left-to-right cross path, through a filter of its own: its response reaches the right output, and nothing reaches the left. |
| `combined/` | `left_to_left`, `left_to_right` | stereo | Every path supported so far together, each with the same taps as in its own fixture. |

## What each folder holds

| File | What it holds |
|---|---|
| `input.f32` | A fixed generated stereo input, 2,112 frames at 48 kHz. Left: an impulse of 0.5 at frame 0, silence to frame 63, then seeded white noise (RMS 0.1) from frame 64. Right: seeded white noise throughout, or silence in `left_to_right/`. The left channel is the same in every fixture. |
| `left_to_left.f32`, `right_to_right.f32`, `left_to_right.f32`, `right_to_left.f32` | The four-path filter fixture (D-14), 48 taps each, `w0` first. An active path has distinct seeded taps of its own; the others are zeros. `left_to_left` (seed 333) peaks at tap 8 (the lookahead) at 0.8. `left_to_right` (seed 335) peaks later, at tap 14, inverted, at −0.6, and shares no tap with `left_to_left`, so the two cannot be mistaken for each other. |
| `expected.f32` | The Python system's output for the input: `apply_linear` through the four filters, the left and right speaker drives. |
| `metadata.json` | The same facts, read by the tests: the fixture's name, sample format, layout, channels, frames, taps, seeds, peaks, lookahead, alignment and tolerance. |

The impulse shows the tap order and scaling, and where each path's contribution goes. Each active path's first 48 output samples on its speaker's channel are its taps, halved, then silence until the noise starts. In `left_to_right/` the left output is silent throughout.

## Representation

- **Samples:** 32-bit IEEE floats, little-endian, full scale at 1.0, no header.
- **Channel order:** interleaved frames, left then right, in `input.f32` and `expected.f32`. The tap files hold one path each, `w0` first.
- **Alignment:** output frame n answers to input frame n, from frame 0. The time alignment is (0, 0). The lookahead (8 samples) is the filter's own convention: output sample n answers to the target's moment n − 8. It does not shift the files.
- **Rounding:** the input and the taps are rounded to float32 first. The expected output is computed in float64 from those exact values and rounded to float32 once.

## Tolerance

A Rust output sample matches when it is within 1e-6 of the expected one, absolute, at full scale 1.0: about −120 dBFS, under one step of a 24-bit converter. The Rust stereo FIR in `runtime/core` (`StereoFir`) sums the paths meeting at each speaker in float64 and rounds once, so in practice it lands within 1e-16.

## Regenerate

```
uv run speaker-correction runtime-reference
```

It writes every file here and in the fixture folders, except this one. `tests/test_runtime_reference.py`, part of `npm run check`, generates the files afresh and fails if any committed one is stale. The expected output may differ only by the last float32 bit, as FFT rounding can differ between machines. The Rust test is `runtime/core/tests/reference_linear.rs`. It runs every fixture and compares both channels. On a mismatch it names the fixture, the channel and the sample.

The generator runs the pre-check ([level-limits.md](../../../03-architecture/level-limits.md#the-check), P-27) on every fixture's input and expected output. If any fails it, nothing is written.
