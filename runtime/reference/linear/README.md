# Reference files: the linear filters

The Rust corrector is tested against these files, sample for sample ([ADR 0002](../../../docs/adr/0002-rust-corrector-with-a-menu-bar-toggle.md#decision)). The Python system wrote them and stays the reference. They are for tests and are never played.

## What they hold

| File | What it holds |
|---|---|
| `input.f32` | A fixed generated stereo input, 2,112 frames at 48 kHz. Left: an impulse of 0.5 at frame 0, silence to frame 63, then seeded white noise (RMS 0.1) from frame 64. Right: seeded white noise throughout. |
| `left_to_left.f32` | The one active path of the four-path filter fixture (D-14): 48 distinct seeded taps, `w0` first, peaking at tap 8 (the lookahead). |
| `right_to_right.f32`, `left_to_right.f32`, `right_to_left.f32` | The other three paths: 48 zero taps each. |
| `expected.f32` | The Python system's output for the input: `apply_linear` through the four filters, the left and right speaker drives. |
| `metadata.json` | The same facts, read by the tests: sample format, layout, channels, frames, taps, seeds, lookahead, alignment and tolerance. |

The impulse shows the tap order and scaling: the left output's first 48 samples are the taps, halved, then silence until the noise starts. The right input is not silent, so a leak from a path that should be zero would show in the left output.

## Representation

- **Samples:** 32-bit IEEE floats, little-endian, full scale at 1.0, no header.
- **Channel order:** interleaved frames, left then right, in `input.f32` and `expected.f32`. The tap files hold one path each, `w0` first.
- **Alignment:** output frame n answers to input frame n, from frame 0. The time alignment is (0, 0). The lookahead (8 samples) is the filter's own convention: output sample n answers to the target's moment n − 8. It does not shift the files.
- **Rounding:** the input and the taps are rounded to float32 first. The expected output is computed in float64 from those exact values and rounded to float32 once.

## Tolerance

A Rust output sample matches when it is within 1e-6 of the expected one, absolute, at full scale 1.0: about −120 dBFS, under one step of a 24-bit converter. The Rust filter in `runtime/core` sums in float64 and rounds once, so in practice it lands within 1e-16.

## Regenerate

```
uv run speaker-correction runtime-reference
```

It writes every file here except this one. `tests/test_runtime_reference.py`, part of `npm run check`, generates the files afresh and fails if any committed one is stale. The expected output may differ only by the last float32 bit, as FFT rounding can differ between machines. The Rust test is `runtime/core/tests/reference_linear.rs`. On a mismatch it names the channel and the sample.

The generator runs the pre-check ([level-limits.md](../../../03-architecture/level-limits.md#the-check), P-27) on the input and the expected output. If either fails it, nothing is written.
