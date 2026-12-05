# Reference files: the linear filters

The Rust corrector is tested against these files, sample for sample ([ADR 0002](../../../docs/adr/0002-rust-corrector-with-a-menu-bar-toggle.md#decision)). The Python system wrote them and stays the reference. They are for tests and are never played.

## Fixtures

Each folder is one fixture: an input, a four-path filter (D-14), and the Python system's output for them.

| Folder | Active paths | Input, 2,112 frames at 48 kHz |
|---|---|---|
| `left_to_left/` | left_to_left: 48 distinct seeded taps (seed 333), peaking at +0.8 on tap 8 (the lookahead) | Left: an impulse of 0.5 at frame 0, silence to frame 63, then seeded white noise (RMS 0.1) from frame 64. Right: seeded white noise throughout. |
| `right_to_right/` | right_to_right: 48 distinct seeded taps (seed 3340), peaking at −0.6 on tap 8, with no tap in common with left_to_left | Right-only. Right: an impulse of 0.5 at frame 0, silence to frame 63, then seeded white noise (RMS 0.1, seed 3341) from frame 64. Left: silent. |
| `left_to_right/` | left_to_right: 48 distinct seeded taps (seed 335), peaking later, at −0.6 on tap 14, with no tap in common with left_to_left | Left-only. Left: the `left_to_left` fixture's left channel. Right: silent. |
| `right_to_left/` | right_to_left: 48 distinct seeded taps (seed 336), peaking later still, at +0.6 on tap 20, with no tap in common with any other path | Right-only. Right: the `right_to_right` fixture's right channel. Left: silent. |
| `combined/` | all four paths at once, with the taps above | Left: the `left_to_left` fixture's left channel. Right: the `right_to_right` fixture's right channel. |

The paths not active are 48 zero taps each.

The impulse shows the tap order and scaling, and where each path's contribution goes: the output on the path's speaker channel starts with the taps, halved, then silence until the noise starts. In `left_to_left/` the right input is not silent, so a leak from a path that should be zero would show in the right output. In `right_to_right/` the left output must stay silent, so the new path's output must land on the right. In `left_to_right/` the left output must stay silent too: the cross path's response must reach the right output and nothing the left. In `right_to_left/` the right output must stay silent: that cross path's response must reach the left output and nothing the right. `combined/` checks that the paths run together, those meeting at each speaker adding.

## What each folder holds

| File | What it holds |
|---|---|
| `input.f32` | The fixed generated stereo input. |
| `left_to_left.f32`, `right_to_right.f32`, `left_to_right.f32`, `right_to_left.f32` | The four paths' taps, one path each, `w0` first. |
| `expected.f32` | The Python system's output for the input: `apply_linear` through the four filters, the left and right speaker drives. |
| `metadata.json` | The same facts, read by the tests: the fixture's name, sample format, layout, channels, frames, taps, which paths are active, seeds, peaks, how each input channel is made, lookahead, alignment and tolerance. |

## Representation

- **Samples:** 32-bit IEEE floats, little-endian, full scale at 1.0, no header.
- **Channel order:** interleaved frames, left then right, in `input.f32` and `expected.f32`. The tap files hold one path each, `w0` first.
- **Alignment:** output frame n answers to input frame n, from frame 0. The time alignment is (0, 0). The lookahead (8 samples) is the filter's own convention: output sample n answers to the target's moment n − 8. It does not shift the files.
- **Rounding:** the input and the taps are rounded to float32 first. The expected output is computed in float64 from those exact values and rounded to float32 once.

## Tolerance

A Rust output sample matches when it is within 1e-6 of the expected one, absolute, at full scale 1.0: about −120 dBFS, under one step of a 24-bit converter. Both channels of every fixture are compared. The Rust stereo FIR in `runtime/core` (`StereoFir`) sums the paths meeting at each speaker in float64 and rounds once, so in practice it lands within 1e-16.

## Regenerate

```
uv run speaker-correction runtime-reference
```

It writes every file here except this one. `tests/test_runtime_reference.py`, part of `npm run check`, generates the files afresh and fails if any committed one is stale. The expected output may differ only by the last float32 bit, as FFT rounding can differ between machines. The Rust test is `runtime/core/tests/reference_linear.rs`. It runs the stereo FIR (`StereoFir`) over each fixture's input in uneven blocks. On a mismatch it names the fixture, the channel and the sample.

The generator runs the pre-check ([level-limits.md](../../../03-architecture/level-limits.md#the-check), P-27) on every fixture's input and expected output. If any fails it, nothing is written.
