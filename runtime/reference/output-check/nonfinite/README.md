# Reference files: the output check, nonfinite branch

The Rust corrector is tested against these files, sample for sample ([ADR 0002](../../../../docs/adr/0002-rust-corrector-with-a-menu-bar-toggle.md#decision)). They show the first branch of the [output check](../../../../03-architecture/runtime.md#guarding-against-an-accidental-full-scale-signal) (P-22): when a corrected block holds a value that is not a number or is infinite ([NaN and infinity](../../../../GLOSSARY.md#nan-and-infinity)), the block plays uncorrected and the network's memory and recent power start again from rest. The Python system wrote the files and stays the reference (`speaker_correction.runtime_output_check`). They are for tests and are never played.

## The branch

The check runs once per block, on both speakers' corrected samples, after they are rounded to 32-bit floats:

- **All finite**: the block goes out as it is, every sample untouched.
- **Any sample of either speaker not finite**: the whole block, both speakers, is the uncorrected signal for its drive frames, the [bypass](../../bypass/README.md) (each channel delayed by the lookahead, bit for bit). Both speakers' [residual](../../../../GLOSSARY.md#residual) memory and [power history](../../recent-power/README.md) go back to rest, zero. The fault is reported. The linear filters, which hold only the finite input, run on, and the stream goes on with no block left out or repeated.
- **The next block** is corrected again: the corrector rerun from its reset state, the residual and power history starting at the reset frame on the linear drive from there.

Without the reset, a NaN or an infinity stays in a network's memory, and every later block would fault and play uncorrected.

## What is fixed

- The [streaming reference's](../../streaming/README.md) four paths, lookahead 6, alignment (0, 4): delays of 6 and 10, a latency of 10.
- Speaker gains 1.0 (left) and 1.25 (right), a power time constant of 4 ms, as the recent-power reference's.
- The input, 4,800 frames: seeded white noise of RMS 0.02 on both channels, with single spikes of 0.8 on the left at frame 1,100, on the right at 2,540, and on both, the left at 3,900 and the right at 3,930.
- The stand-in residual, the same network for both speakers, each with its own state: a memory m of the gain-scaled drive u, m[n] = 0.99·m[n−1] + 0.01·u[n], and the correction 2·u·p + 0.5·m with the power history p. Wherever |u| reaches 0.4, its memory turns to the fault value, and stays so: NaN and infinity carry through the memory's average. Only the spikes reach it, each on its own speaker: no gain-scaled drive comes within 0.126 of 0.4 (the generator refuses less than 0.05), so the Rust core's 32-bit drive triggers at the same frames.
- Blocks of 240 frames (5 ms). The check acts on whole blocks, so the expected outputs hold for this length.

## What the folder holds

32-bit little-endian floats, full scale 1.0, interleaved frames left then right, computed in 64-bit and rounded once. Each output holds the input followed by 10 frames of silence (the tail): 4,810 frames, frame n being drive frame n of a stream from rest.

- `input.f32` and the four paths' taps;
- `uncorrected.f32`: the bypass of the input;
- `normal.f32`: the Python corrector (`apply_corrector`) with the stand-in that never faults. Every block is finite, so the check leaves it as it is;
- `expected-nan.f32`, `expected-inf.f32`, `expected-neg-inf.f32`: the checked stream for each fault value. The blocks from 960, 2,400 and 3,840 fault (left, right, both); they are `uncorrected.f32`. The corrector resets at 1,200, 2,640 and 4,080, and the blocks from there are the corrector rerun from rest;
- `metadata.json`: the stand-in's settings, the block, each scenario's faults (block, first and end frame, each speaker's count of samples not finite) and the tolerance.

A Rust corrected sample matches when it is within 1e-6 of the expected one, absolute. An uncorrected block matches bit for bit. Before the first fault the checked stream is the normal one, bit for bit.

## Regenerate

```
uv run speaker-correction runtime-reference
```

It writes every file here except this one, and the other references. `tests/test_runtime_output_check.py`, part of `npm run check`, generates the files afresh and fails if any committed one is stale. The Rust test is `runtime/core/tests/reference_output_check.rs`.

The generator runs the pre-check ([level-limits.md](../../../../03-architecture/level-limits.md#the-check), P-27) on the input, the uncorrected, the normal and every expected output. If any fails it, nothing is written.

## Not covered here

The check's other branch, output far louder than the input for more than a moment, is not built. An input that is itself not finite gives an uncorrected block that is not finite either; the corrector's input comes from the virtual device after the volume, and nothing here guards it.
