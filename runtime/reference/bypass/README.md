# Reference files: bypass

The Rust corrector is tested against these files, sample for sample ([ADR 0002](../../../docs/adr/0002-rust-corrector-with-a-menu-bar-toggle.md#decision)). The menu-bar toggle switches the correction on and off while the stereo stream stays open: off means [bypass](../../../03-architecture/runtime.md#safety), not silence, and William uses it when reclined (R-15). This reference shows what bypass plays, where its samples sit against the corrected output, and what a stream switched off and on again gives. The Python system wrote the files and stays the reference. They are for tests and are never played.

## The input

2,900 frames at 48 kHz: seeded white noise (RMS 0.2) on both channels, the source, through a digital volume of −6 dB, rounded to 32-bit floats. Volume comes before the corrector ([D-21](../../../01-idea/signal-chain.md#when-listening)), so this plain volume-adjusted input is what the corrector reads.

## The filters

The [streaming reference's](../streaming/README.md) four paths, all active and of unequal length, with a lookahead of 6 and the fit's alignment of (0, 4): delays of 6 (left) and 10 (right), a latency of 10.

## The outputs

Each holds the input followed by 10 frames of silence (the tail, the latency): 2,910 frames per speaker. Frame n is drive frame n of a stream from rest.

- `expected.f32`, **corrected**: `apply_linear` of the four paths with the alignment. Speaker s's drive frame n answers to the target's moment n − delay[s].
- `bypass.f32`, **uncorrected**: each channel to its own speaker, delayed by the lookahead (6) and nothing more, no path across and no alignment. Speaker s's drive frame n is input frame n − 6 of its own channel, bit for bit; the first 6 frames are silent. This is the Python system's own bypass, `no_stereo_correction(lookahead)`, as the scoring uses it.
- `switched.f32`: a stream switched **off** at drive frame 960 and **on** again at 1920: `expected` for frames 0 to 959, `bypass` for 960 to 1919, `expected` from 1920.

## The switch

- **When it takes effect.** At the next block boundary: a switch requested between two blocks applies to the whole of the next block, from its first drive frame. A block is never half corrected. 960 and 1920 start a block for block sizes 64, 192 and 480; with other sizes the switch lands on the first block starting at or after the frame it was asked for.
- **No block omitted or repeated.** The stream keeps running through the switch: every drive frame is emitted once, in order, whether on or off.
- **The filters keep running in bypass.** Their history and the alignment's held samples stay current, so the first corrected block after switching on is the whole-file corrected output, with no new startup.
- **Alignment with the corrected output.** Bypass has the lookahead's delay on both speakers; corrected speaker s has the lookahead plus its alignment. So at the off switch, speaker s jumps from the moment n − delay[s] to n − 6: the left (alignment 0) carries on with no jump; the right (alignment 4) leaves out 4 moments of the input, 83 µs. At the on switch the right plays those 4 moments again. Each switch also changes what each speaker plays from corrected to plain, so it may click; a fade is not part of this.
- **The output check.** Every block, on or off, gives the uncorrected signal for its drive frames beside the output, as `bypass.f32` holds it. The output check (P-22) compares the output with it and falls back to it.

## What the folder holds

`input.f32`, the four paths' taps (`w0` first), `expected.f32`, `bypass.f32`, `switched.f32` and `metadata.json`, in the linear reference's representation (32-bit little-endian floats, full scale 1.0, interleaved frames left then right, the corrected output computed in float64 and rounded once). A Rust output sample matches when it is within 1e-6 of the expected one; bypass samples match bit for bit.

## Regenerate

```
uv run speaker-correction runtime-reference
```

It writes every file here except this one, and the linear, timing and streaming references. `tests/test_runtime_bypass.py`, part of `npm run check`, generates the files afresh and fails if any committed one is stale. The Rust test is `runtime/core/tests/reference_bypass.rs`.

The generator runs the pre-check ([level-limits.md](../../../03-architecture/level-limits.md#the-check), P-27) on the input and every output. If any fails it, nothing is written.
