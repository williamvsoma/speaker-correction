# Reference files: block processing

The Rust corrector is tested against these files, sample for sample ([ADR 0002](../../../docs/adr/0002-rust-corrector-with-a-menu-bar-toggle.md#decision)). The [timing cases](../timing/README.md) show where the [lookahead](../../../GLOSSARY.md#lookback-and-lookahead) and the [time alignment](../../../GLOSSARY.md#time-alignment) put each sample. This reference shows that the core gives the Python system's whole-file output when a device callback feeds it in blocks: each filter's history and the alignment's held samples carry over from one call to the next, from the startup to the end of a finite input, with no gap and no sample twice. The Python system wrote the files and stays the reference. They are for tests and are never played.

## The filters

The four filters (D-14), all active, share a lookahead of 6 samples but end at unequal offsets from the target's moment:

| Path | Taps | Offsets |
|---|---|---|
| `left_to_left` | 47 | −6 to 40 |
| `right_to_right` | 30 | −6 to 23 |
| `left_to_right` | 18 | −6 to 11 |
| `right_to_left` | 38 | −6 to 31 |

The alignment is found as the fit finds it, from first arrivals of 120 (left) and 116 (right): the right speaker is nearer and its drive is delayed by 4. So the delays, lookahead + alignment, are 6 (left) and 10 (right), and the latency is 10.

## The input

2,900 frames at 48 kHz:

- seeded white noise (RMS 0.1) on both channels from frame 0 to 448, so the startup is tested with signal;
- an impulse of 0.5 on the left at frame 959 and on the right at 960;
- an impulse of 0.5 on the right at frame 1919 and on the left at 1920;
- seeded white noise on both channels from frame 2048 to the end.

Frames 960 and 1920 start a block for every block size the tests use (64, 192 and 480), so each pair of impulses sits on both sides of a block boundary. The input ends inside a block for each of them (20 frames into the last), and for the changing partition (1, 64, 333, 7, 480, 2, 128, 5, taken in turn).

## The expected output

`apply_linear` of the input followed by 10 frames of silence (the tail, the latency): 2,910 frames per speaker, every frame a stream from rest emits for the input and the tail.

- **Rust output origin:** Rust output frame n, streamed from rest from input frame 0, is drive frame n.
- **Delay:** speaker s's drive frame n answers to the target's moment n − delay[s].
- **Startup:** speaker s's first alignment[s] frames are silent, whatever the input.
- **Valid span:** speaker s's drive frames from delay[s] to 2,900 + delay[s] answer to the target's moments 0 to 2,900, each once. The tail is what brings the input's last moments out.
- **Reset:** a core put back to rest starts again at drive frame 0, with the same startup.

## What the folder holds

The files of the linear reference, in its representation (32-bit little-endian floats, full scale 1.0, interleaved frames left then right, expected output computed in float64 and rounded once): `input.f32`, the four paths' taps (`w0` first), `expected.f32` and `metadata.json`, which records the paths' lengths and offsets, arrival times, alignment, delays, latency, tail, emitted frames, origin, startup, valid spans, block sizes, partition, boundaries, impulses and tolerance.

A Rust output sample matches when it is within 1e-6 of the expected one, absolute, at full scale 1.0.

## Regenerate

```
uv run speaker-correction runtime-reference
```

It writes every file here except this one, and the linear and timing references. `tests/test_runtime_streaming.py`, part of `npm run check`, generates the files afresh and fails if any committed one is stale. The Rust test is `runtime/core/tests/reference_streaming.rs`.

The generator runs the pre-check ([level-limits.md](../../../03-architecture/level-limits.md#the-check), P-27) on the input and the expected output. If either fails it, nothing is written.
