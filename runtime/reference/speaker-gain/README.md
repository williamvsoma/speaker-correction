# Reference files: speaker gain

The Rust corrector is tested against these files, sample for sample ([ADR 0002](../../../docs/adr/0002-rust-corrector-with-a-menu-bar-toggle.md#decision)). They show that the core puts the [speaker gain](../../../GLOSSARY.md#speaker-gain) where the Python system does (P-30): each speaker's full linear drive v, cross-feed included (D-14), is multiplied by that speaker's gain g on the way into the shared [residual](../../../GLOSSARY.md#residual), and the residual's correction is divided by the same gain on the way out and added to v:

```
drive = v + residual(g·v) / g, each speaker on its own
```

No network has been chosen yet, so the residual is a deterministic stand-in. The Python system wrote the files and stays the reference. They are for tests and are never played.

## The gains and the stand-in

| | Left | Right |
|---|---|---|
| Speaker gain | 0.625 | 1.75 |

The gains are unequal, neither is 1, and neither is the other's inverse.

The stand-in is the polynomial candidate of `joint_training` (`PolynomialResidual`) with coefficients 0.5 and −0.75: its correction of a gain-scaled drive u is 0.5·u² − 0.75·u³. It has no memory and does not use the power history. Being nonlinear, it makes the gain's placement observable: each speaker's correction is 0.5·g·v² − 0.75·g²·v³, which changes, by more than a thousand times the tolerance on each speaker, when the gain is left out, applied on one side only, inverted, divided twice, taken from the other speaker, or when the residual is fed, or its correction added to, the direct paths alone.

## The linear part

The [streaming reference](../streaming/README.md)'s: the same input (seeded noise, impulses either side of block boundaries, 2,900 frames), the same four active paths of unequal length sharing a lookahead of 6, and the fit's alignment (0, 4), so the delays are 6 and 10 and the latency 10. Where the left impulse at frame 959 reaches the right speaker through the cross path alone (drive frame 963), the right speaker's correction is still there.

## What the folder holds

The files of the linear reference, in its representation (32-bit little-endian floats, full scale 1.0, interleaved frames left then right, outputs computed in float64 and rounded once):

- `input.f32` and the four paths' taps (`w0` first);
- `linear.f32`: `apply_linear` of the input followed by 10 frames of silence (the tail, the latency), 2,910 frames. It equals the streaming reference's expected output. It is what a zero residual must leave on both sides;
- `expected.f32`: `apply_corrector` of the same, from a corrector built by `initialize_corrector` with these gains and the stand-in;
- `metadata.json`: the gains, the stand-in's coefficients, the lookahead, alignment, delays, latency, tail, emitted frames and tolerance.

A Rust output sample matches when it is within 1e-6 of the expected one, absolute, at full scale 1.0.

## Regenerate

```
uv run speaker-correction runtime-reference
```

It writes every file here except this one, and the linear, timing and streaming references. `tests/test_runtime_speaker_gain.py`, part of `npm run check`, generates the files afresh and fails if any committed one is stale. The Rust test is `runtime/core/tests/reference_speaker_gain.rs`.

The generator runs the pre-check ([level-limits.md](../../../03-architecture/level-limits.md#the-check), P-27) on the input, the linear output and the expected output. If any fails it, nothing is written.
