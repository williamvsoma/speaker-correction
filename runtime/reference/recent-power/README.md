# Reference files: recent power

The Rust corrector is tested against these files, sample for sample ([ADR 0002](../../../docs/adr/0002-rust-corrector-with-a-menu-bar-toggle.md#decision)). They show that the core gives each speaker's call to the shared [residual](../../../GLOSSARY.md#residual) the power history the Python system gives it: a [running average](../../../GLOSSARY.md#running-average) of recent power, the stand-in for voice-coil temperature ([corrector.md](../../../03-architecture/corrector.md#inputs)). Each speaker has its own, taken of its own drive after the [speaker gain](../../../GLOSSARY.md#speaker-gain):

```
u = g·v
p[n] = p[n−1] + a·(u[n]² − p[n−1]),   a = 1 − exp(−1 / (time constant × sample rate))
drive = v + residual(u, p) / g, each speaker on its own
```

p[n] includes the present sample. Both histories start cold, at 0, at the start of the stream, are carried from one block to the next, and a reset returns both to 0. The Python system wrote the files and stays the reference. They are for tests and are never played.

## What is fixed

| | Left | Right |
|---|---|---|
| Speaker gain | 0.625 | 1.75 |
| Input | noise RMS 0.2 at frames 0 to 1,599, silence to 3,199, noise RMS 0.05 to the end | silence to 799, noise RMS 0.08 at 800 to 2,399, noise RMS 0.25 at 2,400 to 3,999, then silence |

- The power time constant is 4 ms (192 samples at 48 kHz, a = 0.005195), so both histories rise and fall many times in the input's 0.1 s. The corrector's starting value, 0.8 s, would hardly move in that time.
- The two channels differ in level and timing, and each speaker's power leads the other's somewhere by more than ten times. A history shared by the two speakers, one taken of the drive before the gain or with the gain twice, the root mean square in place of the mean square, the other speaker's gain, another sample rate, or the previous frame's power all move a power by more than 100 times its tolerance on each speaker (`tests/test_runtime_recent_power.py`).
- The linear part is the [streaming reference](../streaming/README.md)'s four paths, lookahead 6 and alignment (0, 4), so each speaker's drive, and its power, holds cross-feed. The delays are 6 and 10, the latency 10.
- The stand-in residual uses the power: its correction of a gain-scaled drive u with power p is 2·u·p, so drive = v + 2·v·p. Its largest correction is 0.009 on the left and 0.11 on the right.

## What the folder holds

The files of the linear reference, in its representation (32-bit little-endian floats, full scale 1.0, interleaved frames left then right, computed in float64 and rounded once):

- `input.f32` (4,800 frames) and the four paths' taps (`w0` first);
- `power.f32`: the Python feature sequences, each speaker's power as the Python corrector (`initialize_corrector` with these gains and time constant) passes it to the residual, caught at the call, for every drive frame of the input followed by 10 frames of silence (the tail), 4,810 frames;
- `expected.f32`: that corrector's output, `apply_corrector`, with the stand-in, for the same frames;
- `metadata.json`: the gains, the time constant and the fraction a, the input's stretches and seeds, the stand-in's coefficient, the lookahead, alignment, delays, latency, tail, emitted frames, a changing block partition and the tolerances.

A Rust output sample matches when it is within 1e-6 of the expected one, absolute, at full scale 1.0. A Rust power matches when it is within 1e-5 of the Python one, relative to the larger of that power and 1e-6: Rust takes the power of its float32 linear drive, Python of the unrounded one.

## Regenerate

```
uv run speaker-correction runtime-reference
```

It writes every file here except this one, and the other references. `tests/test_runtime_recent_power.py`, part of `npm run check`, generates the files afresh and fails if any committed one is stale. The Rust test is `runtime/core/tests/reference_recent_power.rs`.

The generator runs the pre-check ([level-limits.md](../../../03-architecture/level-limits.md#the-check), P-27) on the input and the expected output. If either fails it, nothing is written.
