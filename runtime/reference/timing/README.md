# Reference files: lookahead and time alignment

The Rust corrector is tested against these files, sample for sample ([ADR 0002](../../../docs/adr/0002-rust-corrector-with-a-menu-bar-toggle.md#decision)). The [linear reference](../linear/README.md) checks the four filters' arithmetic with no alignment. These cases check the timing: where the [lookahead](../../../GLOSSARY.md#lookback-and-lookahead) (D-07, D-33) and the [time alignment](../../../GLOSSARY.md#time-alignment) (D-05) put each sample. They prove the timing before the listening lookahead is chosen (Q-28). The Python system wrote them and stays the reference. They are for tests and are never played.

## Cases

Each folder is one case: the four filters (D-14), all active, with their own lookahead and lookback, and a time alignment, with the Python system's output for one stereo input.

| Folder | Lookahead | Lookback | First arrivals (left, right) | Alignment (left, right) | Delays (left, right) |
|---|---|---|---|---|---|
| `zero_lookahead/` | 0 | 31 | 120, 120 | 0, 0 | 0, 0 |
| `left_delayed/` | 9 | 31 | 113, 120 | 7, 0 | 16, 9 |
| `right_delayed/` | 9 | 19 | 120, 115 | 0, 5 | 9, 14 |

All counts are samples at 48 kHz. Between `zero_lookahead/` and `left_delayed/` only the lookahead changes; between `left_delayed/` and `right_delayed/` only the lookback (and the alignment) does. In `left_delayed/` the left speaker is nearer and its drive is delayed; in `right_delayed/` the right one is.

The alignment is found as the fit finds it: `estimate_arrival_times` on generated solo takes with these first arrivals, each followed by a stronger reflection, then `align_speakers`. As in `fit_linear`, no alignment delay is beyond the lookahead, so the zero-lookahead case has none.

The input, 2,304 frames: the left an impulse of 0.5 at frame 0, the right an impulse of 0.5 at frame 128, each ringing out in silence, then seeded white noise (RMS 0.1) on both channels from frame 256.

## Timing

- **Offsets:** tap k of every path sits at offset k − lookahead from the target's moment. Negative offsets are the lookahead, positive ones the lookback.
- **Alignment:** each speaker's drive is delayed by its alignment after the filters, once.
- **Delay:** speaker s's drive sample n answers to the target's moment n − delay[s], where delay[s] = lookahead + alignment[s].
- **Python span:** `apply_linear`'s drives cover frames 0 to 2,304, cut to the input's length.
- **Rust output origin:** Rust output frame n, streamed from rest from input frame 0, is drive frame n.
- **Startup:** speaker s's first alignment[s] drive samples are silent, whatever the input.
- **Valid span:** speaker s's drive frames from delay[s] to the end answer to the target's moments 0 to 2,304 − delay[s].

Each impulse gives each path's taps, halved, on its speaker, from the impulse's frame plus that speaker's alignment; the tap at the target's moment lands at the impulse plus the speaker's delay. An alignment applied twice, or not at all, moves them.

## What each folder holds

The files of the linear reference, in its representation (32-bit little-endian floats, full scale 1.0, interleaved frames left then right, expected output computed in float64 and rounded once):

| File | What it holds |
|---|---|
| `input.f32` | The stereo input, the same in every case. |
| `left_to_left.f32`, `right_to_right.f32`, `left_to_right.f32`, `right_to_left.f32` | The four paths' taps, lookahead + lookback + 1 each, `w0` first. |
| `expected.f32` | `apply_linear` of the input through the four filters, the alignment applied: the left and right speaker drives. |
| `metadata.json` | The case, lookahead, lookback, offsets, arrival times, alignment, delays, Python span, Rust output origin, startup, valid span and tolerance. |

## Tolerance

A Rust output sample matches when it is within 1e-6 of the expected one, absolute, at full scale 1.0. Every sample of both channels of every case is compared.

## Regenerate

```
uv run speaker-correction runtime-reference
```

It writes every file here except this one, and the linear reference. `tests/test_runtime_timing.py`, part of `npm run check`, generates the files afresh and fails if any committed one is stale. The Rust test is `runtime/core/tests/reference_timing.rs`. It runs `LinearFilters` in `runtime/core` over each case's input in uneven blocks.

The generator runs the pre-check ([level-limits.md](../../../03-architecture/level-limits.md#the-check), P-27) on every case's input and expected output. If any fails it, nothing is written.
