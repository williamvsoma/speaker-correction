# Reference files: a loaded export

The Rust corrector is tested against these files, sample for sample ([ADR 0002](../../../docs/adr/0002-rust-corrector-with-a-menu-bar-toggle.md#decision)). The other references give the core its taps as files written for the test. This one gives it a real runtime export in the [format](../../export-format.md) Python hands fitted filters over in, and shows that the Rust loader reads it as the runtime would and that the filters it builds give the Python system's output. The Python system wrote the files and stays the reference. They are for tests and are never played.

## The export

`export/` is exactly what `uv run speaker-correction export-runtime` writes with its defaults: the four [linear](../../../GLOSSARY.md#linear) paths (D-14) that the Stage 1 pipeline fits (`fit_linear`) to two generated rooms on a generated stereo input, the speakers aligned first from the rooms' travel delays (D-05). `runtime_export.fit_generated(seed=0)` makes it, and `export_linear` writes it: `export.json` and one float64 file per path.

| | |
|---|---|
| Sample rate | 48 kHz |
| Taps per path | 481 |
| [Lookahead and lookback](../../../GLOSSARY.md#lookback-and-lookahead) | 240 and 240 samples (5 ms each) |
| [Time alignment](../../../GLOSSARY.md#time-alignment) | left 0, right 27 samples |
| Delays (lookahead + alignment) | left 240, right 267 samples |
| [Latency](../../../GLOSSARY.md#latency) from the filters | 267 samples (5.56 ms) |

Both cross paths are strong: `left_to_right` peaks at −0.367 and `right_to_left` at +0.419. `metadata.json` gives the configuration identity.

## The input and the expected output

- `input.f32`: 4,800 frames (0.1 s) of independent seeded white noise on each channel (seed 342, which the fit never saw), RMS 0.05. White noise has much of its energy in the tweeter band, and at RMS 0.1 the output fails the tweeter's fast sustained limit by about 1.5 dB, so the level is half that.
- `expected.f32`: `apply_linear` of the input followed by 267 frames of silence (the tail, the latency), with the exported float64 taps, rounded to float32 once: 5,067 frames, every drive frame a stream from rest emits. The first `alignment` frames of each speaker are silent.
- `metadata.json`: the rate, timing, delays, latency, tail, emitted frames, the configuration identity, the block sizes the test uses, and the tolerance.

Samples are 32-bit little-endian floats, full scale 1.0, interleaved frames left then right, as in the [linear reference](../linear/README.md).

The Rust core filters in float32: it rounds each exported tap once on load. That moves the output by at most 2.0e-8 here (`float32_taps_difference`). A Rust output sample matches when it is within 1e-6 of the expected one, absolute, at full scale 1.0.

## What the Rust test checks

`runtime/core/tests/reference_export_linear.rs` loads `export/` with `LinearExport::read` at 48 kHz, and checks:

- the loaded rate, lookahead, lookback, alignment, delays, latency and configuration identity are the export's and the metadata's, each path's SHA-256 is its file's, and the filters it builds report the same timing;
- every emitted sample of both speakers matches `expected.f32` in blocks of 64, 192 and 480, sample by sample, in one block and in a changing partition (1, 64, 333, 7, 480, 2, 128, 5);
- each check of the format refuses a broken copy of the export, changed in memory, before any filter is built: unsupported format versions, another format or coefficient type, another rate than the runtime's, a residual named, a configuration that is not its identity's, missing, reordered or malformed paths and tap files, taps that are not finite (as float64 or as float32), and invalid lookahead, lookback or alignment.

## Regenerate

```
uv run speaker-correction runtime-reference
```

It writes every file here except this one, and the other references. `tests/test_runtime_export_reference.py`, part of `npm run check`, generates the files afresh and fails if any committed one is stale. The fit's last bits can differ between machines, so the taps are compared within 1e-9 and the expected output within the last float32 bit.

The generator runs the pre-check ([level-limits.md](../../../03-architecture/level-limits.md#the-check), P-27) on the input and the expected output. If either fails it, nothing is written.
