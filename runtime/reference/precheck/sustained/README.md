# Reference files: the sustained pre-check

The Rust core's sustained pre-check is tested against these files ([ADR 0002](../../../../docs/adr/0002-rust-corrector-with-a-menu-bar-toggle.md#decision)). Before a span of samples is eligible for playback, each speaker's signal passes the sustained part of the [pre-check](../../../../03-architecture/level-limits.md#the-check) (P-27, P-28): split at 2.6 kHz, each band squared and passed through a fast (0.8 s) and a slow (20 s) [running average](../../../../GLOSSARY.md#running-average), the highest value of each against its limit. The averages carry on from the [playback history](../../../../GLOSSARY.md#playback-history) and fall during a rest. Only what plays is added to it, so a refused span leaves it as it was. The Python playback check (`precheck.precheck`, `sustained.measure_sustained`, `sustained.rest`) wrote the files and stays the reference. They are for tests and are never played.

## What is fixed

The limits are fixture values, not the starting values, and nothing here reads `rig/measured.toml`:

| | Fast | Slow |
|---|---:|---:|
| Woofer band | −13 dBFS | −25.5 dBFS |
| Tweeter band | −24.5 dBFS | −37 dBFS |

The steps, in order, from a cold history at 48 kHz:

| Step | Left | Right | Python verdict |
|---|---|---|---|
| left alone, 2,400 frames | noise RMS 0.05 | silence | plays (right reads −∞) |
| warm, 9,600 | 300 Hz, peak 0.5 | 8 kHz, peak 0.08, and noise RMS 0.01 | plays |
| short rest, 2,400 | | | |
| woofer fast refused, 4,800 | silence | 250 Hz, peak 0.95 | refused: right woofer fast |
| after the refusal, 4,800 | 300 Hz, peak 0.5 | 250 Hz, peak 0.6 | plays, from the history before the refused span (from its projection it would be refused) |
| long rest, 30 s | | | |
| tweeter fast refused, 2,400 | 9 kHz, peak 0.37 | 400 Hz, peak 0.3 | refused: left tweeter fast |
| silence, 2,400 | silence | silence | plays |
| slow first, 9,600 | 200 Hz, peak 0.6 | 6 kHz, peak 0.17 | plays |
| two-second rest | | | |
| slow refused, 9,600 | the same | the same | refused: left woofer slow, right tweeter slow |

Each of the four limits refuses a candidate, on the left or the right speaker. The long rest is longer than the second the rest runs through the crossover filters, so the averages' closed-form fall is used; the short rest is not. Every finite maximum stands at least 0.1 dB from its limit, so a difference within the tolerance never changes a verdict.

## What the folder holds

- `input.f32`: the candidates' samples one after another (45,600 frames), 32-bit little-endian floats, full scale 1.0, interleaved frames left then right. The Python check reads these float32 samples.
- `steps.tsv`: a header line, then one tab-separated line per step: its name, kind (`candidate` or `rest`), start frame in the input, frames, verdict (`yes`/`no`), failures (`speaker:band:average`, `;` between them, or `none`), each speaker's four maxima in dBFS (`-inf` for a speaker that has heard only silence), then each speaker's four averages after the step as mean squares. A refused candidate's averages after are the ones before it. Floats are written so they read back exactly.
- `metadata.json`: the steps' signals, the crossover's two second-order sections and the two averages' fractions as the Python check builds them, the time constants, the limits and the tolerances.

A Rust maximum matches when it is within 1e-6 dB of the Python one (both −∞ for silence). A Rust average after a step matches when it is within 1e-9 of the Python one, relative.

## Regenerate

```
uv run speaker-correction runtime-reference
```

It writes every file here except this one, and the other references. `tests/test_runtime_sustained.py`, part of `npm run check`, generates the files afresh and fails if any committed one is stale. If a step failed a peak limit, or a maximum came within 0.1 dB of its limit, nothing is written. The Rust tests are `runtime/core/tests/reference_sustained.rs` and `runtime/core/tests/sustained_check.rs`.
