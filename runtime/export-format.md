# The runtime export format, version 1

How the Python system hands fitted values to the listening-time corrector in Rust ([ADR 0002](../docs/adr/0002-rust-corrector-with-a-menu-bar-toggle.md)). Training and fitting stay in Python. The Rust corrector reads an export and runs exactly what was fitted. Version 1 carries the linear form: the four [linear](../GLOSSARY.md#linear) paths (D-14), their [lookahead and lookback](../GLOSSARY.md#lookback-and-lookahead) (D-07) and each speaker's [time alignment](../GLOSSARY.md#time-alignment) (D-05). It reserves a section for the [residual](../GLOSSARY.md#residual).

The writer and the reference reader are `src/speaker_correction/runtime_export.py`. Its round-trip tests are `tests/test_runtime_export.py`. The Rust reader is `LinearExport` in `runtime/core/src/export.rs` (see [Reading one in Rust](#reading-one-in-rust)).

## Making one

```
uv run speaker-correction export-runtime [--output-dir <folder>] [--seed <n>] [--seconds <s>] [--lookahead-ms <ms>] [--lookback-ms <ms>] [--room-length-s <s>]
```

This fits the four paths to two generated rooms on a generated stereo input. The speakers are aligned first from the rooms' travel delays. The command writes the export into `.runs/runtime-export/` at the top of the checkout, which Git does not track, or into `--output-dir`. It overwrites the export's files there. It then reads the export back, and checks that the taps are identical and that `apply_linear` gives the same drives sample for sample on a held-out generated input. The defaults are 1 s of input, 5 ms of lookahead, 5 ms of lookback and rooms 20 ms long, which fit in seconds on a CPU. An alignment greater than the lookahead is refused by the fit, so a pair of rooms far apart needs more lookahead.

From Python:

- `export_linear(filters, folder, configuration=...)` writes any fitted `LinearFilters`.
- `export_linear_baseline(baseline, folder)` hands over the frozen linear-only baseline (P-32), a `TunedLinearBaseline` or `LinearBaseline`. Its chosen lookback, lookahead and smoothing are added to the configuration, with `"corrector": "linear-only baseline"`.
- `export_corrector(corrector, folder)` hands over the chosen corrector, a `joint_training.Corrector`. It writes its trained linear paths and names its residual (see [The residual](#the-residual)), with `"corrector": "joint"` in the configuration.
- `read_runtime_export(folder)` reads an export as the runtime is to read it, with every check below.

## The folder

| File | Holds |
|---|---|
| `export.json` | The manifest: everything below except the taps |
| `left_to_left.f64`, `right_to_right.f64`, `left_to_right.f64`, `right_to_left.f64` | Each path's taps |

## Rate, channels and paths

- `sample_rate`: the rate the filters were fitted at, in Hz, a whole number. The runtime refuses an export at any other rate than the one it runs at. It does not resample.
- `channels`: always `["left", "right"]`. It is the order of the input channels and of the speakers.
- `paths`: the four paths, always in this order:

| Order | `name` | `input` | `speaker` |
|---|---|---|---|
| 1 | `left_to_left` | left | left |
| 2 | `right_to_right` | right | right |
| 3 | `left_to_right` | left | right |
| 4 | `right_to_left` | right | left |

Each entry also gives `file` (the name above with `.f64`), `taps` (how many) and `sha256` (the file's SHA-256, lower-case hexadecimal).

The drives, before alignment, are:

```
left drive  = left_to_left * left input + right_to_left * right input
right drive = right_to_right * right input + left_to_right * left input
```

`*` is causal convolution from rest. The two paths into one speaker are summed before any rounding, as the Python reference sums them in float64.

## Coefficients

- `coefficients`: always `{"type": "float64", "byte_order": "little-endian"}`.
- Each path's file holds its taps as IEEE 754 float64, little-endian, tap 0 first, with nothing before or after. The file is exactly `8 * taps` bytes.
- The values are the fitted ones, unrounded, so reading them back gives the fit exactly. A runtime that filters in float32 rounds each tap once, after reading. Its output is then compared with the Python reference within a stated tolerance (as in [runtime/reference/linear/](reference/linear/README.md)).
- The paths may differ in length. Every path starts at the same moment: tap 0 of each is at offset `-lookahead`. A shorter path ends earlier.

## Timing and alignment

`timing` holds:

- `lookahead`: whole samples. Tap `k` of every path sits at offset `k - lookahead` from the target's moment. Taps before `lookahead` see future input, and taps after it see past input ([corrector.md](../03-architecture/corrector.md#linear-part)). It is under the longest path's length.
- `lookback`: whole samples, the longest path's length minus 1 minus `lookahead`.
- `lookahead_ms`, `lookback_ms`: the same at `sample_rate`, for reading only.
- `alignment`: `{"left": a, "right": b}`, whole samples from 0. Each speaker's drive is delayed by its own amount after the filters. The nearer speaker is delayed so that both speakers' direct sound arrives together at the reference position (D-05, [Time alignment](../03-architecture/corrector.md#time-alignment)). The fit refuses an alignment greater than the lookahead.

The convention is `apply_linear`'s. With the input starting at frame 0 from silence, drive frame `n` of speaker `s` is the filters' output for input frames up to `n - alignment[s]`, delayed by `alignment[s]`. The first `alignment[s]` frames of that drive are silent. The drive answers to the target's moment `n - lookahead`: the target is the input delayed by the travel time plus the lookahead (P-33). So the corrector delays the music by `lookahead` samples ([latency](../GLOSSARY.md#latency)). The runtime does not shift the files or trim the lookahead away.

## Configuration identity

- `configuration`: a JSON object naming what produced the fit, enough to make it again. For the generated fit it gives the seeds, lengths, rate and regularisation. For the baseline it gives the chosen setting.
- `configuration_id`: `"sha256:"` followed by the SHA-256 of the configuration's canonical JSON. The canonical JSON has its keys sorted, `","` and `":"` as separators with no spaces, no NaN or infinity, and UTF-8 encoding. Two exports with the same identity came from the same configuration. The identity does not cover the taps, which have their own `sha256`.

## The residual

- `kind`: `"linear"` when the export is the linear form alone, `"corrector"` when a residual follows the linear form.
- `residual`: `null` for `"linear"`. For `"corrector"` it is an object with:
  - `kind`: the candidate's name in `joint_training.RESIDUALS`, such as `"tcn"` or `"polynomial"`.
  - `architecture`: the candidate and its settings, as the candidate names them.
  - `context`: how many past samples its correction sees, or `null` when unbounded.
  - `parameters`: `speaker_gains` (left, right) and `power_time_constant_s`, from around the residual (P-30).
  - `weights`: `null` in version 1, which defines no format for the weights. A later version gives their files here.
  - `weights_sha256`: identifies the trained weights. It is the SHA-256 over each entry of the residual's state, in order: its name in UTF-8, then its values as little-endian float64.

A reader that runs the linear form only refuses an export naming a residual. It does not play the linear part without the residual.

## What a reader checks

It refuses the export, and plays nothing from it, when any of these fails:

1. `format` is `"speaker-correction runtime export"` and `version` is `1`. A higher version is refused, not guessed at.
2. `coefficients` and `channels` are as above, and `sample_rate` is a whole number above 0.
3. `kind` is `"linear"` with a `null` residual, or `"corrector"` with a residual the reader can run.
4. `configuration_id` is the identity of `configuration`.
5. The paths are the four above, in order, each file present, matching its `sha256` and holding `8 * taps` bytes of finite values.
6. `lookahead` is a whole number from 0 and under the longest path's length, `lookback` agrees with the taps, and `alignment` gives left and right as whole numbers from 0.

## Reading one in Rust

`LinearExport::read(sample_rate, file)` in the Rust core reads an export of the linear form for a runtime running at `sample_rate` Hz. `file` gives a file of the export by name (`export.json`, then the four tap files), or `None` when it is missing; the core reads no folder itself, so the layer around it decides where an export lives. It is asked only for the names above.

It makes every check of the list before it builds anything, and adds the runtime's own: the export's `sample_rate` must be the rate the runtime runs at, each tap must stay finite once rounded to a 32-bit float, and each speaker's `alignment` must be at most the `lookahead`, the bound the fit keeps to, so that every delay and delay line stays shorter than the longest path. A refusal (`ExportRefused`) says which check failed (`Refusal`: format, version, sample rate, residual, configuration, path, coefficients or timing) and what was found. An export of kind `corrector` is refused.

What it read is visible to the caller before and while the filters run: `configuration_id()` (recomputed from the configuration, as Python's canonical JSON), each path's `sha256()` (recomputed from its file), `sample_rate()`, `lookahead()`, `lookback()`, `alignment()`, `delays()` and `latency()`, the lookahead plus the larger alignment in samples. `filters()` builds the four paths, each tap rounded once to float32, with the export's lookahead and alignment, as `LinearFilters`. The test that loads a generated export and matches Python's output sample for sample is [runtime/reference/export-linear/](reference/export-linear/README.md).

## Versions

| Version | Change |
|---|---|
| 1 | The linear form: four float64 paths, lookahead, lookback, alignment, configuration identity, and the residual section reserved |

A change a version 1 reader would misread raises the version. Keys a reader does not know, such as `about`, are notes and can be ignored.
