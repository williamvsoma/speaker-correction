# The freeze bundle

When the final choices are frozen (D-31), the chosen corrector and the linear filters it is compared against are written as one folder, the [freeze bundle](../GLOSSARY.md#freeze-bundle). The Stage 6 parity work ([ADR 0002](../docs/adr/0002-rust-corrector-with-a-menu-bar-toggle.md)) and the Stage 7 renderer (P-24) read it through one Python function, `speaker_correction.frozen_corrector.load_frozen_corrector`. That function is the reference inference path: whatever else runs the corrector must give its output.

The format is Claude's. It is built and tested on generated bundles. The real bundle is written once the choices are frozen.

## Files

| File | What it holds |
|---|---|
| `configuration.json` | The record: the fields below, and each other file's name and SHA-256 |
| `linear-baseline.npz` | The linear-only baseline (P-32): the four paths (`left_to_left`, `right_to_right`, `left_to_right`, `right_to_left`, float64), `lookahead`, `sample_rate` and `alignment`. It has the same form as the Stage 3 baseline's npz (`baseline_bundle`). A corrector started from that baseline gets its npz copied byte for byte |
| `corrector.pt` | The corrector, saved with `torch.save` as two tables. `tensors` holds the corrector's own four linear paths (`linear.<path>`, changed by joint training, D-04), `log_gains` (the logarithm of each [speaker gain](../GLOSSARY.md#speaker-gain), P-30) and the [residual](../GLOSSARY.md#residual)'s weights (`residual.*`), all float64. `settings` holds the sample rate, lookahead, alignment, power time constant and architecture the corrector was saved with. It is read with `weights_only=True`, so it can hold no code |
| `matched-linear.npz` | Optional. Linear filters at the corrector's own sample rate and lookahead, in the same form as `linear-baseline.npz`. The linear-only baseline may use a longer lookahead than the corrector (D-33, Q-28); these filters give Stage 7 a linear comparison at the corrector's timing |

## `configuration.json`

| Field | Meaning |
|---|---|
| `format`, `version` | `"speaker-correction freeze bundle"`, `1` |
| `files` | `linear_baseline`, `corrector` and `matched_linear`, each `{"file", "sha256"}` with the SHA-256 of the file's bytes in lowercase hex. `matched_linear` is `null` when there is none. The file names are fixed |
| `sample_rate` | The corrector's sample rate in Hz (D-23) |
| `effective_lookahead` | `{"samples", "ms"}`: the corrector's lookahead, the linear filters' (D-07, D-33). The residual is causal, so it adds none |
| `lookback` | The corrector's lookback in samples: its longest path's taps less the lookahead and one |
| `alignment` | Each speaker's delay in samples after the filters, left then right (D-05) |
| `model` | `kind` (a `joint_training.RESIDUALS` key, such as `tcn` or `polynomial`), `context_samples` (or `null`), `options` (the constructor's settings, such as the TCN's `channels`) and `architecture` (the name the built network gives itself). `build_residual` records the first three |
| `weights` | `shared` (one network for both speakers, D-30) or `split` (a copy each, P-29) |
| `speaker_gains` | The two speaker gains, left then right (P-30) |
| `recent_power` | `time_constant_s`, the power history's time constant, and `reset`: `each-input-from-silence`. Each speaker's [running average](../GLOSSARY.md#running-average) and the residual's state start from silence at the start of every input. The runtime also resets both when its output check fires ([runtime.md](runtime.md#safety)) |
| `joint_module` | William's joint module (D-14): `null` while there is none |
| `caps` | `cross_feed`: the [cross-feed](../GLOSSARY.md#cross-feed) cap training held the linear filters within, or `null` for none. When present, it is the `cross_feed_cap` preset and geometry (`mode`, `bass_cap_db`, `bass_edge_hz`, `distance_m`, `cube_m`, `speaker_angle_deg`, `speed_of_sound_m_s`) and the enforcement `tolerance` (D-18, D-25, D-26). `boost`: the [effort penalty](../GLOSSARY.md#effort-penalty) that caps boost, `effort_lambda` and `effort_filter` (P-01) |
| `linear_comparator` | Which linear filters Stage 7 compares the corrector against: `linear-baseline` or `matched-linear` |
| `baseline_sha256` | The SHA-256 of the frozen baseline npz the corrector started from (P-05), or `null`. When set, it is `linear-baseline.npz`'s |

## Loading

`load_frozen_corrector(path)` returns a `FrozenCorrector`. Its `corrector` goes to `apply_corrector` and its `linear_comparator` to `apply_linear`. It also holds `linear_baseline`, `matched_linear` and the `configuration`. The function refuses the bundle (`FreezeRefused`) when:

- a file is missing, or a file's SHA-256 is not the one `configuration.json` gives;
- `configuration.json` is not JSON, has another format or version, or lacks a field or holds a malformed one;
- a component cannot be loaded: an npz that is not the four paths and their timing as plain arrays, or a `corrector.pt` that is not plain float64 tensors that fit the configured model exactly;
- the configuration names something not built yet: `split` weights, a joint module, another `reset`, or a model kind `build_residual` does not know;
- the parts disagree: the checkpoint's settings and the configuration, the gains, the lookback, the baseline the corrector started from, or matched linear filters at another sample rate or lookahead;
- a linear filter in the bundle is beyond the recorded cross-feed cap.

`write_freeze_bundle(corrector, linear_baseline, folder, ...)` writes a bundle and applies the same checks before it writes anything.

## Playback

Nothing in the loader plays. `FrozenCorrector.render(x, "corrector" | "linear", limits=..., state=...)` gives the corrector's or the comparator's output for an input. It runs that output through the [pre-check](level-limits.md#the-check) on its floating-point samples first (`processed_output.check_processed_output`, P-01, P-27). Its `for_playback()` returns the samples only when they pass. The playback program still checks again against the [playback history](../GLOSSARY.md#playback-history) at the moment it plays.
