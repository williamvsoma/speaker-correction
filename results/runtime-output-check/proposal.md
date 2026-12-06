# Runaway output: proposed ratio, duration and quiet-input handling

Status: pending William's approval (#360). Proposed by the agent in #359. Nothing here is agreed until William approves it. #361 builds the Rust check from [`policy.toml`](policy.toml) only once its `status` is `"approved"`.

## What is being decided

P-22 settles the rule ([decisions](../../docs/adr/decisions.md#agreed), [runtime.md](../../03-architecture/runtime.md#guarding-against-an-accidental-full-scale-signal)). If a speaker's corrected output is far louder than the input for more than a moment, the corrector switches to the uncorrected signal and resets the network's memory. This happens the same way as for a [NaN or infinite](../../GLOSSARY.md#nan-and-infinity) block, which the Rust core already handles. The rule leaves three things open: how much louder counts as far louder (the ratio), how long a moment is (the duration), and what happens when the input is quiet or silent. This note proposes values for all three, with the evidence behind them.

The check does not replace the gain setting (D-27) and is not a software ceiling (R-17). It must leave normal output untouched. A runaway quieter than the ratio is left alone: the gain setting makes it bearable.

## Proposal

| | Proposed | In `policy.toml` |
|---|---|---|
| Ratio | 30 dB: a speaker's output level is more than 30 dB above the whole input's | `ratio_db = 30.0` |
| Duration | 20 ms of consecutive frames over the ratio | `duration_s = 0.02` |
| Level window | each level is a [running average](../../GLOSSARY.md#running-average) of power with a 10 ms time constant | `window_s = 0.01` |
| Quiet input | judge against a floor of -60 dBFS RMS. In silence or very quiet input, the check fires when a speaker's output holds above -30 dBFS RMS for 20 ms | `rule = "floor"`, `floor_dbfs = -60.0` |

The ratio is tied to the [boost cap](../../03-architecture/training.md#effort-penalty-how-the-boost-cap-works-p-01). It holds for any allowed boost up to +20 dB. If the cap William sets from the headroom (P-40) is above +20 dB, the ratio must rise with it (see below).

## The metric

`speaker_correction.runtime_runaway` is the Python reference. For each speaker and each drive frame:

- **Output level**: the running average of the square of the speaker's corrected sample, before the check acts on it.
- **Input level**: the running average of the square of the newest input frame, both channels' squares added. A speaker's drive takes both inputs, its direct path and the other's cross path (D-14). The average is held at its largest over the last `hold` frames. `hold` is the lookahead plus the larger speaker alignment, so it comes from the loaded filters and is not part of the policy. The hold matters. The linear filters [pre-ring](../../GLOSSARY.md#pre-ringing): they start playing a sound up to a lookahead before the uncorrected signal does. A first run measured the input as it reaches the uncorrected signal. Clicks, hits and starts from silence then fired falsely at every ratio up to 36 dB (pre-ringing read up to +44 dB). With the hold, none fire. It also keeps the input's level until the bypass has played it, so after music stops the tail is not judged against silence.
- **Ratio**: output level over the larger of the input level and the floor.
- **Firing**: each speaker counts its consecutive frames over the ratio. When either count reaches the duration, the block that holds that frame plays uncorrected on both speakers and both residuals reset, as for a nonfinite block. The meter's output levels and counts restart from rest at the end of that block. The input level carries on. The first firing falls on the same frame however the stream is cut into blocks. The tests show this, and they check the metric against a sample-by-sample version of it.

## Evidence

Run `uv run speaker-correction runaway-evidence` to write [`result.json`](result.json). It uses generated signals only. Nothing played. Each case is 1 s at 48 kHz, processed in 256-frame blocks.

**The corrector.** The four linear paths are fitted to the export reference's generated rooms (5 ms lookahead, hold 267 frames), in two ways:

- *capped*: effort penalty λ = 0.0025, so the allowed boost is 1/(2√λ) = +20 dB. The fit's largest drive gain is +9.0 dB.
- *large-boost*: no penalty, as in the P-40 large-boost run. Largest drive gain +25.0 dB, at 18 kHz.

The residual is a stand-in: a bounded correction `0.25·u·p/(1+p)` of the drive and its recent power, at most +1.9 dB. A runaway is added to it at 0.4 s.

**Nominal cases** (17 per fit): pink and white noise at music levels; the same noise on both channels; one channel alone; a sine at each speaker's largest drive gain; a 20 Hz to 20 kHz sweep; clicks and drum-like hits on silence and on quiet input; music stopping dead and starting from silence; pink noise at -60 and -80 dBFS; 16-bit dither; digital silence.

**Runaway cases** (13 per fit): the drive +20, +30 and +40 dB too loud (one speaker, and both); a 1 kHz sine of 0.3, 0.03 and 1.0 on silence, on quiet input and on music; an oscillation growing from 1e-4 to full scale (doubling every 5 ms) on silence and on music; noise of peak 0.5 on silence.

### Nominal correction stays within the boost

Steady-state output level over input level is the drive gain squared, frequency by frequency. By Cauchy–Schwarz over the two paths, a speaker's output can never exceed the whole input by more than its largest drive gain (`boost.boost_response`), whatever the input's channels hold. The highest ratio any nominal case held for 20 ms:

| Fit | Largest drive gain | Highest nominal ratio held 20 ms | Case |
|---|---|---|---|
| capped | +9.0 dB | +8.5 dB | sine at the largest gain |
| large-boost | +25.0 dB | +25.5 dB | sine at the largest gain |

Every other nominal case stays under +8.6 dB through the uncapped fit (sweep +8.5, white noise +5.0, hits +3.9, clicks +4.8) and under +1.4 dB through the capped fit. In silence the output is 0. With quiet input at -80 dBFS and with dither, the ratio to the floor is between -13 and -36 dB. So the nominal ratio is bounded by the boost. Time smearing over the 10 ms window and the stand-in add at most 0.5 dB above it.

### The grid

False firings per fit (capped / large-boost), runaways missed out of 13 per fit, and the longest time from a runaway's onset to the switch. Full grid: ratios 6 to 36 dB, durations 0 to 200 ms, in `result.json` under `grid`.

| Ratio | Duration | False firings | Missed | Longest onset to switch |
|---|---|---|---|---|
| 9 dB | 20 ms | 0 / 92 | 2 / 2 | 91 ms |
| 24 dB | 0 | 0 / 100 | 4 / 4 | 48 ms |
| 24 dB | 20 ms | 0 / 52 | 4 / 4 | 64 ms |
| 27 dB | 0 | 0 / 0 | 5 / 5 | 48 ms |
| 27 dB | 20 ms | 0 / 0 | 5 / 5 | 96 ms |
| **30 dB** | **20 ms** | **0 / 0** | **7 / 5** | **69 ms** |
| 30 dB | 50 ms | 0 / 0 | 7 / 5 | 101 ms |
| 30 dB | 200 ms | 0 / 0 | 7 / 5 | 251 ms |
| 33 dB | 20 ms | 0 / 0 | 7 / 7 | 75 ms |

On the capped fit nothing fires falsely from 9 dB upwards. The large-boost fit needs 27 dB. At every ratio, all of its false firings come from the sine at its +25 dB gain.

With the proposal (30 dB, 20 ms), the check fires 20 ms after onset, and switches 21 ms after, for a 0.3 or full-scale sine on silence or quiet input and for noise on silence. A +40 dB runaway switches after 27 ms (capped) and 21 ms (large-boost). A +30 dB runaway through the large-boost fit switches after 37 ms. The growing oscillation switches after 69 ms; its level only passes -30 dBFS about 45 ms after onset. Missed by design, because they are not 30 dB louder than the input: the +20 dB runaways, +30 dB on the capped fit (+27.5 dB), the 0.03 sine on silence (+26.5 dB over the floor), and every runaway on music at -20 dBFS (+4 to +14 dB, up to full scale). The gain setting (D-27) is what makes these bearable.

### How the ratio relates to the boost cap and peak growth (P-40)

The ratio must sit above anything nominal correction can do:

ratio ≥ allowed boost + margin for peak growth + the residual's own correction + safety.

- **Allowed boost.** The boost cap William sets from the headroom (P-40, Q-09). Nominal output can reach the largest drive gain, which the cap bounds. The capped fit reached +9 dB of an allowed +20 dB.
- **Peak growth.** P-40 subtracts a margin for peak growth from the headroom, because a filter can raise peaks without raising any frequency. Peak growth raises peaks, not levels averaged over 10 ms. Here the 10 ms level rose at most 0.5 dB above the drive gain.
- **The residual.** A trained network corrects distortion by a few percent. The stand-in's +1.9 dB covers more than that.

30 dB is the +20 dB allowed boost plus a 10 dB margin for all three. The uncapped large-boost fit's +25.5 dB clears it by 4.5 dB. Two consequences follow:

- If William's cap is smaller, a lower ratio would catch more. With a +10 dB cap, a 20 dB ratio would catch the +30 dB runaway on the capped fit, which settles at +27.5 dB and which 30 dB misses, but not the +20 dB one, which settles at +17.5 dB. The grid has no 20 dB point: this is read from the settled ratios in `result.json`. On the capped fit, nothing fired falsely at any ratio from 9 dB. The proposal keeps 30 dB until the cap is set, and lowering it then is William's choice.
- If the cap is set above +20 dB, the ratio must rise with it, or nominal boost fires the check. A large-boost corrector is for looking at, not for listening. Even so, nothing fires on it at 30 dB.

### Duration

At ratios of 27 dB and up, no generated nominal case fires at any duration, even 0. So the duration is insurance against what generated signals do not hold: real transients, and a trained network's brief excursions. It costs reaction time almost one for one: the switch comes 5 ms after onset at 0, 21 ms at 20 ms, 53 ms at 50 ms and 203 ms at 200 ms (a 0.3 sine on silence). 20 ms is "a moment" (P-22). It is under the 0.25 s the stop rule allows for a reaction in measurement (D-29), even for a growing oscillation, and short enough that a full-scale burst is over before it is loud for long.

### Level window

At 30 dB and 20 ms, windows of 2, 5, 10, 20 and 50 ms all give no false firings and miss the same cases (`windows` in `result.json`). The longest onset to switch is 187, 69, 69, 75 and 85 ms. With 2 ms, a runaway only just over the ratio flickers across it and the count keeps restarting: the +30 dB runaway through the large-boost fit (+31.8 dB) took 187 ms. With 50 ms, the same runaway took 85 ms to build up. 10 ms is proposed.

### Quiet input

At 30 dB and 20 ms (`quiet_rules` in `result.json`):

| Rule | False firings | Runaways on silence or quiet input caught | Longest onset to switch |
|---|---|---|---|
| floor -50 dBFS | 0 | sine 0.3 and 1.0, growth, noise; not sine 0.03 | 80 ms |
| **floor -60 dBFS** | **0** | **the same** | **69 ms** |
| floor -70 dBFS | 0 | the same, and sine 0.03 (-33.5 dBFS) | 64 ms |
| skip under -60 dBFS | 0 | only the sine on quiet input: every runaway on silence is missed | 37 ms |

Skipping quiet input would leave the most likely runaway unguarded: an unstable network oscillating between tracks, in silence. The floor judges silence against a fixed level instead. With -60 dBFS, a speaker in silence must hold above -30 dBFS RMS for 20 ms to fire. -70 dBFS would also catch the quieter 0.03 sine, and it gave no false firings here. It does leave less room for a network that hisses or carries a small offset in silence, and the trained network's noise floor is not known yet. -60 dBFS is proposed. -70 dBFS is the alternative if William would rather catch quieter faults.

## What this evidence does not show

- The evidence fit has a 5 ms lookahead. The real corrector starts at 250 ms, so its hold is about 12,000 frames. Pre-ringing spread over 250 ms is not tried here. The hold covers it as long as the pre-ring stays 30 dB under the input level held over the lookahead.
- The residual is a stand-in, not a trained network.
- No real music, and no rig. A first check on real material, once the Rust check is built (#361): process William's music offline with the approved policy and count firings, which should be 0. That needs no playback.

## The policy file

[`policy.toml`](policy.toml) is TOML, read by `speaker_correction.runtime_runaway.read_runaway_policy`. #361 loads the same keys:

| Key | Type | Meaning |
|---|---|---|
| `format` | string | `"speaker-correction runaway policy"` |
| `version` | integer | `1` |
| `status` | string | `"pending"` or `"approved"`. The check runs only on `"approved"` |
| `approved_by` | string | who approved it. Present only when approved, and then not empty |
| `[metric] sample_rate` | integer | `48000`, the rate the durations are rounded at |
| `[metric] ratio_db` | float above 0 | output power over the whole input's (or the floor), in dB, above which a frame is over |
| `[metric] duration_s` | float from 0 | consecutive frames over, in seconds (`round(duration_s · sample_rate)`, at least 1), that fire |
| `[metric] window_s` | float above 0 | time constant of both running averages, which move `1 - exp(-1 / (window_s · sample_rate))` of the way each frame, from 0 |
| `[metric.quiet_input] rule` | string | `"floor"`: the reference is the larger of the held input level and the floor. `"skip"`: frames whose held input level is under the floor are not judged, which ends a run |
| `[metric.quiet_input] floor_dbfs` | float under 0 | the floor as an RMS level, 20 log10 of the RMS with full scale 1.0. Its power is `10^(floor_dbfs / 10)` |

Other top-level keys (`proposed_in`, `evidence`, `proposal`) are notes and are not read. A file that is missing, not TOML, of another format or version, has an unknown status, a missing or out-of-range key, or `approved` without `approved_by`, is refused. A pending file is refused unless the reader asks for it (`require_approved=False`, as the evidence command does).
