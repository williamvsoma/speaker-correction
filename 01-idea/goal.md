# Goal

## What we want

The sound at the listening position should match the original digital signal as closely as possible. "As closely as possible" means sample by sample, which covers level, phase and timing at once. Nothing is left off the table in advance (D-01).

The listening position is a volume, roughly a sphere where the listener's head is likely to be. It is not a single point (D-06).

Accuracy comes first. Taste comes second: the listener's preferred tonal balance is a separate equaliser applied before the corrector (D-03).

## The question the project asks

Can neural networks improve audio correction beyond what a linear system achieves? (D-15)

- The linear corrector is the baseline.
- The neural parts are always built and tested against it.
- "The linear system is enough" is a valid result. It would mean nothing complex is needed.

Compare all three setups on the same locked test portion with the same error measure once all choices are frozen (D-31).

| Compared with | No correction | Linear only |
|---|---|---|
| Linear only | improvement | — |
| Linear + neural | improvement | improvement |

Report all three numbers whatever they turn out to be. Linear plus neural is better if it lowers recorded error on the locked test by a [statistically significant](../GLOSSARY.md#statistical-significance) amount compared with linear alone (P-31). The different-day test reflects the goal. Report the same-session result separately (D-31).

Linear filters handle the linear part of the path (D-17). The hypotheses below test whether a network can help with driver behaviour, adapt to playback level or predict upcoming music.

| ID | Hypothesis | Where the gain would come from |
|---|---|---|
| H1 | Distortion | Drivers add harmonics and intermodulation that depend on level. A network can pre-distort to cancel them. |
| H2 | Compression | Drivers play slightly quieter than they should as they heat up. A network that tracks recent power can compensate. |
| H3 | Limits | A linear filter applies the same boost at every volume. A network could correct more when there is room for boost and back off smoothly near the measured ceiling. The ceiling stays below the Rokit's limiter (D-22). The proof of concept keeps headroom and checks file peaks (P-01). |
| H4 | Prediction | A network might predict upcoming music when lookahead is short. The linear filters would use the prediction for phase correction. Speculative. |

For H1, the woofer, tweeter and port are separate sources. Distortion made at the woofer leaves from the woofer. A model with one response per speaker can send it through the wrong path (A-04). With one drive signal, cancellation between drivers works only where their sound stays in step across the listening volume. That is harder at high frequencies. Compare distortion across positions before adding model branches (Q-27).

## Understanding the result

William wants to analyse what the trained network is doing. See [Analysing what the network learned](../03-architecture/corrector.md#analysing-what-the-network-learned) for the probes.

## What success means

1. **Measured:** on music the system was not trained on, at mic positions it was not trained on, the weighted error between target and recording is lower with the corrector than without it.
2. **Heard:** in a blind comparison at matched loudness, the corrected sound is preferred or judged more accurate. Claude proposes asking separately whether a difference is heard and which version is preferred.

Judge the measured result against the repeatability floor, the variation seen when the same signal is recorded with nothing changed. See [measurement.md](../03-architecture/measurement.md).

## Scope

In scope:

- Two speakers (stereo) in one room.
- Correction learned from recordings made in that room.
- Running locally on the connected computer, with low latency. A small physical box can come later (D-11).
- A menu-bar icon on macOS that switches the correction on and off ([ADR 0002](../docs/adr/0002-rust-corrector-with-a-menu-bar-toggle.md)).

Out of scope for now:

- Subwoofers, surround and separate control of the drivers inside a speaker (N-05).
- Correcting for a listener who moves around the room or reclines (R-15).

## Limits we accept

- Nulls cannot be filled. Where a reflection cancels the direct sound, more drive does not help, so the corrector leaves those alone (D-09).
- A speaker cannot play below its physical range. The corrector must not try to force it.
- One microphone is not two ears. A mic measures pressure at a point; a listener has a head between two ears. Measuring over a volume reduces this gap but does not close it (N-02).
