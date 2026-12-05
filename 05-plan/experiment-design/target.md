# Target and error measure

The second part of the experiment design. It fixes the one stereo target every method is scored against and the one error the comparison reports. The methods are no correction, linear only, linear plus neural and an existing room-correction tool (Q-12). No method may be scored on a target, timing, level or error of its own.

Rules that a decision already settles cite it. Rules marked **Claude's proposal** are not agreed yet: William settles them when he agrees the experiment design, before any tuning. They are gathered under [proposals for William](#proposals-for-william). How takes are divided into training, validation and the locked test is in [portions](portions.md).

Last updated 2026-12-05

## The target

The target is the agreed stereo target, defined in [training.md § Target](../../03-architecture/training.md#target) (P-33). This document does not restate it. At each mic position it is the sum of the two channels, each delayed by its own travel time to that position plus one common [lookahead](../../GLOSSARY.md#lookback-and-lookahead), scaled by one calibration constant. Above the speakers' measured bass roll-off it is flat (D-03, P-41). Listener preference stays in its own equaliser before the corrector and is not part of the target (D-03, R-03).

The target is built from the original music, the input to the corrector. It is never built from a method's output. So the same excerpt at the same level and position has the same target for every method.

## Where each input comes from

| Input | Source | Stage |
|---|---|---|
| Travel time of each channel to each position | The first arrival in the measured response of that speaker alone at that position. The responses come from the left-alone and right-alone sweeps (D-16), aligned to the playback clock with the fixed sweep markers (P-34). The nearer speaker's arrival is also the [time alignment](../../03-architecture/corrector.md#time-alignment) the linear part starts from (D-05). | [Stage 3](../roadmap.md#stage-3-linear-baseline-on-the-real-system), from the sweeps at every position. The positions are those in `rig/position-plan.toml` ([portions](portions.md#held-out-by-position)). |
| Calibration constant `k` (P-12) | The UMIK-1 with its calibration file at the centre position, relating digital level to sound pressure at the agreed fixed gain (D-21, P-18). The same constant applies to every recording at that gain. See [level calibration](../../03-architecture/measurement.md#level-calibration-p-12). | [Stage 2](../roadmap.md#stage-2-rig-and-floor), when the full-scale level is estimated (Q-06). Used from Stage 3 on. |
| Common lookahead | 250 ms for files processed ahead of time (D-33). | Fixed now, in the plan. Q-28 trains at other values to plot validation error against lookahead; the methods compared all use one value. |
| Bass roll-off | The close-up recordings of each speaker's woofer and port (P-07), giving the shape of the speakers' own fade over about an octave (P-41). See [near-field measurement](../../03-architecture/measurement.md#near-field-measurement). | [Stage 3](../roadmap.md#stage-3-linear-baseline-on-the-real-system). Before then, simulation uses the simulated speaker's roll-off. |

How each input is read is not fixed by a decision. **Claude's proposals:**

- **First arrival.** The travel time is where the direct sound peaks in the impulse response, found to a fraction of a sample by interpolating around the peak. A 1 cm error is half a wavelength at 17 kHz, so whole samples are too coarse. The fractional delay is applied to the target with a band-limited fractional-delay filter, the same one for every method.
- **Which session's travel times.** Each take is scored with the travel times measured from the uncorrected sweeps of its own session at its own position (P-10). Temperature moves the speed of sound, and ideal speakers on that day would arrive at those times. Every method recorded in that session at that position shares them. The alternative is one set measured in Stage 3 and kept for every day; it would charge every method on a different day with the drift as a timing error.
- **One roll-off for the pair.** The two Rokits are the same model (D-30). The target uses the mean of the two speakers' measured roll-off shapes, applied to both channels. If the two differ by more than the [repeatability floor](../../GLOSSARY.md#repeatability-floor), each channel takes its own speaker's shape instead.
- **Roll-off as a filter.** The measured shape is turned into a minimum-phase high-pass filter applied to the original before the delays. Minimum phase matches how a ported speaker fades, so the target does not ask for a phase the speakers cannot give either.

## Same for every method

Every method is scored on the same:

- **Target.** The one in [the target](#the-target) (P-33, P-41). A method that applies its own house curve or target is still scored against this one.
- **Timing reference.** The same travel times per position and session, read once from the uncorrected sweeps, never from a method's corrected recordings (P-33).
- **Bandwidth.** The low end follows the measured bass roll-off (P-41). **Claude's proposal** for the high end: no cut; the target runs to the Nyquist frequency at 48 kHz (D-23), and the error weighting decides how much the top octave counts.
- **Calibration.** One constant `k` (P-12) at one fixed analog gain (D-21). No method's output or recording is rescaled to fit the target. A method that plays too loud or too soft is charged for it. Loudness matching in the listening trials of [stage 7](../roadmap.md#stage-7-evaluation) is for listening only and does not touch the measured error.
- **Lookahead.** One common lookahead, 250 ms (D-33). No correction is the original delayed by the lookahead, so it is scored against the same target. **Claude's proposal** for the existing tool: its fixed processing delay is measured once from a processed click and its processed files are shifted by whole samples so that its total delay equals the common lookahead. Its remaining fraction of a sample, if any, stays in its error.
- **Excerpts.** The same excerpts of the same source tracks, from the same portion ([portions](portions.md#assigning-a-take)). If any method's version of an excerpt fails the playback pre-check, every version is regenerated at one lower input level (P-36).
- **Positions.** Each method's output is recorded in its own take, at the same mic positions with the same excerpt and level, paired as P-39 sets out. Each method is also reported per position and for held-out positions (D-31).
- **Levels.** The same digital input levels into each method (P-39). The relative levels of the recordings are kept (P-12).

Also shared, so a difference between methods cannot come from processing:

- the UMIK-1 phase correction applied to every recording (P-16);
- the clock alignment by sweep markers (P-34);
- the same day and session for every method's takes of one excerpt. **Claude's proposal:** the methods' takes of an excerpt are interleaved in random order within a session, so drift during the session does not favour one method.

## The error measure

**What is compared.** The recorded error at each mic position: the recording of the method's output against the target (P-31, D-31). It is computed on samples in the time domain (D-02). The effort penalty is part of the training loss only (P-01) and is not in the reported error, since it charges the drive, not the result at the listener.

**The unit.** One independent recording: one excerpt at one level at one position in one session (P-39). Samples within a recording are not counted as independent.

**The comparison.** Paired by excerpt, level and position (P-39). Linear plus neural is better than linear only if its error is lower by a [statistically significant](../../GLOSSARY.md#statistical-significance) amount (P-31). The size of the gain is reported beside its significance (P-39). Same-session and different-day results are reported apart (D-31).

What no decision fixes yet is marked here and listed under [proposals for William](#proposals-for-william). **Claude's proposals:**

- **Which weighting.** The reported error uses the one weighting chosen by the simulation comparison of Q-10 (ISO 226, none or [auditory bands](../../GLOSSARY.md#auditory-band), P-02), frozen before the locked test is opened ([portions](portions.md#opening-the-locked-test)). The weighting that the methods were trained with is the one they are scored with. The plain unweighted error is reported beside it, so a reader can see whether the weighting changes the verdict. The existing tool is scored with the same weighting, though it was not fitted with it.
- **Relative error in decibels.** Each recording's error is its weighted error energy divided by the weighted energy of its target, over the whole excerpt, given in dB. With a single weighting filter `W` (none or ISO 226) it is `10 log10( Σ (W * (y - d))² / Σ (W * d)² )`. With [auditory bands](../../03-architecture/training.md#error-weighting) it is `10 log10( mean over active bands b of Σ (y_b - d_b)² / Σ d_b² )`: each gammatone band's error energy divided by the target's energy in that band, every active band weighted equally. A band is inactive, and does not count, where the target has no energy in it or more than 60 dB less than in its loudest band, the same floor as in training. Training sums each band's energy over all mic positions before dividing, so there a position with more energy in a band counts for more; the reported error is computed per recording, at one position, and only then averaged, because each recording is the unit the paired test counts (P-39) and needs an error of its own. Dividing by the target makes excerpts of different loudness count alike. Each level is still its own unit, so an error that grows with level stays visible. Quiet passages inside an excerpt add their residual to the numerator but cannot divide by zero, since the energy is pooled over the excerpt.
- **Averaging over positions.** A summary for reporting only; the paired test does not run on it. Within one excerpt, level and session, the relative errors at the positions are averaged in linear power with each position weighted equally, then given in dB. Equal weight keeps one loud or close position from dominating. Training positions, validation positions and locked test positions are averaged and reported separately, never mixed (D-31).
- **The paired difference.** The gain is the per-recording difference in dB between the two methods, paired by excerpt, level and position (P-39). Its mean over the recordings is the reported size of the gain, and the paired test runs on these per-recording differences.

## Proposals for William

What the decisions leave open. William accepts, changes or rejects each when he agrees the experiment design ([#51](https://github.com/williamvsoma/speaker-correction/issues/51)):

- **First arrival:** the direct-sound peak, to a fraction of a sample, applied with one band-limited fractional-delay filter.
- **Travel times per session:** each take scored with the travel times of its own session and position, rather than one Stage 3 set for every day.
- **Roll-off:** the mean of the two speakers' measured shapes unless they differ by more than the repeatability floor, applied as a minimum-phase high-pass filter.
- **High end of the bandwidth:** no cut below the Nyquist frequency; the weighting decides what the top octave counts.
- **The existing tool's delay:** shifted by whole samples to the common lookahead, and scored against the same target and weighting as the rest. Which tool it is stays open (Q-12).
- **Interleaving:** the methods' takes of one excerpt interleaved in random order within a session.
- **Which error weighting** the comparison reports: the one Q-10 chooses, frozen before the locked test, with the unweighted error reported beside it (Q-10, P-02).
- **Relative error** in dB per recording, energy pooled over the excerpt, the effort penalty left out. With auditory bands, the equally weighted mean over active bands of each band's error energy over its target energy, with training's 60 dB floor, computed per position rather than pooled over positions as in training.
- **Averaging over positions:** a reporting summary only, in linear power, each position weighted equally, with training, validation and locked test positions kept apart.
- **The gain:** the mean per-recording difference in dB, paired by excerpt, level and position, with the paired test on those differences (P-39).
