# Roadmap

Each stage has an exit test. A stage is done when its test passes. Building starts with the issues cut from these stages ([ADR 0001](../docs/adr/0001-building-starts-with-an-offline-python-system.md)). Who does each issue is in [ADR 0003](../docs/adr/0003-who-does-what.md).

## Stage 0: settle the plan

The [independent review](../04-decisions/spec-review.md) found the plan ready to break into issues. The eighteenth round settled the remaining package. Start with the experiment design and qualifying the measurement rig. Reserve training, validation and locked test portions before tuning (D-31). Continue the discussion on the open choices. Work through the items on the table in [decisions.md](../docs/adr/decisions.md) and the questions listed as choices in [open-questions.md](../04-decisions/open-questions.md). William confirmed the AudioBox iTwo and M7 for the computer-based proof of concept (Q-19, Q-20). The [at-home checklist](at-home-checklist.md) lists what to check on the rig. The [build checklist](build-checklist.md) lists what to do and check once building starts.

Exit: the first issues cover the experiment design and the checks on what the rig can resolve.

## Stage 1: simulation (P-09)

Run the whole pipeline first against a simulated room and a simulated speaker with known distortion (P-09). No hardware.

- Test time alignment, the loss and joint training through the model (P-03).
- Compare the neural architectures (D-13). Claude proposes starting with a small network. Include the agreed polynomial comparison (P-32).
- Run the same pipeline on a purely linear simulation. The network must show no gain there (P-37).
- Measure how sensitive the result is to the error weighting (Q-10).
- Start with 250 ms of lookahead for files processed ahead of time (D-33). Train at several lookahead values and plot validation error against lookahead (Q-28).
- Train once with a very large allowed boost. Check where it puts boost by frequency, especially at narrow dips and in the lowest bass (P-40).
- Train with the strictest proposed cross-feed cap, the loosest proposed cap and no cap (P-19, Q-05). This check comes before any listening test (D-26). Compare mic error. If the three are nearly equal, use the strictest cap. If they differ clearly, repeat the check on the rig first. No cross path above about 514 Hz (D-25). In the no-cap run, check where the optimiser puts cross-feed by frequency.
- Use the agreed recording split: long music takes at one or two positions and shorter takes with sweeps elsewhere (P-14). Check how well it works at validation positions between the training points (Q-04).

The test for a joint effect uses real recordings in stage 2. A simulator that assumes a linear room and independent speakers would favour the agreed order from the start (D-14).

Exit: in simulation, the linear baseline reduces held-out error, the effort penalty is checked against the boost cap `λ` predicts, and there is a measured answer to whether the neural parts reduce the simulated distortion without raising the total error.

## Stage 2: rig and floor

Set up playback and recording with a calibrated mic, following the [setup guide](setup-guide.md). Solve alignment (D-19). Measure the repeatability floor over minutes, an hour and a day. Use sweep snapshots every ten minutes during long takes (P-10). On every long take, predict each sweep from its two neighbours where available. This tests the harder 20-minute spacing. Use a take with five-minute sweeps only if the check fails (P-17). Check every long take with `speaker-correction neighbour-check`, against acceptance criteria set before measuring, and record the interval that passes as `drift.sweep_interval_minutes`. Temperature logging is optional.

Use the UMIK-1 and condenser together first. If the long-recording alignment test fails, use an XLR measurement mic through the interface (Q-14).

Use the serial-number-specific 90° calibration file to estimate and remove the upright UMIK-1's phase response (P-16). Run at 48 kHz (D-23). Estimate the full-scale level with the UMIK-1 at the agreed knob settings (P-18, Q-06). Run the level check: raise the level in small steps, using short bursts below 2.6 kHz and music-shaped noise above it (P-28). Stop at the first sign of the Rokit's limiter or at the ceiling. If limiting shows up first, lower the ceiling. Keep all training recordings at or below the ceiling and leave the analog gain fixed (D-21, D-22, Q-06). Run loud measurements with nobody in the room or with hearing protection (D-24).

An [agent](../GLOSSARY.md#agent) runs data collection while William stays out of the room (P-25). The computer's own speakers are muted (P-26), and playback stops if the mic level is wrong (D-29). Every signal is checked before it plays against full scale and against sustained limits read off music (P-27). Before the first take, measure those limits on William's music excerpts (Q-24). Until then the starting values in [level limits](../03-architecture/level-limits.md) apply (P-28). See [unattended collection](../03-architecture/measurement.md#unattended-collection-run-by-an-agent-p-25-to-p-27-d-29).

Check interface and mic distortion and repeatability by band and level. Use fixed sweeps and a timing tolerance by band. Include one mic remount (P-34). Define the stop rule and test it before unattended runs. Check true peak against full scale (P-35). See the [build checklist](build-checklist.md).

Once alignment and the floor are known, record left alone, right alone and both together for the acoustic [sum test](../GLOSSARY.md#sum-test) (D-16). Claude proposes interleaving and repeating the three takes and allowing for their combined noise. A reproducible difference above that floor after timing and capture checks calls for William's joint module (D-14, Q-25). The digital cross-feed check is separate (D-18).

For the boost cap, note the loudest clean peak reached in the level check and the loudest music peak wanted. Use their gap less the margin for peak growth (P-36, P-40).

Exit: sample alignment holds throughout a long recording (A-07), the floor is known and the sum test result is recorded.

## Stage 3: linear baseline on the real system

Time-align the speakers. Use one calibration constant at fixed gain and keep the relative levels of recordings (P-12). Record at the training positions with long music takes at one or two positions and short takes elsewhere (P-14). Include each channel alone and opposite-polarity passages alongside ordinary stereo music (D-32). Record training data on more than one day (P-38). Record each woofer and port close up to measure the speakers’ own bass roll-off (P-07). Use that shape in the target for every method (P-41). Fit the four linear filters with the weighted time-domain loss. Use the effort penalty to cap boost (P-01). Set the cap from the headroom measured at home after allowing for peak growth (P-40). Measure cross-feed at the output and exempt the bass (D-18). For the proposed cap, repeat the simulation comparison on the rig (P-19, Q-05). Run the short listening test only if the cap costs accuracy (D-26). Recompute the cross-feed upper limit from the measured distance and volume (D-25). Also compare runs with and without a bass cap as a check (D-18). Use one upright listening volume (R-15).

Tune filter length and smoothing on validation data under the same delay and output limits and use the same forward model (P-32). Fit the linear-only baseline separately, since the joint fit can adapt its filters to the network (P-32). Use the common stereo target for every method (P-33).

Exit: lower error than no correction on validation data. Keep the final test locked (D-31).

This is the baseline that D-15 compares against.

## Stage 4: distortion audit

Measure distortion at the listening position across playback levels up to the chosen ceiling, using multitones and long music recordings. Loud runs follow the safety rule in D-24.

Compare predicted and measured distortion across positions before deciding whether to add separate woofer and tweeter branches (Q-27).

Exit: an answer to Q-01. It sets expectations for stage 5 and does not cancel it.

## Stage 5: neural parts

Start at the least-squares linear fit with zero neural correction (P-05). Train the linear and neural parts together through the model fitted to recordings (P-03), with the architecture candidates from stage 1. Start with one network with [shared weights](../GLOSSARY.md#shared-weights). Use one learned gain per speaker (P-30). Continue from the same trained weights for the same number of steps with and without the split. Keep it only if it beats the unsplit control on validation data by more than the repeatability floor (P-29, D-31). Add William's joint module if the sum test in stage 2 calls for it (D-14, Q-25).

Compare predicted and recorded improvements on separate corrected validation takes. Refit before more training if the difference exceeds the tolerance set from a pilot (P-37). Run the polynomial and frozen-filter controls (P-32).

Apply the probes in [Analysing what the network learned](../03-architecture/corrector.md#analysing-what-the-network-learned). Test the hypotheses in [goal.md](../01-idea/goal.md).

Compare the masking-based loss with simpler losses in a separate experiment. Keep waveform error as the main loss (D-20).

Run the comparison on music files processed ahead of time (P-24). A file that peaks above full scale is invalid and is not played (P-01). The playback pre-check refuses files that fail its other limits (P-27). If any version fails the pre-check, regenerate all versions of the excerpt at one lower input level. Report how many excerpts needed this (P-36). Real-time routing starts in stage 6, with the corrector and the virtual audio device, a software output, as separate programs.

Exit: record the validation comparisons, split test and probe results. Freeze the choices before the final evaluation (D-31).

## Stage 6: real-time runtime

Set the real-time lookahead limit using the experiment and the uses to support (D-33, Q-28). Run the chosen corrector on the connected computer with headroom and bypass (D-11). Only the corrector plays to the interface (D-28); verify that the chosen way of enforcing this works. Stay below the Rokit's built-in limiter (D-22). Reconsider whether real-time playback needs a limiter (P-01). P-22 is agreed: an output check against invalid numbers and runaway output.

Write the listening-time corrector in Rust and test each part against the Python system's output, sample for sample. Wrap it in a Swift menu-bar app whose icon switches the correction on and off. Music programs play to BlackHole, and the corrector reads from it ([ADR 0002](../docs/adr/0002-rust-corrector-with-a-menu-bar-toggle.md)).

Exit: stable playback for hours within the chosen real-time latency budget, switched on and off from the menu bar.

## Stage 7: evaluation

Blind listening comparison: no correction, linear baseline, full system, and an existing room-correction tool (Q-12). Claude proposes randomising the order, matching loudness and asking separately whether a difference is heard and which version is preferred. In the short cross-feed test, fewer than 12 of 16 correct means audibility was not shown.

Open the locked test portion once after all choices are frozen (D-31). Report positions and kinds of sound kept out of training. The different-day test reflects the goal. Report the same-session result separately so the effect of the day can be seen. Linear plus neural is better if its recorded error is lower than linear alone by a statistically significant amount (P-31). Pair the comparisons, count independent recordings and show the size of the gain alongside its significance (P-39).

| Compared with | No correction | Linear only |
|---|---|---|
| Linear only | improvement | — |
| Linear + neural | improvement | improvement |

Exit: a written result with all three numbers whatever they turn out to be, and the blind listening results.
