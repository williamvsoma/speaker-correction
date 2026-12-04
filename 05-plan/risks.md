# Risks

Ordered by how likely each is to stop the project or waste the most work.

## 1. The neural part makes things worse

Driver distortion is small. A network that cancels it must be accurate to well below the distortion's own level. If it is not, it adds more error than it removes.

- Seen in: stage 1 in simulation, stage 5 on the real system.
- Response: stage 5 reports total error next to distortion. If total error rises, the listening system uses the linear baseline, and the finding is recorded. The physical driver model in [corrector.md](../03-architecture/corrector.md) is the next thing to try.

## 2. The neural parts show no gain

At normal levels with decent speakers, distortion may be below the repeatability floor or inaudible, and the other hypotheses may not hold.

Published 10–20 dB distortion reductions were measured close to the driver in quiet lab conditions. In one study the reduction fell from 10.4 dB to 0.3 dB as fitting noise rose. The literature reviewed has no result at a listening position in a domestic room. William and Claude agree a gain there is plausible and would regard it as a surprise. See [prior art](../06-research/prior-art.md).

- Seen in: stages 4 and 5.
- Response: this answers the project's question (D-15). Check that the test could have shown a gain, using the simulation with known distortion and the measurements by level. Claim a neural gain only if the recorded improvement over linear alone is statistically significant on the locked test (P-31).

## 3. Drift hides the distortion

Temperature changes shift the room's high-frequency response by more than the size of the distortion. A forward model with a fixed room part would then explain drift as distortion, or the reverse.

- Seen in: the repeatability floor in stage 2.
- Response: embed sweeps in long takes and let the room part of the forward model follow them (P-10). Check the interpolation on every long take using neighbouring sweeps (P-17). Keep the driver part shared.

## 4. Clock drift breaks the loss

If playback and recording are on separate clocks, samples slide out of alignment by about one per second, and a sample-by-sample loss measures the slide.

- Seen in: stage 2.
- Response: use two simultaneous mic recordings to estimate timing and put the UMIK-1 samples on the playback clock. Use an XLR measurement mic on the playback interface if the long-recording test fails (D-19, Q-14).

## 5. The forward model is wrong where it matters

The corrector is trained through the forward model. If the model is inaccurate for corrected drive signals, the corrector learns to exploit the model's mistakes.

- Seen in: the gap between predicted and real error in each refresh round (Q-11).
- Response: record with correction, compare with the model and refit. Use validation data to decide when to stop (D-31). Use the tolerance set from a pilot for the gap between predicted and recorded improvements on separate corrected validation takes (P-37). Use Route B only if the model cannot predict corrected recordings well enough (P-03, Q-11).

## 6. The stereo image is damaged

A loss on a single mic's signal cannot tell which speaker a sound came from.

- Seen in: listening, and in how much the corrector sends to the opposite speaker during single-channel passages.
- Response: measure cross-feed at the corrector's output and exempt the bass (D-18). Use single-speaker takes to measure cross-feed (D-16). Compare the strictest proposed cap, the loosest proposed cap and no cap (P-19, Q-05). If validation mic error is nearly equal, use the strictest cap. Only if it differs clearly, run the short listening test (D-26). No cross path above about 514 Hz (D-25).

## 7. Sample-exact correction does not sound better

The mic measures one point of pressure. Hearing uses two ears and treats reflections differently from direct sound. A lower error at the mic may not be heard as more accurate.

- Seen in: stage 3 and stage 7 listening.
- Response: the listening test decides. The weighting filter `W` and the size of the listening volume are the first things to adjust.

## 8. The correction is fragile

It works on the measurement day and degrades as the room changes.

- Seen in: the locked different-day test, which reflects the goal. Compare it with the separately reported same-session result (D-31).
- Response: train on recordings from several days. Plan for recalibration (N-04).

## 9. Speaker damage and hearing

A corrector that boosts too much, a program fault that sends full scale, or a long unattended recording run at high level. Loud runs can harm the hearing of anyone in the room as well as the speakers.

A stray system sound during collection can spoil a take. If it reaches the monitors at full scale, it can also harm the speakers or anyone's hearing. A steady high tone held for many seconds heats the tweeter far more than music with the same peak (P-27). Nothing published shows that the Rokit's limiter guards against this.

- Response: the gain setting is the guard. At the fixed gain, full scale is the hard ceiling, because the converter cannot output more (D-21, D-27, P-18). For real-time listening, only the corrector plays to the interface, so a crash gives silence (D-28). Keep training recordings and playback at or below the chosen ceiling, which the level check keeps below the Rokit's built-in limiter (D-22). Cap boost with the effort penalty and reserve headroom in uncorrected music for the allowed boost and peak growth (P-01, P-40). Check the peak of every processed file. The playback pre-check refuses files that fail (P-27). A processed file above full scale is invalid and never plays (P-01). If any version fails the pre-check, regenerate all versions of the excerpt at one lower input level. Count how many excerpts needed this (P-36).
- Agreed for collection: the measurement program holds the interface with [exclusive access](../02-concepts/glossary.md#exclusive-access), and the computer's own speakers are muted (P-26). Playback stops on an out-of-range level or a missing or clipped recording. The stop holds until cleared and is tested before the first unattended run (D-29, P-35).
- Also agreed for collection: the playback function checks every signal before it plays. The peak limit is full scale. The sustained limits keep test sounds from loading the woofer or the tweeter harder than the loudest music does (P-27). The starting values are agreed (P-28), and the final values are measured on William's music (Q-24). There is no separate limit for the lowest bass. Tell the agent to keep held tones at or above 45 Hz. See [level limits](../03-architecture/level-limits.md).
- Agreed on top of that: an output check that switches to the uncorrected signal if the networks produce invalid numbers or run away, and checked test signals (P-22). A separate software ceiling below full scale is rejected (R-17).
- No measurement plays louder than the ceiling. High-level runs happen with nobody in the room or with hearing protection, and the UMIK-1 shows how loud each run is (D-24). See [runtime.md](../03-architecture/runtime.md#safety).

## 10. Overfitting to the measured positions

With few measurement positions, a long filter can fit those exact points at high frequencies and make the sound worse between them. Sound field detail is finer than half a wavelength. Half a wavelength is 17 cm at 1 kHz and 1.7 cm at 10 kHz.

- Seen in: higher error at held-out positions inside the listening volume.
- Response: check error at validation positions as the number of training positions changes. Keep the final test positions locked until all choices are frozen (Q-04, D-31).

Reclining moves the head outside the upright listening volume. [Vertical lobing](../02-concepts/glossary.md#vertical-lobing) can make the response differ around the crossover. Use bypass when reclined (R-15).

## 11. The speakers do not behave independently

A joint effect could escape the room-first design. A simulator that assumes a linear room and independent speakers would favour that design from the start.

- Seen in: the sum test on the first real recordings (D-16, Q-25).
- Response: if the difference is reproducible above the sum-test floor after timing and capture checks, add William's joint module (D-14). Claude proposes estimating the floor from repeated and interleaved takes (D-16).
