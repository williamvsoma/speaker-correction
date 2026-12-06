# Cross-feed cap

Cross-feed is the part of one input sent to the opposite speaker. A hard-panned sound starts in one speaker alone. Cap the opposite output relative to the direct output, one frequency at a time, with only one input playing. Keep the bass exemption in D-18. Minimise the existing waveform loss within the cap. [Corrector](corrector.md#cross-feed-and-the-stereo-image) · [Training](training.md#loss)

## Starting limits

| Frequency | Strict default | Basis |
|---|---:|---|
| Below 80 Hz | Exempt | D-18 leaves bass correction free. Use 80 Hz as the bass-management convention. P-23, now parked, proposes the room's Schroeder frequency instead. |
| 80 to 257 Hz | −33 dB | Round the stricter panning estimate down. The ear model supports this starting value. |
| 257 to 514 Hz | Taper from −33 dB to zero gain | Relative arrival phase can drift from 45° to 90° at the volume edge. Agreed (D-25). |
| 514 Hz and up | No cross path built | A fixed correction loses its guaranteed useful phase throughout the cube. Agreed (D-25). |

Use a smooth taper with amplitude multiplier `cos²[(π/2) × (f−257)/(514−257)]` in the transition. The 45° start is a design choice halfway to the 90° limit. Decibels here mean `20 log10(opposite/direct)` for signal amplitudes. The loose run uses −20 dB before the same taper. [First literature pass](../06-research/cross-feed-localization.md)

The 257 and 514 Hz values are for a 30 cm cube at 1.2 m. Recompute them from the measured listening distance and the final size of the listening volume (D-25). See the [at-home checklist](../05-plan/at-home-checklist.md).

### The 80 Hz lower edge

William asked what "the edge" is. It is the frequency where the bass exemption ends and the cap begins. Today it is 80 Hz. Below 80 Hz, cross-feed is unlimited. Above it, cross-feed is capped.

80 Hz is borrowed from subwoofer practice, where bass below about 80 Hz is sent to one subwoofer. William and Claude both regard it as the least principled number left. William notes that content below 80 Hz is mostly mono, so the exemption itself does little harm.

Claude's idea is to take the edge from William's own room instead (P-23). Every room has a frequency below which its sound is dominated by a few strong standing waves, called room modes, the frequencies at which the room rings. Above it there are so many that the room behaves evenly. This is the [Schroeder frequency](../GLOSSARY.md#schroeder-frequency). Below it, using both speakers together against the standing waves pays most. Putting the edge there, typically 150 to 200 Hz in a home room, would hand the band from 80 to 200 Hz to the optimiser. The frequency is estimated as `2000 × sqrt(T60 / V)`, with the reverberation time `T60` in seconds and the room volume `V` in cubic metres. It can also be measured in the room.

Status: parked. Parked means nobody works on it and no choice is needed now. William asked what "parked" means and whether 80 Hz is too low. Claude suspects 80 Hz may be too low, and that the edge could sit as high as about 200 Hz. The sensitivity check (D-26) compares the error between 80 and about 250 Hz with and without the cap. If the two are the same, 80 Hz stays and the idea is dropped. If the uncapped run is clearly better there, raising the edge is taken up again, and the five-minute listening test (D-26) would be used to see whether the image suffers. Caveat: the hearing basis for moving the edge is unverified. One study found that listeners could still judge the direction of 40 Hz sounds at good seats in a room.

## Evidence and cap estimates

- **VERIFIED** — The BBC found about −19 to −20 dB detectable for flat, in-phase leakage on hard-panned male speech. Twelve observers used a 1.67 m equilateral setup (±30°). They adjusted leakage with a hidden offset. The report estimates about 1.6–1.7° of inward movement of the image edge at detection. This is direct evidence for one broadband stimulus and supports the loose trial. [Harwood and Shorter, §§2.1, 2.5–2.7 and Fig. 7](https://downloads.bbc.co.uk/rd/pubs/reports/1964-01.pdf#page=13)
- **VERIFIED** — The just-noticeable difference (JND) is the change detected at a specified success rate. Earphone tone tests found representative timing differences of 27, 17 and 11 microseconds at 250, 500 and 1,000 Hz, with large variation across listeners. Sensitivity to timing within a tone cycle drops sharply near 1.4 kHz. Earphone level-difference thresholds are roughly a decibel across 200 Hz–5 kHz, generally higher near 1 kHz and with a larger starting imbalance. [Brughera et al., Fig. 1 and earlier data plotted there](https://riunet.upv.es/server/api/core/bitstreams/f65b9337-1b1e-4013-9020-8338ac77ad6b/content#page=3) · [Yost and Dye, Figs. 1 and 3](https://www.researchgate.net/publication/19752134_Discrimination_of_interaural_differences_of_level_as_a_function_of_frequency)
- **VERIFIED** — Dick and Herre measured horizontal thresholds of 1–3° for rendered sources across loudspeaker and headphone conditions. The stereo test used a reference straight ahead. [Dick and Herre](https://aes.org/publications/elibrary/elibrary-page/?id=20504) · [Dick, §3.2.2](https://open.fau.de/server/api/core/bitstreams/2dd3c806-71df-4d3e-9659-79fe0bda9e70/content#page=62)
- **NOT FOUND** — Randomised per-band thresholds for in-phase leakage from a hard pan at ±30°, or a separate threshold for movement of the apparent centre of an image near one speaker. The BBC measured the inner edge. Its frequency-shaped tests combined cues across frequencies.

**Panning extrapolation.** A phantom image is the apparent source formed by the two speakers. For a 1.5° inward shift, the tangent and sine laws give −30.3 and −32.6 dB. Both use `r=(1−q)/(1+q)`, where `q` is the tangent or sine of 28.5° divided by that of 30°. The shift is based on discrimination between real sources. Applying these laws at the hard-panned edge is an extrapolation. [First pass and sources](../06-research/cross-feed-localization.md#project-inference)

**Ear-signal extrapolation.** Assume a centred, forward-facing listener with an 8.75 cm rigid spherical head, two matched point sources at 1.2 m and ±30°, and direct sound only. Let `N,F` be the near- and far-ear pressures for one speaker, including phase (position in a wave cycle). Evaluate the finite-distance sphere at 60° and 120° from the respective ears. Its pressure is proportional to `Σ(2ℓ+1) Pℓ(cos θ) hℓ(kR)/h′ℓ(ka)`, with `k=2πf/343`, distance `R` and head radius `a` in metres. `Pℓ` is a Legendre polynomial and `hℓ` a spherical Hankel function for an outgoing wave. The prime differentiates its argument. [Duda and Martens, Eq. 3](https://escholarship.org/uc/item/0kb7r9m9)

For in-phase electrical leakage of amplitude `r`, the ear signals become `N+rF` and `F+rN`. Divide their ratio by its baseline `N/F` to get `Z`. The changes are `20 log10|Z|` in interaural level difference (ILD) and `arg(Z)/(2πf)` seconds in interaural time difference (ITD), up to sign convention. Use the magnitude of each change. Raise `r` from zero until either cue reaches its test threshold. Use 1 dB as a common ILD proxy and carry the 250 Hz timing value down to 125 Hz for illustration.

| Representative frequency | ILD change at −33 dB | ITD change at −33 dB | ITD proxy | Model cap at that frequency |
|---:|---:|---:|---:|---:|
| 125 Hz | 0.04 dB | 16.8 µs | 27 µs | −28.8 dB |
| 250 Hz | 0.04 dB | 16.4 µs | 27 µs | −28.6 dB |
| 500 Hz | 0.04 dB | 13.9 µs | 17 µs | −31.2 dB |
| 1 kHz | 0.12 dB | 7.8 µs | 11 µs | −30.1 dB |
| 2 kHz | 0.22 dB | — | — | −20.1 dB |
| 4 kHz | 0.23 dB | — | — | −20.4 dB |

Timing sets the cap through 1 kHz in this table. Higher rows use ILD alone and omit timing in the loudness contour. At 500 Hz, sweeping the leakage phase through a full cycle at −33 dB gives separate maxima of 0.39 dB and 14.2 µs. Individual ears, room reflections and combined cues could shift these limits. Treat them as cross-checks on the default.

## Why stop near 514 Hz?

This limit is agreed (D-25). In plain words: cross-feed only helps if the other speaker's sound arrives with the right timing against the main speaker's sound. That timing depends on where the head is. Moving 15 cm to one side brings one speaker closer and the other farther. This changes the difference between the two path lengths by about 17 cm.

- At 100 Hz a wavelength is 3.4 m, so 17 cm changes nothing.
- At 514 Hz, 17 cm is a quarter of a wavelength. A cross-feed tuned for the centre does nothing useful at the edge.
- At 1 kHz, 17 cm is half a wavelength. At the edge, the cross-feed does the opposite of what it does at the centre.

Training averages the error over all positions. Above this frequency, cross-feed has no net benefit, and the optimiser would mostly avoid it anyway. The hard limit writes down what the physics enforces. It also stops training from finding a fluke that fits only the measured points.

Above the limit, the cross paths are simply not built. William notes that this removes noise from the optimisation. Fewer free values means fewer ways to fit noise or flukes at the measured points. Claude adds that a cross filter that only works below about 500 Hz can be computed at a much lower sample rate. For example, 2 kHz in place of 48 kHz cuts its number of values about 24-fold for the same length in time. The quarter-wavelength criterion and the 257 Hz taper start are judgment calls within that physics. The limit scales inversely with the size of the listening volume: a volume twice as wide halves it.

The worked geometry follows. Use a 30 cm cube centred on the listener. Let the half-width be `h=0.15 m` and the speakers be at `(±R/2, √3R/2, 0)`. The direct path-length difference is zero at the centre. Its largest magnitude occurs at ear height on the two front vertical edges, `(±h,h,0)`. At `R=1.2 m`, the paths are `√(0.75² + 0.8892²) = 1.1633 m` and `√(0.45² + 0.8892²) = 0.9966 m`. The maximum change from centre is `Δ=0.1667 m`, or 0.3333 m edge to edge.

Keep the cross speaker within a quarter cycle of its centre alignment so its contribution still has a component in the intended direction everywhere. The condition is `360° × fΔ/343 < 90°`, or `f < 343/(4Δ) = 514 Hz`. At fixed ±30° this gives 504 Hz at 1 m, 514 Hz at 1.2 m, 525 Hz at 1.5 m and 536 Hz at 2 m. William estimates the listening distance at 1 to 1.5 m, so the limit hardly depends on distance. It is set mainly by the size of the cube. Far away, `Δ → 2h sin(30°)=h`, so the limit approaches 572 Hz and scales inversely with cube width. This bounds coherence of direct arrivals under the chosen criterion. Reflections can change where correction is effective.

### How sure is this?

- The arithmetic has been checked.
- The quarter-wavelength criterion is a judgment call. At half a wavelength, about 1,030 Hz for the assumed geometry, the effect fully reverses: a cross-feed tuned for the centre does the opposite at the edge.
- The analysis covers direct sound only. Reflections are not included.
- The number is recomputed from the measured distances and cube (see the [setup guide](../05-plan/setup-guide.md)).

**Reflections.** William asked whether reflections change the limit. This is Claude's reasoning and is not verified against measurements. The calculation uses the direct sound of the two speakers. A reflection (sound that bounces off a wall, the floor or the ceiling) acts like an extra copy of a speaker. It is farther away and arrives from another direction.

How fast the timing between two arrivals changes as the head moves depends on how different their directions are. The two speakers' direct sounds arrive 60 degrees apart. Most reflections arrive from directions farther from the other speaker than that, for example from a side wall, the floor, the ceiling or the back wall. Their timing against the other speaker changes faster as the head moves. So cross-feed used against them stops working at a lower frequency, roughly 250 to 500 Hz.

So reflections do not raise the limit. Most of them make cross-feed fail at lower frequencies, not higher. The exception is a reflection that arrives from nearly the same direction as the other speaker's direct sound. It is weak next to that speaker's own direct sound, so it is not expected to matter. Below the limit, where reflections add up to standing waves (the room's loud and quiet spots at particular frequencies), cross-feed remains available. The training run with no cap is the check that includes real reflections.

Empirical confirmation comes from the no-cap training run in the [sensitivity check](#sensitivity-and-decision). That run builds the cross paths at all frequencies. Look at where the optimiser puts cross-feed by frequency. If it puts almost none above the limit unprompted, the argument holds.

## Short listening test, only if needed (D-26)

The earlier 40 to 45 minute test with adaptive runs per band and side is rejected (R-16): William will not sit through it. This short version, proposed by Claude, is agreed (D-26). Run it only if the sensitivity check shows that the cap costs accuracy.

1. Bypass the corrector. Match speaker gains and arrival times at the seat. Use one band, 80 to about 510 Hz: 0.8-second pink-noise bursts (equal energy per octave) with 50 ms fades, at about 65–70 dB sound pressure level at the seat.
2. Run 16 trials. Each trial has two intervals with the same noise sample. In one of them, add a same-polarity, synchronous copy to the other speaker at the loose cap: −20 dB, with the same taper above 257 Hz. Use both speaker sides, in random order.
3. Match average seat level between the two conditions. Vary each interval's overall level at random by ±1.5 dB to hide simple loudness cues. The script orders the two intervals at random. Keep the head centred. Pick the interval in which the sound moved inward. Hide the answers until the end.
4. 12 or more correct out of 16 means William can hear the copy. The chance of doing that by guessing is about 4 percent. Then use the strict cap. Fewer than 12 correct means the copy was not shown to be audible in this test. The comparison is about detection. Ask about preference separately in the main randomised, loudness-matched listening trials.

A few practice trials come first. The whole test takes about five minutes.

## Enforce during training

For each input, constrain the linear frequency responses by `|Hcross(f)| ≤ C(f)|Hdirect(f)|`. This also handles a zero direct response. Projection clips offending complex gains after each update, then refits real finite filters and rechecks a denser frequency grid. A penalty on squared excess charges only outside the cap, but can leave violations. A barrier charges near the boundary from inside and needs a feasible start. A Lagrange multiplier is an adaptive price per violated constraint. It needs convergence and a final check.

What is built uses projection (Claude's choices, `speaker_correction.cross_feed_constraint`). Each cross path is kept in a capped representation: a few band-limited basis filters, the Slepian sequences, with nothing trainable above the upper limit. A 36,001-tap cross path at 48 kHz then has 748 values. The bound carries a floor, `|Hcross(f)| ≤ C(f)|Hdirect(f)| + tolerance`, because no finite filter is exactly silent over a band. The tolerance starts at −80 dB as a plain gain, so a direct path that boosts one band does not loosen the cap in another. The same floor bounds the representation's leakage above the upper limit, relative to the path's own peak. The projection clips each offending gain on a grid of 16 points per tap, maps the result back onto the representation, and repeats. It then scales the cross path down, if needed, until the bound holds at every frequency, not only on a grid. On a grid of 64 points per tap, Taylor's theorem with a remainder bounded from the taps gives the most the cross gain and the least the direct gain can be within half a grid step of each point, and the scaling holds the one under the cap times the other. The least-squares fit and every later training update call the same projection.

The agreed order puts the linear room filters before the per-speaker neural stages (D-14). Each neural stage sees the whole signal for its speaker, including the bass it receives from the other channel. The cap applies only to the linear filters. Check cross-feed on the final digital outputs (D-18). Claude proposes setting a tolerance at the final outputs for leakage from the cross filters above the upper limit. Measure higher-frequency products of cross-fed bass made by the per-speaker neural stage separately. They are part of the driver correction and do not count as a breach. The uncapped run keeps cross paths available above the limit to check whether using them helps.

What is built to read it (Claude's choices, `speaker_correction.measure_cross_feed`): feed a left-only input and a right-only input, each ending in digital silence longer than twice the linear paths' reach. Then give it both inputs, the linear outputs (each speaker's drive after the four filters and the alignment) and, when there are any, the final outputs after the neural stages. For each input it returns, by frequency from 0 Hz to Nyquist, the linear direct and opposite responses and their ratio. A direct response of zero gives an infinite ratio. Because the outputs ring out before the end, each response is exact to rounding: the whole output's spectrum over the whole input's. Against a cap preset it gives the excess `|Hcross| − (C|Hdirect| + tolerance)`, so leakage above the upper limit is judged against the tolerance alone. With final outputs it also gives the final responses and, apart from them, the products: the power the opposite speaker's neural stage adds to its drive, which a solo input fills with cross-fed signal only. It reports the products against the power the direct path delivers, never against the cap. Nothing is masked above the upper limit, so the uncapped run's cross paths there stay visible.

If the sum test calls for a joint module (D-16, Q-25), cap the cross-feed it can add inside the network. Check total digital output with left-only and right-only tones, noise and music at several levels. Count new frequencies and delayed copies under the same cap. Check sustained sounds and short windows around sharp sounds. Repeat on signals kept out of training. A probe only covers the sounds used in the check.

## Sensitivity and decision

This check comes first (D-26), proposed by William. Train **strict cap, loose cap, and no cap**, first in simulation and then on recordings from the rig. Keep the data, model and training settings matched. Compare **mic error on validation data** and **cross-path level by frequency** in both directions (`measure_cross_feed`, [above](#enforce-during-training)). In the no-cap run, check whether the optimiser puts cross-feed above the upper limit (D-25). Use repeat recordings to judge whether error differences exceed measurement variation. **If the errors are close, use the strict cap. If they are not, the [short listening test](#short-listening-test-only-if-needed-d-26) decides.** At home, check speaker distance and the cube ([checklist](../05-plan/at-home-checklist.md), [setup guide](../05-plan/setup-guide.md)). Check the chosen cap with hard-panned music at the centre and nearby seats.

The queued experiment `experiments/cross-feed/` runs this check in simulation (`speaker_correction.cross_feed_comparison`). On one generated volume it fits Route A's linear-only baseline through one forward model four times: strict, loose, no cap, and strict with a −33 dB cap below 80 Hz as well (Q-05). The fits share the takes, the forward model, the target, the effort penalty and the training budget; only the cap differs, and the no-cap fit is given none. The taper start and upper limit come from the documented geometry (1.2 m, 30 cm cube, ±30°: 257 and 514 Hz). Every fit is scored on the same validation takes on the simulator's truth, as the whole error and as the error between 80 and 250 Hz (P-23). Differences are paired on the take, and each take's value is kept with their spread. A left-only and a right-only input read each fit's opposite over direct output by frequency, in both directions. The capped fits are checked against the −80 dB enforcement tolerance there. `plot.svg` draws both directions with the cap curves, and the uncapped curve above 514 Hz.
