# Level limits

The playback function checks every signal before it plays (P-27). There are two kinds of limit. The peak limit is digital [full scale](../GLOSSARY.md#full-scale), which the gain setting already fixes (D-27). The sustained limits say how much power a test sound may hold over time in each driver's range. They are read off music: no test sound may load a driver harder than the loudest music does. [Measurement](measurement.md#level-limits-checked-before-playback-p-27) · [Evidence](../06-research/tweeter-sustained-level.md)

Status: the pre-check and the principle are agreed (P-27). In the thirteenth round William accepted the starting values and the recommendations as a package (P-28). The final values come from William's own music (Q-24).

## Starting limits

| | Fast average, 0.8 s | Slow average, 20 s | Basis |
|---|---:|---:|---|
| Woofer band, below 2.6 kHz | −11 dBFS | −14 dBFS | The average level of the quietest of 54 chart songs from 2024, which is the strict end of that sample. |
| Tweeter band, above 2.6 kHz | −24 dBFS | −27 dBFS | The same music, less the 13 dB by which the average spectrum of 12,345 tracks puts the tweeter band below the whole. |

Check [true peak](../GLOSSARY.md#true-peak) against full scale (P-35). The limit needs no further number here.

How to read the table:

- [dBFS](../GLOSSARY.md#dbfs) means decibels relative to full scale. The levels are [RMS levels](../GLOSSARY.md#rms-level), a measure of average power. On this scale a steady tone whose peaks touch full scale reads −3 dBFS.
- The values are for one speaker's signal, for music scaled so that its highest peak is at full scale.
- Each number is the highest value the music reaches under that average. A test sound passes if it stays at or below all four.
- The fast column is 3 dB above the slow column. That gap is the weakest part of the table. See [how sure](#how-sure-is-this).

The four numbers rest on two sourced figures and one offset. They are starting values in the same sense as in the [cross-feed cap](cross-feed-cap.md): something to plan with until the rig gives better ones.

## The principle

1. **Peak.** Nothing can exceed full scale, because the converter cannot output more. The gain is set so that full scale is the loudest peak wanted (D-27). There is nothing to derive.
2. **Sustained.** The corrector is only ever used on music, film and speech. A test sound that loads a driver harder than the loudest of that material teaches nothing the corrector needs. So the limit is measured on the music itself, separately for the woofer and the tweeter.
3. **No margin.** A test sound may be exactly as demanding as the music and no more. See [margin](#margin).

The principle uses no figure that KRK has not published. It rests on one assumption: music that peaks at full scale at the fixed gain is safe for the speakers. That is how the speakers are used every day once the gain is set, and the level check confirms it (D-22).

### Did the principle hold up?

Mostly. Three points came out differently from Claude's proposal.

- **One average is not enough.** The proposal was one average with the time constant of the tweeter's coil. That leaves a hole. See [why two averages](#why-two-averages).
- **It does not cover the woofer's travel in the low bass.** An average of power says nothing about how far the cone moves. See [what the limits do not cover](#what-the-limits-do-not-cover).
- **The level check uses music-shaped noise in the tweeter band.** A burst at full scale above 2.6 kHz goes beyond anything music does there. See [tones and bursts](#tones-and-bursts).

## The check

The same small function does two jobs. Run on music, it produces the limits. Run on a test sound, it says whether the sound stays within them.

For one speaker's signal:

1. **Split the signal at 2.6 kHz.** This is the Rokit's [crossover](../GLOSSARY.md#crossover), the frequency where the speaker hands over from the woofer to the tweeter. The part below is the woofer band. The part above is the tweeter band. Use a gentle filter pair, with a slope of 12 dB per octave (a second-order Butterworth low-pass and high-pass).
2. **Square each band's samples.** The square of the signal is proportional to the electrical power sent to the driver.
3. **Pass each band's power through two [running averages](../GLOSSARY.md#running-average).** One has a [time constant](../GLOSSARY.md#time-constant) of 0.8 s and one of 20 s. Each is the simplest kind, a first-order average: it moves a fixed fraction of the way towards the present value at every sample, as a warm object approaches the temperature of its surroundings.
4. **Note the highest value each average reaches.** That gives four numbers per signal. Express them in dBFS.

**To set the limits:** scale each music excerpt so that its largest sample is at full scale. Run the function on each channel of each excerpt. Each limit is the highest value found over all excerpts and both channels. Use whole tracks, or excerpts of at least a minute, so that the slow average has time to settle.

**To check a sound before it plays:** check true peak against full scale (P-35), then run the sustained level check on each speaker's signal. If any of the four values would exceed its limit, the sound is not played. The function reports which limit failed and by how many decibels. It never alters the sound. The averages carry on from one sound to the next and fall during silence, as a coil cools. So ten sweeps in a row are judged as one long sound, and a rest between sounds counts.

The check applies to everything that plays, including music. The music the limits were read from passes by construction. The starting limits live in the design document, and the measured ones in `rig/measured.toml`, committed by William ([ADR 0003](../docs/adr/0003-who-does-what.md#decision)). The pre-check only reads them, so the [agent](../GLOSSARY.md#agent) cannot change them (Q-22).

### Why these bands

- **One split at 2.6 kHz is enough.** The Rokit has two drivers and two amplifiers, and the published crossover frequency is the only place where they divide.
- **The slope of the real crossover is not published, and it matters by about 2 dB.** A very steep filter in the check would leave a hole. A steady tone just below 2.6 kHz would count as woofer sound and be allowed at the woofer's limit. The real tweeter would still receive a good part of it, roughly 9 dB more than music gives it. A gentle 12 dB per octave filter counts such a tone into the tweeter band. Real two-way speakers rarely use a gentler slope than that. This last point is judgement, not a sourced fact.
- **The cost of the gentle filter.** If the real crossover is steeper (24 dB per octave is common), the check counts a little too much music into the tweeter band. The tweeter limit then comes out about 2 dB too high. That is small next to the 10 dB and more by which music tracks differ from each other. No correction is made for it.
- **Calculation.** The 2 dB and 9 dB figures come from passing the published average music spectrum through filters of different slopes. The tweeter band's share is −12.6 dB at 12 dB per octave, −13.6 dB for an ideal sharp cut and −14.8 dB for a 24 dB per octave Linkwitz-Riley filter, a common crossover type.
- **No separate low-bass band.** See [what the limits do not cover](#what-the-limits-do-not-cover).

### Why two averages

A driver heats in stages. The voice coil, the wire that carries the signal, heats first and fast. The magnet and metal around it follow slowly.

- **VERIFIED.** Chapman measured a tweeter voice-coil time constant of 0.8 s. His bass driver had 7.4 s for the coil, 19.2 s for the gap around it and 3240 s for the magnet. [Research note, Q1](../06-research/tweeter-sustained-level.md#how-fast-can-a-dome-tweeter-overheat)
- **Judgement.** The fast average uses Chapman's 0.8 s. A first-order average of power with the coil's time constant is a crude model of the coil's temperature. The slow average uses 20 s, rounded from the 19.2 s gap constant. It stands for everything slower than the coil. No slow constant is published for any tweeter, so 20 s is a stand-in: long next to the coil, short next to a music track.

Why one average fails, either way:

- **Only the fast average.** A steady tone could sit for minutes at the level of the music's loudest second. Music is that loud only briefly. Its average over a track is several decibels lower. The slow parts of the driver would get more heat than music ever gives them.
- **Only a slow average.** A one-second burst could be about ten times stronger than the limit and still pass, because the rest of the window is silent. The coil follows within a second and would get hotter than music ever makes it.

The research note suggested one rolling 10 s window. That is the second case. Ten seconds is not the time constant of any part. It was chosen as several times 0.8 s. It is a reasonable slow average and a poor model of the coil. The 0.8 s constant is better founded for the coil, but it cannot stand alone either.

With both averages, a test sound may be as hot as music's hottest second for about a second, and as hot as music's average for as long as it likes.

**Both drivers use the same two time constants.** The woofer's coil is slower than 0.8 s. Using 0.8 s for it is a simplification. It keeps the check to one rule.

**A two-number version exists.** Apply the slow limit to the fast average and drop the fast limits. A test sound may then never exceed music's average level, even for a second. This is stricter, has no hole and needs only two numbers. It costs the gap between the columns: 3 dB with the starting values, and more if William's music turns out to vary more. Keep four numbers until the gap is measured (Q-24). Reconsider the two-number version if the gap is about 3 dB or less (P-28).

### Margin

None. The strict reading of the principle is that a test sound may equal the music.

- A margin above the music would be a claim that the tweeter tolerates more than music gives it. Nothing published supports any figure. The research note's "about 3 dB" was a judgement call.
- A margin below the music is not needed. Music at this level is everyday use.
- The known errors in the check are about 2 dB (crossover slope) and a few decibels (the stand-in slow constant). They can fall either way. Music tracks differ from each other by far more.
- A limit that is too strict costs only sweep level, which longer or repeated sweeps win back.

## Where the starting values come from

Each step says whether it is sourced, calculated or judged.

### Step 1: how far the average sits below the peak

| Source | Peak above average |
|---|---|
| EAW, Rane, Elliott ([research note, Q3](../06-research/tweeter-sustained-level.md#peak-to-average-ratio-of-music)) | 10 to 20 dB. About 6 dB for the most compressed recordings. |
| 54 chart songs from 2024 (iZotope), converted as below | 9 to 14 dB, typically 11 dB |

- **VERIFIED.** Ian Stewart measured the 54 songs that reached the top ten of the Billboard Global 200 in the first half of 2024. Their integrated loudness averaged −8.3 LUFS with a standard deviation of 1 LU. The loudest was −6 and the quietest −11.1. Four in five reached or passed full scale at their peaks. [iZotope, Mastering trends in 2024](https://www.izotope.com/en/learn/mastering-trends.html)
- LUFS is the broadcast measure of a programme's average loudness. It is an RMS level with a mild frequency weighting, summed over both channels. A difference of 1 LU is 1 dB.
- **Calculation.** For music with the published average spectrum and two equally loud channels, the LUFS figure is 2.7 dB above one channel's RMS level in dBFS. Of this, 2.3 dB comes from summing two channels and from the measure's fixed offset, and 0.4 dB from its frequency weighting applied to that spectrum. So −8.3 LUFS is about −11 dBFS for one speaker, −6 is about −9, and −11.1 is about −14. This conversion is mine and goes beyond the research note. The weighting filter was entered from memory of the ITU-R BS.1770 standard, not from an opened copy. It reproduces the standard's known gain of 0.69 dB at 997 Hz.
- **Range.** −9 to −14 dBFS for current chart music. Down to about −20 dBFS for recordings with wide dynamics, such as much classical music.
- **Starting value: −14 dBFS.** This is the strict end of the chart sample. The limit is set by the loudest music William plays, which is not known yet. A value that is too low only costs sweep level. A value that is too high defeats the limit. The −20 end is not taken, because it would only be right if nothing in the collection were louder than a wide-dynamics recording.
- The woofer band holds nearly all of the power. Its level is 0.2 dB below the whole signal's. The woofer's slow limit is therefore the same −14 dBFS.

### Step 2: how much of the power is in the tweeter band

| Source | Tweeter band below the whole signal |
|---|---|
| Elliott's chart, 3 kHz crossover, "approximate" | about 8 dB (15%) |
| Average spectrum of 12,345 tracks, through the check's filter | 12.6 dB (5.5%) |
| The same, ideal sharp cut at 2.6 kHz | 13.6 dB (4.4%) |

- **VERIFIED.** Elowsson and Friberg give a fitted curve for the average spectrum of 12,345 popular tracks, in equations 5 and 6 of their paper. The spectrum is power per hertz, smoothed over a sixth of an octave. Tracks differ from the average by a standard deviation of about 4.5 to 6.5 dB between 3 and 10 kHz. The most percussive eleventh of the tracks is about 1.5 to 5 dB above the middle group in that range. The last two figures are read off their Figures 3 and 7 by eye. [Elowsson and Friberg, AES Convention Paper 9762](https://www.diva-portal.org/smash/get/diva2:1108529/FULLTEXT02)
- **Calculation.** I integrated the fitted curve from 30 Hz to 15.7 kHz through the check's filters. The research note's own integration gave "about 5%" from 94 Hz. Mine agrees: 4.7% over that range with a sharp cut. One detail: equation 5 as printed has a positive first coefficient. With that sign the curve does not match the paper's Figure 5. With a negative sign it meets equation 6 at the joining point to within 0.03 dB, so I used the negative sign. It affects only the bass and changes the tweeter share by 0.2 dB.
- **Range.** 8 to 14 dB. Bright, percussive music is at the 8 dB end.
- **Starting value: 13 dB.** It is the calculated figure for the average of a very large sample, rounded. It is also the strict end.
- Tweeter slow limit: −14 − 13 = **−27 dBFS**.

### Step 3: how far the loudest second sits above the average

- **VERIFIED.** In the same 54 songs, the highest short-term loudness is 2 to 4 LU above the integrated loudness. Short-term loudness uses a 3 s window. [iZotope](https://www.izotope.com/en/learn/mastering-trends.html), [EBU Tech 3343, section on loudness time scales](https://tech.ebu.ch/docs/tech/tech3343.pdf)
- **Judgement.** The fast limits are set 3 dB above the slow limits, the middle of that range. A 0.8 s average is quicker than a 3 s window, so the true gap for a 0.8 s average is at least as large. Taking the 3 s figure is therefore on the strict side.
- **NOT FOUND.** The same figure for the tweeter band alone. Meyer Sound and Klippel say that music is more uneven in level at high frequencies ([research note, Q3](../06-research/tweeter-sustained-level.md#peak-to-average-ratio-of-music)), so the gap there is probably larger. Using 3 dB is again strict.
- Fast limits: −14 + 3 = **−11 dBFS** for the woofer band, −27 + 3 = **−24 dBFS** for the tweeter band.

### The whole range

| | Loud, bright end | Starting value | Quiet, dull end |
|---|---:|---:|---:|
| Woofer band, slow | −9 dBFS | −14 dBFS | −20 dBFS |
| Tweeter band, slow | −17 dBFS | −27 dBFS | −34 dBFS |

The tweeter value spans 17 dB. Which music William plays decides it. That is why the values are measured at home and not argued further here.

## What the limits allow

All figures follow from the starting limits and move with them. They are calculation: each stimulus was passed through the check, by simulation of the two averages, and its level raised until one limit was reached. One case, the 10 s sweep, was also checked sample by sample at 48 kHz and agreed to within 0.1 dB. Levels are RMS. A tone's or sweep's peak is 3 dB higher.

### Sweeps

A sweep is a tone that glides from low to high. A log sweep spends equal time in each octave, and 29.5% of its length above 2.6 kHz ([research note, Q5](../06-research/tweeter-sustained-level.md#q5-how-long-does-a-log-sweep-spend-above-26-khz)).

| Log sweep, 20 Hz to 20 kHz, one level throughout | Highest level, alone | Highest level, repeated without pause | Limit reached |
|---|---:|---:|---|
| 5.5 s | −23 dBFS | −23 dBFS | Tweeter, fast |
| 10 s | −24 dBFS | −24 dBFS | Tweeter, fast |
| 30 s | −24 dBFS | −24 dBFS | Tweeter, fast |
| 60 s | −25 dBFS | −25 dBFS | Tweeter, slow |
| 87 s | −25.5 dBFS | −25.5 dBFS | Tweeter, slow |

- **The tweeter band sets the level of every sweep.** A sweep is a steady tone for as long as it is in the band. So it may be about as loud there as music's loudest second: about −24 dBFS, with peaks at −21 dBFS.
- **This is 12 dB below REW's default sweep level** of −12 dBFS. REW is the measurement program quoted in the research note. A sweep at REW's default would fail the check.
- **Is −24 dBFS useful?** Probably yes. An example, not a plan: if full scale is set to 100 dB SPL peak at the seat, a −24 dBFS sweep is about 76 dB SPL. REW's author calls about 75 dB SPL enough for room measurements ([research note, Q4](../06-research/tweeter-sustained-level.md#q4-what-do-measurement-sources-recommend-or-warn)). The real figure depends on the gain chosen at home. The repeatability floor shows whether the sweeps are clean enough.
- **If more is needed, there are two ways.** Repeat the sweep and average the recordings. Each doubling gains about 3 dB over steady room noise. Or let the sweep be louder below the crossover than above it. A 10 s sweep that stops at 1 kHz may be −11 dBFS, which is 13 dB more. The analysis divides by the signal that was played, so a sweep whose level changes on the way up is still a valid measurement. Neither is a change to the plan. They are options if sweeps turn out noisy.
- Sweep markers and the ten-minute drift sweeps (P-10) are sweeps like any other and follow the same table.

### Noise and multitones

These are steady, so the slow limits decide.

| Steady signal | Highest level | Limit reached |
|---|---:|---|
| Pink noise, 20 Hz to 20 kHz (equal power in each octave) | −22 dBFS | Tweeter, slow |
| White noise (equal power in each hertz) | −26 dBFS | Tweeter, slow |
| Any signal with the spectrum of average music | about −14.5 dBFS | Tweeter, slow |

- Pink noise has 30% of its power in the tweeter band. Average music has about 5%. That is why pink noise must be about 7 dB quieter than music-shaped noise.
- A multitone, many steady tones at once (D-08), follows the same rule: its tweeter-band part may total −27 dBFS and its woofer-band part −14 dBFS. A multitone shaped like music can be about 7 dB louder than one shaped like pink noise. `multitone.generate_multitone` checks the combined waveform, never each tone alone: two tweeter tones each at a held tone's highest level total 3 dB more, past the slow limit. A take plays one through `multitone_stimulus.multitone_stimulus`, which checks the whole drive again, silence and the 24-bit grid included, before it can play.

### Tones and bursts

| Tone | Highest level, held | Limit reached |
|---|---:|---|
| Below about 1 kHz | −14 dBFS | Woofer, slow |
| 2 kHz | −21 dBFS | Tweeter, slow |
| 2.6 kHz | −24 dBFS | Tweeter, slow |
| 5 kHz and above | −27 dBFS | Tweeter, slow |

A full-scale tone reads −3 dBFS. So a held tone must be 11 dB below full scale in the woofer band and 24 dB below it in the tweeter band. Between 1 and 2.6 kHz the gentle filter counts part of the tone into the tweeter band, so the allowed level falls gradually.

A burst is a tone switched on briefly. It may be louder, because the averages have no time to rise.

| Burst length | Woofer band, highest level | Tweeter band, highest level |
|---|---:|---:|
| 10 ms | full scale | −5 dBFS |
| 50 ms | full scale | −12 dBFS |
| 0.1 s | full scale | −14.5 dBFS |
| 0.2 s | −4.5 dBFS | −17 dBFS |
| 0.5 s | −7.5 dBFS | −20.5 dBFS |
| 1 s | −9.5 dBFS | −22.5 dBFS |

- **Longest burst at full scale:** 0.14 s in the woofer band and 6 ms in the tweeter band.
- **Rest between bursts.** The slow limit sets it. The share of time a burst is on must not exceed the ratio of the slow limit to the burst's level. Examples that pass when repeated without end: a 0.1 s burst every 2 s at −15 dBFS in the tweeter band or at −3 dBFS (full scale) in the woofer band. A 50 ms burst every 2 s at −12 dBFS in the tweeter band.
- **Distortion measurement.** Steady tones work up to the held levels above. For higher levels, use bursts. This matches standard practice ([research note, Q4](../06-research/tweeter-sustained-level.md#q4-what-do-measurement-sources-recommend-or-warn)). The research note's suggested start, bursts of at most 1 s with at least 10 s rest, passes at −22.5 dBFS in the tweeter band.
- **The level check (D-22) is affected.** Below 2.6 kHz, short bursts can reach full scale if they pass the check. In the tweeter's range above 2.6 kHz, use music-shaped noise in place of held tones (P-28). Music-shaped noise spreads its power across frequencies much as music does. It still has to pass the check. The one published look at the limiter places it before the crossover, acting on the whole signal ([research note, Q2](../06-research/tweeter-sustained-level.md#q2-typical-long-term-power-of-a-1-inch-dome-and-whether-the-active-design-makes-it-safe)). That was inferred from another model's circuit. If it holds, bursts below the crossover test the limiter fully.

## What the limits do not cover

- **The woofer's travel in the low bass.** The Rokit has a port, an opening that strengthens the bass. Below the frequency the port is tuned to, the air in the box no longer holds the cone back, and the cone moves much further for the same signal. Damage from this depends on how far the cone moves at each instant. It does not depend on heat. A power average does not measure it. A held 25 Hz tone at −14 dBFS passes the check, and its peaks are 11 dB below full scale. Whether music ever moves the cone that far depends on the music.
  - The principle could cover it with a third band below the port's tuning, with limits read off music in the same way. The research note did not look at cone travel. The port's tuning is not published. Music differs most of all in the lowest bass (Elowsson and Friberg, Figure 4), so the limit would swing widely with the choice of excerpts.
  - Add no third limit (P-28). Sweeps are held to about −24 dBFS by the tweeter limit, so they move the cone little. The case that remains is a deliberate loud tone below the speaker's range. One published measurement shows the Rokit's distortion climbing rapidly below 45 Hz ([hardware on hand](../06-research/hardware-on-hand.md)). Tell the agent to keep held tones at or above 45 Hz.
- **Hearing.** The limits protect drivers. The hearing rule is separate (D-24).
- **What the room and knobs do.** The check sees only the file. The mic-based stop rule covers the rest (D-29).
- **Music processed by the corrector.** Reject a version if its true peak exceeds full scale or if it fails a sustained limit (P-01, P-27, P-35). A boost in the treble can take a file over the tweeter limit. If any version fails, report which limit failed and by how much, then regenerate all versions at one lower input level. Check them again before playback. Report how many excerpts needed this (P-36). Leave room for boost and peak growth when setting the input level (P-40). The gate is `speaker_correction.processed_output.check_processed_output`: it runs the pre-check on each version's floating-point samples before they are written to a file, where an integer encoding would clip an overshoot and hide it. Only a valid version gives its samples for playback, unchanged. A refused one keeps its samples and reports its failures. The playback program still checks the signal again before it plays.
- **Music corrected live.** The real-time corrector's stream comes in blocks, so no whole file is there to check. The Rust core's `TruePeakCheck` reads the same true peak as the stream arrives. It holds each channel back by 64 frames, the samples after a frame that the waveform up to the next frame depends on, so an overshoot that straddles a block boundary is caught. A frame is released only once it has passed; from the first refused frame on, both channels are silence. A hard cut to silence rings after the last frame, so a frame also passes only if the frames up to it followed by silence stay at or below full scale: no cut the check makes overshoots. A loud signal can therefore be refused although its own true peak passes, such as a steady tone at 0.88 of full scale (−1.1 dB). The sustained limits are not checked on the live path. This is proposed as P-42 and awaits William's confirmation. See [the true-peak reference](../runtime/reference/precheck/true-peak/README.md) and [runtime.md](runtime.md#latency).

## How the values are finalised

1. William picks music excerpts that include the loudest and brightest things he plays. Film and speech count if he wants them covered.
2. The function is run on them as described under [the check](#the-check). No sound is played and no hardware is needed. It can be done before the first take.
3. The four results replace the starting values. They are committed to `rig/measured.toml` as a `sustained_limits` table holding all four: `woofer_fast_dbfs`, `woofer_slow_dbfs`, `tweeter_fast_dbfs` and `tweeter_slow_dbfs`, in dBFS. The pre-check uses the starting values while the table is absent and the four from the table once it is there. A table missing one of the four is an error, never a mix. See the [at-home checklist](../05-plan/at-home-checklist.md) (Q-24).
4. Compare them with the range above. A result outside the range means a mistake in the scaling or the function, or unusual music. Look before using it.
5. If the fast and slow results are within about 3 dB of each other, consider the two-number version.

**What would make the limits unnecessary.**

- A published long-term power rating for the Rokit's tweeter that its 20 W amplifier cannot exceed. Or evidence that its limiter guards against heat. Neither was found.
- Sweeps and tones that are clean enough well below the limits. The limits then never bind. They stay as a guard against a mistake and cost nothing.

**What would make them wrong.**

- Excerpts that leave out William's loudest or brightest music. The limits are then too strict. That is harmless.
- Music not scaled to peak at full scale before measuring. The limits are then too low by the same amount.
- A gain set so high that music itself strains the speakers. The principle assumes music at full scale is safe.
- A real crossover gentler than 12 dB per octave, or not at 2.6 kHz.
- The points under [what the limits do not cover](#what-the-limits-do-not-cover).

## How sure is this?

- **Sourced.** That a held tone heats a tweeter far more than music at the same peak, and within seconds. The 0.8 s coil constant, from one tweeter that is not the Rokit's. The loudness of 54 chart songs. The average spectrum of 12,345 tracks. All are in the [research note](../06-research/tweeter-sustained-level.md) or under [sources](#sources).
- **Calculation.** The tweeter band's share of music power. The conversion from LUFS to dBFS for one speaker. Everything under [what the limits allow](#what-the-limits-allow). The arithmetic was run twice in different ways for the sweep. It has not been checked by a second person.
- **Judgement.** The 20 s slow constant. Using one pair of time constants for both drivers. The 12 dB per octave filter. Taking the strict end of each range. The 3 dB between the fast and slow columns, which is the least certain number here: it comes from 54 songs, a 3 s window and the whole signal, and is applied to a 0.8 s average and to the tweeter band.
- **Not known.** The Rokit tweeter's rating, its coil, its limiter's behaviour and its crossover slope. Whether the limits protect anything that needed protecting. The research note calls the limit cheap insurance, not a proven need. This note does not change that.
- **Expected accuracy.** The form of the check is sound to a few decibels. The starting values could be off by 5 to 10 dB for William's music, in either direction. The measurement at home removes that part.

## Sources

- [Tweeter risk and sustained level](../06-research/tweeter-sustained-level.md). The project's research note. Everything on heating, Chapman's time constants, peak-to-average figures, REW and burst practice comes from it.
- **Opened for this note.** [Elowsson and Friberg, Long-term Average Spectrum in Popular Music, AES Convention Paper 9762, 2017](https://www.diva-portal.org/smash/get/diva2:1108529/FULLTEXT02). Read as extracted text and page images: section 2.2, equations 5 to 7, Table 1, Figures 3 to 7.
- **Opened for this note.** [Ian Stewart, Mastering trends in 2024, iZotope, 16 July 2024](https://www.izotope.com/en/learn/mastering-trends.html). Read as a fetch tool's extract, not the page as displayed. A company blog, not a study.
- **Opened for this note.** [EBU Tech 3343, 2023](https://tech.ebu.ch/docs/tech/tech3343.pdf). Used only for the 400 ms and 3 s loudness windows.
- **Not opened.** ITU-R BS.1770, the standard that defines LUFS. Its weighting filter was entered from memory. Deruty and Tardieu's study of 4,500 tracks, which a search result described and the publisher's page refused.
- **NOT FOUND.** Measured figures for how the tweeter band's level varies over seconds in music. Any time constant for the slow heating stage of a dome tweeter.
