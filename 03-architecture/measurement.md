# Measurement

## Rig

- Two active speakers, each with its own amplifier. They form an equilateral triangle with the upright reference position. The left speaker is at −30° and the right at +30° from straight ahead. This matches the geometry of the published formulas used to estimate the cross-feed cap (A-12, P-19).
- One measurement microphone on a stand.
- A computer that plays and records at the same time.

Two requirements follow from using a sample-by-sample loss:

1. **Playback and recording must stay aligned for the whole take.** See the next section.
2. **A calibrated mic.** The mic's own frequency response must be removed from the recordings, or the corrector will correct the mic (A-05). Its sensitivity must be known too, so that recordings are in absolute SPL.

## Hardware on hand

- A miniDSP UMIK-1 USB measurement mic. It has a calibration file and its own clock. It records at 48 kHz only (D-23).
- Two KRK Rokit 5 G3 active monitors. Each has its own amplifier and rear volume knob. Its internal crossover splits one input between the woofer and tweeter. See [the signal chain](../01-idea/signal-chain.md).
- A PreSonus AudioBox iTwo interface for speaker playback and mic inputs (Q-20).
- A PreSonus M7 condenser mic for timing (Q-19).

The AudioBox iTwo and M7 were confirmed by William in the twentieth round. See [hardware on hand](../06-research/hardware-on-hand.md) for background. Three findings affect the rig:

- **The Rokit has a built-in limiter.** A [limiter](../GLOSSARY.md#limiter) turns the gain down when the input gets too loud. Its threshold is not hunted for. A short level check shows whether it matters below the chosen ceiling. See [level check and hearing safety](#level-check-and-hearing-safety-d-22-d-24).
- **The Rokit mutes itself after 30 minutes without signal.** It takes one to two seconds to wake. Play something before each take so the start is not lost. The signal level that counts as silence is not published. A higher interface output with lower speaker gain can make false muting during quiet music less likely.
- **The interface's Mix knob stays fully at Playback, as William confirmed. Keep software monitoring off.** Otherwise the timing mic's signal is sent to the speakers.

## Keeping playback and recording aligned (P-11)

Two things can be wrong between what was played and what was recorded:

- **Offset:** the recording starts at a different moment. A marker at the start fixes this, like a clapperboard.
- **Rate:** the DAC and the ADC count time with separate clocks that tick at slightly different speeds. A typical difference is 20 parts per million, which at 48 kHz is about one sample every second. After a minute the two are 58 samples apart. A marker at the start does not fix this.

| Recording option | Alignment | Calibration or condition |
|---|---|---|
| UMIK-1 for recording, interface for playback | Separate clocks. Use sweep markers at the start and end of each take and at intervals in long takes. Estimate the rate difference and resample. | Use the UMIK-1 calibration file. |
| UMIK-1 and existing condenser recorded together | The UMIK-1 has its own USB clock. The condenser records through the interface on the playback clock. Compare the fixed sweep markers in both recordings. Interpolate between them and resample the UMIK-1 to put its samples on the interface's time grid (P-34). | Agreed starting setup (D-19). The UMIK-1 measures the room. The condenser supplies timing. |
| XLR measurement mic through the interface | One clock. Alignment can be sample-exact. | Fallback, about €80. Use an individually calibrated mic or compare it with the UMIK-1 by recording the same sweep from the same spot. This is [transfer calibration](../GLOSSARY.md#transfer-calibration). See [measurement hardware research](../06-research/measurement-hardware.md#affordable-omnidirectional-xlr-mics). |

Use the fixed sweeps to estimate clock drift. The two mics are spaced apart and hear different mixtures of the room. Comparing them on music can mistake changes in the music for changes in the clocks (P-34).

Claude proposes this mounting guidance to test on the rig.

- Put the UMIK-1 upright, with its tip up and at the measurement point. Use its 90° calibration file. Both speakers then reach it at the same angle.
- Mount the condenser on the same stand, 20–30 cm below the UMIK-1's tip and slightly behind it as seen from the speakers. Aim its front at the midpoint between the speakers. Keep it out of the path from either speaker to the UMIK-1.
- Check once with two sweeps, one with the condenser in place and one with it removed. The difference shows how much the condenser body disturbs the measurement.
- Keep both mics fixed relative to each other throughout each take. Record both with the operating system's drift correction turned off.
- Only the UMIK-1's level matters for calibration. Its gain is fixed. The condenser's preamp knob can be set anywhere that avoids clipping, which cuts off peaks that exceed the input range.
- Leave the chair in place and upright.

For the marker method, use a short sweep. A single-sample click has little energy and is smeared by the room. A sweep can be located to a fraction of a sample by comparing the recorded and played shapes at different offsets, a method called cross-correlation.

Use the fixed sweeps as timing markers and interpolate between them (P-34). Follow the ten-minute sweep plan (P-10). Set a tolerance by frequency band before measuring and check it against independent markers. At 10 kHz, a tenth of a sample at 48 kHz is already 7.5 degrees of phase.

`speaker_correction.timing_tolerances.timing_tolerances` turns that policy into numbers: given each band's edges in Hz and the phase error it may carry, it gives each band's tolerance in seconds and in samples at 48 kHz, taken at the band's upper edge, where a timing error moves the phase most. The same allowance gives a lower band a wider tolerance. It reads no take, so what a recording shows cannot widen it. Its rows, keyed by band, go in `rig/measured.toml` as `alignment.timing_bands`.

Whether the UMIK-1 alone can stay within those tolerances (P-11) is scored by `speaker_correction.umik_only_timing.check_umik_only_timing` on a long take captured by the UMIK-1 alone. Before the take, its markers are split into fit sweeps and held-out sweeps: by default every other marker from the second is a fit sweep, so the start, the end and markers between are held out. That needs at least six markers, so a take on the ten-minute schedule runs at least 40 minutes, or uses the five-minute one. The USB clock is a straight line fitted from the fit sweeps' known playback frames to their positions, located on the one fixed path from speaker to mic. In each band the held-out sweeps are timed against a recorded fit sweep, from the slope of their cross-spectrum's phase, and compared with where that band's fit puts them. The result gives each held-out sweep's residual and verdict by band. It says `fail` when one is outside its tolerance, `incomplete` when a marker is missing, ambiguous or clipped or a part of the take has no held-out sweep, and `pass` otherwise. Clock error and a change in acoustic travel time enter the same residual, and the result says so. `report()` gives the JSON for `results/rig-umik-only/result.json`. Choosing between the two mics and the XLR mic is left to the long alignment check.

Use the two mics on hand first (D-19). Stage 2 checks alignment throughout a long recording (Q-14). If the test fails, use an XLR measurement mic through the interface.

One take is `speaker_correction.measurement.record_take`. It rounds the drive to the interface's 24 bits, checks it with the pre-check (P-27), and captures both mics while it plays. It saves each mic's native samples, with its device, channel, clock and read-back settings and where it started on its clock. The AudioBox input also says at which of its samples playback began, so the alignment step can place it. The drive itself is saved as 24-bit FLAC beside the mic recordings, with its checksum, routing, the frames it played on the playback clock and the level it was checked at. Any take can then be played again exactly from the [take manifest](../GLOSSARY.md#take-manifest) and the data folder. A refused drive, an interrupted capture or a failed save lists nothing in the manifest, and the streams are released either way.

## Level calibration (P-12)

Use one calibration constant for all recordings at fixed gain (P-12). It relates digital level to sound pressure at the reference position. Use the same fixed analog gain when measuring and listening (D-21). Keep the relative levels of the recordings so that any level-dependent shortfall remains visible. `calibrate_umik_take(..., units="Pa")` multiplies every UMIK-1 take by one fixed constant from the calibration file's sensitivity factor. It reads the factor as this mic's reading above the UMIK-1's nominal −18 dBFS for a 94 dB SPL sine at 1 kHz at 18 dB analog gain, with a full-scale sine at 0 dBFS as REW reads it. That reading is assumed, and is checked against REW's SPL reading on the rig. A file without a sensitivity gives relative units only and is refused for pascals.

## Level check and hearing safety (D-22, D-24)

Keep the agreed gain settings (P-18). The sound level at digital [full scale](../GLOSSARY.md#full-scale) is estimated from a quieter signal at these settings (D-27, Q-06). Use the level check to find the clean ceiling within the planned levels (D-22).

William does not need 100 dB. The 85 dB he gave was an average listening level, not a precise figure. The levels to test are found on the rig at home (Q-06).

Claude's note (Q-06): music peaks sit roughly 10 to 20 dB above its average level. Music at 85 dB average has peaks near 95 to 105 dB. The Rokit 5 G3 is rated at 106 dB peak, and the corrector's boosts add to that. The speaker may be close to its limit on those peaks, so the level check up to the ceiling matters.

The level check does not look for the exact threshold of the Rokit's limiter. It only checks that the speaker responds in step with the input up to the ceiling. "In step" means that 1 dB more input gives 1 dB more sound at the mic.

1. Start well below the ceiling. Use short bursts at several frequencies below 2.6 kHz. In the tweeter's range above 2.6 kHz, use music-shaped noise, which spreads power across frequencies like music, in place of held tones (P-28).
2. Raise the level in small steps.
3. Stop at the first sign of limiting or at the ceiling, whichever comes first.

If no limiting shows up up to the ceiling, the limiter does not matter. If it does, lower the ceiling. Every measurement stays at or below the ceiling. Note the loudest clean peak reached and the loudest music peak wanted. Their gap, less the margin for peak growth, sets the boost cap (P-40). Test signals are generated at fixed levels, and their peak is checked before they play (P-22).

Both signals must pass the sustained limits (P-27). With the starting values, a burst at full scale may last about 0.1 s below 2.6 kHz. See [level limits](level-limits.md#tones-and-bursts).

Loud sound can harm hearing as well as speakers. No measurement plays louder than the ceiling. High-level measurements run with nobody in the room or with hearing protection. Use the UMIK-1's level reading to know how loud each run is (D-24).

For context only, and not medical advice: a common occupational guideline allows 85 dBA for eight hours and halves the time for every 3 dB more. That is about 15 minutes at 100 dBA. dBA is sound level weighted to match the ear's lower sensitivity to bass.

### Estimating the full-scale level

William suggested measuring the sound level with the UMIK-1, and Claude agrees (Q-06). Put the UMIK-1 at the centre listening position and load its calibration file for absolute sound level. Play pink noise at −22 dBFS [RMS](../GLOSSARY.md#rms-level) or lower through one speaker and then both. Check it against the [level limits](level-limits.md#noise-and-multitones) before playback. `pink_noise.generate_pink_noise` makes it: the caller gives the duration and the fixed level (20 Hz to 20 kHz by default, equal power in each octave), and the noise comes back only once the pre-check passes it, as the final speaker channels to look at before playback. The same noise plays on each speaker named, so the one-speaker take feeds that speaker exactly what the both-speaker take does. Record the sound level for each take and calculate the full-scale estimate from the difference in digital level. For example, if −22 dBFS noise reads 78 dB SPL, a full-scale sine at −3 dBFS RMS would read about 97 dB SPL with peaks around 100 dB SPL. Do not play a full-scale tone to find this out.

The example is an estimate from the gain difference. The level check still shows where the speakers play cleanly. The estimated full-scale level at the seat and the clean ceiling give the upper end of the headroom check (P-40).

## Unattended collection run by an agent (P-25 to P-27, D-29)

An [agent](../GLOSSARY.md#agent), an AI program that operates the computer, runs the whole data collection (P-25). William and Claude agree on this. William is in the house but not in the room. An empty room gives a better measurement, because a person changes how sound travels through the room (N-03). Staying out also satisfies the hearing rule (D-24).

The agent may decide anything that stays within the design document (Q-22). The design document must therefore state the limits that matter: the level rule (D-22, D-24, P-27) and the stop rule (D-29). William will later break the work into small issues, so the agent does one thing at a time. That comes after the discussion is finished.

### Moving the mics (P-25)

1. William places the mics and leaves the room.
2. The agent runs the takes and reports what happened.
3. When the mics need moving, the agent tells William. He re-enters only after the program reports that playback has stopped.
4. He moves the mics, leaves the room and tells the agent to continue.

The agent reaches William through [Remote Control](../GLOSSARY.md#remote-control), a Claude Code feature for watching and answering a session from a phone. This is agreed (Q-23). The channel works both ways: after moving the mics, William tells the agent to continue. He can also see what it is doing. The agent asks an explicit question when it needs the mics moved, so that the phone alerts him. The computer must stay awake, because the session pauses if it sleeps. Both are still to be tried at home ([checklist](../05-plan/at-home-checklist.md)).

Claude suggests that the program plays a short, quiet wake signal before each take, so the Rokits are awake when the take starts.

### Keep other sounds out (P-26)

The measurement program holds the interface with [exclusive access](../GLOSSARY.md#exclusive-access), as described for D-28. Nothing else can then play through the monitors. The computer's own speakers are muted, so anything that tries to play through them makes no sound. The mics then cannot record an alert and spoil the take. William will just mute the computer speakers.

When building, try to play from another program while the measurement program holds the interface. Check that nothing reaches the monitors. See the [build checklist](../05-plan/build-checklist.md#playback-and-routing).

### Stop rule (D-29)

If the mic registers a level above the allowed maximum, or clearly different from what the agent expected to hear, playback stops and the agent is told that something is wrong. The allowed maximum is the chosen ceiling (D-22, D-24). A level that differs from what was expected means something is not as planned: a stray sound, a speaker that is limiting, muted or changed, or a wrong playback level.

Before the first unattended run, define the level measure, time window, expected range and reaction time (P-35). Stop also on a missing or clipped recording. Keep the stop in force until William or the agent clears it. Test the stop on purpose before the first unattended run. Claude's proposal for these, awaiting William's approval, is in [the stop rule](../rig/stop-rule.md).

The level checks are `speaker_correction.level_guard`. Given to `record_take` (or `play_and_capture`), the guard checks each UMIK-1 block as it arrives, before the next is read: every sample against `playback.ceiling_db_spl_peak` in dB SPL peak, and the [playback gain](../GLOSSARY.md#playback-gain) over 1 s against the take's `stop.expected_ranges` entry. A level outside a bound stops playback and fails the take with the check, the reading, the violated bound and the frame. The level comes from `calibration.k_pa_per_fs`, accepted only beside the verified calibration file with its sensitivity factor. `arm_unattended` arms from the committed keys only, and refuses while `rig/stop-rule.md` is marked `status: pending`. `arm_pilot`, for the supervised sitting before those keys exist, arms only from a temporary quiet bound William approved, recorded in the take's manifest entry. Missing and clipped capture beyond an interruption, the drive-against-plan check, silence and wake segments, and the stop's hold are not built yet.

### Level limits checked before playback (P-27)

William and Claude agree on this. The playback function checks every signal before it plays. In the measurement program it is `speaker_correction.playback.play_checked`: it checks the final speaker channels with the pre-check and hands the device the checked samples only if they pass. A `PlaybackSession` keeps the [playback history](../GLOSSARY.md#playback-history) between sounds: the silence since the last sound by its clock, and what played of each sound. A refused sound adds nothing. There are two kinds of limit.

1. **Peak.** The limit is digital [full scale](../GLOSSARY.md#full-scale). The gain setting fixes it (D-27), so there is no number to choose. A processed file above full scale is invalid and never plays (P-01). Check [true peak](../GLOSSARY.md#true-peak), including peaks between samples, against full scale (P-35).
2. **Sustained.** No test sound may load the woofer or the tweeter harder than the loudest music does at the same peak. The corrector is only ever used on music, so nothing is learned by going further. The limits are therefore measured on the music itself, separately for the woofer's range and the tweeter's range. The two ranges meet at the Rokit's 2.6 kHz [crossover](../GLOSSARY.md#crossover).

**Why a sustained limit at all.** Two sounds can have the same peak and very different energy. Music reaches its peak for an instant and is much quieter most of the time. A steady tone sits at its peak all the time. Speakers are damaged by heat, and heat follows the average power, not the peak. The tweeter tolerates much less continuous power than the woofer. A well-meaning agent might hold a high tone to measure distortion. The [research note](../06-research/tweeter-sustained-level.md) checked this reasoning. It found the limit justified as cheap insurance for an unattended run, not as a proven need.

**Why both this check and the stop rule.** William asked whether the check before playback makes the mic check unnecessary. Both stay. The check before playback sees only the file. It catches a signal that is wrong before any sound is made, including one the agent chose on purpose. The mic hears the room. It catches what no file shows: a knob that was moved, a speaker that is muted or limiting, noise from outside, or a mic that has fallen over (D-29).

**The exact check and the numbers** are in [level limits](level-limits.md). The check uses the agreed starting values until the measurement on William's music replaces them (P-28, Q-24). In short: each band's power is averaged over about a second and over about 20 seconds, and neither average may exceed what music reaches. With the starting values a sweep may be about −24 [dBFS](../GLOSSARY.md#dbfs), a held tone −14 dBFS below about 1 kHz and −27 dBFS in the tweeter's range. The final values are measured on William's own music excerpts before the first take (Q-24).

## Mic phase

A mic changes the level of some frequencies and shifts their timing within a cycle. This timing shift is called [phase](../GLOSSARY.md#phase). The calibration file corrects level only. The loss compares samples one by one, so the corrector learns to undo any mic phase left in the training recordings.

The effect is usually small in the middle of the range. At the bottom, a mic acts like a gentle high-pass filter, which rolls off low frequencies. For a simple filter with a 10 Hz corner, the phase shift is about 27° at 20 Hz, 14° at 40 Hz and 6° at 100 Hz. At the top, resonance in the mic capsule can shift phase above roughly 5–10 kHz.

William and Claude agree to use this procedure for the UMIK-1 (P-16). William has a calibration file. miniDSP supplies both 0° and 90° files for each serial number. The mic points straight up, so use the 90° file for his serial number. Check which file he has.

1. Read the calibration file. It lists how many decibels (dB) the mic's level is off at each frequency. The file gives level only. `speaker_correction.umik_calibration.read_umik_90_calibration` reads it for a take: it checks the serial and the 90° angle recorded with the take (the UMIK-1 input's mic `UMIK-1 serial <serial>`, the capture's `umik_angle_deg`) against the file's name and header and against `calibration.umik_serial` and `calibration.umik_angle_deg` in [rig/measured.toml](../rig/measured.toml). It takes the file from `calibration.umik_file`, kept under `rig/umik-1/`. It keeps the sensitivity apart from the level curve.
2. Assume the mic capsule and electronics behave like a simple device whose level curve fixes its phase curve. This property is called [minimum phase](../GLOSSARY.md#minimum-phase). For example, a simple first-order high-pass filter that is 3 dB down at 10 Hz shifts phase by 45° at 10 Hz and about 27° at 20 Hz.
3. Compute the phase curve that goes with the file's level curve. Together they describe the estimated mic response. `speaker_correction.umik_phase.estimate_umik_phase` computes it at 48 kHz from the curve alone. The sensitivity and any fixed delay from speaker to mic or in capture stay outside it: the delay is the alignment's (P-34). Below the file, the level goes on by default as the first- or second-order high-pass that best fits the file's bottom octave. Above it, the level goes on at the slope of the top octave. Either way it moves at most 20 dB from the file's edge value, which bounds the inverse's boost there. Holding the edge values, or the outermost octave's slope at both ends, are options. Each estimate states this assumption, the file's range, and the band it is supported in: ten times the lowest frequency to half the highest. For a second-order high-pass 3 dB down at 10 Hz, the phase there is within 2.5° of the true phase (8.1° at 100 Hz), and within 0.25° from 1 kHz. Most of what is left is the roll-off more than 20 dB down.
4. Build a filter that reverses that response. Pass each UMIK-1 recording through it before training. The recording should be closer to what a perfect mic would capture. The corrector then trains on audio with the estimated mic response removed. The estimate's `inverse` and `apply_inverse` are this filter. It is minimum phase, so it needs no lookahead. `speaker_correction.umik_take.calibrate_umik_take` does this for a take: it reads the UMIK-1 recording through the take manifest, or takes the recording already put on the playback grid when timing is needed (P-34), and keeps its time origin, polarity and relative level. It states the usable samples (the start is left out until the inverse's tail is 60 dB down), the band the correction is supported in, and whether the samples are relative full-scale units or pascals.

The file runs from about 10 Hz to 20 kHz. The phase near either end depends on the level beyond the measured range, which has to be assumed. The mic may depart from minimum phase. Checking the result would take a reference mic of known phase. This is a best estimate. The alternative is to correct the mic's level only and accept a phase error of the size described above. The condenser's phase stays fixed during a take, so the timing comparison needs no phase correction for that mic.

## The repeatability floor

Before anything else, record the same signal twice, a few minutes apart, with nothing changed. Subtract one recording from the other. What remains is noise plus drift.

This gives a first estimate of noise and drift between takes. It shows what differences can be resolved under those recording conditions. Measure it again across an hour and across a day. Include one remount of the mic (P-34). Repeat takes by band and level to see what the rig can resolve. `speaker_correction.repeat_difference.measure_repeat_difference` subtracts two calibrated takes on the playback grid, in the representation `calibrate_umik_take` returns, over the samples both can use. It gives the residual's RMS by octave band beside the reference take's RMS, and the ratio in dB. Two takes are repeats when the take manifest gives them the same stimulus, position, drive level (`level`) and gain (`gain` in the capture table). The day, the input's timing and the mounting (`mount` in the capture table) may differ and are kept, so the floor can be grouped by hour, day and remount. A mismatched pair, or one without a common calibration, time base and usable interval, is flagged and not subtracted. Wire the interface output to its input to measure the converters’ own distortion. To check the mic, keep the same speaker drive and record at two distances. Speaker distortion keeps its proportion at the source. Distortion made by the mic changes with the level reaching it. Allow for room effects when comparing the two recordings.

## Positions

Use one listening volume around the upright head position (D-06, R-15). William does his critical listening upright. His measurements showed good evenness from side to side and much larger changes up and down.

[Vertical lobing](../GLOSSARY.md#vertical-lobing) explains how the two stacked drivers can cause this. Above or below the speaker's axis, the woofer and tweeter have different travel times to the head. Their sound can partly cancel around the crossover frequency, where both drivers play.

The corrector sends one signal to each speaker. It can correct what the positions have in common. The two drivers share that signal and their relative timing is set inside the speaker. A correction fitted to the upright position may be worse than none when reclined, so use bypass then.

Use the centre of the volume as the reference for time alignment. Use the eight corners and centre of a 30 cm cube as nine training positions, as in one published linear design. Start with about four points between them outside training. Reserve validation points for choices and separate locked positions for the final test (D-31). Most positions need only sweeps and a few minutes of music under P-14. See [prior art](../06-research/drift-and-spatial-robustness.md#how-far-correction-extends).

William notes that a small mic move gives another position. Claude notes that this is cheap and useful at high frequencies, where a centimetre matters. Nearby positions give nearly the same bass information (D-31). Test the size and count in Q-04. A larger volume tolerates more head movement and allows less correction at high frequencies.

## Stimuli (D-08)

| Stimulus | Used for | Why |
|---|---|---|
| Sine sweep | Time alignment, impulse responses | Highest signal-to-noise. Covers every frequency evenly. |
| Multitone | Distortion measurement | Many tones at once excite intermodulation, which a sweep never does. |
| Music, film and speech | Training and evaluation | It is what will be played. It exercises the driver the way real use does. |

Alongside ordinary stereo music, include passages with each channel alone and with both channels in [opposite polarity](../GLOSSARY.md#opposite-polarity) (D-32). One mic hears the sum. Changing the relation between the channels helps training tell a left error from a right error.

Music alone is a poor stimulus for the linear part: it has little energy in some ranges, so the fit there is weak. Sweeps alone are a poor stimulus for the neural part: they play one tone at a time.

Play each stimulus at several volumes. Keep every training recording at or below the chosen ceiling (D-22, D-24, Q-06).

Sweeps, multitones and any tones must also pass the sustained limits (P-27). Sweeps for alignment, impulse responses, timing markers and drift (P-10, P-34) all come from `log_sweep.generate_log_sweep`: the caller gives the endpoints, the duration and the fixed level, and the sweep comes back only once the pre-check passes it. Pink noise, for the full-scale estimate, comes from `pink_noise.generate_pink_noise` in the same way. A take plays one through `sweep_stimulus.sweep_stimulus`: it adds silence before and after the sweep and puts the drive on the 24-bit grid. It gives the take three things: a reference that makes the same drive again, the exact drive, and the sweep's frames within it. `sweep_stimulus.record_sweep_take` records it and keeps those frames on the playback clock. `sweep_response.extract_sweep_response` reads such a take back by its ID, checks that the saved drive and the sweep's window match the reference, and divides a recording already on the playback grid by the exact sweep that played. It gives the [impulse response](../GLOSSARY.md#impulse-response) in mic full scale per drive full scale, with lag 0 at the moment a drive frame went out on the playback clock, so responses from any take and either mic share one timing reference. It reports frames the recording lacks or clips and the frequencies the sweep cannot resolve, and returns the drive's level and metadata so responses can be compared at one prescribed drive level. Tell the agent to keep held tones at or above 45 Hz (P-28). No sweep or tone level is planned yet. With the starting values, a sweep from 20 Hz to 20 kHz may be about −24 [dBFS](../GLOSSARY.md#dbfs), and a steady multitone shaped like pink noise about −22 dBFS (P-28). See [level limits](level-limits.md#what-the-limits-allow).

Record each stimulus three ways: left speaker alone, right speaker alone and both together (D-16). Keep the input to each speaker the same in its solo and both-together takes. Keep the mic and gain fixed and align the recordings to the playback clock.

`sum_test.matched_set` makes the three versions from one pair of per-speaker samples, put on the 24-bit grid once, so each solo plays exactly the samples its speaker gets in the both-together version and its other channel is silent. Every version passes the pre-check from the given history, and the three pass it again one after another in the order they are to play (back to back, each from the state the one before leaves), before the set is given, so a set is not stopped partway by the pre-check; `record_take` checks each again from the session's own history before it plays. `sum_test.record_sum_test_take` keeps, beside the stimulus in the [take manifest](../GLOSSARY.md#take-manifest), a `sum_test` table: the plan's set and repeat, the routing (`left`, `right` or `both`) and the SHA-256 of each playing speaker's samples. `sum_test.sum_test_sets` pairs the interleaved takes by set and repeat, and refuses takes whose speaker samples differ.

- The solo takes show what each speaker does on its own. Measure digital cross-feed separately at the corrector output (D-18).
- For the [sum test](../GLOSSARY.md#sum-test), add the two aligned solo recordings sample by sample and subtract the sum from the recording of both. Distortion that each speaker makes on its own is already in its solo take. `sum_residual.measure_sum_residual` does this for one set and repeat. It takes each take's samples on the playback grid (`prepare_playback_grid_take`) and its calibrated pressure in the form `calibrate_umik_take` returns, so a calibrated XLR take can be given the same way. It refuses the set, naming each take at fault, unless each speaker's saved drive matches its set, the whole drive played, the position, level, capture setup, mic and input settings (a gain among them) match, and the pressures share units and one calibration constant (P-12). It never scales a take on its own. It returns the signed residual over the playback-grid span all three takes cover and its level by octave band beside the both take's. It lists any clipped input with its take ID.
- Claude proposes interleaving and repeating the three takes with matched warm-up. Allow for noise from all three recordings. With equal independent noise, that is about 1.8 dB above the difference between two takes. Use the repeated sets to check the floor. Check timing and capture before treating a reproducible excess as a joint effect and adding William's joint module (D-14, D-16, Q-25).

The sum includes cancellation. Pressures add with their sign. Where one speaker’s wave arrives half a period after the other’s, the sum is quieter than either one. The sum of the two single-speaker recordings predicts that interference.

## How much data

Make long music recordings at one or two positions (P-14). This keeps a session to a couple of hours. Hours of music can help average out room noise when fitting distortion. The driver's nonlinear behaviour is shared across positions (A-04).

At the remaining positions, use sweeps and a few minutes of music to capture the room response. Keep sweeps and music at validation positions out of training and save separate positions for the locked test (D-31). Check in simulation how well this split works at positions between the training points (Q-04).

## Drift

The speed of sound changes by about 0.18% per degree Celsius. Over a 3 m path, one degree shifts the arrival time by about 15 microseconds, which is roughly 50 degrees of phase at 10 kHz. A correction that is sample-exact at high frequencies in the morning is not exact in the afternoon.

To put that in proportion: 15 microseconds is 5 mm of path. One degree of temperature change is like moving the head 5 mm towards the speaker.

### Tracking drift (P-10)

Include a short sweep every ten minutes during a long recording. Each sweep is a snapshot of the room at that moment.

William and Claude agree to interpolate the time stretch between consecutive sweeps (P-17). This estimates how the room changes between snapshots as the speed of sound changes. Estimate how much the response stretches or shrinks, then apply the intermediate stretch by resampling the response. Averaging two slightly shifted responses sample by sample can cancel some treble.

`room_stretch.estimate_room_stretch` measures that [room stretch](../GLOSSARY.md#room-stretch) between two sweep snapshots of the same speakers on the playback grid, given as take IDs or as responses from `extract_sweep_response`. It cuts the earlier impulse response into short windows, finds each window's delay in the later one to a fraction of a sample, and fits a line to the delays against time. It reports the factor that maps earlier times onto later ones, the reference time the stretch is taken about (lag 0, the moment a drive frame went out, by default), the delay left at that time and the comparison span it used. A response with too few arrivals has no stretch to measure: a direct sound alone gives one delay and no slope. Then the factor is missing and the problems say why. The snapshots' own problems, such as missing or clipped frames, are listed too.

Postma and Katz found large errors in estimated decay time when they averaged waveforms. Resampling to align them first gave much smaller errors. Prawda et al. found that late treble reflections grew less similar over 20–30 minutes even after correcting for stretch. That timescale makes ten minutes a reasonable starting interval. A single stretch factor captures only part of the drift. See [drift research](../06-research/drift-and-spatial-robustness.md#how-fast-the-room-changes).

On every long take, predict each sweep that has two neighbours by interpolating between those neighbours. Compare the prediction with the actual sweep. The neighbours are 20 minutes apart. This is harder than the 10-minute spacing used in training, so a pass is conservative. The check needs no extra sweeps and can flag sudden changes, such as a door opening. Only run a take with five-minute sweeps if this check fails.

`long_take.long_take` builds a long take's timeline. The same fixed sweep, the marker, plays on the chosen speakers at the start, at the end and every ten minutes between (`TEN_MINUTES`), or every five on the rerun (`FIVE_MINUTES`; `marker_schedule(p17_check_failed=True)`). The material plays in order between the markers. The whole timeline, markers and material together, passes the pre-check from the playback history before it can play. `long_take.record_long_take` records it. The take manifest keeps the plan in the take's `[take.markers]` table: the marker's reference, which makes the same marker again; each marker's ID (`marker00`, `marker01`, ...) and the frame in the drive where its sweep starts; the markers the time-stretch fit uses (all of them); and the check's assignments, each marker that has two neighbours with the two it is predicted from. The drive's playback table gives each marker's sweep on the playback clock. `long_take.take_marker_plan` reads the plan back from a loaded take.

`sweep_markers.locate_sweep_markers` finds the markers in a recorded long take, given its take ID. It loads each mic's recording and looks for each marker in the stretch of samples where the plan puts it. On the timing mic that stretch is set by the sample where playback began. The UMIK-1's clock is its own, and its recording starts before playback does, by a gap the take does not record. So until a marker is found on it, each stretch also runs up to 5 seconds further on (`start_allowance_s`), stopping a whole sweep short of where the next marker could start, so the start of the next sweep is never taken for a marker that was not heard; the first marker's stretch begins at its first sample. After that, each marker found sets where to look for the next one, so drift does not build up. Within the stretch it cross-correlates the recording with the marker's sweep. The strongest peak gives the marker's position to a fraction of a sample, read from the cross-correlation's spectrum. Each marker comes back for each mic with its ID, its position, whether the fit uses it and the check that predicts it. It also comes back with a status: found, missing (no peak stands well clear), ambiguous (a second, separate peak nearly as strong) or clipped (the recorded sweep reaches full scale). Only found markers go to the clock estimate. The others keep their IDs, so a person can see which ones failed. A reflection close to the direct sound shifts the peak by a few hundredths of a sample. On one mic's fixed path it shifts every marker by the same amount, so the spacing between markers stays exact.

`playback_clock.fit_playback_clock` turns the markers found on both mics into a map from the UMIK-1's samples to the playback clock. The timing mic's capture origin, the sample where playback began, places each marker on the playback grid, which counts playback-clock samples from that moment. The UMIK-1 hears each marker later than the timing mic by the fixed difference between the two mics' paths. The markers cannot tell that delay from the UMIK-1's unknown start, so it comes from a separate reference under the same geometry and is given to the fit. Each UMIK-1 marker then maps to where it reached the UMIK-1 on the playback grid, so the UMIK-1's own acoustic delay is kept. Between consecutive fit markers the map is a straight line, and each interval gives the UMIK-1's rate in parts per million. The path delay is the same at both ends of an interval, so it never enters a rate. A marker is used when the plan's fit names it, it is found on both mics and it is not held out as an independent check. Moving a held-out marker leaves the map unchanged. The fit also says whether the markers it used play at or before the start and at or after the end of the stretch of the drive to be analysed. If not, that stretch is not bracketed and is flagged.

`playback_grid.prepare_playback_grid_take` gives one mic input of a take, loaded by the take's ID, on the playback grid: one sample per playback-grid position, the index of the moment playback began, and the span of positions that have a sample. The UMIK-1 is resampled with the take's clock map. Each grid position is read from its samples where the map puts it, between samples by band-limited interpolation (a windowed sinc 64 samples long, which keeps sound below 20 kHz to about -120 dB). Only the fit span is available, less any positions whose interpolation would run past the end of the recording. The XLR fallback records on the playback clock, so its samples are given as they are, at the capture origin its timing records or the caller supplies, and the whole recording is available. Both keep the input's own units and polarity. A position with no sample is NaN, and asking for one by position is refused. The FLAC in the data folder is only read.

`predict_neighbour_sweeps` runs that check on a recorded long take. `sweep_response.extract_marker_response` reads each marker's impulse response on the playback grid. Each marker with two neighbours is then predicted by `drift_check.predict_sweep`, which is given the two neighbours' responses and the marker's time and never the marker's own response. It measures the room stretch between the neighbours and takes the marker's share of it in proportion to its time between them. It resamples each neighbour onto that stretch and only then averages the two, weighted by nearness. Each prediction reports its discrepancy from the recorded response by frequency band (the energy of the difference relative to the recorded response, in dB), the schedule's nominal spacing between the two neighbours and the actual span between their sweeps. The end marker follows the material, so the last span is shorter than the nominal one. A band the marker does not resolve is not scored, and neighbours with too few arrivals to show a stretch give no prediction and say so. The tolerance a pass needs is set before measuring; the check does not choose it.

`check_sweep_spacing` gives the verdict. The acceptance criteria are named and give the largest discrepancy each band may have, and the owner sets them before measuring (`sweep_spacing.SpacingCriteria`, or a TOML file read by `read_spacing_criteria`). A take passes when every interior marker was predicted and scored in every band within its limit. It fails when any scored marker is over a limit; the failing markers and their bands are kept. It is inconclusive when nothing failed but a marker could not be predicted or scored, or too few interior markers were checked. On the ten-minute schedule the check tests the twenty-minute span between neighbours. A failure there requests a take with five-minute sweeps, and nothing else does. Given that take, the same check runs on it and the verdict says whether five minutes passed. The interval that passed is the value for `drift.sweep_interval_minutes` in `rig/measured.toml`, and `SweepSpacing.result()` is the JSON for `results/rig-drift/result.json`.

Every long take in every stage is checked with `uv run speaker-correction neighbour-check <take-id> --criteria <file>` (`check_long_take_neighbours`). It writes `results/neighbour-check/<take-id>.json`: each interior prediction with its discrepancy by band, the verdict, whether a five-minute take is requested (`follow_up_requested`, true only when the take failed on a measurement at a spacing longer than five minutes), the interval that passed for `drift.sweep_interval_minutes` (`sweep_interval_minutes`, null when the take did not pass), and the usable spans. The command prints the same: "a five-minute take is requested" or "passing interval: N minutes". A five-minute take that fails requests nothing more. A usable span is a stretch between two consecutive markers that later fits may use. A stretch next to a failed marker is unusable, and one next to a marker that could not be checked is unchecked.

Every fit and analysis of a real long take reads its stretches through `load_accepted_stretches(take_id)`, so only the [accepted stretches](../GLOSSARY.md#accepted-stretch) reach it (risk 3). It reads the take's record and gives the usable spans as frames on the playback clock: from one marker's sweep start to the next, placed by the drive's playback table in the manifest. A record whose take, sample rate or marker frames disagree with the manifest is not used. A take with no record, an unreadable record or no usable span gives no stretch, with the reason for the caller to report.

`alignment_markers.check_alignment_markers` rechecks the alignment on the markers held out of the clock fit, in a span of the drive the caller asks for (by default the whole analysis span). For each held-out marker it takes the same stretch of the playback grid from the aligned UMIK-1 and from the condenser: the marker's sweep, half the silence before it and all the silence after. It divides the UMIK-1's spectrum by the condenser's. That relative response holds the two mics' different responses, the different mixture of the room each hears and the fixed distance between their capsules. It is then divided by the fixed relative path reference, the same relative response measured once with the path delay the clock was fitted with. `alignment_markers.relative_path_reference` measures it on the fit markers whose stretch both mics have on the grid. The same reference serves every marker. What is left in each band is read as a delay: the straight line through zero frequency that best fits the phase. It is the signed residual in samples, positive when the UMIK-1 lands late. Each residual is compared with its band's tolerance (above), which it never changes. A clock error is one delay in every band, with the phase on its line and the level unchanged. A changed mixture of reflections bends the phase by tens of degrees and makes the bands disagree. A band whose phase strays more than 10 degrees from its line is therefore reported unusable, not as a timing error. A change in the capsules' distance is a delay too, and is read as one. A marker not found on both mics, or outside the UMIK-1's aligned samples, is unusable, as is a band outside the marker's sweep. Coverage is judged for each stretch between two consecutive fit markers in the span. It is covered in a band when a held-out marker inside it gives a usable residual there. The check is within tolerance only when the fit markers bracket the span, every stretch is covered in every band and every residual is within its band's tolerance. A residual outside its tolerance makes it outside. Otherwise it is incomplete, and the gaps are named. The UMIK-1's aligned samples end at the first and last fit markers' arrivals. So the take's first and last markers fit the clock and cannot be rechecked, and the start and the end are checked on the held-out markers next to them.

No temperature reading is needed. A sensor is optional and only for curiosity. The corrector itself takes no temperature or time-of-day input.

The repeatability floor shows whether drift stays within the tolerance of the listening volume (Q-15).

## Near-field measurement

Place the mic a few centimetres from each speaker's woofer and then from its port, the opening that helps it make bass. Make a recording at each spot (P-07). The close-up recordings show the speaker's own roll-off for the target (P-41). Room resonances at the listening position can hide that shape.

Each spot is a sweep take (`sweep_stimulus.record_sweep_take`) on that speaker alone, recorded at the position that labels its source group: `close-up-left-woofer`, `close-up-left-port`, `close-up-right-woofer` and `close-up-right-port`. Repeats at a spot join its group. The mic is one on the playback clock (the measurement input through the AudioBox, else the M7 timing input), the same for all four, so woofer and port share a timing reference. The sweep starts at least half an octave below the lowest frequency to be read, and reaches the fade at least 12 dB down. The woofer's and port's radiating areas go in `rig/measured.toml` as `near_field.woofer_area_cm2` and `near_field.port_area_cm2`.

`uv run speaker-correction bass-rolloff` then reads the four groups through their checked sweep references (`sweep_response.extract_sweep_response`) and adds each speaker's woofer and port on the playback clock, the port weighted by the square root of its area over the woofer's (Keele's near-field sum). It sets each speaker's level to 0 dB over 200-500 Hz and takes the mean of the two speakers in dB as the common shape (target.md, One roll-off for the pair). It writes `results/real-bass-rolloff/result.json` (each speaker's and source's estimate, the takes and references, the combination, normalization and uncertainty) and `results/real-bass-rolloff/target.npz` (the target's level and its minimum-phase filter at the takes' sample rate, with the takes and references it came from). A missing group, a reference that does not match its drive, a take missing frames or clipped, missing areas, or a sweep that does not reach the fade is an error: no default cutoff stands in. `bass_rolloff.load_bass_rolloff` reads the filter back as the `BassRolloff` the shared target takes.

These recordings can also help fit the driver model if needed. Close up, small distortion is easier to measure. The loss stays at the listening position (P-07). The room changes the levels of different frequencies by different amounts, including those created by distortion. If distortion cannot be measured at the listening position even with long recordings, hypothesis H1 in [goal.md](../01-idea/goal.md) has little room to show a gain (Q-01).
