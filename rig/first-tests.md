# First tests on the rig, 2026-12-05 and 2026-12-06

What Claude measured on the rig over two days, the second ending with [an unattended session in the empty house](#unattended-session-in-the-empty-house-2026-12-06), before the macOS audio device ([#119](https://github.com/williamvsoma/speaker-correction/issues/119), [#121](https://github.com/williamvsoma/speaker-correction/issues/121)) exists. It is a log to plan the sittings from, not their result: no key in [`measured.toml`](measured.toml) comes from here, and every number below is measured again by the sitting that owns it.

## How it was measured

- **Rig.** Two KRK Rokit 5 G3, the AudioBox iTwo with its output knob at maximum, the UMIK-1 (serial 7093941) upright at the centre listening position, and the PreSonus M7 beside it.
- **Program.** Scratch scripts over PortAudio, not the project's capture code. Every signal passed `precheck` with the starting limits before it played. From the second day the scripts sit behind the `AudioDevice` interface, so `record_burst_train_take` ran through them ([pull request 526](https://github.com/williamvsoma/speaker-correction/pull/526)).
- **Recordings.** In `~/data/speaker-correction/scratch/2026-12-05-first-rig-test/`, `~/data/speaker-correction/scratch/2026-12-06-after-knob-change/` and `~/data/speaker-correction/scratch/2026-12-06-empty-house/`, with the scripts in each folder's `scripts/` (the first folder holds them beside the takes). They are not in [`takes.toml`](takes.toml).
- **Bands.** Levels are over 100 Hz to 10 kHz unless a line says otherwise.

## Sound level from the UMIK-1 is not settled

The 90° calibration file gives a Sens Factor of −1.878 dB. Two readings of it differ by 9.0 dB:

| Reading | Full scale (an RMS of 1.0) is | Source |
|---|---|---|
| Used in this log | 124 − Sens Factor = 125.9 dB SPL | REW's calibration dialog as quoted in [an issue on another UMIK-1 project](https://github.com/danielfcollier/py-umik-base-app/issues/43), with the operating system's input gain at 0 dB |
| `umik_take.pa_per_full_scale` | 9.0 dB lower: 13.98 Pa where the reading above gives 39.4 Pa | 94 dB SPL taken to read −18 dBFS + Sens Factor |

REW is not installed on the MacBook, so neither is confirmed on this unit. The check is the one [#497](https://github.com/williamvsoma/speaker-correction/issues/497) lists for pull request 448: read the same noise in REW, or beside a calibrated sound level meter. **If the code's reading is right, subtract 9.0 dB from every dB SPL figure in this log.** Differences between two figures do not change.

macOS shows no input gain control for the UMIK-1. Its samples carry a constant offset near −62 dBFS, which has to be removed before a level is read.

## Level at the seat

William lowered both rear gain knobs between the two days. Pink noise from 20 Hz to 20 kHz, 6 s, level given as the digital RMS of each channel:

| Signal | 2026-12-05, knobs as first set | 2026-12-06, knobs lowered | Change |
|---|---|---|---|
| Left, −30 dBFS | 80.2 dB SPL | 69.4 | −10.8 dB |
| Right, −30 dBFS | 78.5 | 68.3 | −10.1 dB |
| Both, −30 dBFS | 84.7 | 74.1 | −10.6 dB |
| Left, −22 dBFS | 88.2 | 77.4 | −10.8 dB |
| Right, −22 dBFS | 86.4 | 76.3 | −10.1 dB |
| Both, −22 dBFS | 92.5 | 82.0 | −10.5 dB |

- **Ambient.** 43 dB SPL on the first day and 39 dB SPL on the second, with the house quiet.
- **Linearity.** From −50 to −22 dBFS the level at the mic followed the drive within 0.1 dB.
- **Left against right.** Left is 1.1 dB louder than right after the knob change (1.8 dB before). From 2 to 8 kHz the two agree within 0.3 dB; the differences below 1 kHz are the room.
- **AudioBox.** It has no software volume: samples go out as sent.

### Full-scale estimate at the lowered knobs

From the table, pink noise at X dBFS RMS reads about X + 99.4 dB SPL on the left speaker, X + 98.3 on the right and X + 104.1 on both.

| Signal at full scale | Estimate at the seat |
|---|---|
| Sine on one speaker (−3 dBFS RMS) | about 96 dB SPL |
| Sine on both speakers | about 101 dB SPL, peaks about 104 |
| Pendulum, "Halo", 60 s to 120 s of the track, as the file is | about 97 dB SPL average, unweighted |

Before the knob change each figure was about 10.5 dB higher, above the Rokit's rated 106 dB peak.

### Music

| Day | Gain on the file | Level at the seat |
|---|---|---|
| 2026-12-05 | −22.4 dB (−31 dBFS RMS a channel) | 85.2 dB SPL average, unweighted above 15 Hz |
| 2026-12-06 | −12.0 dB (−20.6 dBFS RMS a channel) | 85.4 dB SPL average unweighted; 83.1 from 100 Hz to 10 kHz; loudest second 85.5; peak 101 dB SPL |

### Level check with tone bursts, left speaker, lowered knobs

Four bursts of 0.3 s at each step, read at the fundamental:

| Tone | Level at −18 dBFS | Rise for each 6 dB of drive, −36 to −18 dBFS | Harmonics 2 to 5 at −18 dBFS |
|---|---|---|---|
| 100 Hz | 76.9 dB SPL | 5.90, 5.93, 5.96 dB | −40 dB |
| 500 Hz | 79.8 dB SPL | 5.99, 5.96, 5.98 dB | −44 dB |
| 1 kHz | 76.8 dB SPL | 5.97, 5.96, 5.99 dB | −51 dB |
| 2 kHz | 81.8 dB SPL | 5.89, 5.96, 5.86 dB | −51 dB |

The [unattended session](#unattended-session-in-the-empty-house-2026-12-06) took the same check to −9 dBFS on both speakers.

## Sustained levels of William's music

Seven tracks, each scaled to peak at full scale, measured without playing. Values in dBFS:

| Track | Woofer fast | Woofer slow | Tweeter fast | Tweeter slow |
|---|---|---|---|---|
| Pendulum, "Halo" | −6.8 | −7.4 | −16.0 | −17.4 |
| Skrillex, "Real Spring" | −5.7 | −7.6 | −19.1 | −21.4 |
| Rammstein, "Zeit" | −9.2 | −10.7 | −16.9 | −18.9 |
| Snarky Puppy, "What About Me" | −9.4 | −10.5 | −18.7 | −21.2 |
| Taylor Swift, "cardigan" | −8.2 | −9.3 | −21.7 | −24.9 |
| Porter Robinson, "Look at the Sky" | −7.6 | −9.0 | −18.6 | −20.5 |
| Jacob Collier, "Sleeping On My Dreams" | −7.1 | −9.1 | −18.4 | −21.6 |
| Highest | −5.7 | −7.4 | −16.0 | −17.4 |
| Starting limits (P-28) | −11 | −14 | −24 | −27 |

Every track at full scale is above the starting limits, by 3 to 10 dB. Four of the seven have a true peak above full scale, the highest by 1.24 dB, so the pre-check refuses them as they are. Choosing the excerpts and committing `[sustained_limits]` stays William's (Q-24).

## Timing

- **The M7 is on AudioBox input 2**, so the setup is `two_mic_setup(timing_channel=1)`. Input 1 is empty.
- **M7, on the playback clock.** Sweep markers 5 s apart landed within 0.007 to 0.015 sample RMS of each other over three minutes.
- **UMIK-1 clock.** It runs 61.4 ppm slow against the AudioBox on the first day and 60.5 ppm on the second: 14.7 samples every 5 s, steady to 0.02 sample. With that rate removed, a marker is predicted from its neighbours 10 s either side to 0.015 sample RMS, 0.04 at worst.
- **Round trip.** A sound appears at the M7 about 8640 to 8940 frames after the frame it was sent in. Most of that is the scratch program's buffering, so the real device will differ.

### The UMIK-1 capture loses samples about every 80 s

In every recording longer than about 75 s, 13 or 14 samples go missing from the UMIK-1's stream every 77 to 81 s of stream time. PortAudio raises no flag. The capture timestamp jumps by about 50 samples (1 ms) at the same moments.

- It happens with the UMIK-1 recording alone and nothing playing, at two buffer sizes (jumps at 80 s and 161 s, and at 80 s and 158 s).
- It is not PortAudio. A recorder that reads the UMIK-1 straight from the Core Audio HAL (an IOProc on the device) lost 16 samples between 74 s and 79 s and 13 between 144 s and 149 s. So the loss is in macOS's USB audio driver or in the mic.
- The HAL does not report it: the callback's sample time runs on without a gap and no flag changes. The callback's host time does show it. Host time falls behind sample time by about 0.25 sample a second, then steps forward by 50 samples at each loss (at 77.2 s and 147.7 s in that recording).
- The first loss has never come before 70 s of a stream. Takes under a minute, each on a newly opened stream, have shown none.
- Markers 5 s or 10 s apart locate each loss. Markers ten minutes apart would not.
- The Core Audio capture of [#121](https://github.com/williamvsoma/speaker-correction/issues/121) should watch the host time against the sample time and treat a step as lost frames. How many frames each step loses (13 to 16 so far) is only known from the markers.

## Repeating one take

The same 45 s take (an 8 s sweep on each speaker at −30 dBFS RMS, then 20 s of music on both) four times in 9 minutes, nothing moved. Residual of take 1 less a later take, relative to take 1, after the best delay for each part. M7, left sweep:

| Later by | 250 Hz | 500 Hz | 1 kHz | 2 kHz | 4 kHz | 8 kHz |
|---|---|---|---|---|---|---|
| 1 minute | −40 dB | −38 | −32 | −27 | −21 | −18 |
| 5 minutes | −35 | −32 | −25 | −20 | −15 | −13 |
| 9 minutes | −33 | −30 | −24 | −19 | −14 | −12 |
| 9 minutes, after a fitted time stretch of 330 ppm | −38 | −38 | −34 | −29 | −23 | −21 |
| Mic noise against the sweep | −34 | −38 | −37 | −33 | −34 | −30 |

- Two takes minutes apart differ far more than the noise above 1 kHz, and the gap grows with the minutes between them.
- Stretching the impulse response in time by about 300 ppm removes about 10 dB of it, on the M7 for both speakers and on the UMIK-1 for the left one. A 300 ppm change in the speed of sound is about 0.2 °C.
- The stretch fit did not converge on the UMIK-1's right-speaker sweeps; that is a fault in the scratch analysis, left unfixed.
- Below 1 kHz the takes agree to −30 dB or better.

## The MacBook

- The first recording from a new program hangs every audio stream on the machine, playback included, until the macOS microphone permission dialog is answered. An unattended run would stall on it.
- System alerts went to the AudioBox at alert volume 100 until 2026-12-06. They now go to the built-in speakers, which are muted, and the default output is the built-in speakers too.
- The eqMac driver is installed but not in the signal path.

## Unattended session in the empty house, 2026-12-06

75 minutes from 12:33, nobody home, knobs as lowered, mics unmoved. 144 takes were tried, each on a newly opened stream and under 61 s, plus one ten-minute marker take: 141 recorded, two refused by the pre-check and one muted by the guard. Every drive passed the pre-check; a guard on the UMIK-1's level muted the output above 100 dB SPL (102 for music). The speaker-correction Sandcastle was stopped on the MacBook and asked to pause on the desktop; the room read 39.4 dB SPL between takes throughout.

`log.jsonl` in the session's folder lists every take with its level, peaks and result. The takes are scratch: they are not in [`takes.toml`](takes.toml) and no portion is assigned to them.

### What was recorded

| Takes | What | Level |
|---|---|---|
| 66 | Tone bursts for the level check, each speaker alone: 60, 100, 200, 500 and 1000 Hz from −24 to −9 dBFS in 3 dB steps, 2 kHz to −18 dBFS | Table below |
| 12 | Tweeter-range noise (2.6 to 15.7 kHz, 1.5 s), each speaker, −39 to −24 dBFS | 55.4 to 70.3 dB SPL, 3.0 dB a step on both |
| 2 | Pink noise, 30 s, each speaker, −30 dBFS | 69.4 dB SPL left, 68.3 right |
| 4 | Three 10 s sweeps (20 Hz to 20 kHz), each speaker, at −30 and at −24 dBFS | |
| 42 | Music: 50 s excerpts starting at 60 s and at 170 s of each of the seven tracks, played on both speakers, on the left alone and on the right alone, file level less 12 dB, with a 1 s sweep marker on each playing speaker before and after | 75 to 85 dB SPL on both, 72 to 80 on one |
| 8 | The reference take of [Repeating one take](#repeating-one-take), spread over the session | 79 dB SPL |
| 7 | Silence | 39.4 dB SPL |

### Level check to −9 dBFS

UMIK-1, read at the fundamental over four bursts of 0.3 s:

| Speaker, tone | Level at −9 dBFS | Rise over the 15 dB from −24 dBFS | Last 3 dB step | Harmonics 2 to 5 at −24, at −9 dBFS |
|---|---|---|---|---|
| Left, 60 Hz | 86.7 dB SPL | 14.3 dB | +2.70 dB | −33, −36 dB |
| Left, 100 Hz | 85.8 | 15.1 | +3.01 | −34, −31 |
| Left, 200 Hz | 89.2 | 14.8 | +2.94 | −45, −42 |
| Left, 500 Hz | 88.2 | 14.9 | +2.94 | −43, −40 |
| Left, 1 kHz | 85.7 | 15.2 | +3.22 | −50, −44 |
| Right, 60 Hz | 92.2 | 11.6 of 12 from −21 dBFS | +2.83 | −39, −42 |
| Right, 100 Hz | 92.9 | 15.1 | +3.03 | −45, −35 |
| Right, 200 Hz | 94.7 | 14.9 | +2.96 | −52, −47 |
| Right, 500 Hz | 84.0 | 16.2 | +3.57 | −43, −37 |
| Right, 1 kHz | 88.8 | 14.8 | +2.95 | −56, −56 |

- **60 Hz compresses a little.** Both speakers, on both mics, rise 2.7 to 2.9 dB for each 3 dB above −18 dBFS. The other tones follow the drive within about 0.1 dB a step.
- **Right speaker at 500 Hz is unexplained.** The UMIK-1 rises 3.6 dB over the last step while the M7 rises 2.6 dB. The two mics disagree in opposite directions, and the tone is 5 to 10 dB weaker than its neighbours, so this looks like a null that moves, not the speaker. To be repeated.
- **2 kHz stops at −18 dBFS.** The pre-check refuses the −15 dBFS bursts on the tweeter limits, on both speakers.
- **The right speaker's first take was 2.4 dB low**, on both mics (60 Hz at −24 dBFS; the next step rose 5.4 dB). It had played nothing for some minutes: the Rokit's standby, which the wake step ([#149](https://github.com/williamvsoma/speaker-correction/issues/149)) is for.
- Distortion rises with level at 100 Hz and above on the right speaker, to −35 dB (1.8 %) at 100 Hz and −9 dBFS.

### The reference take over an hour

Residual of the first good reference take less a later one, on the impulse response from the left sweep (first 240 ms), UMIK-1:

| Later by | 1 kHz, delay fitted | 4 kHz | 8 kHz | Fitted stretch | 1 kHz, stretch fitted | 4 kHz | 8 kHz |
|---|---|---|---|---|---|---|---|
| 13 minutes | −28 dB | −16 | −16 | 140 ppm | −35 dB | −25 | −24 |
| 32 minutes | −27 | −14 | −14 | 180 ppm | −32 | −25 | −21 |
| 51 minutes | −26 | −14 | −13 | 220 ppm | −31 | −22 | −22 |
| 66 minutes | −23 | −11 | −10 | 320 ppm | −30 | −21 | −22 |

- The stretch grows steadily and is the same within 40 ppm on both mics and both speakers: the room cooled by about 0.2 °C over the hour.
- Without the stretch, a take an hour old matches at −10 dB at 8 kHz. With it, −21 dB. Mic noise is near −30 dB.
- What the stretch does not explain also grows, by about 3 dB over the hour at 8 kHz.

### The UMIK-1's sample loss, measured over ten minutes

Recorded from the HAL with a marker every 5 s:

- Nine losses in 618 s, 65 to 71 s apart, the first at 67 s.
- Each loses 13.0 samples (12.9 to 13.0 by the markers).
- Each shows as a step of 50.3 to 50.4 samples in host time against sample time. The sample time never breaks.
- None of the 144 short takes had one.

So a long UMIK-1 take can be repaired: at each host-time step, 13 samples are missing. The count being constant here does not prove it always is.

### Two captures that went wrong without an error

- **The UMIK-1 delivered only zeros for one whole take** (the right-speaker take of "Real Spring", 61 s). Callbacks came on time and no flag was raised; the M7 recorded the take normally. The level guard reads the UMIK-1, so it saw nothing during that take. The stop rule's frozen-value check would catch this; it happened once in about 140 streams.
- **The first reference take was muted by the guard.** The UMIK-1 read a 94 dB SPL low-frequency pulse 12 s in, which the M7 barely registered (it rolls off in the bass): most likely the front door closing as William left. A pressure pulse like that trips a level bound though the speakers did nothing wrong.

## What this leaves for the sittings

- Check the Sens Factor reading against REW or a sound level meter.
- Decide whether the knobs stay where they are. The full-scale estimate and every level here are void if they move.
- The level check reaches −9 dBFS without limiting, apart from mild compression at 60 Hz. Going higher needs the limits measured from the music first, since the pre-check stops there.
- Repeat the right speaker's 500 Hz steps.
- Decide how long takes deal with the UMIK-1 sample loss: detect and repair each one, keep takes under a minute, or use the shared-clock XLR route.
- Measure the repeatability floor with the project's own takes, and decide how often a reference sweep is needed for the stretch: over an hour the room moved by 320 ppm.
- Check each UMIK-1 block for all-zero or frozen samples before trusting a take or the level guard.
