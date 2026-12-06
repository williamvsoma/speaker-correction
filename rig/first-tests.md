# First tests on the rig, 2026-12-05 and 2026-12-06

What Claude measured on the rig over two days, before the macOS audio device ([#119](https://github.com/williamvsoma/speaker-correction/issues/119), [#121](https://github.com/williamvsoma/speaker-correction/issues/121)) exists. It is a log to plan the sittings from, not their result: no key in [`measured.toml`](measured.toml) comes from here, and every number below is measured again by the sitting that owns it.

## How it was measured

- **Rig.** Two KRK Rokit 5 G3, the AudioBox iTwo with its output knob at maximum, the UMIK-1 (serial 7093941) upright at the centre listening position, and the PreSonus M7 beside it.
- **Program.** Scratch scripts over PortAudio, not the project's capture code. Every signal passed `precheck` with the starting limits before it played. From the second day the scripts sit behind the `AudioDevice` interface, so `record_burst_train_take` ran through them ([pull request 526](https://github.com/williamvsoma/speaker-correction/pull/526)).
- **Recordings.** In `~/data/speaker-correction/scratch/2026-12-05-first-rig-test/` and `~/data/speaker-correction/scratch/2026-12-06-after-knob-change/`, with the scripts in each folder's `scripts/` (the first folder holds them beside the takes). They are not in [`takes.toml`](takes.toml).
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

Nothing above −18 dBFS has been played as a tone, so where the speaker stops following is not known yet.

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

## What this leaves for the sittings

- Check the Sens Factor reading against REW or a sound level meter.
- Decide whether the knobs stay where they are. The full-scale estimate and every level here are void if they move.
- Raise the level check above −18 dBFS to find the clean ceiling.
- Decide how long takes deal with the UMIK-1 sample loss: detect and repair each one, keep takes under a minute, or use the shared-clock XLR route.
- Measure the repeatability floor with the project's own takes, and decide how often a reference sweep is needed for the stretch.
