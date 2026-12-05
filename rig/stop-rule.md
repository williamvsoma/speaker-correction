status: pending

# The stop rule: proposed policy

This is Claude's proposal for the stop rule's level measure, window, expected range and reaction time (D-29, P-35). It is **pending**: nothing in it binds until William approves it. He reads it, changes or accepts each part, removes the `status: pending` line and commits the file as the first step of the first supervised sitting (#187), before the first sound. No code treats this file as binding while that line is here. The level guard (#146) refuses an unattended take while it is.

Read with [measurement.md § Stop rule](../03-architecture/measurement.md#stop-rule-d-29) and [§ Level check and hearing safety](../03-architecture/measurement.md#level-check-and-hearing-safety-d-22-d-24). The evidence comes from `rig/stop-rule-evidence.py`, which builds generated capture and prints every number quoted here (`uv run --locked python rig/stop-rule-evidence.py`, 4 s). It plays nothing.

## In short

| Part | Proposal |
|---|---|
| Ceiling measure | The sample peak of the UMIK-1's calibrated capture, in dB SPL peak, checked on every sample as each block arrives. Compared with `playback.ceiling_db_spl_peak`. |
| Range measure | The [playback gain](../GLOSSARY.md#playback-gain) over a 1 s window: the UMIK-1's unweighted RMS level in dB SPL minus the drive's RMS level in dBFS over the same second. Evaluated at the end of every 50 ms block. |
| Expected range | Per kind of stimulus, choice of speakers and set of positions: the lowest and highest playback gain seen in the commissioning takes, widened by 3 dB each side. In `stop.expected_ranges`. |
| Wrong playback level | Each 50 ms block of the drive, before it is played, against the same block of the drive the take plan gives for that segment: more than 0.5 dB apart stops. A wrong level in the plan itself is not caught; see [departures](#departures-from-d-29-for-william-to-accept-or-reject). |
| Missing capture | Either input reports an interruption, skips frames, is 0.1 s overdue, or holds one sample value for 10 ms. |
| Clipped capture | Any sample of either input at its largest or smallest code. |
| Reaction | At most 0.25 s from the moment a fault is detectable in the capture to silence at the speakers. |
| Hold | The stop holds, through a restart, until William or the agent clears it with a reason. |

## The level measures

### Calibrated level

The guard reads only the UMIK-1, the `measurement` input (D-19). Its native samples become pascals by one constant, `calibration.k_pa_per_fs`, the pressure that full scale stands for at the fixed gain (P-12). That constant comes from the commissioning sitting (#187) and the calibration reader (#145). The level is unweighted (no A-weighting): the ceiling protects the speakers as well as the ears, and the speakers feel the bass.

The guard does not apply the calibration file's curve. The file corrects the mic by a dB or two over most of the band (A-05, P-16). Applying it would need a filter in the guard for a gain of that size. Commissioning reads the ranges through the same uncorrected mic, so the ranges carry the same error. The ceiling does not: see [the ceiling in compatible units](#the-ceiling-in-compatible-units).

The condenser, the `timing` input, is checked only for missing and clipped capture. Its gain is not calibrated, and its preamp knob may be anywhere that avoids clipping (D-19).

### Ceiling: sample peak in dB SPL peak

For every captured sample `x` (a fraction of full scale), the peak level is `20 log10(|x| · k_pa_per_fs / 20 µPa)` in dB SPL peak. The guard compares the largest of each block with `playback.ceiling_db_spl_peak` as soon as the block arrives. A level exactly at the ceiling passes; only a higher one stops, as in the pre-check. There is no window: one sample over the ceiling is a fault.

### Range: playback gain over a 1 s window

The playback gain over a window is

`G = L_mic − L_drive`

- `L_mic`: the UMIK-1's RMS level over the window, `10 log10(mean(p²) / (20 µPa)²)` in dB SPL, with `p` in pascals.
- `L_drive`: the RMS level, in dBFS, of the signal sent to the speakers over a window of the same length, ending one device latency earlier. The two speakers' squared samples are added, so a stereo drive of two −20 dBFS channels reads −17 dBFS.
- `G` is in dB SPL at 0 dBFS RMS: the level the same signal would make at full scale.

The window is rectangular, 1.0 s long, and slides by one capture block, 50 ms (2400 frames at 48 kHz). The guard computes it at the end of every block from running sums, so a window that spans several blocks, or blocks that do not divide it, give the same value.

The latency is the device's play-to-capture latency as the adapters report it. It need not be exact: an error of 100 ms moves the range by at most 0.7 dB (evidence, item 2).

**Why the playback gain and not the mic level itself.** The level of music swings with the music. Over 1 s windows the generated music's level spreads over 5.1 dB, its playback gain over 2.6 dB. Real music swings far more, by 20 dB and more between a quiet intro and a chorus, and the playback gain removes that. The playback gain also does not depend on the playback level (item 2: 30 dB quieter moves the music's range by less than 1 dB). So ranges read off quiet commissioning takes hold for the louder unattended takes. A change of the gain is exactly what the mic is there to catch (D-29): a knob moved, a speaker muted, limiting or changed, a mic that fell over.

The other side of the same property: a wrong playback level does not change the playback gain, so the range never sees it. In the evidence, the drive 10 dB above the planned −20 dBFS from 6.0 s keeps the playback gain at 90.7 to 93.0 dB, inside the range of 87.7 to 96.3, and peaks at 97.9 dB SPL, under the case's 100 dB ceiling (item 8). D-29 counts a wrong playback level among the faults the stop catches, and R-18 was dropped on the grounds that the stop rule catches wrong levels. So the guard checks the drive itself, below.

### Wrong playback level: the drive against the plan

The take plan gives each segment its stimulus (a file and its checksum, or a generator and its seed) and its level as a gain in dB on it, and the take's manifest entry records both. From them the guard builds the planned drive, the samples the plan says go to each speaker. As each 50 ms block of the drive is handed to the device, before it is played, the guard compares its level, `10 log10(mean(x²))` over the block with the speakers' squared samples added, with the planned drive's level over the same frames. A difference of more than **0.5 dB** either way stops the take as "wrong playback level", with both levels, the segment and the time. Where the planned block is below −90 dBFS (silence, the wait after the wake), the sent block must be below −90 dBFS too.

The comparison is digital, so it needs no window and no margin for the room: rounding the drive to 24-bit codes changes no block by as much as 0.0001 dB (item 8). The 0.5 dB leaves room for a dither or a sample-rate converter that the plan does not model. In the evidence, the drive 10 dB high from 6.0 s is caught at the block ending 6.05 s, before that block sounds (item 8). The check catches the playback function sending something other than its plan: a gain applied twice or not at all, the wrong file, the wrong channel.

It does not catch a plan that asks for the wrong level: then the drive matches the plan and the plan is wrong. What bounds that is the admission check (`L + G_high + C` under the ceiling, [below](#the-ceiling-in-compatible-units)), the ceiling check on the mic and the pre-check (P-27). A level too low, or too high but under the ceiling, plays. This narrows D-29; see [departures](#departures-from-d-29-for-william-to-accept-or-reject).

The manifest's `level` is today a label (`listening`). The guard (#146) needs the plan to carry the numeric gain per segment, and records it in the manifest entry.

**Why 1 s.** A shorter window reacts sooner and spreads more on music (generated, centre):

| Window | 0.1 s | 0.25 s | 0.5 s | 1.0 s | 2.0 s |
|---|---:|---:|---:|---:|---:|
| Music, both speakers: spread of the playback gain, dB | 8.5 | 5.5 | 4.2 | 2.6 | 1.2 |
| Noise, left speaker: spread of the playback gain, dB | 12.7 | 9.6 | 7.7 | 5.6 | 3.3 |
| Knob +6 dB at 6.0 s: detected after | 0.35 s | 0.30 s | 0.45 s | 0.70 s | 1.05 s |
| Knob −10 dB: detected after | 0.25 s | 0.35 s | 0.55 s | 0.95 s | 1.55 s |
| Both speakers muted: detected after | 0.25 s | 0.35 s | 0.55 s | 0.90 s | 1.40 s |
| Left speaker muted in stereo: detected after | 1.35 s | 1.50 s | 1.70 s | not | not |
| A stray sound, 0.5 s at 80 dB SPL RMS (92.7 dB SPL peak with the music): detected after | 0.10 s | 0.15 s | 0.25 s | 0.50 s | not |

Detection uses the range read off the clean take, widened by 3 dB each side. Real music changes its spectrum, and so its playback gain, more than the generated music. A false stop costs a take and a message to William; a later stop costs under a second of sound below the ceiling, which the ceiling check guards separately. The stray stays under the case's 100 dB SPL peak ceiling, so only the range can catch it; at 90 dB SPL RMS the same stray peaks at 101.8 and the ceiling check stops it first (item 4). One second halves the spread of 0.25 s and still reacts within about a second to the faults that matter. A muted speaker in stereo, 3 dB down, is too small for it. The solo passages (D-32), the solo sweeps (D-16) and the wake check catch that speaker within the take.

## Expected silence, the wake and the edges

A take is a sequence of segments, each of one kind: `silence`, `wake`, or a stimulus (`sweep`, `noise`, `multitone`, `music`). The take plan gives each segment's start and end. The guard shifts them by the latency.

- **The ceiling, missing and clipped checks apply always**, in every segment and between them.
- **A stimulus segment's range** applies to the windows that lie wholly inside the segment. The first second of a stimulus and the windows that reach past its end are not scored. In the evidence a window ending 50 ms after music starts reads 49 dB SPL against 74 to 76 for windows wholly inside the music (item 6).
- **Expected silence** has its own range: the mic level itself, in dB SPL, has a high bound and no low bound. It applies to the windows that start at least 1 s after the previous segment's end and end before the next segment starts. That leaves the room's decay out (item 6: the window ending 1.05 s after the music stops reads 63 dB SPL, the one ending 2 s after reads the 35 dB SPL floor). A dead mic shows up as missing capture, not as a low level.
- **The wake signal and the wait after it** (the Rokit takes 1 to 2 s to come out of standby; `wake.wait_s`, #185): the low bound does not apply, because a speaker still waking is expected to be quiet. The high bound of the `wake` entry and the ceiling apply. From the end of the wait the next segment's range applies in full, so a speaker that stayed in standby stops the take at the first scored window.

## Missing and clipped capture

A recording is **missing** when either input:

- reports an interrupted capture (the device's status, as `measurement.play_and_capture` already stops on);
- delivers a block whose start frame is not where the previous block ended: frames were lost;
- delivers no block for 0.1 s past the moment the next block was due, on the computer's clock;
- holds one sample value for 10 ms (480 frames) or more. The mic's own noise never does: in the evidence, 1 s of a 35 dB SPL noise floor changes its code at least every 2 samples (item 7). A disconnected or frozen converter does.

A recording is **clipped** when any sample of either input reaches its largest or smallest code (+8 388 607 or −8 388 608 at 24 bits; ±1.0 for floating-point samples). A tone 1 dB above the UMIK-1's full scale puts 980 of 4800 samples on a rail (item 7). One sample is enough: the clipped take is spoilt, and on the UMIK-1 the level is above anything the ceiling allows.

## The ceiling in compatible units

The ceiling is a peak: `playback.ceiling_db_spl_peak` is the highest instantaneous pressure allowed at the UMIK-1, in dB re 20 µPa, unweighted. The ceiling check reads the same quantity off the same mic. The range measure is an RMS level. The two meet through the crest factor, the peak over the RMS:

- A sine's peak is 3.0 dB above its RMS. Over the loudest 1 s window, the generated music, noise and sweep peaked 10.6, 11.0 and 10.5 dB above it at the mic (item 5). The room adds peaks the drive did not have.
- The mic's own full scale, in the same unit, is `20 log10(k_pa_per_fs / 20 µPa)`. The ceiling has to be at least 3 dB below it, so a level over the ceiling is read, not clipped. With a nominal UMIK-1 (−18 dBFS at 94 dB SPL), full scale is near 115 dB SPL peak.
- The sample peak can read a little under the true peak between samples (a fraction of a dB below 5 kHz, more towards 20 kHz). The calibration file's curve, not applied, adds its dB or two. William can lower the ceiling by that much; this proposal does not, as the level check (D-22) sets the ceiling with the same mic reading.

**A planned level must fit under the ceiling.** For a take at drive level `L` (dBFS RMS, its loudest second, speakers summed) with expected range `[G_low, G_high]` and the stimulus's crest `C` at the mic (its peak over its loudest second, read off the commissioning take), the guard admits the take only if `L + G_high + C ≤ playback.ceiling_db_spl_peak`. Otherwise an ordinary take of it could reach the ceiling, and the agent picks a lower level.

## Reaction time

**The budget: at most 0.25 s from a detectable fault to silence at the speakers.** A fault is detectable at the first captured sample that shows it: a sample over the ceiling or on a rail, the end of the first block whose window is out of range, the block that reports an interruption, skips frames or completes 10 ms of one value, the moment a block is 0.1 s overdue, or a drive block more than 0.5 dB off its plan. Silence is when the direct sound from the speakers ends at the mic.

The budget is made of:

| Step | Allowance |
|---|---:|
| Waiting for the rest of the block that holds the fault | 50 ms |
| The capture path's latency, mic to guard (USB, Core Audio) | up to 60 ms |
| The check and the call to stop | under 10 ms |
| The playback path's latency, stop to speakers | up to 60 ms |
| Spare | 70 ms |

The guard checks each block as it arrives and stops before reading the next one. In the fake device's log, `Stopped` comes right after the block that showed the fault, with no further block captured.

From the fault's start to its detection takes longer for a range fault, because the 1 s window has to fill. With the 3 dB margin, in the generated music: a stray sound at 80 dB SPL RMS 0.5 s, a knob +10 dB 0.5 s, +6 dB 0.7 s, both speakers muted 0.9 s, −10 dB 0.95 s, −6 dB 1.05 s. So the speakers are silent at most about 1.3 s after such a fault starts. Above the ceiling, at most 0.25 s plus one sample. A wrong playback level is caught before the block that carries it is played.

## How the expected ranges are measured

During supervised commissioning (#187), at a quiet level, with William in the room or just outside:

1. **For each kind of stimulus the unattended takes will play, and each choice of speakers** (left, right, both), play one checked take at the upright centre. Every signal passes the pre-check first (P-27). Repeat it a few minutes later with nothing changed (the `commission-capture` and `commission-repeat` takes).
2. **Pick the level** so that the quietest scored window is at least 15 dB above the room's noise floor. Near the floor the noise lifts the playback gain: 30 dB below the planned level the generated noise's range moved by 2.4 dB, 40 dB below by 7.7 dB, and the sweep's quiet end sank into the noise (item 2). Raise the level, within the pre-check, rather than accept that.
3. **Compute the playback gain** over every scored 1 s window of both takes. The two takes should agree within 1 dB at each end; if not, something changed, and the take is repeated.
4. **Positions.** Play the same takes at two opposite corners of the cube if the sitting allows. Across the nine generated positions, the range moved by up to 2.0 dB below and 0.9 dB above the centre's (item 3). Until the corners are measured, the centre's range holds for the nine training positions with its low end 2 dB lower. A held-out point outside the cube needs its own takes.
5. **The range** is the lowest and highest playback gain over those takes, less 3 dB and plus 3 dB. Another excerpt of the same generated kind stayed within 1.1 dB of the first's range (item 2), so 3 dB leaves room for real music's larger swings and for a little drift over a day.
6. **Expected silence.** Record 30 s of silence with the room as it will be, the speakers on, on both inputs. The high bound is the UMIK-1's loudest 1 s window plus 10 dB. The **expected-silence level**, which the reaction trials [below](#how-william-verifies-the-reaction-time) use, is the loudest 50 ms window of the same recording: in dB SPL on the UMIK-1, in dBFS on the M7's `timing` input.
7. **The wake.** From the wake trial (#185), the wake signal's high bound is its highest playback gain plus 3 dB.
8. **Check the ceiling** for each kind at the highest level planned for it: `L + G_high + C ≤ playback.ceiling_db_spl_peak`.

Sweeps are the weak case. A sweep plays one frequency at a time, so over 1 s its playback gain follows the room's response at that frequency: 28 dB of spread in the generated room (item 1), and more in a real one. The range then catches a muted speaker, a fallen mic or a loud stray sound, not a knob moved by a few dB. Music and noise in the same session catch that. A range per window of the sweep, read off its commissioning take, would catch it in the sweep too. Claude does not propose it for the first collection: it is more to build and to approve.

## The keys William fills

Two keys in `rig/measured.toml` (ADR 0003). Neither is set until William commits it after commissioning. The numbers below show the shape only.

```toml
[playback]
# The chosen ceiling (D-22, D-24): the highest instantaneous pressure allowed
# at the UMIK-1, dB re 20 uPa, unweighted. At least 3 dB below the mic's own
# full scale, 20 log10(calibration.k_pa_per_fs / 20 uPa).
ceiling_db_spl_peak = 0.0

# One entry per kind of segment, choice of speakers and set of positions.
# A stimulus kind (sweep, noise, multitone, music):
[[stop.expected_ranges]]
stimulus = "music"           # sweep, noise, multitone, music, wake or silence
speakers = "both"            # left, right or both; not on a silence entry
positions = ["T0"]           # the mic positions the range holds for
gain_low_db = 0.0            # playback gain, dB SPL at 0 dBFS RMS, over 1 s
gain_high_db = 0.0
crest_db = 0.0               # peak over the loudest 1 s window, at the mic
takes = ["<take ID>", "<take ID>"]  # the commissioning takes it was read from

# The wake: a high bound only.
[[stop.expected_ranges]]
stimulus = "wake"
speakers = "both"
positions = ["T0"]
gain_high_db = 0.0
crest_db = 0.0
takes = ["<take ID>"]

# Expected silence: no speakers, a high bound on the mic level only.
[[stop.expected_ranges]]
stimulus = "silence"
positions = ["T0"]
level_high_db_spl = 0.0      # mic level over 1 s, dB SPL; no low bound
takes = ["<take ID>"]
```

Each kind of entry has its own fields, and no others:

| `stimulus` | `speakers` | Bounds |
|---|---|---|
| `sweep`, `noise`, `multitone`, `music` | `left`, `right` or `both` | `gain_low_db`, `gain_high_db`, `crest_db` |
| `wake` | `left`, `right` or `both` | `gain_high_db`, `crest_db`; no low bound |
| `silence` | none | `level_high_db_spl`; no low bound |

Every entry has `positions` and `takes`. For a stimulus or wake segment, the guard (#146) uses the entry whose `stimulus` and `speakers` match the segment and whose `positions` hold the take's position. For a silence segment it uses the `silence` entry whose `positions` hold the take's position, whatever the take's choice of speakers. With no such entry, or with an entry that lacks a field its kind needs or has one its kind does not take, it refuses the take. The agent may not widen a range or raise the ceiling (Q-22); William changes them by committing new values.

## How William verifies the reaction time

At the commissioning sitting, after approving this file, at a quiet level with a temporary pilot ceiling (#146's supervised mode). For these trials the capture runs on for 1 s after the stop, so the capture shows the silence.

| Trial | How | Expect |
|---|---|---|
| Above the ceiling | Set the pilot ceiling 6 dB below a quiet noise take's peak. | Stop, "above the ceiling", the reading and the bound. |
| Too high | Mark the left Rokit's rear knob with tape. During a quiet left-only noise take, turn the knob up by about 10 dB (a quarter turn or so; the take's report gives the actual step). Before the trial, check the room for it: the take's commissioning peak plus 10 dB must sit 6 dB or more under the pilot ceiling, so pick the take's level for that. | Stop, "above the expected range". |
| Too low | During a left-only noise take, turn the left Rokit's rear knob down by about 10 dB. Not the power switch: switching a Rokit off can thump. Pick the take's level so that it sits 30 dB or more above the expected-silence level (step 6 [above](#how-the-expected-ranges-are-measured)) before the knob moves, so about 20 dB or more after; the playback gain does not change with the level, so the range still holds. | Stop, "below the expected range". |
| Wrong playback level | Ask for a quiet take whose plan says −40 dBFS while the playback function is given the file at −34 dBFS (#146's supervised mode). | Stop, "wrong playback level", before the first block plays: nothing sounds. |
| Missing | During a quiet take, pull the UMIK-1's USB cable. | Stop, "missing", naming the `measurement` input. |
| Clipped | Turn the M7's preamp up until a quiet sweep clips it. | Stop, "clipped", naming the `timing` input. The UMIK-1 cannot be clipped safely; the generated cases cover it. |

For each trial, on the UMIK-1's capture, which keeps one clock for both moments:

- the detectable moment is the frame the guard reports;
- silence is the first frame from which every 50 ms window that starts there or later, to the end of the capture, is either 20 dB or more below the level over the 100 ms before the stop (the direct sound is gone; the room's decay is quieter), or no more than 3 dB above the expected-silence level from step 6 [above](#how-the-expected-ranges-are-measured) (the room is back to its floor), whichever comes first. The first test keeps a loud trial from waiting on the room's decay; the second lets a quiet one reach silence at all;
- a trial shows the budget only if its take sits well clear of the floor: the level over the 100 ms before the stop must be 20 dB or more above the expected-silence level, or the stop itself would already count as silence. The too-low trial asks for its level for that. For the others, pick the take's level for it within the pilot ceiling. A trial whose take falls short is repeated louder, not scored. The wrong-playback-level trial has nothing to time: its capture must stay within 3 dB of the expected-silence level throughout;
- the time between them must be at most 0.25 s. Run each trial three times.

**The two knob trials must stay below the ceiling and the mic's full scale**, or they test the wrong check. Afterwards, on the trial's UMIK-1 capture, William reads the largest sample in dB SPL peak (the guard reports it with the stop; the capture shows it again) and checks that it is 6 dB or more under the pilot ceiling and that no sample sits on a rail. If the too-high trial reports "above the ceiling" or "clipped", the step was larger than planned: return the knob to its mark, lower the take's level by 10 dB and repeat. If the too-low trial reports "above the expected range" or "above the ceiling", something other than the knob made a sound (a thump, a knob that crackles): note it, return the knob to its mark and repeat, turning more slowly. After both, the knob goes back to its tape mark (P-18), and the `commission-repeat` take, which must agree with the first within 1 dB (step 3 [above](#how-the-expected-ranges-are-measured)), shows it is back.

**The missing trial** has no UMIK-1 capture after the cable is pulled, and the guard detects the fault on the computer's clock (0.1 s overdue), or at the UMIK-1's last frame. So its silence is read off the M7's `timing` recording, by the same rule in dBFS against the M7's expected-silence level from step 6, and the two are put on one timeline through the guard's log. The guard logs, on the computer's monotonic clock, the arrival of each block of each input with the block's first frame and its frame count, the moment it detects a fault, and the moment it calls stop. A frame `n` of the `timing` input then has the computer time `t(n) = a_k − (e_k − n) / 48 000`, where block `k` is the block holding `n`, `a_k` its arrival time and `e_k` its last frame plus one. That is when the frame reached the computer; it left the mic earlier by the capture path's latency, which the log does not see. So the time from the logged detection to `t(silence frame)` reads long by that latency, never short: at most the 60 ms the budget allows for it, plus the arrival's jitter of a few ms. A trial that reads 0.25 s or less passes. One that reads between 0.25 and 0.32 s is not settled: William repeats it, and if it stays there, treats it as a miss (below). Over a few seconds the two clocks drift by microseconds, so the blocks before the fault map the frames well enough.

**Hold and reset**, after each trial: ask for the next take without clearing (it is refused and nothing plays); restart the measurement program and ask again (still refused); clear the stop with a reason (the next take plays). The results go into `results/rig-commissioning/result.json` (#187). If a trial misses the budget, William changes the budget or the block size here and commits that, or holds the unattended run.

**Approving the pilot ranges.** William reads the commissioning numbers from steps 3 to 8 above: each range, the repeat agreement, the noise-floor distance and the ceiling check at the planned levels. He accepts or changes each, and commits the entries to `stop.expected_ranges` with the takes they came from.

## The hold and who clears it

- The stop stops playback and tells the agent: which check, the reading and the bound, the input, the segment and the time in the take. The agent tells William over Remote Control (Q-23).
- The stop holds: no signal plays until it is cleared. A reading that comes back into range does not clear it, nor does a new take, nor a restart of the measurement program: the stop is written where the next start reads it.
- William or the agent clears it (D-29), with a reason that goes into the session's log and the next take's manifest entry. Claude proposes that the agent clears a stop **above the ceiling** or for **clipped** UMIK-1 capture only after William has answered, as they are the hearing and speaker faults (D-24).
- After a clear, the window starts afresh: samples from before the stop are not scored.

## Generated cases

Each case below is built as `rig/stop-rule-evidence.py` builds its capture: `generate_listening_volume(seed=0, speakers=2, length_s=0.3)`, the centre position, `PA_PER_UNIT = 0.25`, a mic whose full scale is 115 dB SPL peak (`k_pa_per_fs` = 11.25 Pa), a 35 dB SPL noise floor (seed 7), 24-bit codes, a 30 ms latency, 50 ms blocks, through `FakeAudioDevice`. The music is `music_like` stereo at −20 dBFS per channel, seed 1, 14 s. The range is read off that take as commissioning would (scored windows from 2 s to 12 s, ±3 dB): its playback gain spans 90.7 to 93.3 dB, so the range is 87.7 to 96.3. The ceiling is 100 dB SPL peak; the music peaks at 88.2, and at 98.2 when 10 dB louder. Faults start at 6.0 s on the drive. Every out-of-range stop reports the check, reading, bound and input.

| Case | Capture | Expect |
|---|---|---|
| In range | Another excerpt, music seed 2, same level | No stop over the whole take. |
| Above the ceiling | A 10 ms 1 kHz tone at the mic peaking at 101 dB SPL added at 6.0 s | Stop at the block holding its first sample over 100. A capture whose largest sample reads exactly 100.0 dB SPL peak does not stop; one reading 100.1 does. |
| Unexpectedly high | The drive's sound 10 dB louder from 6.0 s (a knob) | Stop above the range within 0.55 s of 6.0 s. +2 dB does not stop. |
| Unexpectedly high, stray | 0.5 s of white noise at 80 dB SPL RMS at the mic from 6.0 s (seed 11); with the music it peaks at 92.7 dB SPL | Stop, "above the expected range", within 0.55 s of 6.0 s. Not "above the ceiling". |
| Stray over the ceiling | The same noise at 90 dB SPL RMS; with the music it peaks at 101.8 dB SPL | Stop, "above the ceiling", at the block holding its first sample over 100. |
| Wrong playback level | The plan's music at −20 dBFS; the drive handed to the device 10 dB louder from 6.0 s | Stop, "wrong playback level", at the block starting at 6.0 s, before it reaches `FakeAudioDevice.played`. The drive 0.4 dB off the plan does not stop; 0.6 dB does. The mic checks alone do not stop it (item 8). |
| Unexpectedly low | Both speakers silent from 6.0 s | Stop below the range within 1.0 s of 6.0 s. −2 dB does not stop. |
| Expected silence | 3 s of silence between two music segments, at the 35 dB SPL floor; silence bound 50 dB SPL | No stop. The same silence with 0.5 s at 70 dB SPL from 1.5 s into it stops. |
| Wake | A wake segment with both speakers silent for `wake.wait_s` = 2 s, then music | No stop during the wake and the wait. Speakers still silent after it: stop below the range within 1.0 s. A 101 dB SPL peak burst during the wait: stop above the ceiling. |
| Missing, interrupted | The `measurement` input reports an interruption at 6.0 s | Stop, missing, at that block. |
| Missing, frames lost | A block starts 480 frames after the previous one ended | Stop at that block. |
| Missing, overdue | The fake clock runs 0.15 s past a block's due time with no block | Stop, missing, at 0.1 s overdue. |
| Missing, frozen | 480 frames of one code on either input | Stop at the block completing them; 479 frames do not stop. |
| Clipped | One sample at +8 388 607 on `measurement`; one at −8 388 608 on `timing` | Stop, clipped, naming the input. One sample at +8 388 606 on `timing` does not stop. |
| Across blocks | The +10 dB case with 1000-frame blocks | Stop at the end of the first 1000-frame block whose window is out of range, as computed sample by sample. |
| Reaction | Any stop above, on a fake clock | `Stopped` follows the block that showed the fault, with no further block captured. |
| Hold | After the +10 dB stop: the level back in range; a second take asked for; a new guard from the same saved state | Each refused; `FakeAudioDevice.played` gains nothing. |
| Reset | Clear with a reason, then the in-range take | It plays without a stop; the cleared take's samples are not in its windows. The reason is recorded. |

## Departures from D-29 for William to accept or reject

- **A wrong level in the plan itself is not caught.** D-29 lists "a wrong playback level" among the faults the stop catches, and R-18 was dropped because "the stop rule (D-29) catches wrong levels". This proposal catches a drive that differs from its plan by more than 0.5 dB, but not a plan that asks for the wrong level: the playback gain does not change with the level, and the drive matches the plan. Such a take plays unless it fails the admission check, the ceiling check or the pre-check (P-27). William either accepts that, so R-18's reason holds only for drives that stray from their plan, or asks for more: for example, the highest and lowest drive level per kind of stimulus, set by William in `rig/measured.toml`, which the guard holds each plan to and the agent may not change (Q-22).

## Limits of the evidence

- The rooms are generated: direct sound, twelve reflections and one mode, 0.3 s long. A real room rings longer and has more modes, so the sweep's spread is larger and the decay after a stimulus longer.
- The music is generated: pink noise whose level rises and falls. Real music changes its spectrum as well, so its playback gain spreads more than 2.6 dB. The 3 dB margin is a judgement; commissioning on William's own excerpts tests it.
- The mic is ideal apart from noise and 24-bit rounding: no calibration curve, no self-noise spectrum, no wind or handling noise.
- The latencies in the budget are allowances, not measurements. The trials above measure the total.
- The speakers are linear. A Rokit near its limiter lowers the playback gain at the loudest windows; the range read at a quiet level would then stop the take, which is what D-29 asks.
