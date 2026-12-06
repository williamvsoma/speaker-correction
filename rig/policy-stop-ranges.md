status: pending

# Stop ranges: how supervised pilots establish and test them

This is Claude's proposal (#184) for turning the stop rule into commissioning rules: how quiet, supervised pilot takes establish `stop.expected_ranges`, what William records before the first sound, and how the stop is triggered on purpose without making the room loud. It is **pending**: nothing in it binds until William approves it. He reads it, changes or accepts each part, removes the `status: pending` line and commits it together with [the stop rule](stop-rule.md), as the first step of the first supervised sitting ([#187](https://github.com/williamvsoma/speaker-correction/issues/187)), before the first sound. No code reads this file.

It builds on [the stop rule](stop-rule.md) and changes none of its measures. The [playback gain](../GLOSSARY.md#playback-gain) over 1 s, the scored windows, the ceiling's sample peak in dB SPL peak, the missing and clipped criteria, the 0.25 s reaction budget and the hold are all as that file proposes. The entry fields are those of its [keys William fills](stop-rule.md#the-keys-william-fills), and the level guard (`speaker_correction.level_guard`) takes the entries shown here as they stand (`tests/test_policy_stop_ranges.py` checks it). Where this file asks for something the stop rule does not, it says so under [departures](#departures-from-the-stop-rule-for-william-to-accept-or-reject).

Its numbers are a starting point: no pilot has been played. The levels quoted come from [the first rig tests](first-tests.md), which were taken with scratch scripts and carry an open 9 dB question about the UMIK-1's sensitivity.

## In short

| Part | Proposal |
|---|---|
| Quiet commissioning bound | One number in dB SPL peak, on the guard's own reading, chosen by William and recorded and committed before the first sound. Claude suggests 88 dB SPL peak. Every pilot is armed with it alone (`arm_pilot` without the take's stimulus, speakers and position) and checked against it afterwards. |
| Calibrated reading | The verified 90° file with its sensitivity factor and one `k_pa_per_fs`. Until the 9 dB question is settled, the constant that reads the higher level. |
| Stop authority | William at the rig for every pilot, able to stop playback himself. During a supervised sitting only William clears a latched stop. |
| What an entry is for | One kind of stimulus, one route (`left`, `right` or `both`) and a set of positions. The level is not part of the entry: each entry has a verified span of levels, recorded beside it. |
| Pilots per entry | At the centre: a capture and a repeat a few minutes later at level `L1`, and one more at `L1 − 6 dB`. |
| Approval | The pilots are clean and under the bound, agree within 1 dB at each end of the range, and sit at least 15 dB above the room's floor. The range is their lowest and highest playback gain, widened by 3 dB each side. William commits each entry; later pilots are still armed without their take, so a committed entry never holds or refuses them. |
| Silence and wake | Silence: 30 s at each position, high bound only. Wake: each part of the wake step, high bound only, from standby and from awake. |
| No verified range | The take does not play. The agent skips it, tells William, and changes no range. A supervised pilot establishes the missing entry later. |
| Deliberate stop | On a quiet pilot take, with the guard narrowed below the real bound or the real range: a trial bound for the ceiling path, armed without the take's range; a trial range for the high and low paths, chosen so the admission check still lets the take play. The real quiet bound stays armed. Missing and clipped capture are shown by #132's generated cases; the missing trial also by unplugging the UMIK-1. |
| Record | Per trial: the cause, the detectable and silence frames, the stop latency against 0.25 s, the latch and the clear. Judged against the stop rule (#131). |

## Before the first sound: the quiet commissioning bound

The pilots run before `playback.ceiling_db_spl_peak` and `stop.expected_ranges` exist. The level guard then has only one bound: the temporary quiet bound William approves (`PilotBound`, passed to `arm_pilot`, which writes it into each take's manifest entry). This section says how that bound is chosen, recorded and checked.

### A calibrated reading first

The bound means nothing unless the guard reads dB SPL. `arm_pilot` refuses to arm without a verified sensitivity: the UMIK-1's 90° calibration file, verified against the mic's serial, with its sensitivity factor (`verified_sensitivity`), and one calibration constant, `calibration.k_pa_per_fs`, committed or given to `arm_pilot` from the sitting.

The first rig tests found two readings of the same sensitivity factor 9.0 dB apart ([first-tests.md](first-tests.md#sound-level-from-the-umik-1-is-not-settled), #497). Until a sound level meter or REW settles it, **the pilots use the constant that reads the higher level** (39.4 Pa at full scale in the log, against 13.98 Pa). If that one is wrong, the guard reads 9 dB too loud and stops early; the other way round it would read 9 dB too quiet and stop late. Which constant was used, and why, goes into the bound's record.

A range is read with the constant the guard will use. If the committed constant later differs from the one the pilots used, every range moves by the same number of dB. The entries are then read again from the same pilot takes with the new constant and William approves them again. No new sound is needed.

### Choosing the bound

The bound is the loudest instantaneous level any pilot may reach at the UMIK-1, in dB SPL peak, unweighted, as the guard reads it. It is William's choice. Claude suggests **88 dB SPL peak** on the higher reading:

- **It is quiet for the room and for William.** Noise peaking there has an RMS level near 77 dB SPL. William is in the room or just outside for the pilots (D-24).
- **It is far below where the speakers work hard.** At the lowered knobs, the log estimates a full-scale sine near 96 dB SPL from one speaker.
- **It leaves room for useful pilots.** From the log, pink noise at X dBFS reads about X + 99.4 dB SPL on the left speaker, X + 98.3 on the right and X + 104.1 on both. The stop rule's generated stimuli peak about 11 dB above their loudest second. Left at −30 dBFS then peaks near 80 dB SPL, right at −30 near 79 and both at −36 near 79. Each is at least 6 dB under the bound and at least 25 dB above the 39 to 43 dB SPL ambient level.
- **The guard accepts it.** On the higher reading the mic's full scale is near 126 dB SPL peak, so the bound is far more than the 3 dB below it that `arm_pilot` requires.

### Recording it before the first sound

William records the bound in the sitting's result file, `results/rig-commissioning/result.json` (#187), under `pilot.quiet_bound`:

- `db_spl_peak`: the bound;
- `approved_by`: `William`;
- `k_pa_per_fs` and where it came from (committed, or the sitting's value and which reading of the sensitivity factor);
- the UMIK-1's serial and the calibration file's SHA-256, as `verified_sensitivity` reports them.

He commits it in the commit that approves this file and the stop rule, or in one right after it. Either way it lands before the first take's manifest entry. The bound does not go into `rig/measured.toml`: it is a temporary limit for supervised takes, not a measurement, and `arm_unattended` must never find it. The value passed to `arm_pilot` is the committed one. A changed bound is a new record, committed before the take it applies to, and never higher than the last one without William saying so in the record.

### Checking each pilot against it

Before the pilot, the agent plans its level so that its expected peak sits at least **6 dB under the bound**. The expected peak is `L + G + C`, where `L` is the drive's loudest second in dBFS RMS (speakers summed), `G` is the playback gain and `C` the crest at the mic. Until a pilot of the same kind and route has been read, `G` comes from the log above and `C` is 11 dB. The first pilot of each route starts 10 dB below that plan. Every drive passes the pre-check first (P-27).

During the pilot, the guard is armed with `arm_pilot(bound, ...)` **without** the take's stimulus, speakers and position, so the quiet bound is its only bound. A sample over the bound stops the take, and the stop holds. Given them, `arm_pilot` applies the committed entry that matches, once `stop.expected_ranges` holds any, and refuses the take when none does ("has no stop.expected_ranges entry for noise on right at T0"). So once the first entry is committed, every pilot for another kind, route or position would be refused, and a pilot that establishes a lapsed entry again would be held to the old range. Instead:

- the take's kind, route and position go into the result file beside its take ID, and the result file, not the manifest's guard fields, says which entry the pilot is for;
- before it plays, the agent checks that the drive carries signal only on the route it names, the check `LevelGuard.admit` makes for a guard armed for a take;
- the 6 dB plan above, not the guard's admission check, keeps the pilot's level under the bound: the guard has no range to check it with.

The deliberate stop trials are the one exception: the high and low trials are armed for their take, through a trial copy of `rig/measured.toml` (below).

After the pilot, it counts as checked against the bound only if:

- its manifest entry says `level_guard = "pilot"`, and its `level_guard_quiet_bound_db_spl_peak` and `level_guard_quiet_bound_approved_by` match the committed record. Its `level_guard_k_pa_per_fs`, serial and calibration SHA-256 match too;
- the largest UMIK-1 sample, read again from the saved capture, is at or under the bound. Its margin under the bound is recorded;
- the take completed: no level stop, no missing or clipped capture.

A pilot that fails any of these is not used for a range. A pilot stopped above the bound is a real stop: William finds the cause before he clears it.

### Supervised stop authority

The ranges do not exist yet, so the guard catches only the loud faults. William's presence covers the rest. While ranges are being established:

- William is at the rig for every pilot, in the room or at its door, and can stop playback himself. He can stop the measurement program or turn the AudioBox's output knob down. The knob then goes back to its mark (P-18), and the next repeat take shows it is back.
- The guard is armed for every pilot (`arm_pilot`), and the capture guard and the stop latch work as always.
- Only William clears a stop latched during a supervised sitting (`speaker-correction stop clear --by William --reason "..."`). The agent does not, even where the stop rule would let it.
- Nothing plays unattended. `arm_unattended` keeps refusing until the stop rule is approved and both keys are committed. This file adds no way around that.

## How pilot windows establish a range

A **pilot window** is a scored window of a pilot take, as the stop rule scores them: 1 s, wholly inside a stimulus segment, shifted by the device latency, with a drive that is not silent. Its playback gain is computed as the guard computes it. No code yet computes it offline from a saved take; until it does, the sitting's agent computes it with the guard's definition and keeps the script with the evidence.

### One entry for each kind, route and set of positions

The take plans for unattended collection (#186, #154) name the stimulus kinds and routes they will play. Each pair that will play gets one entry. Pairs that will not play get none. An entry's `positions` name only positions it was verified for, as below.

The level is not part of the entry. Below the Rokit's limiter, the playback gain does not change with the drive level (the stop rule's evidence, item 2). The entry holds over a **verified span of levels**:

- **Lower end:** the lowest level a pilot of the entry was played at. Below it, the quietest window may be too close to the room's floor, where noise lifts the playback gain.
- **Upper end:** the highest pilot level, until the level check (D-22, #190) shows the speakers respond in step up to the ceiling. After that, the guard's admission check `L + gain_high_db + crest_db ≤ playback.ceiling_db_spl_peak` sets it.

The span is recorded beside the entry, in the result file, not in the entry: the guard refuses an entry with a field it does not take.

### The pilots

For each entry, at the centre position `T0`:

1. **Capture and repeat.** Two pilot takes at level `L1`, a few minutes apart, with nothing changed between them. `L1` is the highest level the bound allows (6 dB margin). Each has at least 10 s of scored windows: a stimulus of 12 s or longer, or a whole sweep.
2. **A second level.** One more take at `L1 − 6 dB`. Its quietest scored window must still be at least 15 dB above the room's floor (see [silence](#silence)).
3. **A wake step in front of each,** where the unattended takes will have one (#185). It provides the wake readings below.

### Positions

The stop rule's step 4 applies. Where the sitting allows, the capture and repeat are played again at two opposite corners of the cube (`T1` and `T8`). The entry then lists every training position `T0` to `T8`, and its range covers all three positions' pilots. Otherwise the entry lists `T0` to `T8` with its low end 2 dB lower than the centre's pilots give, and the result file says it was widened that way. A held-out position (`H1`, ...) needs its own pilots. It is never covered by widening.

### Reading the range

For each pilot: the lowest and highest playback gain over its scored windows, and its crest, the largest sample over the loudest 1 s window, at the mic. Then:

- `gain_low_db` is the lowest over all the entry's pilots, less 3 dB, and less 2 dB more where the corners were not played;
- `gain_high_db` is the highest over them, plus 3 dB;
- `crest_db` is the largest crest among them;
- `takes` lists the pilots' take IDs, from `rig/takes.toml`.

### Silence

Before the first stimulus pilot at a position, the agent records 30 s with the speakers on and awake and nothing playing. Both inputs are recorded, the room is as it will be for collection, and William is outside it. From that recording:

- the `silence` entry's `level_high_db_spl` is the loudest 1 s window of the UMIK-1, plus 10 dB. It has no low bound and no speakers;
- the **expected-silence level** is the loudest 50 ms window: in dB SPL on the UMIK-1 and in dBFS on the M7's `timing` input. The deliberate stop trials use it below.

Silence inside a pilot take (its lead, its tail, the gaps between segments) is not a pilot window for any stimulus entry. The first second after a segment ends is the room's decay and is not scored at all. A silence segment's windows are held to the silence bound only from 1 s after the previous segment ends (stop-rule.md); the guard does not score silence segments yet. A mic that dies during silence is not a low level: it shows up as missing capture (frozen or overdue).

### The wake

The wake step has three parts: the wake signal and wait on both speakers, then each speaker's awake check alone (`wake`). Each part gets one `wake` entry, with a high bound only. The guard holds windows wholly inside a part to the entry whose `speakers` match it.

- The readings come from the wake steps in front of the pilots: at least one played **from standby** (the speakers left 30 minutes or more without signal, as before every unattended session) and one with the speakers already awake. A speaker still waking plays quietly, so only the awake run sets the high end. Both runs must stay under it.
- For each part, `gain_high_db` is its highest playback gain plus 3 dB. A part shorter than 1 s has no scored window. Its playback gain is then read over the whole part, as one window, so the admission check still has a bound for it. `crest_db` is the largest sample over the part's loudest second.
- The wait after the wake signal has a silent drive, so it has no playback gain. There, as in every segment, the ceiling and the missing and clipped checks apply.
- A speaker that stays asleep is not missed. Its awake check (`wake.awake_threshold_db_spl`) fails before the take's drive starts, and failing that, the take's low bound stops it at the first scored window.

### When William approves a range

William approves an entry when all of these hold, and he reads each in the result file:

1. **Every pilot it comes from was checked against the bound** (above): armed with it, completed and under it.
2. **The capture and the repeat agree within 1 dB** at each end: their lowest playback gains within 1 dB of each other, and their highest too. If not, something changed between them; the agent finds what, and both are taken again.
3. **The two levels agree within 1 dB** at each end. If not, the playback gain is not independent of the level here, and the entry is not approved; William decides what to do.
4. **The quietest scored window of every pilot is at least 15 dB above the floor.** The floor is the silence recording's loudest 1 s window.
5. **The corners, if played, are within the range.** Otherwise the range is the widened centre one, and the result file says so.
6. **Nothing has changed since the pilots:** the rear knobs are on their marks (P-18), the AudioBox's output knob and the mic mount are unchanged, and the calibration constant is the one the ranges were read with.
7. **The ceiling fits,** once it is committed: `L + gain_high_db + crest_db ≤ playback.ceiling_db_spl_peak` at the highest level the plans will use for this kind and route. Until the ceiling is committed, the entry can be committed but no unattended take uses it.

He then commits the entry to `stop.expected_ranges` in `rig/measured.toml`. Entries can be committed one at a time: the pilots for the next entries are armed without their take, as above, so a committed entry does not refuse them. In the same commit, the result file gets the entry's evidence under `pilot_ranges`: the pilots and their take IDs, each pilot's lowest and highest gain and crest, the repeat and level agreement, the distance from the floor, the verified span of levels, any widening and the ceiling check. An entry he rejects is recorded there with its reason and not committed.

An entry for a left-only noise take, as committed (numbers illustrative, read from no pilot):

```toml
[[stop.expected_ranges]]
stimulus = "noise"
speakers = "left"
positions = ["T0", "T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8"]
gain_low_db = 94.0           # lowest pilot gain 99.0, less 3, less 2 (corners not played)
gain_high_db = 103.0         # highest pilot gain 100.0, plus 3
crest_db = 11.2
takes = ["commission-capture", "commission-repeat", "pilot-noise-left-low"]

[[stop.expected_ranges]]
stimulus = "wake"
speakers = "both"
positions = ["T0", "T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8"]
gain_high_db = 106.5
crest_db = 9.8
takes = ["commission-capture", "commission-repeat"]

[[stop.expected_ranges]]
stimulus = "wake"
speakers = "left"
positions = ["T0", "T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8"]
gain_high_db = 101.6
crest_db = 9.5
takes = ["commission-capture", "commission-repeat"]

[[stop.expected_ranges]]
stimulus = "wake"
speakers = "right"
positions = ["T0", "T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8"]
gain_high_db = 100.4
crest_db = 9.6
takes = ["commission-capture", "commission-repeat"]

[[stop.expected_ranges]]
stimulus = "silence"
positions = ["T0", "T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8"]
level_high_db_spl = 54.0     # loudest 1 s of 30 s silence, 44.0, plus 10
takes = ["silence-T0"]
```

## A later take with no verified range

A take has no verified range when no entry matches its kind, route and position, or when its level is outside the entry's verified span. It also has none when the entry has lapsed because something it was read under changed: the rear knobs or the AudioBox's output knob off their marks, a speaker, the seat or the marks moved, the mics remounted differently, the calibration constant or file changed, or a speaker repaired or replaced.

- **The take does not play.** `arm_unattended` refuses a take with no matching entry, or with more than one, or with a malformed one. Its admission check refuses a level that could reach the ceiling. A lapsed entry or a level below its span is not something the guard can see. The collection instructions (#154) hold the agent to them: the agent keeps each take's level within the span the result file gives, and does not play a kind whose entry it knows has lapsed.
- **The agent changes no range.** It does not use the nearest entry, copy an entry to another position, route or kind, widen one, or edit `rig/measured.toml` (Q-22).
- **The agent skips the take and tells William.** It goes on with the takes whose ranges are verified. Over Remote Control (Q-23) it names the take's kind, route, position and level, and why there is no range. It does not decide whether a lapsed range still holds.
- **William decides.** He drops the take from the plan, or establishes the entry at the next supervised sitting by this file's procedure. After a change like a moved knob, he takes the affected entries again, or puts the change back and shows it with a repeat take that matches its pilot within 1 dB.
- **A stop does not make a range wrong.** After a range stop in an unattended take, the agent does not establish a new range. William reads the stop's record before anyone clears it. If the range itself proves wrong, he takes it again by this procedure.

## Deliberate stop trials on quiet checked audio

P-35 asks for a deliberate stop before the first unattended run. The trials run in the sitting that proves the safeguards (#190, step 3), on pilot takes as quiet as any other pilot. The guard is made stricter for the trial, so a quiet take trips it. Nothing is made louder to trip it.

- **The real bound stays armed.** Every trial take is armed with `arm_pilot` and the committed quiet bound, or a trial bound lower than it. A committed ceiling, if lower, applies as always.
- **Each trial is armed so the guard admits it.** The ceiling trial is armed without its take (no stimulus, speakers or position), so the lowered bound is its only bound. The high and low trials are armed for their take through a trial copy holding the narrowed entry, and the narrowed entry is chosen so the admission check (`L + gain_high_db + crest_db` at most the bound, in `LevelGuard.watch`) passes. The arithmetic is under [the trials](#the-trials).
- **Narrowing only.** A trial may lower the bound or move a range away from the take's real playback gain. It may not raise the bound, widen a range, or attenuate or replace what the guard reads.
- **Every drive is checked.** It passes the pre-check (P-27), and its expected peak sits at least 6 dB under the real bound.
- **A level the latency can be read at.** The take's level over the 100 ms before the stop must be at least 20 dB above the expected-silence level (stop-rule.md). The trial take is planned as a pilot is, 6 dB under the bound from the entry's own pilots: with the illustrative entry (highest pilot gain 100.0, crest 11.2) and an 88 dB SPL peak bound, its loudest second is `L = 88 − 6 − 100 − 11.2 = −29.2` dBFS. Its level at the mic is then `L` plus the playback gain, 99.0 to 100.0: about 70 to 71 dB SPL RMS, against an expected-silence level likely in the 40s (the illustrative silence entry's loudest second is 44.0). It counts for latency while the expected-silence level is at most about 50 dB SPL. A trial that falls short still shows the stop path; it just does not count for latency, and it is repeated louder within the bound.

### The trials

Each runs three times on a left-only noise pilot at the centre, at least 12 s long.

| Path | How it is narrowed | Expect |
|---|---|---|
| Above the configured limit | `arm_pilot` with a trial bound 6 dB under the take's peak from its last clean pilot, **without** the take's stimulus, speakers and position, so only the lowered bound applies. It is approved by William and recorded beside the real bound. | Stop, "above the ceiling", within the first block that holds a sample over the trial bound. The report gives the reading, the trial bound, the `measurement` input and the frame. |
| Unexpectedly high | A trial range for this kind, route and position: `gain_high_db` 3 dB under the lowest playback gain of the entry's pilots, and `gain_low_db` 10 dB under that. Its high end is below the real one, so the admission check passes with more room than a pilot. | Stop, "above the expected range", at the first scored window: about 1 s plus the latency after the stimulus starts. |
| Unexpectedly low | A trial range with `gain_low_db` 3 dB over the highest playback gain of the entry's pilots, and `gain_high_db` 5 dB over it. A higher `gain_high_db` would have the admission check refuse the take before it plays (below). | Stop, "below the expected range", at the first scored window. |
| Missing | During a quiet pilot, William pulls the UMIK-1's USB cable (stop-rule.md). It makes no sound. | Stop, "missing", naming the `measurement` input. The latency is read off the M7 as the stop rule says. |
| Missing and clipped, generated | #132's generated cases (below). No sound. | Every case passes on the sitting's checkout. |

**How a trial range reaches the guard.** The trial gets a copy of `rig/measured.toml` outside the repository, in the data folder (`~/data/speaker-correction/trials/<trial id>/measured.toml`). The copy keeps every committed key as it is and replaces the one matching entry with the narrowed one, so exactly one entry matches. It is passed as `measured=` to `arm_pilot`, with the real bound. It is never committed. Its path, its SHA-256 and the narrowed entry go into the trial's record, and the take's manifest entry carries the trial range (`level_guard_gain_low_db`, `level_guard_gain_high_db`). If no entry is committed yet, the copy holds just the trial entry and the committed keys. The guard then holds the take to the trial range and the real bound.

**Armed without the range, the ceiling trial plays.** Armed for its take while the entry is committed, the guard would check the trial take's loudest second against the trial bound: the take peaks near `−29.2 + 100 + 11.2 = 82.0` dB SPL peak, so the trial bound is 76.0, and `−29.2 + 103.0 + 11.2 = 85.0` is above it. The take would be refused before it plays. Armed without stimulus, speakers and position, the guard has no range and no admission check, and the sample over 76.0 stops it.

The narrowed entry for the high trial, from the illustrative entry above (lowest pilot gain 99.0). Its admission check: `−29.2 + 96.0 + 11.2 = 78.0`, under 88.

```toml
# trial: high
[[stop.expected_ranges]]
stimulus = "noise"
speakers = "left"
positions = ["T0"]
gain_low_db = 86.0           # 10 dB under the trial's high bound
gain_high_db = 96.0          # 3 dB under the lowest pilot gain: every window is above it
crest_db = 11.2
takes = ["commission-capture", "commission-repeat", "pilot-noise-left-low"]
```

The narrowed entry for the low trial (highest pilot gain 100.0). The admission check refuses a take when `L + gain_high_db + crest_db` is above the bound. With the trial take at `L = −29.2` dBFS, that is `−29.2 + 105.0 + 11.2 = 87.0`, under 88 by 1 dB. A `gain_high_db` 10 dB over `gain_low_db` (113.0) would give `95.0` and refuse the take; in general `gain_high_db` may be at most 6 dB over the highest pilot gain, the take's 6 dB margin. Every window of the take, at 99.0 to 100.0, is below the low end of 103.0, so it stops at the first scored window.

```toml
# trial: low
[[stop.expected_ranges]]
stimulus = "noise"
speakers = "left"
positions = ["T0"]
gain_low_db = 103.0          # 3 dB over the highest pilot gain: every window is below it
gain_high_db = 105.0         # 5 dB over it, so L + 105.0 + 11.2 stays under the bound
crest_db = 11.2
takes = ["commission-capture", "commission-repeat", "pilot-noise-left-low"]
```

**Injected capture.** The guard could also be shown a fault by adding a generated signal to the UMIK-1 blocks it reads, such as a stray burst in an otherwise normal take. Nothing in the measurement program does that on the rig, and a harness that did would have to keep the untouched capture under the real bound beside the injected one. Claude does not propose building it for the first collection. On the rig the narrowed bounds show the same paths and need no new code. Injected capture stays in the generated cases on the fake device, where the level guard's own tests (`tests/test_level_guard.py`) already put a burst above the ceiling and a level on each side of the range.

**Missing and clipped capture, generated.** Clipping the UMIK-1 would need a sound louder than anything the stop rule allows. Clipping the M7 would need its set gain moved. Neither is done. #132's cases build the faults on the fake device: an interruption on either mic while the other stays valid, an input 0.1 s overdue, a late block, lost frames, 480 frozen frames (479 do not stop), one sample on either rail of either mic (one code short does not stop), floating-point full scale, and a faulty take that names its input and cause, stops output and is not saved. On the sitting's checkout the agent runs `uv run --locked pytest tests/test_capture_faults.py tests/test_level_guard.py tests/test_stop_latch.py`. It records the commit, the command and the result: every test passes, or the trials do not count.

### Hold, clear and recovery

After each stop, in this order:

1. **Ask for the next take without clearing.** It is refused (`StopLatched`) before anything opens. Nothing plays and no device is opened.
2. **Restart the measurement program and ask again.** Still refused.
3. **Restore the input** after the missing trial (plug the UMIK-1 back in) **and ask again.** Still refused.
4. **William clears the stop** with a reason (`speaker-correction stop clear --by William --reason "..."`).
5. **A separate recovery take.** A new checked pilot under the real configuration (the real bound and the committed `rig/measured.toml`, no trial copy) plays to its end. Its manifest entry carries the clearance.

### The record, judged against the stop rule

Each trial goes into the sitting's result file under `stop_trials`, one record per run:

| Field | What |
|---|---|
| Trial | Its ID, the path (ceiling, high, low, missing, generated) and how it was induced (trial bound, trial range, unplugged, generated). |
| Bounds | The real quiet bound and its approval; the trial bound or the trial copy's path, its SHA-256 and the narrowed entry. |
| Take | Its take ID, stimulus reference, route, level in dBFS and position, and the largest UMIK-1 sample in dB SPL peak. |
| Cause | What the stop reported: the check or cause, the input, the reading and the bound, and the frame and time in the take. |
| Latency | The detectable frame, the silence frame by the stop rule's method, the time between them, and the pre-stop level against the expected-silence level (whether the trial counts for latency). |
| Latch | The `stop.json` written, the refusals at steps 1 to 3 with their messages, and evidence that nothing played (no device opened). |
| Clear | Who cleared and the reason, the `stop-log.jsonl` line, the recovery take's ID and its manifest entry's clearance. |
| Verdict | Against #131's stop rule: the right cause; the latency at most 0.25 s, unsettled from 0.25 to 0.32 s on the missing trial; the hold through every refusal; and the clear recorded. |

A generated run records the commit, the command and the test result instead of a take.

A trial that misses the budget, or gives the wrong cause, follows the stop rule: William changes the budget or the block size there, or holds the unattended run. Once every trial passes, William notes that the deliberate stop is shown, and the result file's commit is the record P-35 asks for.

## Departures from the stop rule, for William to accept or reject

- **Only William clears during a supervised sitting.** The stop rule lets William or the agent clear any stop. This file asks that during pilots only William does, because no range yet stands behind the agent's judgement.
- **A second pilot level.** The stop rule reads each range at one level. This file adds a take 6 dB lower, so an entry has a verified span of levels and the claim that the playback gain does not depend on the level is checked on the rig, not only in generated evidence.
- **Narrowed ranges in place of the knob trials.** The stop rule's "too high" and "too low" trials turn the left Rokit's rear knob by about 10 dB during a take. This file narrows the range instead. The room never gets louder than a pilot, and no knob leaves its mark (P-18). What it does not test is the acoustic path from a real change of gain to the mic; the generated evidence (stop-rule.md, items 2 and 8) covers that, and William may still run the knob trials as well.
- **No clipping trial on the M7.** The stop rule's clipped trial turns the M7's preamp up until a sweep clips. This file uses #132's generated cases, so the M7's set gain is not moved after the mount is approved.
- **The higher-reading constant** until the UMIK-1's sensitivity is settled (#497).
- **The span of levels is not enforced in code.** The guard enforces the top of the span (the admission check) but not the bottom. The collection instructions (#154) keep the agent within it.

## Limits

- No pilot has been played. The levels come from scratch tests with an open 9 dB question, and the suggested bound, margins and trial levels are a starting point for the sitting, not a measurement.
- No code computes the playback gain offline from a saved take, or applies a silence entry during a take. The first is done with a script kept with the evidence; the second waits for the guard's silence segments.
- The 3 dB margin, the 1 dB agreement and the 15 dB floor distance are the stop rule's judgements, carried over.
