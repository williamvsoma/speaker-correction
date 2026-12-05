# Recording plan

The third part of the experiment design. It says which kinds of take are recorded at which kind of mic position, on which days and in which [portion](portions.md). It turns P-14, D-16, D-32, P-38 and D-08 into one plan, which the stage 2 and stage 3 collection sessions follow ([roadmap](../roadmap.md#stage-2-rig-and-floor)). It does not choose the actual points. William does.

Rules that a decision already settles cite it. Rules marked **Claude's proposal** are not agreed yet: William settles them when he agrees the experiment design, before any tuning ([#51](https://github.com/williamvsoma/speaker-correction/issues/51)). They are gathered under [proposals for William](#proposals-for-william). The portions, and the rule that gives each take one of them, are in [portions](portions.md). The target and error every method is scored with are in [target and error measure](target.md).

No level in this plan is a number. Each is named by the `rig/measured.toml` keys it depends on (`playback.ceiling_db_spl_peak`, `levels.listening_spl_db`), and that file holds only what was measured on the rig ([ADR 0003](../../docs/adr/0003-who-does-what.md)). Until the keys a level depends on are committed, the level cannot be planned and no take at it is recorded.

Last updated 2026-12-05

## Positions

A position is where the UMIK-1, the measuring mic, stands (D-19). The condenser goes on the same stand as the [setup guide](../setup-guide.md#mics) places it. The listening volume is a cube around the upright head position (D-06, R-15). It starts as a 30 cm cube (Q-04). See [the listening volume](../setup-guide.md#the-listening-volume) and [positions](../../03-architecture/measurement.md#positions).

| Kind of point | Names | Where | Portion |
|---|---|---|---|
| Centre | `T0` | The middle of the head, seated upright. The reference for time alignment. | `training` |
| Corners | `T1` to `T8` | The eight corners of the cube, 15 cm from the centre each way. | `training` |
| Held out, inside | `H1`, `H2`, ... (about four) | Between the training points, inside the cube (Q-04). | Each one `validation` or `locked_test`, at least one of each, none both (D-31) |
| Just outside | `O1`, `O2`, ... (if any) | Just outside the cube, to measure the error where the listener has left the measured volume (A-06). | Held out like an `H` point, never `training`: `validation` or `locked_test` (a proposal in [portions](portions.md#held-out-by-position)) |

The portion each kind of point belongs to is the one [portions](portions.md#held-out-by-position) gives it. This plan adds none.

- **The points are William's to choose**, in [#46](https://github.com/williamvsoma/speaker-correction/issues/46): where each `H` and `O` point is, which held-out portion it is in, and whether any `O` point is used. He chooses them before the number or placement of training points is tuned (Q-04), and before any take at them is used. They are written in `rig/position-plan.toml` ([portions](portions.md#held-out-by-position)).
- **The names `O1`, `O2`, ...** for points just outside the volume are **Claude's proposal**. The training and inside held-out points are named in [portions](portions.md#held-out-by-position).
- **The long music positions** are one or two of the training positions (P-14). Which ones is William's choice in [#46](https://github.com/williamvsoma/speaker-correction/issues/46). **Claude's proposal:** `T0`, the reference. If William wants a second, no decision prefers one corner, so he picks it. A held-out position is never a long music position: its music would be held-out tracks, and P-14 keeps long takes for fitting the driver.
- The close-up recordings of each woofer and port (P-07) are not listening positions. They measure the speakers' own bass roll-off for the target (P-41). **Claude's proposal:** they are `training`, recorded once on the first training day, since the target they feed is shared by every method.

## Takes at each position

Long music takes go at one or two training positions. Sweeps and a few minutes of music go everywhere else, held-out positions included (P-14). The driver's nonlinear behaviour is shared across positions (A-04), so the long takes fit the driver, and the short takes at each position fit its room response.

| Position | Takes |
|---|---|
| Long music position (`T0`, perhaps one more training position) | The set of sweeps ([below](#stimuli)). Multitones. Long music takes of training tracks, at every planned level, with a short sweep every ten minutes (P-10). |
| Other training positions | The set of sweeps. A few minutes of music of training tracks at every planned level. |
| `validation` positions (`H` or `O`) | Always visited. The set of sweeps. A few minutes of music at every planned level, of tracks from the position's own portion only ([portions](portions.md#assigning-a-take)). |
| `locked_test` positions (`H` or `O`) | Visited in the training sessions only if the [#50](https://github.com/williamvsoma/speaker-correction/issues/50) schedule keeps uncorrected `locked_test` takes ([days](#days)). Then the same takes as a `validation` position: the set of sweeps and a few minutes of music at every planned level, of `locked_test` tracks only. |

- Every take at a position is in the portion that position gives it, unless its sound or day is held out more strictly. Then the strictest count wins ([portions](portions.md#assigning-a-take), a proposal there).
- Every long take is checked for drift: each sweep with two neighbours is predicted from them and compared with its recording. A take with five-minute sweeps is used only if the check fails (P-17).
- Multitones at the long music positions only. **Claude's proposal.** They measure distortion, which A-04 shares across positions, and stage 4 needs them across levels, not across positions ([roadmap](../roadmap.md#stage-4-distortion-audit)).
- **Claude's proposal for durations:** at a long music position, 60 minutes of music per training day, in takes of 20 to 30 minutes, so each long take holds at least three sweeps and the P-17 check has a sweep with two neighbours. "A few minutes of music" at every other position is 3 minutes per planned level. The set of sweeps is one sweep per speaker choice per level. None of these durations is set by a decision.

## Stimuli

Training uses varied material, at several levels (D-08). Sweeps alone are not enough and music alone is not enough: music fits the linear part weakly where it has little energy, and sweeps play one tone at a time ([stimuli](../../03-architecture/measurement.md#stimuli-d-08)).

| Stimulus | Speakers | Used for |
|---|---|---|
| Sine sweep | Left alone, right alone, both together (D-16) | Time alignment, impulse responses, timing markers (P-34), drift snapshots (P-10), the [sum test](../../GLOSSARY.md#sum-test). |
| Multitone | Left alone, right alone, both together (D-16) | Distortion and intermodulation (stage 4). The sum test. |
| Music, film and speech | Ordinary stereo, with passages of the left channel alone, the right channel alone and both in [opposite polarity](../../GLOSSARY.md#opposite-polarity) (D-32) | Training and evaluation. |

- **Left alone, right alone and both together** (D-16). Each speaker's input is the same in its solo and both-together takes. The mic and gain stay fixed, and the recordings are aligned to the playback clock. The three takes are interleaved and repeated with matched warm-up, which D-16 records as Claude's proposal. They are recorded at `T0` once alignment and the floor are known (stage 2). **Claude's proposal:** repeat the set three times, at the listening level and at the top level.
- **One-channel and opposite-polarity passages** (D-32) are made from the same source track as the ordinary stereo around them, and stay in that track's portion ([portions](portions.md#held-out-by-kind-of-sound)). **Claude's proposal:** in every music take, about a quarter of the time is one-channel or opposite-polarity, split evenly between left alone, right alone and opposite polarity.
- **Kinds of sound.** Music, film and speech (D-08). Which kinds and tracks are held out, and in which portion, is William's choice in [#36](https://github.com/williamvsoma/speaker-correction/issues/36). Until he fills the table in [portions](portions.md#held-out-by-kind-of-sound), no music take is used.
- **Every signal passes the pre-check** before it plays: full scale, true peak and the sustained limits (P-27, P-35). Held tones stay at or above 45 Hz (P-28). Test signals are generated at fixed levels (P-22). Nothing is limited or clipped to pass.
- A short, quiet wake signal plays before each take, so the Rokits are awake when it starts. This is Claude's suggestion in [moving the mics](../../03-architecture/measurement.md#moving-the-mics-p-25).

### Levels

Every stimulus plays at several levels (D-08), every one at or below the ceiling (D-22, D-24). Each level has a name, written as `level=` in the take manifest, and is worked out from keys in `rig/measured.toml`:

| Level | `level` in the take manifest | Depends on in `rig/measured.toml` | What sets it |
|---|---|---|---|
| Top | `ceiling` | `playback.ceiling_db_spl_peak` | The highest level whose takes stay under the chosen ceiling, `playback.ceiling_db_spl_peak` ([stop rule](../../rig/stop-rule.md#the-ceiling-in-compatible-units)). A take at drive level `L` is admitted only if `L + G_high + C` is at most the ceiling, with the expected range and crest of its kind of stimulus. If the level check finds limiting below the chosen ceiling, the ceiling is lowered and this level with it (D-22). |
| **Normal listening** | `listening` | `levels.listening_spl_db` | Music at William's normal listening level at `T0`, the calibrated listening level that ISO 226 weighting is applied at (P-02). It is measured at home with the calibrated UMIK-1 (Q-06) and committed as `levels.listening_spl_db` with the ceiling. It is at or below the top level. |
| Quiet | `quiet` | `playback.ceiling_db_spl_peak` and `levels.listening_spl_db` | Below the listening level by the gap between the listening level and the top level. |

- **The listening level, `listening`, from `levels.listening_spl_db`, is the normal listening level.** The ISO 226 weighting in training uses it (P-02, [error weighting](../../03-architecture/training.md#error-weighting)). The other levels let level-dependent effects show (D-08) and are not weighted at their own level.
- **Sweeps and multitones** also stay within the sustained limits, the `[sustained_limits]` table of `rig/measured.toml` or the starting values until it is committed (P-27, P-28). Their top level is the lower of what the ceiling and the sustained limits allow. The levels of a sweep or multitone are not otherwise planned yet ([stimuli](../../03-architecture/measurement.md#stimuli-d-08)).
- One calibration constant applies at fixed gain, and the relative levels of the recordings are kept (P-12, D-21).
- **Claude's proposal:** three levels, `quiet`, `listening` and `ceiling`, with `quiet` spaced as in the table. No decision sets how many levels or how far apart. Takes at the top level run with nobody in the room or with hearing protection (D-24); the agent runs them while William is out of the room (P-25).

## Days

Training data is recorded on more than one day (P-38). The day of every take is in the [take manifest](../../GLOSSARY.md#take-manifest), and a day with any `training` take is a training day ([portions](portions.md#held-out-by-day)).

- **Training days.** At least two (P-38). **Claude's proposal:** two training days to start, not adjacent, so the room temperature has a chance to differ. On each training day, the long music takes at the long music positions and the full round of every other training position, so every training position is heard on more than one day.
- **Validation.** **Claude's proposal:** validation positions are recorded on each training day, in the same sessions as the training takes. Validation then spans the same days as training and does not tell the day apart; the day check is the locked test's.
- **Locked test, same-session and different-day** (D-31). Their results are reported apart, so a difference between them can be attributed to the day. A same-session `locked_test` take is recorded in a session on a training day; a different-day one on a day with no `training` take ([portions](portions.md#held-out-by-day)). Both groups use the same excerpts, positions, levels and measures for every method, and each comparison is paired: the same excerpt, level and mic position for both methods (P-39). **Claude's proposal**, from [portions](portions.md#held-out-by-day): no `training` or `validation` take is recorded on a different-day test day.
- **What is open.** Final corrected playback exists only after every choice is frozen, so when the `locked_test` takes are recorded, and what "same-session" means for corrected playback, is not settled. The options are laid out in `05-plan/experiment-design/locked-test-schedule.md` ([#50](https://github.com/williamvsoma/speaker-correction/issues/50)), and William chooses. Until he does, this plan records the uncorrected takes at the `locked_test` positions in the stage 3 sessions only if that schedule keeps them, and plans no different-day session.
- **The repeatability floor** is measured over minutes, an hour and a day, with one mic remount (P-34, [roadmap stage 2](../roadmap.md#stage-2-rig-and-floor)). Its takes are not training data. **Claude's proposal:** they are `validation`, since the floor is used to judge differences (P-29) and the locked test may not be read for it ([portions](portions.md#opening-the-locked-test)).

## Sessions

An [agent](../../GLOSSARY.md#agent) runs every session while William stays out of the room. It tells William when the mics need moving and continues when he says so (P-25). The computer's speakers are muted (P-26), every signal passes the pre-check (P-27), and the stop rule is in force (D-29). A session lasts a couple of hours (P-14).

Each take's position, level, day, stimulus and portion are written in the take manifest when the take is planned, before it is recorded, and never changed ([portions](portions.md#assigning-a-take)). `speaker_correction.measurement.record_take` takes them as `position=`, `level=`, `day=`, `stimulus=` and `portion=`.

### Stage 2: the rig and the floor

Before any take this plan counts as data, stage 2 qualifies the rig ([roadmap](../roadmap.md#stage-2-rig-and-floor)): the full-scale estimate and the level check, which give the ceiling and the listening level; the sustained limits read off William's music (Q-24); alignment over a long recording (A-07); and the repeatability floor. Then, at `T0`, the left, right and both-together sets for the sum test (D-16). All of it is at `T0`.

### Stage 3: training sessions

**Claude's proposal** for the order of one training day, in two sessions:

1. **Session A, at the long music position.** A reference set of sweeps. The long music takes at each level, quietest first, with a sweep every ten minutes (P-10). Multitones. A reference set of sweeps again at the end, so drift over the session can be read.
2. **Session B, the round of positions.** At each position other than the long music positions in turn: the set of sweeps, then a few minutes of music at each level. `T0` is not visited again: its sweeps and music are in session A, whose reference sweeps at the start and end already read the drift. The `validation` positions are always visited. The `locked_test` positions are visited only if the [#50](https://github.com/williamvsoma/speaker-correction/issues/50) schedule keeps uncorrected `locked_test` takes ([days](#days)); until William chooses, they are left out. The held-out positions visited are spread between training positions, not all at the end, so a drift over the session does not fall on held-out positions alone. **Claude's proposal for the order:** the corners `T1` to `T8` one by one, with the held-out positions visited that day placed in turn after every second corner (after `T2`, `T4`, `T6` and `T8`). With fewer held-out positions than four, the later slots stay empty; with more (for example `O` points), a slot takes two.
3. A second long music position, if William chooses one, gets its own session A.

**Rough length, Claude's proposal:** session A about 90 minutes for 60 minutes of music at three levels, sweeps, multitones and rests between sounds that the sustained limits need. Session B visits the 8 corners and the held-out positions of that day: with about four `H` points of which half are `validation`, about 10 when only the `validation` points are visited and about 12 when the `locked_test` points are kept as well, and one more for each `O` point. Each takes about 12 minutes: 3 minutes of music per level, a minute of sweeps and a couple of minutes for the mic move. That is roughly 2 hours for 10 positions and 2½ hours for 12.

## Proposals for William

Nothing here is decided. William accepts, changes or rejects each when he agrees the experiment design ([#51](https://github.com/williamvsoma/speaker-correction/issues/51)). The choices that are his outright, not proposals, are the points and their portions and the long music positions ([#46](https://github.com/williamvsoma/speaker-correction/issues/46)), the held-out kinds of sound and tracks ([#36](https://github.com/williamvsoma/speaker-correction/issues/36)), and when the locked test is recorded ([#50](https://github.com/williamvsoma/speaker-correction/issues/50)).

- **Positions.** Points just outside the volume are named `O1`, `O2`, ... `T0` is the first long music position. The close-up woofer and port recordings are `training`, once, on the first training day.
- **Takes.** Multitones only at the long music positions. 60 minutes of music per training day at a long music position, in takes of 20 to 30 minutes. 3 minutes of music per level at every other position. One sweep per speaker choice per level in a set of sweeps.
- **Stimuli.** The sum test set repeated three times, at the listening level and the top level. About a quarter of each music take is one-channel or opposite-polarity, split evenly between left alone, right alone and opposite polarity.
- **Levels.** Three: `quiet`, `listening` and `ceiling`, with `quiet` as far below the listening level as the top level is above it.
- **Days.** Two training days to start, not adjacent, each with the long music takes and the full round of positions. Validation positions are recorded on training days. The repeatability floor's takes are `validation`.
- **Sessions.** Two sessions per training day: the long music position, then the round of positions. Reference sweeps at the start and end of session A. Session B visits the corners only, not `T0` again. Held-out positions visited between training positions, in the order above, `locked_test` ones only if the #50 schedule keeps them. Levels quietest first. The rough session lengths above.
