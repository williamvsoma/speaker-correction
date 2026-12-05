# Portions

The first part of the experiment design. It fixes, before any tuning, how recordings are divided into training, validation and the locked test, so that no later choice can leak the locked test into training or tuning (D-31). It turns [held-out data](../../03-architecture/training.md#held-out-data) into rules for each take.

Rules that a decision already settles cite it. Rules marked **Claude's proposal** are not agreed yet: William settles them when he agrees the experiment design, before any tuning. What the decisions leave open is listed under [choices for William](#choices-for-william).

Last updated 2026-12-05

## Portions

Every take is in one of three [held-out data](../../GLOSSARY.md#held-out-data) portions (D-31). The value in the right-hand column is how the portion is spelled wherever a file records it: in the [take manifest](../../GLOSSARY.md#take-manifest) (`rig/takes.toml`, [ADR 0004](../../docs/adr/0004-recordings-and-training-runs.md#decision)), in `rig/measured.toml` and in the position plan, `rig/position-plan.toml`. No other spelling is used.

| Portion | Used for | Value |
|---|---|---|
| Training | Fit the [forward model](../../GLOSSARY.md#forward-model), the linear filters and the network. | `training` |
| Validation | Choose settings, compare candidates and decide when to stop training. Includes the corrected validation takes that check the forward model (P-37). | `validation` |
| Locked test | Compare the frozen methods once, at the end (P-31, P-39). | `locked_test` |

Three checks are kept apart: position, kind of sound and day (D-31). Each has its own section below. A take can be held out on more than one count. The rule that says which portion it then lands in is under [assigning a take](#assigning-a-take).

## Held out by position

The listening volume is a cube around the upright head position (D-06). Its nine training positions are the centre and the eight corners, `T0` to `T8`. About four points between them are kept out of training, `H1` onwards (Q-04). See [positions](../../03-architecture/measurement.md#positions).

- `T0` to `T8` are training positions.
- Every `H` position belongs to exactly one held-out portion, `validation` or `locked_test`. At least one is `validation` and at least one is `locked_test`, and no position is both (D-31).
- The held-out positions and their portions are chosen before the number or placement of training points is tuned (Q-04), and before any take at them is used. They are written in `rig/position-plan.toml`.
- A point just outside the volume, if the recording plan asks for one, is held out like an `H` position: it is never training data. **Claude's proposal.**
- A small mic move gives a new position (D-31). A position that has been held out stays held out: it is never moved into training after its takes have been looked at, and a training position is never moved onto it. **Claude's proposal.**

The locked test reports positions kept out of training separately from positions inside training (D-31).

## Held out by kind of sound

Training uses varied material: music, film, speech and multitones (D-08). Some kinds of sound are kept out of training, for example speech or solo piano when training has pop and classical. If the correction holds on them, the system has learned the speakers and the room. A drop suggests it learned the music (D-31).

- A kind of sound kept out of training is in `validation` or in `locked_test`, never in both. At least one kind is `locked_test` only. **Claude's proposal**, following [#36](https://github.com/williamvsoma/speaker-correction/issues/36).
- Music of the kinds that are trained on is also divided by source track. Some tracks of each such kind are kept for `validation` and some for `locked_test`. That gives held-out music for the position check that is not a new kind of sound. **Claude's proposal.**
- Sweeps and multitones are generated, not source tracks, so the same sweep can play at every position. A sweep or multitone take is in the portion its position and day give it.
- One-channel and opposite-polarity passages (D-32) made from a source track belong with that track.

Which kinds of sound are held out, and in which portion:

| Kind of sound | Portion | Source tracks |
|---|---|---|
| Not chosen yet | | |

William fills this table ([#36](https://github.com/williamvsoma/speaker-correction/issues/36)). Until it is filled, no music take is assigned a portion and no music take is used. **Claude's proposal.**

The locked test reports kinds of sound kept out of training separately from kinds that were trained on (D-31).

## Held out by day

Training data is recorded on more than one day, so the corrector learns what holds across days and temperatures (P-38). A day on which any `training` take is recorded is a **training day**.

The locked test has two groups, and their results are reported apart so a difference between them can be attributed to the day (D-31):

| Group | What it is |
|---|---|
| Same-session | `locked_test` takes recorded in a session on a training day. |
| Different-day | `locked_test` takes recorded on a day that is not a training day. |

The different-day result reflects the goal: correction that holds across days (D-31). The same-session result is reported beside it. A temperature change shifts travel time and adds linear error in the treble for every method; a different-day test alone could hide a real neural gain, and a same-session test alone could overstate its value in use (D-31).

- The take manifest records each take's day. Whether a `locked_test` take is same-session or different-day follows from the days of the `training` takes, so it is worked out from the manifest rather than typed in by hand. **Claude's proposal.**
- No `training` or `validation` take is recorded on a different-day test day, so no choice is tuned to that day. **Claude's proposal.**
- Both groups use the same excerpts, positions, levels and measures for every method, and each comparison is paired (P-39).

Final corrected playback exists only after every choice is frozen. When the `locked_test` takes are recorded, and so what "same-session" means for corrected playback, is not settled here: [#50](https://github.com/williamvsoma/speaker-correction/issues/50) lays out the options and William chooses.

## Assigning a take

- **Every take belongs to exactly one portion.** The take manifest gives each take one of `training`, `validation` or `locked_test`. A take with no portion is used for nothing.
- **Excerpts and alternate versions of one source track stay in one portion** (D-31): every excerpt of it, every level it is played at, every remaster, live version or other mix, its one-channel and opposite-polarity passages, and every take of it at any position and on any day. A source track named in one portion is never played in a take of another.
- **A take at a held-out position is never training data** (D-31). It is `validation` or `locked_test`, as its position is.
- **The strictest count wins.** A take is `locked_test` if its position, its kind of sound, its source track or its day is reserved for the locked test. Otherwise it is `validation` if any of them is reserved for validation. Otherwise it is `training`. **Claude's proposal.**
- Because a source track stays in one portion, held-out positions play only music from their own portion: a `validation` position plays `validation` tracks and a `locked_test` position plays `locked_test` tracks. Their sweeps and multitones need no such care. **Claude's proposal.**
- Corrected takes recorded during development go by the same rules. Those that check the forward model are `validation` (P-37). Those added to refit the model are `training` (Q-11). None is `locked_test`.
- A take's portion is written in the manifest when the take is planned, before it is recorded, and never changed afterwards. A take recorded in the wrong place is marked unusable, not moved. **Claude's proposal.**

## Opening the locked test

The `locked_test` portion is opened once, after every choice is frozen (D-31). Until then no `locked_test` take is used for anything: not to fit or check the forward model, not to fit or tune a corrector, not for the repeatability floor and not for listening. Its manifest entry and checksum can be checked; its audio is not read. **Claude's proposal**, for what "locked" covers.

Before it is opened, a record of the frozen choices is committed to the repository. It holds:

- every method compared, with its fitted filters and weights named by file and hash, so the methods scored are the methods frozen;
- every setting those methods were chosen with, including the training points, filter length, effort penalty, lookahead and when training stopped;
- the stereo target and error measure every method is scored with (P-33), as fixed in [target and error measure](target.md);
- the paired test, the significance level and how independent recordings are counted (P-31, P-39);
- the `locked_test` takes from the manifest, with their checksums, positions, kinds of sound and same-session or different-day group;
- the held-out positions and kinds of sound, as chosen in this document.

What the record holds is **Claude's proposal**. That it exists and comes first is D-31: choices are frozen before any final result is looked at.

Then:

- The commit that holds the record comes before any code reads a `locked_test` take. Its date and hash show that the choices came first. **Claude's proposal.**
- The locked test is opened once. Every result it gives is reported, whatever it shows: by position, by kind of sound, and by same-session and different-day (D-31).
- If a fault is found after opening, the first result is still reported. Any rerun is reported beside it and labelled as made after opening. **Claude's proposal.**

## Choices for William

What the decisions leave open. Nothing here is chosen yet.

- **Which held-out positions are validation and which locked test.** About four points between the training points, each `validation` or `locked_test`, with at least one of each (D-31, Q-04). Also whether any point just outside the volume is used. William chooses them in [#46](https://github.com/williamvsoma/speaker-correction/issues/46) and writes them in `rig/position-plan.toml`.
- **Which kinds of sound are held out, and in which portion.** For example speech or solo piano (D-31). Which source tracks of the trained kinds are kept for validation and for the locked test. William chooses them in [#36](https://github.com/williamvsoma/speaker-correction/issues/36) and fills the table under [held out by kind of sound](#held-out-by-kind-of-sound).
- **When the locked test is recorded,** and what "same-session" means for corrected playback ([#50](https://github.com/williamvsoma/speaker-correction/issues/50)).
- **Claude's proposals in this document,** each marked above. William accepts, changes or rejects them when he agrees the experiment design ([#51](https://github.com/williamvsoma/speaker-correction/issues/51)):
  - points just outside the volume are held out, and a held-out position stays held out;
  - each held-out kind of sound is in one held-out portion, with at least one kind `locked_test` only, trained kinds also keep some tracks back, and no music take is used until the table is filled;
  - the same-session or different-day group is worked out from the manifest, and no `training` or `validation` take is recorded on a different-day test day;
  - the strictest count wins, and held-out positions play only music from their own portion;
  - a take's portion is fixed when it is planned;
  - what "locked" keeps the portion out of, what the record of frozen choices holds, that it is committed first, and how a fault found after opening is reported.
