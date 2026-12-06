# rig/

What the rig at home gives the code: the numbers measured there, the plans and forms for the sittings, and the record of every take. A rig issue ends by committing what it measured to [`measured.toml`](measured.toml), and code reads each number from there by its key ([ADR 0003](../docs/adr/0003-who-does-what.md#decision)). The [key table](#keys-in-measuredtoml) below gives each key's name and unit. Code reads the names, so the table is the contract: a key is renamed, or its unit changed, only here and in the code that reads it, in the same commit.

## Files

| File | What it is for |
|---|---|
| [`measured.toml`](measured.toml) | The numbers measured on the rig, one key each, committed by the issue that measures it and never guessed ahead of it. Code reads a key with `speaker_correction.rig.read_measured`, naming it with dots (`listening_volume.cube_size_m`). A key that is not there yet is a `MissingMeasurement` error. Its comments say what later stages add and what the code does until then. |
| `position-plan.toml` | William's held-out mic positions and the training positions that get long music takes ([#46](https://github.com/williamvsoma/speaker-correction/issues/46)): `long_music_takes` and a `[held_out.<id>]` table per point, with `x_m`, `y_m`, `z_m` and `portion` in the [position convention](#position-convention). `uv run mic-positions` reads it ([#39](https://github.com/williamvsoma/speaker-correction/issues/39)). Not written yet. |
| `at-home-checks.md` | The form William fills in during the stage 0 sittings: one section per sitting, for the notes that are not numbers (settings seen, which computer, how the mics fit), naming the keys each sitting commits ([#38](https://github.com/williamvsoma/speaker-correction/issues/38)). Not written yet. |
| `remote-control-trial.md` | What William sets up, and the prompt he pastes into a session on the MacBook, to check that a question alerts his phone, his reply reaches the session and the computer stays awake for as long as a collection session (Q-23, [#41](https://github.com/williamvsoma/speaker-correction/issues/41)). Not written yet. |
| [`umik-1/`](umik-1/) | The UMIK-1's calibration files from miniDSP, under miniDSP's file names: `<serial>.txt` for 0° and `<serial>_90deg.txt` for 90°. The mic stands upright, so its takes use the 90° file `calibration.umik_file` names (P-16). |
| [`takes.toml`](takes.toml) | The [take manifest](../GLOSSARY.md#take-manifest): every take's ID, FLAC path in `~/data/speaker-correction/`, checksum, position, level, day, stimulus and portion ([ADR 0004](../docs/adr/0004-recordings-and-training-runs.md)). |
| [`sync-takes.sh`](sync-takes.sh) | Copies `~/data/speaker-correction/` between the MacBook and the desktop with `rsync` over SSH, either way. It deletes nothing and leaves `takes.toml` to Git. |
| [`stop-rule.md`](stop-rule.md) | The stop rule's level measures, window, expected ranges, reaction time and trials (D-29, P-35). Pending until William approves it. |
| [`stop-rule-evidence.py`](stop-rule-evidence.py) | Prints the generated evidence `stop-rule.md` cites. |

## Keys in measured.toml

The keys the stage 0 sittings commit. Each is committed by the sitting named, and only by it; until then code that needs it stops with `MissingMeasurement`. Later issues add their own keys to this table.

| Key | Unit | Meaning | How it is measured | Committed by |
|---|---|---|---|---|
| `listening_volume.cube_size_m` | metres | Edge length of the cube around the centre point within which the training and held-out positions lie (D-25, Q-04). The training corners are half of it from the centre on each axis. | Confirmed by William: the agreed starting 0.30 m unless the room forces less. It is the initial size, and is updated, with the positions, if validation later selects another volume. | Speaker and geometry sitting, [#45](https://github.com/williamvsoma/speaker-correction/issues/45) |
| `listening_volume.centre_height_m` | metres | Height of the centre point above the floor: the middle of the head, seated upright. | Seated upright in the chair, ear height measured from the floor with a tape measure. | Speaker and geometry sitting, [#45](https://github.com/williamvsoma/speaker-correction/issues/45) |
| `geometry.left_speaker_to_centre_m` | metres | Distance from the front of the left tweeter to the centre point. With the right one and the cube it sets the cross-feed upper limit (D-25) and the check of A-12. | Tape measure, front of the tweeter to the centre point. | Speaker and geometry sitting, [#45](https://github.com/williamvsoma/speaker-correction/issues/45) |
| `geometry.right_speaker_to_centre_m` | metres | The same for the right tweeter. | As above. | Speaker and geometry sitting, [#45](https://github.com/williamvsoma/speaker-correction/issues/45) |
| `geometry.speaker_to_speaker_m` | metres | Distance between the fronts of the two tweeters. Equal to both distances above when the speakers and seat form the equilateral triangle A-12 assumes. | Tape measure, front of one tweeter to the front of the other. | Speaker and geometry sitting, [#45](https://github.com/williamvsoma/speaker-correction/issues/45) |
| `positions.<id>.x_m` | metres | A mic position's offset from the centre point towards the right speaker's side (negative: towards the left). | Printed by `uv run mic-positions` from the cube; where a mark ended up more than about 2 cm from the printed place, its real offset measured from the centre's floor mark. | Marking sitting, [#47](https://github.com/williamvsoma/speaker-correction/issues/47) |
| `positions.<id>.y_m` | metres | Its offset forward, towards the speakers (negative: back). | As above. | Marking sitting, [#47](https://github.com/williamvsoma/speaker-correction/issues/47) |
| `positions.<id>.z_m` | metres | Its offset up (negative: down). | As above, as the height of the mark on the stand. | Marking sitting, [#47](https://github.com/williamvsoma/speaker-correction/issues/47) |
| `positions.<id>.portion` | none: `"training"`, `"validation"` or `"locked_test"` | The [held-out data](../GLOSSARY.md#held-out-data) portion the position's takes belong to (D-31). | Not measured: `T0` to `T8` are `training`; each held-out point's portion is the one `position-plan.toml` gives it. | Marking sitting, [#47](https://github.com/williamvsoma/speaker-correction/issues/47) |
| `mics.condenser_below_umik_tip_m` | metres | How far below the UMIK-1's tip the condenser sits on the shared stand (20 to 30 cm). | Tape measure on the stand, once both mics are mounted and fit at every marked point. | Marking sitting, [#47](https://github.com/williamvsoma/speaker-correction/issues/47) |
| `mics.condenser_behind_umik_tip_m` | metres | How far behind the UMIK-1's tip, away from the speakers, the condenser sits. | As above. | Marking sitting, [#47](https://github.com/williamvsoma/speaker-correction/issues/47) |
| `calibration.umik_serial` | none (string) | The UMIK-1's serial number. Checked against the calibration file's name and header and each take's mic. | Read off the mic itself. | Computer sitting, [#42](https://github.com/williamvsoma/speaker-correction/issues/42) |
| `calibration.umik_angle_deg` | degrees | The angle of the calibration file in use: `90`, as the mic stands upright with the sound arriving from the side (P-16). | Read from the calibration file's header and name. | Computer sitting, [#42](https://github.com/williamvsoma/speaker-correction/issues/42) |
| `calibration.umik_file` | repository path | The 90° calibration file for that serial, in [`umik-1/`](umik-1/), relative to the repository root. | The file downloaded from miniDSP for the serial, kept under miniDSP's name. Committed ahead of the sitting by [#447](https://github.com/williamvsoma/speaker-correction/pull/447); the sitting confirms it or replaces it. | Computer sitting, [#42](https://github.com/williamvsoma/speaker-correction/issues/42) |
| `sustained_limits.woofer_fast_dbfs` | RMS dBFS | The woofer band's limit on its fast running average for every signal the pre-check passes (P-27, P-28, Q-24). | `uv run measure-music-limits` on William's loudest and brightest music, each excerpt scaled to peak at full scale; the printed table copied in. | Music-limits sitting, [#44](https://github.com/williamvsoma/speaker-correction/issues/44) |
| `sustained_limits.woofer_slow_dbfs` | RMS dBFS | The woofer band's limit on its slow running average. | As above. | Music-limits sitting, [#44](https://github.com/williamvsoma/speaker-correction/issues/44) |
| `sustained_limits.tweeter_fast_dbfs` | RMS dBFS | The tweeter band's limit on its fast running average. | As above. | Music-limits sitting, [#44](https://github.com/williamvsoma/speaker-correction/issues/44) |
| `sustained_limits.tweeter_slow_dbfs` | RMS dBFS | The tweeter band's limit on its slow running average. | As above. | Music-limits sitting, [#44](https://github.com/williamvsoma/speaker-correction/issues/44) |
| `sustained_limits.form` (optional) | none: `"two_number"` | Present only if William adopts the two-number version of P-28: each band's slow limit then also applies to its fast average, and the fast limits are not used ([#48](https://github.com/williamvsoma/speaker-correction/issues/48)). Absent, the four limits apply as above. | Not measured: William's decision, taken when a band's fast and slow limits are within about 3 dB, and recorded as a change to P-28. | Music-limits sitting, [#44](https://github.com/williamvsoma/speaker-correction/issues/44) |

The four `sustained_limits` keys are one table, committed together. A table missing one of them is an error; the pre-check uses the starting values (P-28) only while the whole table is absent ([level limits](../03-architecture/level-limits.md#how-the-values-are-finalised)).

### Position convention

- Each position is an offset in metres from the centre point: `x` towards the right speaker's side, `y` forward towards the speakers, `z` up. Seen from the seat, a negative `x` is to the left, a negative `y` behind the centre and a negative `z` below it.
- IDs: `T0` is the centre; `T1` to `T8` are the eight corners of the cube, half `listening_volume.cube_size_m` from the centre on each axis; `H1`, `H2`, ... are the held-out points `position-plan.toml` names.
- `portion` is one of `training`, `validation` or `locked_test`, spelled as everywhere else a file records it ([portions](../05-plan/experiment-design/portions.md#portions)).

### When to measure again

The geometry and position keys (`listening_volume.*`, `geometry.*`, `positions.*`) describe the room as it stood when they were measured. Whenever the speakers, the chair or the marks move, they are measured again and committed again before the next take, and the cross-feed upper limit is recomputed from them (D-25). The same holds for the `mics.*` offsets when the mics are remounted differently on the stand.
