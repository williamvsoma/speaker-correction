# Issue plan

Status: for William's approval. Nothing has been created on GitHub. This file is deleted once the issues exist, since the tracker then holds the plan ([ticket-breakdown-prompt.md](ticket-breakdown-prompt.md), step 3).

The plan cuts the specification into 385 issues under eight trackers. Each issue is drafted in full, one file per issue, in `.issue-drafts/` at the root of the worktree `spec-to-github-issues-0d46fc` (untracked: scratch until the issues are created). An issue has a draft ID, `S<stage>-<nn>`, which becomes its GitHub number at creation. Trackers are `T0` to `T7`.

| Stage | Agent | Mac agent | William | Total |
|---|---|---|---|---|
| Stage 0: settle the plan | 33 | 0 | 8 | 41 |
| Stage 1: simulation | 60 | 0 | 2 | 62 |
| Stage 2: rig and floor | 82 | 3 | 12 | 97 |
| Stage 3: linear baseline on the real system | 36 | 0 | 10 | 46 |
| Stage 4: distortion audit | 13 | 0 | 3 | 16 |
| Stage 5: neural parts | 45 | 0 | 6 | 51 |
| Stage 6: real-time runtime | 35 | 4 | 7 | 46 |
| Stage 7: evaluation | 17 | 0 | 9 | 26 |
| **All stages** | **321** | **7** | **57** | **385** |

Issues with no blockers that Sandcastle can start on its first cycle (`ready-for-agent`), 12 in all:

- S0-01: The Python package, tests and linter run in the local and pull request check
- S0-31: The experiment design fixes the training, validation and locked test portions
- S0-33: The experiment design gives every method one stereo target and error measure
- S0-48: Sandcastle's planner sees every open ready-for-agent issue
- S0-49: Sandcastle leaves an issue alone until rig/measured.toml holds the key it reads
- S2-16: The measurement stop rule has a proposed policy and timing budget awaiting William's approval
- S2-25: One command syncs the recording folder over SSH
- S2-27: Sandcastle can confirm that it is paused and resume from that state
- S2-62: An interface flatness tolerance is proposed for William's approval
- S6-01: The Rust workspace builds, tests and lints in the local and pull request check
- S6-29: The routing plan specifies how only the corrector reaches the AudioBox
- S7-01: William has the evidence to choose an existing linear room-correction tool


## Decide before approving

These are the points where the specification was silent or two rules pulled apart. Each has a default in the drafts; say which you want changed.

1. **When the locked test is recorded.** D-31 asks for same-session and different-day results and P-39 for paired comparisons. Recorded error for a corrected version needs corrected playback, which exists only after every choice is frozen, so a corrected take cannot share a session with training takes or with uncorrected takes recorded in stage 3. The specification does not say what "same-session" means for takes recorded after the freeze. Default: a design note (S0-50) lays out the options, you settle it when you agree the experiment design (S0-35), and the stage 3 capture of `locked_test` takes (S3-10, part of S3-08) is conditional on that answer. An answer now would remove that conditional branch.
2. **Whether the real-time corrector applies the level-limits pre-check to live music.** The specification asks the listening-time corrector only for the output check against invalid numbers and runaway output (P-22). The coding standard says code that produces a signal for playback checks it against `03-architecture/level-limits.md` first. Default: three issues (S6-19 to S6-21) build the check into the Rust corrector. What it does when live music fails a sustained limit is not specified anywhere.
3. **Thresholds the specification leaves open.** The stop rule's level measure and ranges, the timing tolerance per band, interface flatness, what counts as the first sign of limiting, the peak-growth margin, the drift allowance, the sum test's reproducibility rule, the runaway-output ratio and duration. Default: an agent proposes each with its evidence and marks it pending; you approve it as the first step of the sitting that first uses it. No agent issue makes such a value binding.
4. **The significance test.** P-31 and P-39 name no test and no level. Default: an agent proposes them in the experiment design (S0-32) and you agree them as new decision IDs (S0-35) before any tuning.
5. **Conditional work.** Work needed only if an earlier result goes one way (the XLR fallback, five-minute sweeps, the joint module, separate woofer and tweeter paths, the forward-model refit and Route B, the short listening test, the weighting and masking listening comparisons, the two-number limits, a refit for the real-time lookahead limit) is drafted now. Each conditional agent issue names a trigger file that the settling issue commits only when the condition holds; Sandcastle leaves an issue alone while a file it names is missing. A conditional issue never blocks an unconditional one. Each stage's exit note lists the conditional issues that were not triggered, for you to close as not planned.
6. **Sandcastle's planner must see every issue, before the issues are created.** `.sandcastle/plan-prompt.md` lists open `ready-for-agent` issues with `--limit 100`, newest first. This plan creates about 321 of them, so the planner would see only late-stage issues, all blocked, and never the foundation. S0-48 fixes it, but S0-48 would itself be one of the oldest issues and so invisible. Default: I make that change on this branch before creating anything, and S0-48 is dropped. S0-48 as drafted raises the limit to 1,000. Whether the planner's context holds about 250 issue bodies each cycle is untested; if it does not, the listing can leave out issues that have an open native blocker.
7. **The ADRs are not on `main`.** ADRs 0001 to 0004 and the amended roadmap are in one unpushed commit, `e18b501`, on the local branch `williamsoma/docs-breakdown-tickets-916110`. Every issue links to files on `main`. This branch is fast-forwarded to that commit, so merging this branch brings them. They must be on `main` before the issues are created.
8. **Placement of two items the roadmap gives no stage.** Q-07 (sizing a later physical box) is a compute note under stage 6 (S6-39). A-11 (response shape at different knob settings) applies only if variable gain returns (R-22), so it has no issue; S2-59 covers the fixed-gain half.
9. **The pre-check on day one.** The prompt says the playback pre-check "needs no hardware and nothing else". Its first slice (S0-03) is blocked by the package issue (S0-01) alone, because two issues cannot both create the package.
10. **A quiet reservation never expires.** The pause that keeps both machines from training during a take (S1-35, S1-36, S1-38) is held until the collection session releases it, including after a crash. A crashed session leaves training paused until someone releases it. The alternative is a timeout.

Smaller points raised by the drafters, each already handled as stated:

- A music excerpt scaled to peak at full scale can still fail the true-peak check (P-35), although `level-limits.md` says it passes by construction. The limit measurement (S0-13) and the pre-check (S0-07) each follow their own rule as written.
- Fitted models and filters are committed under `results/` (`results/real-forward-model/model.pt`, `results/stage-3/linear-baseline.npz`, `results/stage-5/frozen/`), so a later issue can name the file it waits for. Recordings stay outside the repository.
- If you raise the analog gain when settling Q-06 (S2-74), the same sitting repeats the SPL, stop-range and level-check steps before it closes.
- The UMIK-1-only timing trial (P-11) is a fixed step of the long alignment sitting (S2-79), not optional.
- If the purely linear control (P-37) misses its no-gain tolerance twice, stage 1 is held and the agent asks you how to proceed (S1-62).
- Under Route B there is no same-model linear fit, so you choose the stage 7 linear comparator at the freeze (S5-45).
- If separate driver paths are chosen (Q-27) and no committed take separates them, a near-field capture at woofer, tweeter and port is the conditional sitting (S4-14 to S4-16).
- New `rig/measured.toml` keys beyond those ADR 0003 lists are named in each sitting's draft (for example `wake.awake_threshold_db_spl`, `levels.listening_spl_db`).
- The first supervised session on the rig (S2-69) is the largest sitting: ten steps, from approving the stop-rule and wake policies to the first sound, the SPL estimate and proving the sync. Say if you want it cut into two visits.
- The evidence file for the cross-feed cap choice (S3-30) is written by S3-26, or by S3-29 when the short listening test ran: two producers, one of which applies.

## Conventions in the drafts

- **Paths.** `rig/measured.toml` holds numbers from the rig; `rig/takes.toml` is the take manifest; `experiments/<name>/` holds an experiment's script and configuration; the job runner commits `results/<name>/result.json`; the read-the-result issue writes `results/<name>/note.md`. The experiment design is four documents in `05-plan/experiment-design/`.
- **An experiment on generated data** is two issues: the script proved on a tiny CPU run and queued, and the note that reads the result file. No issue waits on a run.
- **A quick analysis of real takes** is run by the Mac agent session at the end of the sitting, which commits the result file beside the takes and keys. A following agent issue reads it.
- **A fit or training run on real takes** is queued by its script issue naming the takes it needs; the job runner holds it until they are in the data folder (S1-37).
- **Code provable on generated signals never waits for the rig.** It takes the measured value as an input and is tested on a fixture. The issue that first runs it on real takes is the one blocked by the issue that commits the number, and it names the key.
- **Held pull requests.** A sitting that first tries code whose pull request is held names those issues, starts from the built pull requests and ends by releasing those that pass. GitHub shows such a sitting as blocked by them until then.
- **Portions** are spelled `training`, `validation` and `locked_test`. Mic positions are `T0` to `T8` and `H1` onwards in `rig/measured.toml` (these position names are not the tracker IDs).

## How the issues were made and checked

Twelve drafting jobs, one or more per stage, each read its stage's documents and wrote the drafts. A mechanical check (`.issue-drafts/_tools/check.py`) confirms the format, that every blocker exists, that front matter and "Blocked by" agree, and that there are no cycles. Three independent audits then read every draft against the specification: one for coverage (301 items: 269 covered, 31 partly, 1 missing at first pass) and two for the graph, labels and rules (84 must-fix findings). Five fixers applied the findings, a reconciler merged what two fixers had built twice and checked that every file one issue waits for is produced under the same name by another, and the coverage gaps were verified again. The mapping below is the result.

## The issues, by stage

Who: `agent` is `ready-for-agent` (Sandcastle), `mac agent` is `ready-for-mac-agent`, `William` is `ready-for-human`. "Blocked by" lists direct blockers only. Every issue is a sub-issue of its stage's tracker.

### Stage 0: settle the plan

Tracker `T0`. Exit test: The first issues cover the experiment design and the checks on what the rig can resolve.

| ID | Who | Title | Blocked by |
|---|---|---|---|
| S0-01 | agent | The Python package, tests and linter run in the local and pull request check | none |
| S0-02 | agent | Rig measurements have a TOML file and a reader that names missing keys | S0-01 |
| S0-03 | agent | The pre-check refuses a file above full scale | S0-01 |
| S0-04 | agent | The pre-check catches a woofer signal above the fast sustained limit | S0-03 |
| S0-05 | agent | The pre-check catches a tweeter signal above the fast sustained limit | S0-04 |
| S0-06 | agent | The pre-check enforces both slow sustained limits | S0-05 |
| S0-07 | agent | The pre-check refuses an intersample peak above full scale | S0-03 |
| S0-08 | agent | A violation on either speaker's channel fails the pre-check | S0-06, S0-07 |
| S0-09 | agent | Sustained averages carry over between successive sounds | S0-08 |
| S0-10 | agent | Silence between sounds cools both running averages | S0-09 |
| S0-11 | agent | The pre-check reports which limit failed and its excess in decibels | S0-08 |
| S0-12 | agent | The pre-check can use the measured sustained limits in place of the starting limits | S0-02, S0-06 |
| S0-13 | agent | An offline command measures four sustained limits from local music files | S0-06 |
| S0-14 | agent | A processed version that fails the playback pre-check is invalid | S0-11 |
| S0-15 | agent | Generated test signals are checked at their requested fixed level | S0-09, S0-11 |
| S0-16 | agent | Held test tones follow the 45 Hz floor | S0-15 |
| S0-17 | agent | The level check can request checked short tone bursts | S0-15 |
| S0-18 | agent | The level check can request checked music-shaped noise | S0-15 |
| S0-19 | agent | The full-scale estimate can use checked pink noise | S0-15 |
| S0-20 | agent | A fixed-level logarithmic sweep is checked before playback | S0-15 |
| S0-21 | agent | A fixed-level multitone is checked as the combined waveform | S0-15 |
| S0-31 | agent | The experiment design fixes the training, validation and locked test portions | none |
| S0-32 | agent | The experiment design says how the neural gain is judged | S0-31 |
| S0-33 | agent | The experiment design gives every method one stereo target and error measure | none |
| S0-34 | agent | The experiment design plans the mic positions and takes | S0-31 |
| S0-35 | William | William has agreed the experiment design before any tuning | S0-32, S0-33, S0-34, S0-50 |
| S0-36 | William | William has chosen which kinds of sound are kept out of training | S0-31 |
| S0-37 | agent | A note in rig/ describes every key the stage 0 sittings commit | S0-02 |
| S0-38 | agent | A form in rig/ holds what William notes at each stage 0 sitting | S0-37 |
| S0-39 | agent | A command prints the mic positions to mark from the measured cube | S0-02, S0-37 |
| S0-40 | agent | A written trial lets William check Remote Control alerts, replies and wakefulness | S0-38 |
| S0-41 | William | The collection MacBook keeps other sounds off the monitors and the UMIK-1 file is checked | S0-37, S0-38 |
| S0-42 | William | Remote Control alerts William's phone and carries his reply over a session's length | S0-38, S0-40 |
| S0-43 | William | The sustained limits measured on William's music are in rig/measured.toml | S0-02, S0-13, S0-38 |
| S0-44 | William | The speakers are placed and the listening geometry is in rig/measured.toml | S0-37, S0-38 |
| S0-45 | William | William has chosen the held-out mic positions and where the long music takes go | S0-31, S0-34, S0-39, S0-44 |
| S0-46 | William | The mic positions are marked, both mics fit the stand and the room is ready | S0-38, S0-39, S0-44, S0-45 |
| S0-47 | agent | The pre-check applies the two-number sustained limits when William has adopted them | S0-43, S0-12 |
| S0-48 | agent | Sandcastle's planner sees every open ready-for-agent issue | none |
| S0-49 | agent | Sandcastle leaves an issue alone until rig/measured.toml holds the key it reads | none |
| S0-50 | agent | The experiment design lays out when the locked test can be recorded | S0-31 |

### Stage 1: simulation

Tracker `T1`. Exit test: In simulation, the linear baseline reduces held-out error, the effort penalty is checked against the boost cap `λ` predicts, and there is a measured answer to whether the neural parts reduce the simulated distortion without raising the total error.

| ID | Who | Title | Blocked by |
|---|---|---|---|
| S1-01 | agent | One command fits a simulated room and reports held-out error | S0-01 |
| S1-02 | agent | The simulated speaker adds distortion with known parameters | S1-01 |
| S1-03 | agent | The stereo linear corrector fits four signal paths | S1-02 |
| S1-04 | agent | The simulated speakers are time-aligned before fitting | S1-03 |
| S1-05 | agent | The fit uses a weighted time-domain error | S1-01 |
| S1-06 | agent | An ISO 226 contour supplies a fixed error filter | S1-05 |
| S1-07 | agent | The auditory-band objective counts relative error per ERB band | S1-05 |
| S1-08 | agent | One fit scores several simulated mic positions | S1-03, S1-05 |
| S1-09 | agent | Training, validation and locked test data stay separate | S0-01 |
| S1-10 | agent | Generated takes exercise the agreed recording split | S1-09, S1-08 |
| S1-11 | agent | The linear fit takes a configurable lookback and smoothing | S1-03 |
| S1-12 | agent | The offline fit takes an independent lookahead | S1-11 |
| S1-13 | agent | Every simulated method uses the same stereo target | S1-04, S1-08, S1-12 |
| S1-14 | agent | The effort penalty limits boost in the simulated fit | S1-05 |
| S1-15 | agent | A simulated fit reports boost by frequency | S1-11, S1-14, S1-08 |
| S1-16 | agent | Synthetic geometry supplies cross-feed cap presets | S0-01 |
| S1-17 | agent | The linear filters stay within the cross-feed cap during training | S1-12, S1-14, S1-16 |
| S1-18 | agent | Solo inputs report cross-feed at both digital outputs | S1-17 |
| S1-19 | agent | A fitted forward model predicts simulated mic signals | S1-10 |
| S1-20 | agent | Joint training starts at the linear fit with zero neural correction | S1-19, S1-17 |
| S1-21 | agent | The shared network learns one drive gain per speaker | S1-20 |
| S1-22 | agent | A TCN candidate trains and reports its context and compute | S1-21 |
| S1-23 | agent | A recurrent candidate trains with separate state for each speaker | S1-21 |
| S1-24 | agent | A transformer candidate trains over a window of past samples | S1-21 |
| S1-25 | agent | A physical driver candidate trains learned curves in driver equations | S1-21 |
| S1-26 | agent | A polynomial stage trains as a baseline control | S1-21 |
| S1-27 | agent | The frozen-filter control updates only the residual stage | S1-20 |
| S1-28 | agent | The split and unsplit controls start from the same trained weights | S1-21, S1-09 |
| S1-29 | agent | The full training path can run on a purely linear simulated system | S1-22, S1-13, S1-02, S1-40 |
| S1-30 | agent | The desktop runner runs one queued experiment and commits its result | S0-01 |
| S1-31 | agent | Queued experiments are declared under experiments/ | S1-30 |
| S1-32 | agent | The desktop runner serves the queue one job at a time | S1-31 |
| S1-33 | agent | Each GPU run reports its peak GPU memory | S1-32 |
| S1-34 | agent | The host job limit can be raised from measured GPU use | S1-33 |
| S1-35 | agent | The host job runner confirms a quiet pause and resumes its queue | S1-32 |
| S1-36 | agent | One SSH command pauses and resumes both desktop workers | S1-35, S2-27 |
| S1-37 | agent | A queued job waits for the takes it names | S1-32, S2-02 |
| S1-38 | agent | William can run the same experiment by hand on the MacBook | S1-30 |
| S1-39 | William | The job runner is installed on the desktop and runs a generated job | S1-30, S1-31, S1-32, S1-33, S1-35 |
| S1-40 | agent | An independent linear-only baseline is fitted through the forward model and tuned on validation | S1-19, S1-13, S1-17 |
| S1-41 | agent | The simulated linear baseline reports held-out error and checks the predicted boost | S1-10, S1-13, S1-15, S1-40, S1-29, S1-31 |
| S1-42 | agent | The linear exit note records the held-out gain and the null check | S1-41 |
| S1-43 | agent | The known-distortion run checks Route A on held-out generated takes | S1-04, S1-10, S1-13, S1-20, S1-22, S1-29, S1-31, S1-40 |
| S1-44 | agent | The known-distortion note records what Route A corrects in simulation | S1-43 |
| S1-45 | agent | The neural candidate comparison records validation error, context and compute | S1-13, S1-21, S1-22, S1-23, S1-24, S1-25, S1-26, S1-27, S1-29, S1-31, S1-40 |
| S1-46 | agent | The candidate note names the architectures Stage 5 carries forward | S1-45 |
| S1-47 | agent | The purely linear run reports any apparent neural gain | S1-43, S1-29, S1-31, S1-40 |
| S1-48 | agent | The purely linear note records whether the network shows no gain | S1-47 |
| S1-49 | agent | The weighting run compares three objectives on the same validation data | S1-06, S1-07, S1-10, S1-13, S1-20, S1-22, S1-31 |
| S1-50 | agent | The weighting note records whether Stage 7 needs a listening comparison | S1-49 |
| S1-51 | agent | The lookahead sweep plots validation error from the 250 ms starting point | S1-10, S1-13, S1-40, S1-31 |
| S1-52 | agent | The lookahead note records what extra offline lookahead buys | S1-51 |
| S1-53 | agent | The large-boost run shows where the simulated fit spends boost | S1-10, S1-13, S1-15, S1-40, S1-31 |
| S1-54 | agent | The large-boost note gives the rig stages a frequency and peak-growth diagnostic | S1-53 |
| S1-55 | agent | The cross-feed run compares strict, loose and uncapped fits by frequency | S1-10, S1-13, S1-18, S1-40, S1-31 |
| S1-56 | agent | The cross-feed note records the strict-cap rule and what the rig must check | S1-55 |
| S1-57 | agent | The spatial validation run tests the recording split, volume and position count | S1-10, S1-13, S1-20, S1-29, S1-31 |
| S1-58 | agent | The spatial validation note records where the generated recording split holds up | S1-57 |
| S1-59 | agent | The Stage 1 exit note records the simulated pipeline's measured outcomes | S1-42, S1-44, S1-46, S1-48, S1-50, S1-52, S1-54, S1-56, S1-58 |
| S1-60 | William | The desktop job limit is set from observed GPU memory | S1-34, S1-39, S1-43 |
| S1-61 | agent | The fault behind a failed purely linear control is fixed and the control is queued again | S1-48 |
| S1-62 | agent | The rerun note records whether the purely linear control now shows no gain | S1-61 |

### Stage 2: rig and floor

Tracker `T2`. Exit test: Sample alignment holds throughout a long recording (A-07), the floor is known and the sum test result is recorded.

| ID | Who | Title | Blocked by |
|---|---|---|---|
| S2-01 | agent | The measurement program uses an audio device interface and a fake | S0-01 |
| S2-02 | agent | A take can be saved as FLAC and loaded through its manifest | S0-01 |
| S2-03 | agent | The playback function sends only signals that pass the pre-check | S2-01, S0-03, S0-10, S0-11, S0-12 |
| S2-04 | mac agent | The macOS measurement adapter takes exclusive access to the AudioBox | S2-01, S2-03 |
| S2-05 | agent | The measurement program captures both mics at 48 kHz | S2-01 |
| S2-06 | mac agent | Core Audio captures the UMIK-1 and AudioBox without drift correction | S2-04, S2-05 |
| S2-07 | agent | A single checked take captures and saves the two mic inputs | S2-02, S2-03, S2-05 |
| S2-08 | agent | Measurement sweeps use the requested fixed level | S2-03, S0-20 |
| S2-09 | agent | A pink-noise take uses a fixed level for the SPL estimate | S2-03, S0-19 |
| S2-10 | agent | Measurement multitones use a fixed level | S2-03, S0-21 |
| S2-11 | agent | The level check can request short fixed-level bursts below the crossover | S2-03, S0-17 |
| S2-12 | agent | The level check can request fixed-level music-shaped noise | S2-03, S0-18 |
| S2-13 | agent | Long takes include fixed sweep markers with recorded offsets | S2-02, S2-08 |
| S2-14 | agent | Solo and both-speaker takes use matched speaker signals | S2-02, S2-03 |
| S2-15 | agent | The measurement program plays checked files and stereo training passages | S2-03 |
| S2-16 | agent | The measurement stop rule has a proposed policy and timing budget awaiting William's approval | none |
| S2-17 | agent | An unexpected mic level stops playback and reports the cause | S2-16, S2-05, S0-02, S2-38 |
| S2-18 | agent | Missing or clipped capture stops the active take | S2-16, S2-07 |
| S2-19 | agent | A stopped measurement stays stopped until explicitly cleared | S2-17, S2-18 |
| S2-20 | agent | The collection program runs planned takes in sequence | S2-07, S2-19 |
| S2-21 | agent | Both speakers receive a checked wake signal before each take | S2-20, S0-02 |
| S2-22 | agent | The collection program stops for a mic move until William says to continue | S2-20 |
| S2-23 | mac agent | Collection checks the MacBook’s built-in speaker mute before each take | S2-04, S2-21 |
| S2-24 | agent | The collection agent has instructions for every handoff and stop | S2-16, S2-22, S2-23, S2-25, S2-29 |
| S2-25 | agent | One command syncs the recording folder over SSH | none |
| S2-26 | agent | Sandcastle can read the desktop’s recordings through a read-only mount | S2-02 |
| S2-27 | agent | Sandcastle can confirm that it is paused and resume from that state | none |
| S2-28 | agent | The first take waits for a confirmed desktop pause and a reserved quiet MacBook | S2-20, S2-27, S1-36, S1-38 |
| S2-29 | agent | Collection resumes desktop services after the session ends | S2-28, S2-22 |
| S2-31 | agent | Fixed sweep markers are located to a fraction of a sample | S0-01, S2-02, S2-13 |
| S2-32 | agent | Sweep markers define a map from the UMIK-1 clock to the playback clock | S2-31 |
| S2-33 | agent | Mic takes expose samples on the playback grid | S2-32 |
| S2-34 | agent | A phase allowance becomes a timing tolerance for each band | S0-01 |
| S2-35 | agent | Independent sweeps report alignment error by band throughout a take | S2-33, S2-34 |
| S2-36 | agent | The long alignment test tells William when to use the XLR mic | S2-35 |
| S2-37 | agent | The UMIK-1 alone can be scored against the same timing tolerance | S2-31, S2-34 |
| S2-38 | agent | The upright UMIK-1 uses its own 90° level calibration curve | S0-01, S2-02, S0-02 |
| S2-39 | agent | The UMIK-1 calibration curve supplies a minimum-phase estimate | S2-38 |
| S2-40 | agent | Calibrated UMIK-1 samples preserve the relative levels of the takes | S2-39 |
| S2-41 | agent | One fixed calibration constant links digital level to pressure at the reference point | S2-40, S2-09 |
| S2-42 | agent | A known sweep yields a playback-referenced impulse response | S0-01, S2-02, S2-08 |
| S2-43 | agent | The loopback sweep reports interface flatness by band | S2-42 |
| S2-44 | agent | Quiet pink noise estimates the sound level at digital full scale | S2-40, S2-09 |
| S2-45 | agent | Stepped bursts and music-shaped noise report input and output changes | S2-40, S2-11, S2-12 |
| S2-46 | agent | The level check identifies the first sign of limiting and the last clean peak | S2-45 |
| S2-47 | agent | The measured clean peak gives the available boost and required input headroom | S2-46 |
| S2-48 | agent | Sweep responses measure how much the room response stretches | S2-42 |
| S2-49 | agent | Each interior sweep is predicted from its two neighbours | S2-48, S2-13 |
| S2-50 | agent | The neighbour check reports whether a five-minute sweep take is needed | S2-49 |
| S2-51 | agent | Matched repeats yield a pressure difference by frequency band and drive level | S2-33, S2-40 |
| S2-52 | agent | The repeatability floor is reported over minutes, an hour, a day, and a mic remount | S2-51 |
| S2-53 | agent | An electrical loopback take quantifies converter distortion | S0-01, S2-02, S2-10 |
| S2-54 | agent | Two mic distances show how measured distortion changes with pressure | S2-40, S2-53 |
| S2-55 | agent | The acoustic sum residual uses aligned left, right, and both takes | S2-33, S2-40, S2-14 |
| S2-56 | agent | Repeated interleaved sets estimate the acoustic sum test’s own floor | S2-55 |
| S2-57 | agent | The acoustic sum test reports whether the joint module is called for | S2-56 |
| S2-58 | agent | Matched sweeps quantify the disturbance from the condenser mount | S2-42 |
| S2-59 | agent | Two fixed-gain drive levels reveal changes in the impulse response | S2-42 |
| S2-60 | William | A required five-minute sweep take checks drift on the accepted two-mic route | S2-78, S2-79, S2-80, S2-64, S2-72, S2-25, S1-36 |
| S2-61 | agent | A timing tolerance for each frequency band is proposed for William's approval | S2-34 |
| S2-62 | agent | An interface flatness tolerance is proposed for William's approval | none |
| S2-63 | agent | A level-check stopping criterion and peak-growth margin are proposed for William's approval | S2-46, S2-47 |
| S2-64 | agent | Long-take drift and listening-volume allowances are proposed by band for William's approval | S2-50, S2-52, S0-44 |
| S2-65 | agent | A reproducibility rule for the acoustic sum test is proposed for William's approval | S2-57 |
| S2-66 | agent | The supervision plan specifies how to establish and test stop ranges | S2-16 |
| S2-67 | agent | A quiet wake candidate and awake check are proposed for William's approval | S2-21, S0-15, S0-43 |
| S2-68 | agent | The first sound and SPL sitting has a take plan and field sheet | S2-20, S2-25, S2-41, S2-44, S2-58, S2-66, S2-67 |
| S2-69 | William | The first supervised session verifies routing, captures and seat SPL | S2-68, S2-04, S2-06, S2-21, S2-23, S2-26, S2-28, S2-29, S1-36, S2-16, S2-67, S2-25, S2-09, S2-08, S0-46, S0-41, S0-43, S1-37, S1-38 |
| S2-70 | agent | The first sound, SPL estimates and mounting evidence are reviewed | S2-69, S0-44 |
| S2-71 | agent | The level, stop and mic-move sitting has a checked step plan | S2-11, S2-12, S2-24, S2-46, S2-47, S2-63, S2-66 |
| S2-72 | William | The live stop and mic handoff work and the clean ceiling is measured | S2-71, S2-70, S2-69, S2-63, S2-17, S2-18, S2-19, S2-22, S2-23, S2-24, S2-25, S1-36, S0-42 |
| S2-73 | agent | The level and collection results give William the headroom tradeoff | S2-72, S2-70 |
| S2-74 | William | William has chosen the fixed gain and every level measurement in use is valid at it | S2-73, S1-54 |
| S2-75 | agent | The electrical loopback has a take plan and a printable connection checklist | S2-08, S2-10, S2-25, S2-43, S2-53, S2-62 |
| S2-76 | William | The AudioBox loopback has measured flatness and converter distortion | S2-75, S2-62, S0-43, S2-06, S2-25, S2-28, S2-29, S1-36 |
| S2-77 | agent | The interface evidence establishes usable bands and a converter distortion reference | S2-76, S2-62 |
| S2-78 | agent | The timing and drift visits have take plans and fallback checklists | S2-13, S2-33, S2-36, S2-37, S2-50, S2-61, S2-64 |
| S2-79 | William | A long two-mic recording has independent timing and drift checks | S2-78, S2-74, S2-72, S2-69, S2-61, S2-64, S2-25, S1-36 |
| S2-80 | agent | The long-take results identify the accepted route or required follow-up | S2-79 |
| S2-81 | William | The fallback XLR measurement chain has a fixed calibration | S2-80, S2-78, S2-69, S2-72, S2-06, S2-25, S1-36, S2-96, S2-97, S2-98 |
| S2-82 | agent | The XLR calibration evidence identifies the usable pressure path | S2-81, S2-80 |
| S2-83 | William | A required long XLR take verifies the shared-clock fallback route | S2-78, S2-79, S2-80, S2-82, S2-61, S2-64, S2-72, S2-25, S1-36 |
| S2-84 | agent | The long-take follow-up resolves the alignment and spacing gates | S2-80 |
| S2-85 | agent | The acoustic comparison and repeat visits have matched take plans | S2-08, S2-10, S2-25, S2-52, S2-54, S2-59, S2-64 |
| S2-86 | William | The first repeatability visit records an unchanged minutes baseline | S2-85, S2-79, S2-80, S2-74, S2-72, S2-25, S1-36 |
| S2-87 | agent | The minutes comparison identifies usable baseline pairs | S2-86 |
| S2-88 | William | The one-hour visit records matched repeatability takes | S2-85, S2-86, S2-72, S2-25, S1-36 |
| S2-89 | agent | The one-hour comparison has a bandwise reading | S2-88, S2-64 |
| S2-90 | William | The next-day visit completes the floor, mic and level-response checks | S2-85, S2-86, S2-88, S2-72, S2-64, S2-25, S1-36 |
| S2-91 | agent | The acoustic results state what the rig resolves over time and by level | S2-90, S2-87, S2-89, S2-80, S2-77, S2-79 |
| S2-92 | agent | The sum-test visit has a matched interleaving plan and field sheet | S2-14, S2-57, S2-65 |
| S2-93 | William | Matched interleaved takes produce the acoustic sum-test result | S2-92, S2-65, S2-79, S2-80, S2-90, S2-91, S2-74, S2-72, S2-25, S1-36 |
| S2-94 | agent | The acoustic sum verdict tells stage 5 whether the joint module is called for | S2-93, S2-91, S2-65 |
| S2-95 | agent | The stage 2 exit records the verified route, floor and acoustic sum verdict | S2-80, S2-91, S2-94, S2-79, S2-90 |
| S2-96 | agent | A calibrated shared-clock XLR mic drives the live level and stop checks | S2-80, S2-05, S2-17, S2-18, S2-19, S2-97 |
| S2-97 | agent | An XLR take yields calibrated pressure on the playback grid | S2-80, S0-02, S2-33, S2-40, S2-42, S2-51, S2-54, S2-55 |
| S2-98 | agent | The long alignment check gives a shared-clock XLR verdict | S2-80, S2-13, S2-33, S2-35, S2-36 |

### Stage 3: linear baseline on the real system

Tracker `T3`. Exit test: Lower error than no correction on validation data. Keep the final test locked (D-31).

| ID | Who | Title | Blocked by |
|---|---|---|---|
| S3-01 | agent | The long training visit has a take plan and reference sweeps | S0-34, S0-45, S0-46, S0-43, S2-74, S2-72, S2-13, S2-15, S2-24, S0-35, S2-79, S2-80 |
| S3-02 | agent | The short training visit has a different-day take plan | S0-34, S0-45, S0-46, S0-43, S2-72, S2-15, S2-24, S0-35 |
| S3-03 | agent | Held-out collection plans keep validation and locked takes separate | S0-34, S0-36, S0-46, S0-43, S2-72, S2-08, S2-24, S0-35 |
| S3-04 | agent | The close-up visit has a checked four-source take plan | S0-43, S2-02, S2-08, S2-24, S2-72, S2-66 |
| S3-05 | agent | Reference sweeps yield the nearer speaker’s delay | S1-04, S2-07, S2-33, S2-42 |
| S3-06 | agent | The close-up sweeps yield a common bass roll-off | S2-02, S2-40, S2-42 |
| S3-07 | William | The first training visit records long takes and speaker timing | S3-01, S3-05, S0-42, S2-24, S2-74, S2-95, S2-25, S3-41, S2-50 |
| S3-08 | William | A second training day records the short takes and any scheduled locked block | S3-02, S3-03, S3-07, S0-42, S2-24, S2-74, S2-95, S2-25, S2-50 |
| S3-09 | William | Uncorrected validation is recorded inside and just outside the volume | S3-03, S0-42, S2-24, S2-74, S2-95, S2-25, S0-46 |
| S3-10 | William | A scheduled different-day locked block is captured and left sealed | S3-03, S3-08, S0-42, S2-24, S2-74, S2-95, S2-25 |
| S3-11 | William | Every woofer and port has a close-up recording | S3-04, S3-06, S0-42, S2-24, S2-74, S2-95, S2-25 |
| S3-12 | agent | The reference timing note records both first arrivals and the applied delay | S3-07 |
| S3-13 | agent | The bass roll-off note traces the target to four close-up paths | S3-11 |
| S3-14 | agent | The linear fit can load recorded takes through the manifest | S2-02, S2-07, S2-33, S1-09, S3-42 |
| S3-15 | agent | Recorded takes retain one calibration and their relative levels | S3-14, S1-13, S2-69, S2-40, S2-74, S2-77 |
| S3-16 | agent | The real fit applies speaker alignment and shares first-arrival targets | S3-14, S3-15, S2-42, S1-04, S1-13, S0-33 |
| S3-17 | agent | All real methods use the measured bass shape in the stereo target | S3-16, S1-13, S3-06 |
| S3-18 | agent | A queued forward fit learns the speakers and room from real training takes | S3-01, S3-02, S3-15, S1-19, S2-48, S1-37 |
| S3-19 | agent | The real forward model has a reviewed training-fit record | S3-18, S3-07, S3-08 |
| S3-20 | agent | The real effort weight uses the measured boost allowance | S2-72, S2-74, S1-54, S1-14, S2-63 |
| S3-21 | agent | The cross-feed taper and upper limit use the measured geometry | S0-44, S1-16, S1-17 |
| S3-22 | agent | Real-system cross-feed is checked at both digital outputs | S3-21, S1-03, S1-18 |
| S3-23 | agent | The spatial experiment measures error versus training position count and volume | S3-03, S3-17, S3-19, S3-20, S3-21, S0-46, S1-58, S1-37, S0-33, S0-44, S3-13, S3-41 |
| S3-24 | agent | The spatial note records the supported upright volume and training positions | S3-23, S3-07, S3-08, S3-09 |
| S3-25 | agent | The real-data cross-feed comparison tests strict, loose, uncapped and bass-cap fits | S3-24, S3-17, S3-19, S3-20, S3-22, S1-56, S2-91, S1-37, S3-23, S3-13, S3-41 |
| S3-26 | agent | The cross-feed result records whether listening is required | S3-25, S2-91, S3-45, S2-90 |
| S3-27 | agent | The five-minute detection trial has a checked blind playback pack | S3-26, S3-07, S2-69, S3-21, S3-24, S0-43, S2-72, S2-03 |
| S3-28 | William | William records the conditional 16-trial detection result | S3-26, S3-27, S2-72, S2-74, S0-43, S2-24 |
| S3-29 | agent | The short listening note records what the trial resolved | S3-26, S3-28, S3-27 |
| S3-30 | William | The operating cross-feed cap is recorded before baseline tuning | S3-26 |
| S3-31 | agent | Validation tunes filter length and smoothing under fixed limits | S3-30, S3-24, S3-19, S3-17, S3-20, S0-33, S1-11, S1-50, S1-37, S3-23, S3-13, S3-41 |
| S3-32 | agent | The tuning note records the supported filter settings | S3-31, S3-07, S3-08, S3-09 |
| S3-33 | agent | A separate real fit produces the four linear baseline filters | S3-32, S3-19, S3-17, S3-20, S3-22, S1-15, S1-37, S3-13, S3-41 |
| S3-34 | agent | The candidate note records the independent fit and output checks | S3-33, S3-07, S3-08, S3-09 |
| S3-35 | agent | Validation and hard-panned music have checked offline playback plans | S3-34, S3-03, S3-20, S0-14, S0-43, S2-72, S2-15 |
| S3-36 | agent | A quick scorer compares recorded bypass and correction on validation | S3-17, S3-15, S0-33, S3-41 |
| S3-37 | William | The chosen cap is heard on hard-panned music at the centre and nearby seats | S3-35, S3-30, S2-72, S2-74, S0-43, S2-24 |
| S3-38 | William | Paired real validation takes measure the selected linear correction | S3-35, S3-36, S0-42, S2-95, S2-25, S2-72, S2-74, S0-43, S2-24 |
| S3-39 | agent | The measured validation note states whether correction beats bypass | S3-38, S2-91, S2-90 |
| S3-40 | agent | The Stage 3 exit records and freezes the measured linear baseline | S3-39, S3-37, S3-12, S3-13, S3-24, S3-30, S3-34, S3-03 |
| S3-41 | agent | Real fits weight the error by ISO 226 at the measured listening level | S1-06, S3-15, S0-33 |
| S3-42 | agent | Fits and analyses use only the accepted stretches in each long take's neighbour-check record | S2-02, S2-50 |
| S3-43 | agent | The cross-feed cap variants have a checked plan for a recorded comparison | S3-25, S3-03, S3-20, S0-14, S0-43, S2-72, S2-15 |
| S3-44 | agent | A recorded scorer compares the cap variants on paired validation takes | S3-36, S3-43, S3-41 |
| S3-45 | William | The cap variants are recorded at the validation positions in one sitting | S3-43, S3-44, S3-25, S0-42, S2-24, S2-25, S2-72, S2-74, S0-43, S2-95, S2-50 |
| S3-46 | agent | A reopened P-23 has a room-based edge from measured decay and volume | S3-26, S2-02, S2-42 |

### Stage 4: distortion audit

Tracker `T4`. Exit test: An answer to Q-01. It sets expectations for stage 5 and does not cancel it.

| ID | Who | Title | Blocked by |
|---|---|---|---|
| S4-01 | agent | Multitone analysis measures harmonics and intermodulation by drive level | S0-01 |
| S4-02 | agent | Long music analysis measures the residual after the linear response | S1-02 |
| S4-03 | agent | The distortion report shows what the rig can resolve by band and level | S4-01, S4-02 |
| S4-04 | agent | One offline command reports measured distortion from audit takes | S4-03, S2-02, S2-33, S2-40, S2-42, S2-49, S2-50, S3-42 |
| S4-05 | agent | The distortion-paths command compares matched predicted and measured distortion | S4-04, S1-19, S3-18 |
| S4-06 | agent | The distortion audit has a checked take plan for the seat and comparison positions | S4-04, S2-10, S2-13, S2-14, S2-15, S2-24, S2-72, S2-74, S0-43, S0-46 |
| S4-07 | William | The distortion audit sitting records and reports normal and loud playback | S4-06, S2-25, S2-77, S2-90, S2-76, S2-79, S2-80, S2-50 |
| S4-08 | agent | Audit takes have a matched comparison with the fitted one-path model | S4-05, S4-07, S3-19 |
| S4-09 | agent | The audit note answers how much distortion the seat measurements resolve | S4-07, S1-44 |
| S4-10 | agent | The distortion-paths note shows where the one-path model matches the rig | S4-08 |
| S4-11 | William | William has decided whether the forward model needs separate driver paths | S4-10 |
| S4-12 | agent | The recorded distortion-path decision controls the Stage 5 branch work | S4-11 |
| S4-13 | agent | The Stage 4 exit records the distortion finding and the Stage 5 inputs | S4-09, S4-12 |
| S4-14 | agent | A triggered driver-path capture has a checked take plan | S4-12, S4-06, S2-08, S2-10, S2-24, S2-72, S0-43, S3-03 |
| S4-15 | William | The triggered driver-path takes are recorded and checked | S4-14, S4-04, S0-42, S2-24, S2-25, S2-72, S2-74, S0-43, S2-95, S2-50 |
| S4-16 | agent | The driver-path capture names the fit-ready takes for the branch fit | S4-15, S4-12 |

### Stage 5: neural parts

Tracker `T5`. Exit test: Record the validation comparisons, split test and probe results. Freeze the choices before the final evaluation (D-31).

| ID | Who | Title | Blocked by |
|---|---|---|---|
| S5-01 | agent | The real joint-training start reproduces the frozen linear baseline | S1-20 |
| S5-02 | agent | Real joint training updates the filters and shared network through a frozen model | S5-01, S3-19, S3-17, S3-20, S3-22, S3-30, S3-32, S1-21 |
| S5-03 | agent | A validation scorer reports total error beside measurable distortion | S3-36, S4-04 |
| S5-04 | agent | The forward predictor can sum separate woofer and tweeter paths | S4-12, S3-18 |
| S5-05 | agent | A queued fit learns the separate driver-path forward model | S4-12, S5-04, S3-01, S3-02, S1-37, S3-42 |
| S5-06 | agent | The separate driver-path fit has a reviewed Stage 5 checkpoint | S4-12, S5-05, S3-07, S3-08 |
| S5-07 | agent | William's joint module caps the cross-feed it adds inside the network | S2-94, S5-02 |
| S5-08 | agent | A queued real run trains the capped joint-module candidate | S2-94, S5-07, S5-15, S1-37 |
| S5-09 | agent | The joint-module result records its validation and cap evidence | S2-94, S5-08, S3-07, S3-08, S3-09 |
| S5-10 | agent | An offline comparison regenerates every excerpt version at one lower input level | S3-35, S0-14, S0-43, S2-72, S2-74 |
| S5-11 | agent | Matched recorded takes expose the forward model's error in predicted improvement | S3-18, S3-36, S3-23 |
| S5-12 | agent | The pilot and model checks have separated validation plans and a tolerance rule | S5-10, S5-11, S3-03, S2-91, S0-46, S0-33 |
| S5-13 | William | A corrected pilot visit measures the forward-model tolerance | S5-12, S3-40, S2-95, S2-24, S2-25, S2-50, S0-43, S2-72 |
| S5-14 | agent | The pilot fixes the tolerance before corrected validation is judged | S5-13 |
| S5-15 | agent | The real architecture grid trains every carried-forward candidate against the same references | S5-02, S1-46, S1-48, S5-48, S3-40, S3-33, S2-69, S3-01, S3-02, S3-03, S1-37 |
| S5-16 | agent | The real candidate-grid result identifies the checkpoints to record | S5-15, S3-07, S3-08, S3-09 |
| S5-17 | William | The first corrected validation visit records the candidate comparison for the model check | S5-12, S5-16, S5-29, S5-31, S5-33, S2-95, S2-24, S2-25, S2-50, S5-14, S5-48 |
| S5-18 | agent | The initial corrected validation check either accepts the model or requires a refit | S5-17, S5-14, S5-13 |
| S5-19 | agent | A required refit has named corrected training inputs and a separate verification plan | S5-18, S5-12, S5-10, S3-01, S3-02 |
| S5-20 | William | A refit visit records corrected drives reserved for model fitting | S5-18, S5-19, S2-95, S2-24, S2-25, S2-50 |
| S5-21 | agent | The forward refit uses corrected training drives and keeps validation separate | S5-18, S5-19, S3-18, S1-37, S3-42 |
| S5-22 | agent | The revised forward checkpoint is ready for a separate verification visit | S5-18, S5-21, S5-20, S3-07, S3-08 |
| S5-23 | William | A follow-up visit records corrected validation drives for the refitted model | S5-18, S5-22, S5-12, S2-95, S2-24, S2-25, S2-50 |
| S5-24 | agent | The refitted model passes the fixed tolerance or provides evidence for Route B | S5-18, S5-22, S5-23, S5-14, S5-13 |
| S5-25 | agent | The Route B inverse fit uses solo recordings and exposes its output limits | S5-24, S5-01, S3-15, S3-20, S3-30 |
| S5-26 | agent | A queued Route B experiment fits the direct inverse on authentic solo takes | S5-24, S5-25, S3-01, S3-02, S1-37 |
| S5-27 | agent | The Route B result records which fallback candidates qualify for recorded validation | S5-24, S5-26, S3-07, S3-08, S3-09 |
| S5-28 | agent | Corrector training resumes against the verified refitted forward model | S5-24, S5-15, S5-29, S5-31, S5-33, S1-37 |
| S5-29 | agent | A queued real polynomial control uses the same linear tuning and limits | S5-15, S1-26, S1-37 |
| S5-30 | agent | The polynomial result shows what a simple nonlinear stage achieved | S5-29, S5-35, S3-07, S3-08, S3-09 |
| S5-31 | agent | A queued real neural control keeps the least-squares linear filters frozen | S5-15, S1-27, S1-37 |
| S5-32 | agent | The frozen-filter result measures what changes when the FIRs can learn | S5-31, S5-35, S3-07, S3-08, S3-09 |
| S5-33 | agent | Split and unsplit continuations start from the same trained shared checkpoints | S5-16, S1-28, S1-37 |
| S5-34 | agent | Every applicable Stage 5 method has a checked matched validation pack | S5-18, S5-10, S5-03, S5-29, S5-31, S5-33, S5-48, S3-03 |
| S5-35 | William | A matched validation sitting records the neural candidates and their controls | S5-34, S2-95, S2-24, S2-25, S2-50, S2-90, S2-91 |
| S5-36 | agent | Recorded validation selects the architecture and the supported playback path | S5-35, S5-37, S5-30, S5-32, S4-09, S1-44, S1-48 |
| S5-37 | agent | The recorded split verdict accounts for equal extra training and repeatability | S5-33, S5-35, S2-90, S2-91, S3-07, S3-08, S3-09, S5-17 |
| S5-38 | agent | The trained corrector exposes its FIR responses, nonlinear probes and H1 ablation | S5-36, S5-03, S4-09, S1-37 |
| S5-39 | agent | The H1 probe note shows where measured distortion was cancelled | S5-38, S5-35, S4-09, S1-44 |
| S5-40 | agent | A controlled probe tests whether recent power explains the neural gain (H2) | S5-36, S1-37 |
| S5-41 | agent | The hypothesis note states what supports H2, H3 and H4 | S5-40, S5-49, S5-50, S3-07, S3-08, S3-09 |
| S5-42 | agent | The separate masking experiment compares simpler losses and estimates residual above threshold | S5-36, S1-50, S5-03, S1-37 |
| S5-43 | agent | The masking note gives residual threshold estimates and the response-error caveat | S5-42, S3-07, S3-08, S3-09 |
| S5-44 | agent | The Stage 5 exit evidence and freeze-candidate bundle are ready to freeze | S5-36, S5-39, S5-41, S5-43, S5-48, S5-51, S1-50 |
| S5-45 | William | William has frozen the Stage 5 methods before final evaluation | S5-44, S1-50 |
| S5-48 | agent | Stage 5 training has its forward-model and joint-module handoffs | S4-12, S3-19, S2-94 |
| S5-49 | agent | A controlled probe tests whether drive limits explain the neural gain (H3) | S5-36, S2-72, S1-37 |
| S5-50 | agent | A controlled probe tests whether short-lookahead prediction explains the neural gain (H4) | S5-36, S1-52, S1-37 |
| S5-51 | agent | load_frozen_corrector reloads a freeze bundle and reproduces its output | S1-20, S1-21, S5-01 |
| S5-52 | agent | The triggered weighting choice names the frozen fits it changes and queues their refit | S1-50, S7-13, S5-36, S5-15, S1-37 |
| S5-53 | agent | The weighting refit's new fits and hashes are ready for the freeze | S5-52, S3-07, S3-08, S3-09 |

### Stage 6: real-time runtime

Tracker `T6`. Exit test: Stable playback for hours within the chosen real-time latency budget, switched on and off from the menu bar.

| ID | Who | Title | Blocked by |
|---|---|---|---|
| S6-01 | agent | The Rust workspace builds, tests and lints in the local and pull request check | none |
| S6-02 | agent | Python reference files prove the Rust left-to-left FIR sample for sample | S6-01, S1-03 |
| S6-03 | agent | The Rust right-to-right FIR agrees with the Python reference | S6-02, S1-03 |
| S6-04 | agent | The Rust left-to-right FIR agrees with the Python reference | S6-02, S1-03 |
| S6-05 | agent | The Rust right-to-left FIR agrees with the Python reference | S6-02, S1-03 |
| S6-06 | agent | Rust lookahead and fitted alignment preserve the Python sample timing | S6-03, S1-04, S1-12 |
| S6-07 | agent | Rust block processing matches Python whole-file filtering across block boundaries | S6-04, S6-05, S6-06 |
| S6-08 | agent | Rust applies and removes the learned drive gain separately for each speaker | S6-07, S1-20, S1-21 |
| S6-09 | agent | Rust gives each speaker its own recent-power history | S6-08, S1-21 |
| S6-10 | agent | Python exports fitted FIR filters in a documented runtime format | S1-03, S1-12 |
| S6-11 | agent | Rust loads exported linear filters and reproduces Python output | S6-07, S6-10 |
| S6-12 | agent | The frozen linear baseline has a verified runtime export | S6-11, S3-40 |
| S6-13 | agent | Python exports the configuration selected for listening | S6-10, S5-45 |
| S6-14 | agent | The selected per-speaker inference path runs on generated references in Rust | S6-09, S1-20, S5-45 |
| S6-15 | agent | Rust loads the frozen listening configuration and agrees with Python | S6-11, S6-13, S6-14 |
| S6-16 | agent | Runtime bypass sends the plain stereo input while the stream stays open | S6-07 |
| S6-17 | agent | A nonfinite corrected block switches to uncorrected input and resets memory | S6-09, S6-16 |
| S6-18 | agent | Sustained runaway output switches to uncorrected input and resets memory | S6-17, S6-42, S6-43 |
| S6-19 | agent | The runtime true-peak pre-check covers intersample peaks at block boundaries | S6-07, S0-07 |
| S6-20 | agent | The runtime sustained pre-check tracks both speakers across blocks and silence | S6-07, S0-10, S0-12 |
| S6-21 | agent | Every block admitted to the playback sink passes the level-limits pre-check | S6-16, S6-18, S6-19, S6-20 |
| S6-22 | agent | The lookahead evidence is translated into playback budget options | S1-52 |
| S6-23 | William | William has chosen the supported uses and real-time lookahead limit | S6-22, S6-13 |
| S6-24 | agent | The listening setup has a documented digital-volume and headroom plan | S2-63, S2-72, S2-74, S3-20 |
| S6-25 | William | William has set up BlackHole and approved the listening headroom | S6-24, S6-29 |
| S6-26 | agent | A silent replay shows whether headroom and the output checks suffice without a limiter | S6-15, S6-21, S6-24, S6-25 |
| S6-27 | William | William has recorded whether live playback needs a limiter | S6-26, S6-25 |
| S6-28 | agent | The selected live limiter runs within its agreed budget and preserves the playback checks | S6-27, S6-21, S6-34 |
| S6-29 | agent | The routing plan specifies how only the corrector reaches the AudioBox | none |
| S6-30 | mac agent | The Core Audio input reads the stereo BlackHole stream at the configured rate | S6-07, S6-29 |
| S6-31 | mac agent | The Core Audio output opens the AudioBox exclusively and submits only checked audio | S6-21, S6-29 |
| S6-32 | mac agent | The Swift menu-bar icon switches correction on and off without stopping the stream | S6-16 |
| S6-33 | mac agent | The menu-bar app starts and stops one checked corrector session | S6-30, S6-31, S6-32, S6-11 |
| S6-34 | agent | The Rust corrector reports per-block compute against the real-time deadline | S6-11, S6-21 |
| S6-35 | agent | The listening trials have checked inputs and a repeatable evidence sheet | S0-15, S6-21, S6-29, S6-33, S6-34, S6-46 |
| S6-36 | William | William hears the first checked playback and verifies exclusive access and crash silence | S6-15, S6-23, S6-25, S6-27, S6-30, S6-31, S6-32, S6-33, S6-35, S0-43, S2-72 |
| S6-37 | William | William verifies bypass, invalid-output recovery and normal playback | S6-36, S6-35, S6-46 |
| S6-38 | William | The corrector plays for hours within the approved latency budget | S6-37, S6-23, S6-27, S6-35 |
| S6-39 | agent | Measured corrector compute sizes a later physical box | S6-36 |
| S6-40 | agent | The Stage 6 exit note records the tested real-time configuration and verdict | S6-38, S6-39, S6-12 |
| S6-41 | agent | The selected joint module runs in Rust and agrees with Python | S2-94, S5-07, S5-45, S6-14, S6-17 |
| S6-42 | agent | A proposed runaway-output policy is backed by evidence from generated signals | S1-20, S1-21 |
| S6-43 | William | William has approved the runaway-output ratio, duration and quiet-input policy | S6-42 |
| S6-44 | agent | A queued refit trains the frozen configuration at the approved real-time lookahead | S6-23, S5-45, S1-37 |
| S6-45 | agent | The budget-compatible refit has a runtime export that agrees with Python | S6-44, S6-15, S6-23 |
| S6-46 | agent | A device-free fault rehearsal shows the output check's fallback and reset | S6-21 |

### Stage 7: evaluation

Tracker `T7`. Exit test: A written result with all three numbers whatever they turn out to be, and the blind listening results.

| ID | Who | Title | Blocked by |
|---|---|---|---|
| S7-01 | agent | William has the evidence to choose an existing linear room-correction tool | none |
| S7-02 | William | William has chosen the existing tool for the Q-12 comparison | S7-01 |
| S7-03 | agent | The chosen tool has a same-rig calibration and offline export plan | S7-02, S2-24, S0-46, S2-72, S0-43 |
| S7-04 | William | The existing tool produces a reproducible correction on William's rig | S7-03, S2-74, S2-95, S2-25 |
| S7-05 | agent | Each excerpt's offline comparison versions share one checked input level | S0-14, S0-43, S2-72, S5-10, S5-51 |
| S7-06 | agent | The listening pack hides method identities and collects detection and preference separately | S7-05, S2-15 |
| S7-07 | William | William has completed the blind four-way comparison | S7-06, S7-04, S3-40, S2-95, S2-69, S2-74, S5-45 |
| S7-08 | agent | The listening note records what William heard and preferred | S7-07, S3-30 |
| S7-09 | agent | Matched real-rig weighting fits are available for the triggered comparison | S1-50, S3-40, S2-69, S2-74, S1-37 |
| S7-10 | agent | The triggered weighting question has a blind matched listening pack | S1-50, S7-09, S7-06 |
| S7-11 | William | William has recorded the blind responses for the triggered weighting comparison | S1-50, S7-10, S2-95 |
| S7-12 | agent | The triggered weighting result shows which choices the listening evidence supports | S1-50, S7-11 |
| S7-13 | William | William has settled the triggered weighting choice before the locked test | S1-50, S7-12 |
| S7-14 | agent | The triggered masking predictions have a blind listening pack | S7-06, S5-43 |
| S7-15 | William | William has recorded the responses for the triggered masking comparison | S7-14, S2-95, S5-43 |
| S7-16 | agent | The masking note shows which listening observations the estimates explain | S7-15, S5-43 |
| S7-17 | agent | The locked recording plan defines which takes can form a matched comparison | S3-03, S0-35, S0-46, S2-24 |
| S7-18 | agent | Each locked recording can be scored against the common stereo target | S0-33, S0-35, S3-15, S3-17, S2-69, S2-02 |
| S7-19 | agent | The locked scorer is proven on generated paired recordings before opening | S7-18, S7-17, S0-32, S0-35 |
| S7-20 | William | William has opened the locked test once after verifying the freeze | S7-17, S7-19, S3-03, S3-40, S7-04, S1-50, S5-45 |
| S7-21 | William | All methods have valid captures for the locked same-session comparison | S7-20, S7-05, S2-95, S2-74, S0-42, S2-25, S2-50, S5-45 |
| S7-22 | William | The different-day captures complete the locked analysis | S7-21, S7-19, S7-05, S2-95, S2-74, S0-42, S2-25, S2-50, S5-45 |
| S7-23 | agent | The locked report shows all three gains and the measured Q-12 comparison | S7-22, S1-44, S4-09, S2-91 |
| S7-24 | agent | The two locked day results inform the recalibration follow-up | S7-23 |
| S7-25 | agent | Stage 7 has a written result covering the locked test and blind listening | S7-08, S7-23, S7-24, S1-50, S5-43 |
| S7-26 | agent | The closing note records what was demonstrated and what is running | S7-25, S6-40 |

## Coverage

Every item the prompt lists under "Coverage", with the issues that cover it. An item counts as covered only if some issue's acceptance criteria would fail were it left undone.

### `05-plan/roadmap.md`

#### Stage 0

Item | Issues
--- | ---
Reserve all three portions before tuning (L7, D-31) | S0-31, S0-35–36, S1-09
Work through the open level choice (L7, Q-06) | S2-69, S2-72–74
Work through the proposals on the table (L7, P-02 to P-23) | S1-49–50, S2-78–80, S3-25–30, S3-41, S3-43–46, S5-42–43, S7-09–16
At-home and build checks (L7) | S0-41–46, S1-47–48, S1-59, S1-61–62, S2-21, S2-50, S2-69–95, S3-03, S3-26, S3-40, S3-43–45, S5-44, S5-52–53, S7-25
Exit: experiment design (L9) | S0-31–36, S0-50
Exit: checks on rig resolution (L9) | S2-61–65, S2-76–91, S2-95

#### Stage 1

Item | Issues
--- | ---
End-to-end CPU simulation with known distortion (L13, P-09) | S1-01–03, S1-19–20, S1-43–44
Test simulated time alignment (L15a, P-03) | S1-04, S1-43–44
Test the weighted loss (L15b, P-03) | S1-05, S1-43–44
Jointly train through the fitted model (L15c, P-03) | S1-19–20, S1-43–44
Compare neural candidates, starting small (L16a, D-13) | S1-22–25, S1-45–46
Include polynomial comparison (L16b, P-32) | S1-26, S1-45–46
Run the full pipeline on a linear system (L17a, P-37) | S1-29, S1-47–48
Require no neural gain in the linear control (L17b, P-37) | S1-29, S1-40, S1-47–48, S1-59, S1-61–62
Measure error-weighting sensitivity (L18, Q-10) | S1-49–50
Start offline with 250 ms lookahead (L19a, D-33) | S1-12, S1-51
Plot validation error at several lookaheads (L19b, Q-28) | S1-51–52
Run a large-boost fit (L20a, P-40) | S1-53–54
Inspect boost at moving dips and lowest bass (L20b, P-40) | S1-53–54
Fit strict, loose and uncapped variants (L21a, P-19, Q-05) | S1-55–56
Compare mic errors and choose strict if close (L21b, D-26) | S1-55–56, S3-26, S3-30
Repeat on rig before conditional listening (L21c, D-26) | S1-56, S3-25–28, S3-43–45
Omit capped cross paths above about 514 Hz (L21d, D-25) | S1-16–17, S1-55
Inspect uncapped cross-feed by frequency (L21e, Q-05) | S1-18, S1-55–56
Simulate long music and short sweeps elsewhere (L22a, P-14) | S1-10, S1-57–58
Check validation between training points (L22b, Q-04) | S1-57–58
Use real takes for the joint-effect test (L24, D-14) | S2-92–94
Exit: linear fit lowers held-out error (L26a) | S1-01, S1-41–42, S1-59, T1
Exit: check the boost bound predicted by λ (L26b) | S1-14, S1-41–42, S1-59
Exit: measure distortion reduction and total error (L26c) | S1-43–44, S1-59

#### Stage 2

Item | Issues
--- | ---
Set up calibrated playback and recording (L30a) | S0-41, S0-44–46, S2-04–07, S2-68–69
Align capture to playback (L30b, D-19) | S2-31–36, S2-79–84, S2-98
Measure repeatability over minutes, hour and day (L30c) | S2-51–52, S2-85–91
Place fixed sweeps every ten minutes (L30d, P-10) | S2-13, S2-78–79, S3-01, S4-06–07
Predict every interior sweep from its neighbours (L30e, P-17) | S2-49–50, S2-60, S2-79–80, S3-01, S3-07–08, S3-45, S4-04, S4-07, S5-13, S5-17, S5-20, S5-23, S5-35, S7-21–22
Try five-minute sweeps only on ten-minute failure (L30f, P-17) | S2-50, S2-78, S2-80, S2-83–84, S4-06
Try UMIK-1 and condenser together first (L32a, D-19) | S2-05–06, S2-79
Use calibrated interface XLR on alignment failure (L32b, Q-14) | S2-80–84, S2-96–98
Estimate and remove upright UMIK-1 phase (L34a, P-16) | S0-41, S2-38–40
Record at 48 kHz (L34b, D-23) | S2-05–06, S2-69
Estimate full-scale SPL at fixed gain (L34c, P-18, Q-06) | S2-09, S2-44, S2-69–70
Use small steps, bursts below crossover and shaped noise above (L34d, P-28) | S2-11–12, S2-45–46, S2-63, S2-71–72
Stop at ceiling or limiting and lower ceiling if needed (L34e, D-22) | S2-46, S2-63, S2-72
Record within ceiling at fixed analog gain (L34f, D-21, D-22) | S2-17, S2-24, S2-72–74, S3-01–02, S5-10
Keep loud runs empty or use hearing protection (L34g, D-24) | S2-24, S2-72, S4-06–07
Agent collects while William is out (L36a, P-25) | S2-20, S2-22, S2-24, S2-69, S2-72
Mute the MacBook speakers (L36b, P-26) | S0-41, S2-23, S2-69, S2-72
Stop on unexpected mic levels (L36c, D-29) | S2-16–19, S2-66, S2-72
Check every signal for full scale and sustained level (L36d, P-27) | S0-03–12, S2-03, S2-24
Use starting limits until music values are measured (L36e, P-28, Q-24) | S0-12–13, S0-43, S2-24
Measure William's music limits before first take (L36f, Q-24) | S0-43, S2-24, S2-69
Check converter distortion by band and level (L38a) | S2-53, S2-75–77
Check mic distortion by band and level (L38b) | S2-54, S2-85, S2-90–91
Check repeatability by band and level with one remount (L38c, P-34) | S2-51–52, S2-85–91
Use fixed sweeps and per-band timing tolerance (L38d, P-34) | S2-13, S2-34–35, S2-61, S2-79
Define and trial stop rule before unattended runs (L38e, P-35) | S2-16–19, S2-24, S2-66, S2-71–73
Check true peak against full scale (L38f, P-35) | S0-07, S2-03
Record aligned matched solo and both takes (L40a, D-16) | S2-55, S2-92–93
Repeat and interleave, using the combined floor (L40b, D-16) | S2-56–57, S2-65, S2-92–94
Trigger joint module only on reproducible excess (L40c, D-14, Q-25) | S2-57, S2-94, S5-07–09
Keep digital cross-feed check separate (L40d, D-18) | S1-18, S2-93–94, S3-22
Record clean peak and wanted music peak (L42a, P-40) | S2-46, S2-72–74
Subtract peak-growth margin to get boost (L42b, P-36, P-40) | S2-47, S2-63, S2-72, S3-20
Exit: alignment holds throughout a long take (L44a, A-07) | S2-79–84, S2-95, S2-98
Exit: repeatability floor known (L44b) | S2-90–91, S2-95
Exit: sum-test result recorded (L44c) | S2-93–95

#### Stage 3

Item | Issues
--- | ---
Align speakers before fitting (L48a, D-05) | S3-05, S3-07, S3-12, S3-16
Use one calibration and preserve relative levels (L48b, P-12) | S2-40–41, S2-69, S3-15
Record long music at one or two points and short takes elsewhere (L48c, P-14) | S0-34, S3-01–02, S3-07–08
Record solo, opposite-polarity and normal stereo passages (L48d, D-32) | S2-15, S3-01–02, S3-07–08
Record training data on multiple days (L48e, P-38) | S3-07–08, S3-18–19
Measure each woofer and port close up (L48f, P-07) | S3-04, S3-06, S3-11–13
Use measured bass roll-off in every real target (L48g, P-41) | S3-17, S7-18
Fit four filters with weighted time-domain loss (L48h) | S3-16, S3-31, S3-33
Cap boost with the effort penalty (L48i, P-01) | S1-14, S3-20, S3-33–34
Derive cap from measured headroom and peak growth (L48j, P-40) | S2-47, S2-72–74, S3-20
Measure output cross-feed and exempt bass (L48k, D-18) | S3-21–22, S3-33–34
Repeat cap sensitivity on the rig (L48l, P-19, Q-05) | S3-25–26, S3-35–39, S3-43–45
Listen only if the cap costs accuracy (L48m, D-26) | S3-26–30, S3-43–45
Recompute the cross-feed taper and cutoff (L48n, D-25) | S0-44, S3-21, S3-25
Compare fits with and without a bass cap (L48o, D-18) | S3-25–26
Use one upright listening volume (L48p, R-15) | S0-44, S3-23–24
Tune filter length and smoothing at fixed limits and model (L50a, P-32) | S3-31–32, S5-15
Fit independent linear-only baseline (L50b, P-32) | S3-33–34, S5-01–02
Use a common stereo target (L50c, P-33) | S0-33, S3-15–17, S7-18
Exit: recorded validation beats bypass (L52a) | S3-36, S3-38–40
Exit: keep final test locked (L52b, D-31) | S0-35, S1-09, S1-37, S3-03, S3-08–10, S3-14, S3-40

#### Stage 4

Item | Issues
--- | ---
Measure seat distortion with multitones (L58a, Q-01) | S4-01, S4-04, S4-06–09
Measure seat distortion with long music (L58b, Q-01) | S4-02, S4-04, S4-06–09
Measure across levels within the ceiling and hearing rules (L58c, D-24) | S2-24, S4-06–07, S4-09
Compare predicted and measured distortion across positions (L60a, A-04) | S4-05, S4-08, S4-10
Decide whether separate driver paths are needed (L60b, Q-27) | S4-10–12
Exit: answer Q-01 and set Stage 5 expectations (L62) | S4-09, S4-13

#### Stage 5

Item | Issues
--- | ---
Start at least-squares fit with zero correction (L66a, P-05) | S5-01–02
Train linear and neural parts through a real fitted model (L66b, P-03) | S3-18–19, S4-12, S4-14–16, S5-02, S5-04–06, S5-15–16
Try architectures from simulation (L66c, D-13) | S1-46, S5-15–17, S5-35–36
Train shared weights with one learned gain per speaker (L66d, P-30) | S1-21, S5-02, S5-15
Match split and unsplit starts and step counts (L66e, P-29) | S5-33, S5-37
Keep split only for gain above the validation floor (L66f, P-29, D-31) | S5-35–37
Add the joint module only if the sum test calls for it (L66g, D-14) | S2-94, S5-07–09, S5-36
Compare predicted and recorded corrected validation (L68a, P-37) | S5-11–12, S5-17–18
Set pilot tolerance and refit before further training on a miss (L68b, P-37) | S5-13–14, S5-18–24, S5-28, S5-36
Run the polynomial control (L68c, P-32) | S5-29–30, S5-34–35
Run the frozen-filter control (L68d, P-32) | S5-31–32, S5-34–35
Run the network probes (L70a) | S5-38–41
Test H1 through H4 against linear (L70b, Q-17) | S5-38–41, S5-44
Compare masking and simpler losses separately (L72a, D-20) | S5-42–43
Keep waveform as the main objective (L72b, D-20) | S5-02, S5-42, S5-44
Process comparison music ahead of playback (L74a, P-24) | S2-15, S5-10, S5-34–35
Refuse overshoot and other pre-check failures (L74b, P-01, P-27) | S0-14, S2-03, S2-15, S5-10
Rerender all versions together and report the count (L74c, P-36) | S5-10, S5-34–35
Use separate corrector and virtual device in Stage 6 (L74d, P-24) | S6-25, S6-29–33
Exit: record comparisons, split and probes (L76a) | S5-35–44
Exit: freeze choices before final evaluation (L76b, D-31) | S5-44–45, S5-52–53, S7-13, S7-20

#### Stage 6

Item | Issues
--- | ---
Choose real-time lookahead for supported uses (L80a, D-33, Q-28) | S1-51–52, S6-22–23
Run the chosen corrector within live timing (L80b, D-11) | S6-13–15, S6-23, S6-33, S6-36, S6-38, S6-44–45
Use measured headroom and bypass (L80c, D-11) | S6-16, S6-24–26, S6-36–38
Verify exclusive access and crash silence (L80d, D-28) | S6-29, S6-31, S6-35–36
Stay below the Rokit limiter (L80e, D-22) | S2-72, S6-24–26, S6-36, S6-38
Reconsider need for a real-time limiter (L80f, P-01) | S6-26–28
Guard against invalid numbers and runaway output (L80g, P-22) | S6-17–18, S6-21, S6-37
Implement listening-time corrector in Rust (L82a, ADR 0002) | S6-01–15, S6-16–21
Compare Rust parts against Python samples (L82b, ADR 0002) | S6-02–21, S6-41–42
Toggle correction from Swift menu bar (L82c, ADR 0002) | S6-16, S6-32–33, S6-37
Send music through BlackHole into corrector (L82d, ADR 0002) | S6-25, S6-29–30, S6-33, S6-36
Exit: stable playback for hours within budget (L84a) | S6-35–38, S6-40
Exit: switch correction on and off from menu bar (L84b) | S6-32, S6-37–38, S6-40

#### Stage 7

Item | Issues
--- | ---
Compare four systems in blind listening (L88a, Q-12) | S7-01–08
Randomise order and match loudness (L88b) | S7-05–07
Separate heard difference from preference (L88c) | S7-06–08
Report fewer than 12 of 16 as no audibility shown (L88d, D-26) | S3-28–29, S7-08
Open locked portion once after freezing (L90a, D-31) | S5-45, S7-19–20
Report held-out positions and kinds of sound (L90b, D-31) | S7-17, S7-19, S7-23
Use different-day result for goal, report same-session separately (L90c, D-31) | S3-03, S3-08, S3-10, S7-17, S7-19–25
Require significant recorded neural gain over linear (L90d, P-31) | S0-32, S7-19, S7-23
Pair trials and count independent recordings (L90e, P-39) | S0-32, S7-17–23
Report gain size beside significance (L90f, P-39) | S7-19, S7-23
Report linear versus bypass (L94) | S7-19, S7-23, S7-25
Report full system versus bypass (L95a) | S7-19, S7-23, S7-25
Report full system versus linear (L95b) | S7-19, S7-23, S7-25
Exit: written result with all three numbers and blind results (L97) | S7-08, S7-23, S7-25

### `05-plan/build-checklist.md`

Item | Issues
--- | ---
Exclusive access (L7, D-28, P-26) | S2-04, S2-69, S6-31, S6-36
Files processed ahead of time (L8, P-24, D-28) | S2-04, S2-15, S5-34–35, S6-30–33, S7-05–06
Gain and headroom (L9, D-21, D-22, D-27, P-01, P-18, P-40) | S2-47, S2-69, S2-72–74, S3-20, S6-24–26
Output check (L10, P-22) | S6-17–18, S6-35, S6-37
Real-time playback (L11, D-11, D-33, Q-28) | S6-16, S6-22–23, S6-37–38
Playback limits (L15, P-27, P-28, Q-24) | S0-03–12, S2-03, S2-15, S5-10
Processed file peaks (L16, P-01, P-24, P-27, P-36) | S0-14, S2-15, S3-35, S5-10, S7-05
True peak (L17, P-35) | S0-07, S2-03, S6-19
Test signal levels (L18, P-22) | S0-15–21, S2-08–15
Held tones (L19, P-28, Q-22) | S0-16, S2-10, S2-24
Level check (L20, D-22, P-28, Q-06) | S2-11–12, S2-45–46, S2-63, S2-71–72
Hearing safety (L21, D-24) | S2-17, S2-24, S2-66, S2-72, S4-06–07
Mic stop rule (L25, D-29) | S2-16–17, S2-66, S2-71–72
Stop faults and reset (L27, P-35) | S2-16–19, S2-24, S2-66, S2-72–73
Collection tasks (L31, Q-22) | S2-20, S2-68–72, S2-75–94, S3-01–11
Collection instructions (L32, P-25, P-26, Q-22) | S2-23–24, S2-71–72
Wake signal (L33, P-25) | S2-21, S2-24, S2-67–69
Mic move and resume (L34, P-25, Q-23) | S0-40–42, S2-22, S2-24, S2-71–72
Mic mounting and gain (L38, D-19, P-11) | S0-46, S2-58, S2-69–70, S2-72, S2-79
Recording settings (L39, D-19, D-23, P-11) | S2-05–06, S2-69
Two-mic alignment (L40, D-19, Q-14, A-07) | S2-31–36, S2-79–84, S2-98
Calibration (L41, P-12, P-16, A-05) | S2-38–43, S2-69, S2-76–77, S3-15
Speaker timing (L42, D-05) | S3-05, S3-07, S3-12, S3-16
Repeatability floor (L43, Q-15, A-03, A-10, P-34) | S2-51–52, S2-85–91
Timing tolerance (L44, P-34, D-19) | S2-13, S2-32–36, S2-61, S2-79–84
Converter distortion (L45) | S2-53, S2-75–77
Mic distortion (L46) | S2-54, S2-85, S2-90–91
Neighbour-prediction drift check (L47, P-10, P-17) | S2-49–50, S2-60, S2-78–84, S3-01, S3-07–08, S3-45, S4-04, S4-07, S5-13, S5-17, S5-20, S5-23, S5-35, S7-21–22
Acoustic sum test (L48, D-14, D-16, Q-25) | S2-55–57, S2-92–94, S5-07–09
Digital cross-feed (L49, D-18) | S1-18, S3-22, S3-33–34
Distortion (L50, D-08, Q-01) | S4-06–09
Close-up bass recordings (L51, P-07, P-41) | S3-04, S3-06, S3-11–13, S3-17
Distortion paths (L52, A-04, Q-27) | S4-05, S4-08, S4-10–12
Measurement assumptions (L53, A-01, A-11, R-22) | S2-59, S2-85, S2-90–91, S2-94
Experiment design (L57, D-31, P-31, P-33, P-39) | S0-31–36, S7-19, S7-23
Stereo training sounds (L58, D-32, P-38) | S2-15, S3-01–02, S3-07–08
Simulation comparisons (L59, P-09, P-03, D-13, D-14, Q-10) | S1-43–46, S1-49–50, S2-92–94
Linear start (L60, P-05) | S1-20, S1-43, S5-01–02
Lookahead (L61, D-33, Q-28) | S1-12, S1-51–52
Purely linear simulation (L62, P-37) | S1-29, S1-40, S1-47–48, S1-59, S1-61–62
Boost cap (L63, D-09, P-01, Q-09) | S1-14, S1-41–42, S3-33–34
Large-boost run (L64, P-36, P-40) | S1-53–54, S3-20
Recording plan and positions (L65, P-14, Q-04, A-06) | S0-34, S1-57–58, S3-23–24, S3-36–39
Cross-feed limit (L66, D-18, D-25, P-19, Q-18) | S1-17–18, S3-21–22, S5-02, S5-07–09
Cross-feed sensitivity (L67, D-18, D-26, P-19, Q-05) | S1-55–56, S3-25–30, S3-38, S3-43–45
Cross-feed on music (L68, D-18, P-19, Q-05) | S3-35, S3-37
Forward model on real recordings (L69, Q-11, P-37, D-31) | S5-11–14, S5-17–24, S5-36
Baseline and controls (L70, P-32) | S3-31–34, S5-15, S5-29–32, S5-34–35
Shared network and split test (L71, P-29, P-30, D-30, D-31, Q-25) | S5-02, S5-15, S5-33, S5-35–37
Neural gain and probes (L72, D-15, D-20, Q-17) | S5-36, S5-38–43
Locked test (L73, D-31, Q-12) | S3-03, S3-40, S5-45, S5-52–53, S7-05–08, S7-13, S7-17–25

### `05-plan/at-home-checklist.md`

Item | Issues
--- | ---
Measure SPL at seat (L7, Q-06, P-40) | S2-09, S2-44, S2-69–70
Choose a peak ceiling (L8, Q-06, D-24, P-40) | S2-46–47, S2-63, S2-72–74
Serial-specific 90° UMIK-1 file (L10, P-16) | S0-41, S2-38
Measure the cube and upright centre (L11, D-25) | S0-44, S3-21
Measure all three distances (L12, A-12, D-25) | S0-44, S2-70
Disable software monitoring (L13, P-18) | S0-41, S2-04, S2-69
Route alerts to built-in speakers (L14, D-28) | S0-41, S2-23, S2-69
Identify collection computer and OS (L15, P-26, D-28) | S0-38, S0-41
Measure final limits from music (L16, Q-24, P-27, P-28) | S0-12–13, S0-38, S0-43, S2-24
Remote Control alerts, phone reply and wakefulness (L17, Q-23) | S0-40–42, S2-71–72
Mute built-in speakers and check before every take (L18, P-26) | S0-41, S2-23, S2-69, S2-72
Place and aim speakers, set HF and LF switches (L19, A-12, D-25) | S0-38, S0-44
Mark and split mic positions (L20, Q-04, D-31) | S0-34, S0-39, S0-45–46
Prepare the room (L21, D-06, P-25) | S0-38, S0-46, S2-24
Fit both mics on the stand (L22, D-19, P-11) | S0-38, S0-46, S2-58, S2-69

### `04-decisions/open-questions.md`

Item | Issues
--- | ---
Playback levels and fixed-gain trade-off (Q-06) | S1-54, S2-44, S2-69, S2-72–74
Seat distortion by level (Q-01) | S4-04, S4-06–09, S4-13
Best neural architecture (Q-03) | S1-45–46, S5-15–17, S5-35–36
Upright volume size and mic count (Q-04) | S0-34, S1-57–58, S3-23–24
Cross-feed cap and mic-error sensitivity (Q-05) | S1-55–56, S3-21–30, S3-43–46
Later box hardware requirements (Q-07) | S6-34, S6-36, S6-39
Maximum boost and λ (Q-09) | S1-53–54, S2-47, S2-72–74, S3-17, S3-20, S3-33–34
Error weighting choice (Q-10) | S1-49–50, S7-09–13
Route A adequacy and refit or Route B (Q-11) | S5-11–14, S5-17–28, S5-36
Measured and heard comparison with existing tool (Q-12) | S7-01–08, S7-19–23, S7-25
Long two-mic alignment and XLR fallback (Q-14) | S2-35–36, S2-61, S2-78–84, S2-96–98
Drift within listening-volume tolerance (Q-15) | S2-50–52, S2-64, S2-79–91
Evidence for H1 through H4 (Q-17) | S5-38–41, S5-44
Final sustained limits from music (Q-24) | S0-12–13, S0-43, S2-24
Acoustic sum and shared versus split (Q-25) | S2-55–57, S2-92–94, S5-33, S5-35–37
Separate driver paths across positions (Q-27) | S4-05, S4-08, S4-10–12
Validation error versus lookahead (Q-28) | S1-51–52, S5-40–41, S6-22–23

### `04-decisions/assumptions.md`

Item | Issues
--- | ---
Acoustic sum and two-level impulse responses (A-01) | S2-59, S2-85, S2-90–94
Driver distortion relative to music by level (A-02) | S4-02–04, S4-07, S4-09
Hour and day stability (A-03) | S2-51–52, S2-88–91
Predicted versus measured distortion across positions (A-04) | S4-05, S4-08, S4-10–12
Mic calibration and electrical flatness (A-05) | S2-38–43, S2-69, S2-76–77
Measure error just outside the volume (A-06) | S3-03, S3-09, S3-35–39
Fractional-sample alignment throughout a long take (A-07) | S2-31–36, S2-61, S2-79–84, S2-95, S2-98
Network cancellation in simulation and on the rig (A-08) | S1-43–44, S5-03, S5-35–39
Acoustic sum against its own floor (A-09) | S2-55–57, S2-93–94
Hour and day drift versus volume tolerance (A-10) | S2-52, S2-64, S2-88–91
Variable-gain sweeps if R-22 returns (A-11) | S2-59, S2-91 (condition recorded only)
Compare both seat distances with speaker spacing (A-12) | S0-44, S2-70

### `05-plan/risks.md`

Item | Issues
--- | ---
Error and distortion, linear fallback, physical-model follow-up (Risk 1) | S5-03, S5-35–36, S5-44–45
Detectability and significant locked-test gain (Risk 2) | S1-43–44, S4-09, S7-19, S7-23
Sweeps, room drift and shared driver (Risk 3) | S2-13, S2-48–50, S3-01, S3-07, S3-14, S3-18, S3-42, S4-04, S5-05, S5-21
Put both mics on playback clock or switch to XLR (Risk 4) | S2-31–36, S2-79–84, S2-96–98
Record corrected validation, refit or use Route B (Risk 5) | S5-11–14, S5-17–28, S5-36
Digital cap, bass exemption and sensitivity before listening (Risk 6) | S1-16–18, S1-55–56, S3-21–30, S3-43–45
Blind listening and first adjustments if it fares poorly (Risk 7) | S7-06–08, S7-25
Train across days and plan recalibration (Risk 8) | S3-07–08, S3-18–19, S7-23–24
Fixed gain, ceilings, exclusive playback, boost reserve and matched retry (Risk 9a) | S2-47, S2-69, S2-72–74, S3-20, S5-10, S6-24–26, S6-31, S6-36
Exclusive muted collection and latched stop trial (Risk 9b) | S2-04, S2-16–19, S2-23–24, S2-69, S2-72–73
True peak, measured sustained limits and held-tone floor (Risk 9c) | S0-03–16, S0-43, S2-03, S2-24
Output fallback and checked test signals (Risk 9d) | S0-15–21, S6-17–18, S6-35, S6-37
Calibrated run levels and hearing precautions (Risk 9e) | S2-17, S2-24, S2-72, S4-06–07
Vary position count and keep test positions locked (Risk 10a) | S1-57–58, S3-23–24, S3-39–40, S7-20
Use bypass for reclined listening (Risk 10b, R-15) | S6-16, S6-32, S6-37
Repeated sum test and conditional joint module (Risk 11) | S2-55–57, S2-92–94, S5-07–09

### `docs/adr/decisions.md`

Item | Issues
--- | ---
ISO 226 at calibrated level, alternatives and conditional listening (P-02) | S1-06–07, S1-49–50, S3-31, S3-33, S3-41, S5-02, S5-15, S5-52, S7-09–13
Two-mic mount and UMIK-1-only timing check (P-11) | S0-46, S2-37, S2-58, S2-69–70, S2-78–80
Above-threshold residual versus listening (P-15) | S5-42–43, S7-14–16
Cap sensitivity and conditional five-minute trial (P-19) | S1-55–56, S3-25–30, S3-43–45
Masking response changes versus added distortion (P-21) | S5-42–43
Keep 80 Hz unless band gain justifies revisiting (P-23) | S1-55–56, S3-25–30, S3-44, S3-46

### `docs/adr/0001-building-starts-with-an-offline-python-system.md`

Item | Issues
--- | ---
One uv package and four declared dependencies (ADR 0001 L13a) | S0-01
Simulator and forward fit in Python (ADR 0001 L13b) | S1-01–03, S1-19, S3-18
Linear fitting and joint training in Python (ADR 0001 L13c) | S1-03, S1-20, S3-33, S5-02
Python pre-check, measurement and analysis (ADR 0001 L13d) | S0-03–14, S2-01–07, S2-51–57, S4-04
pytest and ruff in local and PR check (ADR 0001 L13e) | S0-01
First thin slice produces one held-out score (ADR 0001 L15) | S0-01, S1-01

### `docs/adr/0002-rust-corrector-with-a-menu-bar-toggle.md`

Item | Issues
--- | ---
Rust FIRs and selected network (ADR 0002 L11a) | S6-01–15
Runtime bypass and output guard (ADR 0002 L11b, P-22) | S6-16–18, S6-21, S6-37
Python remains the training and fitting system (ADR 0002 L11c) | S3-18, S3-33, S5-02, S5-15, S6-13
Every Rust arithmetic part tested against Python output (ADR 0002 L13) | S6-02–21, S6-41–42
Swift menu-bar toggle with off as bypass (ADR 0002 L15) | S6-16, S6-32–33, S6-37
BlackHole music input and separate corrector (ADR 0002 L17a, P-24) | S6-25, S6-29–30, S6-33, S6-36
Exclusive interface output (ADR 0002 L17b, D-28) | S6-31, S6-36
Portable Rust core and Mac-only Core Audio and Swift (ADR 0002 L23) | S6-01, S6-30–33
Python pre-renders the research comparison (ADR 0002 L24, P-24) | S5-10, S5-34, S5-44, S7-05–06
Portable core available for a later box (ADR 0002 L25, Q-07) | S6-01, S6-34, S6-39

### `docs/adr/0003-who-does-what.md`

Item | Issues
--- | ---
Linux, Mac and William's work assignments (ADR 0003 L11, L15–17) | S0-01, S2-04–07, S2-69, S6-30–38
Eight trackers with stage exit tests and assignments (ADR 0003 L18) | T0–T7, S0-01, S7-26
MacBook alone plays and captures rig audio (ADR 0003 L20a) | S2-01, S2-04–07, S2-69, S6-30–31
William moves mics and agent runs takes (ADR 0003 L20b, P-25) | S2-20, S2-22, S2-24, S2-72
Rig file and named-key reader (ADR 0003 L22a) | S0-02, S0-37, S0-43–44, S2-72, S2-90
Rig producers commit keys that downstream code reads (ADR 0003 L22b, L28) | S0-12, S0-43–44, S2-47, S2-72, S2-90, S3-20–21, S5-37
Sandcastle waits for the blocker and measured key (ADR 0003 L22c) | S0-02, S0-49, S2-17, S3-20–21
Commit experiment findings under results/ and name inputs (ADR 0003 L24) | S1-30, S1-42–59, S4-08, S5-18, S5-36, S7-23
Hold rig-only PRs for William (ADR 0003 L29) | S2-69, S2-72, S6-31, S6-36

### `docs/adr/0004-recordings-and-training-runs.md`

Item | Issues
--- | ---
Lossless FLAC and sample-preserving copy (ADR 0004 L15a) | S2-02, S2-25, S2-69
External data folder on both hosts (ADR 0004 L15b) | S1-37, S2-02, S2-25–26
Bidirectional rsync over SSH (ADR 0004 L15c) | S2-25, S2-68–69
Tracked take manifest with required fields (ADR 0004 L15d) | S2-02, S2-07, S2-69, S3-14
Read-only recording mount in sandboxes (ADR 0004 L15e) | S2-26
Linux host queued GPU runner (ADR 0004 L17a) | S1-30–33, S1-39, S1-43
Experiment script, config and tiny CPU proof (ADR 0004 L17b) | S1-30–31, S1-41, S1-43, S3-18, S5-15
Runner commits completed results and skips partial output (ADR 0004 L17c) | S1-30–32
Result readers wait until the named file exists (ADR 0004 L17d) | S1-42, S1-44, S4-08, S5-16, S6-12
Start one job and measure representative GPU peak (ADR 0004 L17e) | S1-32–34, S1-39, S1-43
Raise concurrency using measured GPU memory when supported (ADR 0004 L17f, L26) | S1-33–34, S1-39
Same experiment command by hand on MacBook (ADR 0004 L19) | S1-30, S1-38
No training during capture on either machine (ADR 0004 L21a) | S1-35–38, S2-27–29, S2-69, S2-72
Pause both desktop services over SSH before first take (ADR 0004 L21b) | S1-35–36, S2-27–28, S2-69
Resume both services after collection (ADR 0004 L21c) | S1-36, S2-29, S2-69
Ask William if the pause cannot be confirmed (ADR 0004 L21d) | S2-24, S2-28, S2-71–72
Agents end at enqueue and read results separately (ADR 0004 L25) | S1-31, S1-41–44, S3-18–19, S5-15–16
Resolve recording inputs by manifest and artifacts under results/ (ADR 0004 L27) | S1-37, S2-02, S2-26, S3-14, S4-08, S5-34

### Gaps the audit found, and what closed each

Item | What was missing | Closed by
--- | --- | ---
Work through the proposals on the table (L7, P-02 to P-23) | solo-mic, calibrated-weighting and bass-edge checks incomplete | S2-78–80, S3-41, S3-44, S3-46
At-home and build checks (L7) | several checklist criteria incomplete | S2-21, S2-50, S1-47–48, S1-59, S3-43–45, S5-52–53
Require no neural gain in the linear control (L17b, P-37) | stage could pass with apparent gain unresolved | S1-47–48, S1-59, S1-61–62
Repeat on rig before conditional listening (L21c, D-26) | competing cap fits never recorded on the rig | S3-43–45, S3-26
Predict every interior sweep from its neighbours (L30e, P-17) | later long takes lacked mandatory neighbour results | S2-50, S3-07–08, S3-45, S4-07, S5-13, S5-17, S5-20, S5-23, S5-35, S7-21–22
Repeat cap sensitivity on the rig (L48l, P-19, Q-05) | only the selected cap got recorded validation | S3-43–45
Listen only if the cap costs accuracy (L48m, D-26) | listening trigger could rest on estimated accuracy alone | S3-26, S3-43–45
Exit: keep final test locked (L52b, D-31) | exit required sealed captures even if schedule defers them | S0-35, S3-03, S3-08, S3-10, S3-40
Train linear and neural parts through a real fitted model (L66b, P-03) | separate-driver branch lacked identifiable training takes | S4-12, S4-14–16, S5-05
Try architectures from simulation (L66c, D-13) | real comparison could omit a candidate not carried forward | S1-46, S5-15–16, S5-36
Exit: freeze choices before final evaluation (L76b, D-31) | triggered weighting refit and revised freeze had no handoff | S5-52–53, S5-45, S7-20
Run the chosen corrector within live timing (L80b, D-11) | no compatible export required when lookahead exceeds budget | S6-23, S6-44–45, S6-36
Compare Rust parts against Python samples (L82b, ADR 0002) | selected residual and fault guard lacked isolated Python parity | S6-14, S6-17–18, S6-41
Use different-day result for goal, report same-session separately (L90c, D-31) | post-freeze blocks conflicted with mandatory Stage 3 bypass captures | S3-03, S3-10, S7-17, S7-20–22
Wake signal (L33, P-25) | speakers verified awake only during commissioning | S2-21, S2-67, S2-69
Neighbour-prediction drift check (L47, P-10, P-17) | no shared gate required it on every long take | S2-50, S2-60, S3-07–08, S4-07, S5-35, S7-21–22
Purely linear simulation (L62, P-37) | representative run could report gain without resolving it | S1-47–48, S1-59, S1-61–62
Cross-feed sensitivity (L67, D-18, D-26, P-19, Q-05) | no recorded mic-error comparison across cap variants | S3-43–45, S3-26
Locked test (L73, D-31, Q-12) | capture or weighting branches could leave freeze and test blocked | S3-03, S5-52–53, S7-20–22
Best neural architecture (Q-03) | real comparison could omit a candidate | S1-46, S5-15–16, S5-36
Cross-feed cap and mic-error sensitivity (Q-05) | no recorded cap comparisons or revised-edge listening evidence | S3-43–46, S3-26–28
Variable-gain sweeps if R-22 returns (A-11) | no issue; check is due only if R-22 returns | S2-59, S2-91 (condition recorded, no sweeps drafted)
Sweeps, room drift and shared driver (Risk 3) | downstream long takes need not pass neighbour check | S2-50, S3-14, S3-42, S4-04, S5-05, S5-21
Digital cap, bass exemption and sensitivity before listening (Risk 6) | rig accuracy result choosing the cap was only predicted | S3-43–45, S3-26
ISO 226 at calibrated level, alternatives and conditional listening (P-02) | calibrated ISO 226 fitting required only if listening triggers | S3-41, S3-31, S3-33, S5-02, S5-15, S5-52, S7-09
Two-mic mount and UMIK-1-only timing check (P-11) | solo-mic timing trial could be deferred indefinitely | S2-78–80
Cap sensitivity and conditional five-minute trial (P-19) | listening trigger lacked matched recorded cap-variant errors | S3-43–45, S3-26
Keep 80 Hz unless band gain justifies revisiting (P-23) | no listening condition isolated the proposed higher edge | S3-26, S3-27–28, S3-44, S3-46
Every Rust arithmetic part tested against Python output (ADR 0002 L13) | residual and output-guard internals lacked isolated parity tests | S6-14, S6-17–18, S6-41–42
Sandcastle waits for the blocker and measured key (ADR 0003 L22c) | planner did not check for missing TOML keys | S0-49
Bidirectional rsync over SSH (ADR 0004 L15c) | tests did not require the copy command to invoke rsync | S2-25, S2-68–69
No training during capture on either machine (ADR 0004 L21a) | MacBook idleness checked once; manual run could start | S1-35–38, S2-28–29

## Left without an issue, and why

- Completed at-home checks for hiss, knob positions and hardware models. The checklist already records them.
- Closed choices Q-02, Q-08, Q-13, Q-16, Q-18 to Q-23 and Q-26. Implementation and rig confirmations that remain due are mapped above.
- Rejected and retired ideas R-01 to R-22. Retained controls, safety checks and the live limiter decision are mapped where required.
- A-11 gain sweeps during this proof of concept. The check becomes due if variable analog gain returns under R-22; S2-59 and S2-91 record the condition.
- N-01 to N-13 as independent work. They await discussion or already overlap agreed checks. Q-07 sizing and the Risk 8 recalibration plan remain mapped.
- A physical box build, its connections and additional speaker channels. The proof of concept runs on the MacBook.
- Temperature logging. The roadmap makes it optional.
- A recorded-silence check. ADR 0004 defers it pending repeatability evidence.
- An audio driver. ADR 0002 chooses the existing BlackHole device.
- An offline rewrite in a faster language. ADR 0001 requires profiling first if a bottleneck appears.

Nothing else in the specification is unplaced.

## How creation will run, once approved

1. Put the ADRs and the planner fix on `main` (points 6 and 7 above).
2. Create the labels `tracker` and `ready-for-mac-agent`.
3. Create the eight trackers, then the issues in dependency order, each as a sub-issue of its tracker, replacing every draft ID in the body with the GitHub number.
4. Add a native dependency for every line under "Blocked by".
5. Verify as the prompt lists: one label each, every blocker cited exists with a matching native dependency, no cycles, at least five unblocked `ready-for-agent` issues, and no `ready-for-agent` issue that needs sound, a GPU in the sandbox, macOS, a recording outside the manifest or a number no issue produces.
6. Delete this file and commit.
