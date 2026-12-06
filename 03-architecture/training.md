# Training

## Target

William and Claude agree on the stereo target (P-33). At each mic position, delay each channel by its own travel time, then sum them with one fixed calibration and one common lookahead delay:

```
d[n] = k · (left[n - left delay] + right[n - right delay])
```

**Delay.** Each channel's delay is its own travel time to the mic plus the common lookahead. Read the travel times from the first arrivals in the measured responses. A 1 cm difference in distance is half a wavelength at 17 kHz. With the wrong target delay, a take can show a large treble error from timing alone.

**Scale (P-12).** The constant `k` comes from calibration and sets the target sound pressure for a digital level. The same constant applies across recordings at fixed gain. Analog gain stays fixed between measurement and listening (D-21). See [level calibration](measurement.md#level-calibration-p-12). Keeping the relative levels of the recordings preserves any shortfall at high volume.

**Stereo.** The mic hears both speakers summed, so the target is the sum of the two channels' targets. In a left-only passage the target is the left channel alone.

William’s mono sum is right at the centre, where both speakers are equally far from the mic. The question was the timing away from the centre line (P-33).

Move 10 cm to the left of centre. With the speakers at ±30°, the left speaker is about 10 cm closer than the right. Sound from ideal speakers would arrive about 0.29 ms earlier from the left. A target that asks left and right to arrive together at every position asks the pair to do something it cannot do. Training would trade away accuracy across the volume trying to meet that target.

Use the same timing reference, bandwidth and target for every method.

Start with 250 ms of lookahead for files processed ahead of time (D-33). William accepted Claude’s suggestion of half the length of a 500 ms filter, so it can reach equally far before and after. Train at several lookahead values and plot validation error against lookahead (Q-28). Choose the limit for real-time playback when it is built.

Above the bass roll-off, the target is flat. Listener preference stays in its own equaliser (D-03).

Roll off the bottom of the original before using it as the target (P-41). William sees no reason to ask the speakers for bass they will never produce, such as 25 Hz. The speakers fade over about an octave. A sharp cut at 45 Hz would still ask for full level just above it, where the speakers already fade. Follow the measured shape so the target does not ask for boost to undo the fade.

Use the [close-up recordings](measurement.md#near-field-measurement) of each woofer and port to get the shape from the speaker itself (P-07). At the listening position, room resonances can hide that shape. Use the same roll-off for every method. This sets the low end of the target bandwidth from [review finding 4](../04-decisions/spec-review.md).

In simulation, `speaker_correction.shared_target.stereo_target(rooms, x, lookahead_ms=..., calibration_gain=..., bass_rolloff=...)` builds this target once from the original input at each mic position: each speaker's first arrival there (the rooms' travel delays, or arrival times read from the solo sweeps), before any time alignment, plus the one lookahead. `take_targets` builds every generated take's target with one calibration gain, so the takes keep their relative levels. On the rig, `speaker-correction bass-rolloff` measures the roll-off from the close-up recordings and `bass_rolloff.load_bass_rolloff("results/real-bass-rolloff/target.npz")` gives it as `bass_rolloff=` ([near-field measurement](measurement.md#near-field-measurement)). Until the close-up recordings exist, `synthetic_bass_rolloff` stands in for the speakers' roll-off: a fourth-order Butterworth high-pass, minimum phase and flat above its corner, which `with_bass_rolloff` also gives the simulated speakers, so the comparison is matched. `fit_linear(..., target=...)` and `held_out_error(..., target=...)` fit and score against the supplied target, and `score_predictions` scores every method's mic signals, bypass, linear or corrected, against its identical samples.

## Loss

The loss combines weighted error with the effort penalty (P-01).

```
loss = mean( (W * (y - d))² )  +  λ · mean( (V * u)² )
        └──── weighted error ───┘     └── effort penalty ──┘
```

- `*` is convolution with a short filter.
- The error is averaged over samples and mic positions. The effort penalty is averaged over output samples and speakers.
- The main loss is computed on samples in the time domain (D-02).
- Measure cross-feed at the opposite digital output when only one input plays. The bass is exempt, and the limits must come from hearing data or the physics of the setup (D-18). Under P-19, minimise the loss subject to a frequency-dependent cap based on the smallest audible shift in direction. Train with the strictest proposed cap, the loosest proposed cap and no cap (Q-05). Compare mic error. If all three are nearly equal, use the strictest cap. Only a clear difference calls for the short listening test (D-26). No cross path above about 514 Hz (D-25). See [cross-feed and the stereo image](corrector.md#cross-feed-and-the-stereo-image).

Averaging over positions has a useful side effect. Where the positions agree, the correction is applied in full. Where they disagree, which is mostly at high frequencies, no single correction helps all of them, and the optimiser backs off on its own.

Linear plus neural is better if it lowers recorded error on the locked test data by a [statistically significant](../GLOSSARY.md#statistical-significance) amount compared with linear alone (P-31, D-31). The decision sets no minimum gain in decibels.

Pair the comparison using the same excerpt, level and mic position for both methods (P-39). Count independent recordings as units. Neighbouring samples are related, and treating them as independent could make a tiny difference look significant. Report the size of the gain alongside its significance. A small gain can be significant if there is enough data.

## Effort penalty: how the boost cap works (P-01)

The second term charges the corrector for the energy of the signal it sends to the speaker. It is the same idea as weight decay, applied to the output signal.

Take one frequency where the room passes a fraction `g` of the amplitude. A null with `g = 0.1` is a 20 dB dip.

- To restore that frequency fully, the corrector must send 10 times the amplitude, which is 100 times the energy.
- The penalty for that is `λ × 100` times the energy of the content at that frequency.
- The gain is that the error at that frequency goes away.

The optimiser fills the dip only when the gain is worth the cost. For one position, the best corrector gain works out to:

```
gain = g / (g² + λ)
```

| Room gain `g` | Behaviour |
|---|---|
| Much larger than `√λ` | `gain ≈ 1/g`: full correction |
| Much smaller than `√λ` | `gain ≈ g/λ`, close to zero: left alone |

In this one-frequency example, the largest gain is `1 / (2·√λ)`, so `λ` sets the cap in this case:

| `λ` | Maximum boost |
|---|---|
| 0.0625 | 2×, which is +6 dB |
| 0.01 | 5×, which is +14 dB |
| 0.0025 | 10×, which is +20 dB |

Measure the boost cap on the rig and check it in the full system (Q-09, P-40). Reserve headroom in uncorrected music for boost and peak growth (P-01, P-36). A processed file that peaks above full scale is invalid and is not played. The [playback pre-check](measurement.md#level-limits-checked-before-playback-p-27) also refuses files that fail its other limits (P-27).

If any version of an excerpt peaks above full scale or fails the pre-check, regenerate every version at one lower input level. Report how many excerpts needed this (P-36). Even a filter that boosts no frequency can raise a peak by changing when parts of the sound add up. Music with peaks limited in mastering is especially prone to this. Claude notes that headroom needs to cover this peak growth as well as the allowed boost (Q-09).

### Choosing the boost cap (Q-09)

William suggested finding a value with a clear basis or starting with a large value and seeing what the corrector does. Claude suggested doing both. William accepted both as part of the eighteenth-round package (P-40).

- **Measure the headroom.** During the level check at home, note the loudest clean peak reached and the loudest music peak William wants at the seat (D-22, Q-06). Subtract the wanted peak from the clean peak in decibels, then subtract the margin for peak growth (P-36). The result is the cap. Each dB of allowed boost takes one dB away from the maximum loudness of uncorrected music.
- **Try a very large cap.** Train once with a very large allowed boost and inspect boost by frequency, as in the uncapped cross-feed run (D-26). If boost stays within the measured allowance, the cap is doing little and the exact value matters little. If boost is large, its frequency shows where to look.

Claude expects two places to check. A narrow [null](../GLOSSARY.md#null) at one mic position can draw boost that makes other positions worse. Training across several positions should already discourage that. The run checks whether it does. The other place is the lowest bass, where the speakers produce little sound. The agreed bass target follows the speakers’ own roll-off (P-41).

`speaker_correction.boost.boost_response(filters, room, frequencies_hz=..., positions=...)` gives a fitted corrector's gain by frequency, from the input to each speaker's drive, beside each speaker's room response at each position, on one frequency grid. Gains are linear amplitude ratios. A speaker's drive gain counts both input paths that feed it, with the two inputs uncorrelated and at the same level, so the input passed straight to its speaker is 1 (0 dB). The room gain is the mic signal over the drive, with the target's level at 1. Two fits on the same grid compare directly, a large-boost fit against a penalised one.

### Frequency limits on boost

Nulls are handled without a classifier that labels them as unfixable. The filter `V` lets the penalty be stricter in chosen ranges, for example below the speaker's lowest usable frequency, to protect the woofer.

The penalty is a different thing from the error weighting below. The weighting changes how errors are counted. The penalty limits how hard the speaker is driven.

A rule such as "no sample may change by more than x percent" does not do this job. Boost is a property of a frequency, not of a sample, and a per-sample limit is a clipper that adds distortion (R-04).

## Error weighting

### Principle (D-12)

The weighting is derived from published measurements of human hearing. It is fixed before training. It is not tuned by hand until the results look good.

### Why weight at all

Plain MSE already has a weighting built in: the spectrum of the music. Music has most of its energy in the bass, so a 3 dB error at 60 Hz adds far more squared error than a 3 dB error at 6 kHz. That built-in weighting comes from the programme material, not from hearing.

### Candidates

| Weighting | Based on | Notes |
|---|---|---|
| None | Nothing | The baseline. Every other choice is compared with it. |
| Equal-loudness | ISO 226, the measured sensitivity of the ear by frequency at a given loudness | Depends on absolute level, so it needs the calibrated SPL at the listening position. Applied as a filter on the error. |
| Auditory bands | The measured frequency resolution of the ear (the ERB scale of Glasberg and Moore) | Error is counted per band, relative to the signal in that band, with each band weighted equally. |
| Full hearing model | ITU-R BS.1387 (PEAQ), built to predict listening-test scores | For evaluation. Not practical to train through. |

Proposed (P-02): train with the equal-loudness weighting at the calibrated listening level, and compare with the other candidates in simulation.

The auditory bands are 4th-order gammatone filters, one per ERB, centred from 20 Hz up to 20 kHz or 0.45 of the sample rate, whichever is lower. A band's energy is summed over all samples and all mic positions. The fit counts each band's error relative to the energy of the fitting input's target in that band. The validation score counts it relative to the held-out target. A band is inactive, and its error does not count, where the target has no energy in it or more than 60 dB less than in its loudest band. That 60 dB floor is a numerical safeguard against dividing by near-zero band energies. It is not a perceptual threshold and does not come from hearing data. The experiment that compares the weightings treats it as open (Q-10).

### How the weighting is built

1. Take the ISO 226 equal-loudness contour for the calibrated listening level.
2. Turn the contour into a sensitivity curve.
3. Design a short filter with that response.
4. Pass the error through the filter, then square and average it.

`speaker_correction.weighting.iso226_weighting(sample_rate_hz, listening_level_phon)` builds this filter from the ISO 226:2003 contour, normalised to 0 dB at 1 kHz. Until the listening level is calibrated, simulation supplies the level.

The contours were measured with single pure tones in a free field on young listeners. They describe how loud a tone sounds. How audible a reproduction error is in music is a different question. Using the contours as error weights is a reasoned choice. Its value as an error weighting still needs testing. See [ISO 226 background](../06-research/iso-226.md).

### How sensitive the result is

Where the corrector can remove the error completely, the weighting makes no difference: zero error is zero under any weighting. It matters only where the corrector must trade one error against another. That happens where lookahead is limited, where mic positions disagree, and where the boost cap applies.

So the sensitivity can be measured. In simulation, train with each weighting and compare the resulting correctors. If they barely differ, the choice is not critical. If they differ a lot, the listening test decides (Q-10).

The queued experiment `experiments/error-weighting/` runs this comparison (`speaker_correction.weighting_comparison`). It trains the same small TCN corrector three times: with no weighting, with ISO 226 at a synthetic level of 75 phon, and with the auditory bands. Each run takes the Route A path, the least-squares start and then joint training through one fitted forward model, under its own objective. The runs share everything else: data, target, lookahead, lookback, effort penalty and training budget. The setting is constrained: 1 ms of lookahead, an effort penalty, and five training positions spread over the cube. Every run is then scored, with the uncorrected input beside them, on the same validation takes at held-out positions, through the simulator. Each run gets every measure: the unweighted waveform error, both weighted scores and the relative error in each ERB band. Its training loss is not used, because each objective has its own units. Differences between runs are paired by take and reported in dB for each position.

### Masking

[Masking](../GLOSSARY.md#masking) occurs when a loud sound hides a quieter sound nearby in frequency and time. A small error can disappear under a cymbal crash and be audible under a solo flute.

| Loss | How it counts error |
|---|---|
| Plain waveform error | Counts equal-sized errors equally anywhere in the signal. |
| Loudness-weighted error (D-12) | Gives more weight to frequencies the ear is sensitive to, regardless of what the music is doing at that moment. |
| Masking-based loss | Estimates how much error the music would hide in each short time slice and frequency band. It charges only for error above that threshold. Audio codecs such as MP3 and AAC use the same kind of calculation to compress audio. |

Waveform error remains the main loss. William and Claude agree to train a separate experiment with a masking-based loss and compare it with the simpler losses (D-20). See [ISO 226 and audible reproduction errors](../06-research/iso-226.md#better-measures-for-this-experiment).

Check the evaluation-first use of masking in the masking experiment and listening comparison (P-15). Estimate how much of the remaining error is above the masking threshold to help judge whether a measured gain is audible.

Claude raised a caveat to check (P-21). Masking describes how music can hide an added sound, such as noise or tones created by distortion. A frequency-response error changes the level of the music itself at some frequencies. The ear can detect level and tone changes of about 1 dB by a different mechanism. A masking loss may give too little weight to linear response errors, which are expected to be the largest errors here. It may suit the nonlinear remainder that the neural part targets. Verify this in [masking and response error research](../06-research/masking-vs-response-error.md).

## Getting a gradient through the room

### Route A: a model of the speaker and room (P-03)

William and Claude agree on this route (Q-13). The loss across several mic positions, the cross-feed cap and the boost cap need a model to train against. Route B has no natural place for them.

1. Record once on the real system.
2. Fit a model of the speakers and room on the recordings.
3. Compute the corrector from the model.
4. Play and record with and without correction on the real system to validate.
5. If useful, add the new recordings, refit and repeat once or twice.

The thousands of adjustments happen inside the computer against the model. Backpropagation tells the optimiser how each number affects the predicted error. The room is used for the initial recordings and the validation rounds.

The model predicts the mic signal from the signal sent to the DAC.

```
u ──> driver model (per speaker, shared by all positions) ──> room impulse response (per speaker and position) ──> y
```

The same driver model is fitted across positions. The speaker makes its distortion before the sound reaches the mic. One room response per speaker can still miss how distortion from the woofer, tweeter and port reaches each position (A-04, Q-27). Plain regression fits the forward model (R-07). The method fits the forward model first and then the corrector. The linear and neural parts of the corrector are trained together (D-04).

`speaker_correction.forward_model.fit_forward_model(training_takes, room_taps=..., driver_options=...)` fits it to training takes only (D-31): it reads the training portion of a `Split`, or takes that each declare the training portion, and refuses a take that declares none. Each driver model is a polynomial in the drive, `u + a2·u² + a3·u³ + …`, up to the order in `driver_options`. The fit alternates two least-squares steps: the room responses with the drivers fixed, then the drivers with the room responses fixed. `predict_mics(forward_model, u, positions=...)` gives the predicted mic signal at fitted positions, and a torch drive keeps its gradient. The model refuses a position it has no room response for. The simulator, which holds every position, scores a corrector at the withheld ones.

The same fits read recorded takes. `speaker_correction.recorded_takes.load_recorded_takes(take_ids, alignment_mode=..., clocks=...)` reads takes named by their IDs in the [take manifest](../GLOSSARY.md#take-manifest) from the shared data folder ([ADR 0004](../docs/adr/0004-recordings-and-training-runs.md#decision)). Before any FLAC is opened it refuses a `locked_test` take (D-31) and a near-field take (a `close-up-...` position, which serves the bass roll-off, not the listening-position fit). It then checks every recording's checksum and resolves the take's references: the exact drive that passed the pre-check and its routing to the two speakers, the capture, the 48 kHz rate (D-23), the position, level, session and source, and a sweep take's sweep or a long take's markers, each checked against the saved drive. The measurement mic is put on the playback grid by `prepare_playback_grid_take` (P-34), so drive frame `i` and mic sample `i` are the same grid position. The alignment mode says how: `two-mic` resamples the UMIK-1 with each take's clock map, `shared-clock` reads the XLR mic on the playback clock (D-19). Tests give the mode; on real takes it is `alignment.mode` in `rig/measured.toml`, and loading is refused while that key is missing. Only the usable span reaches the fit, from where playback began. A long take gives only its [accepted stretches](../GLOSSARY.md#accepted-stretch), each as its own take, and is refused when it has no neighbour-check record or no accepted stretch. Each `RecordedTake` holds the drive as `x` and the mic as `y`, at full scale 1.0, and declares its portion, so `fit_forward_model` and `fit_linear_baseline` read it as they read a generated take. `RecordedTakes.training` is the fit's input; `validation` is kept apart, and the fits refuse it.

### Predict the artifacts and subtract them

William and Claude agreed to drop this as the correction method (R-14). Write what arrives through the linear room as `x + A(x)`. Here `x` is the original and `A(x)` is the change the room adds. When the series settles, the exact pre-correction is `x − A(x) + A(A(x)) − A(A(A(x))) + …`. One subtraction keeps the first two terms. Each repetition adds one more term.

The series settles only if the artifact is smaller than the signal at every frequency. At a +10 dB room peak, the room multiplies the signal by 3.16, so the artifact is 2.16 times the original. Each term at that frequency is 2.16 times as large as the one before it. The series never settles. Solving for the inverse directly gives a gain of `1 / (1 + 2.16) = 0.316`, or −10 dB, in one step.

William compared this with models of how volatility changes over time. A compact recursive GARCH(1,1) model can be written as an ARCH model with infinitely many past terms. Here the direct inverse is the compact, closed form of the series. The equivalence holds only where the series converges.

One subtraction can be accurate enough for a small nonlinear remainder. If distortion is 40–60 dB below the music and the extra correction gets reduced by a similar factor again, the artifact of the artifact is roughly 80–120 dB down. In Route A, the corrector is trained through the forward model, which predicts what reaches the mic.

### Testing directly against the room, with no model

One trial gives one number that tells us whether the error got better or worse. The corrector has tens of thousands of numbers to set. A 500 ms lookback at 48,000 samples per second gives 24,000 taps for one filter. This is a starting value based on how long bass rings in a domestic room. Trial and error in the room cannot train that many numbers. A rig that stays set up is still useful. It makes the validation and refitting rounds automatic.

### What the model does and does not learn

The model holds one impulse response per speaker and mic position. It does not learn the room as a space or interpolate between positions.

For a linear path, an impulse response predicts the response to any signal exactly. It can predict the response to music it has never seen. The driver model is only trustworthy for levels and content like those in the recordings.

Working across positions is the corrector's job. Use validation positions when choosing settings. Save the locked positions for the final test (D-31). With few positions, a long filter can fit those points at high frequencies and make the sound worse between them. Sound field detail is finer than half a wavelength. Half a wavelength is 17 cm at 1 kHz and 1.7 cm at 10 kHz (Q-04). See [Overfitting to the measured positions](../05-plan/risks.md#10-overfitting-to-the-measured-positions).

### Route B: learn the inverse directly from recordings

Use this fallback only if the model cannot predict corrected recordings well enough (Q-11).

Turn the problem around. Take the recording as the input and the signal that was played as the answer. Train the corrector directly to recover what was played from what was heard. The linear filters must still handle the linear effects (D-17).

This is one fit, on authentic data only, with no model of the room. It is the standard method for linearising radio amplifiers.

Weaknesses:

- It learns to undo the room on room-coloured sound, and is then used on clean sound. For a linear system this makes no difference. For the nonlinear part it is only approximately right.
- Mic noise enters at the network's input and biases the fit.
- It fits recordings directly. Applying the effort penalty or the proposed cross-feed cap would need a separate way to enforce them.
- It needs each speaker played alone, because one mic signal cannot be split back into two speaker signals.

### Checking on the real system

Training can exploit flaws in the model. The corrector may look good on the model and worse in the room. Play and record with and without correction. Compare what the model predicts for corrected audio with what the mic records (Q-11). If needed, add the new training recordings and refit. Keep the locked test recordings separate (D-31). Compare the predicted and recorded improvement on separate corrected validation takes. Use a tolerance set from a pilot. If the difference exceeds it, refit before more training. Run the whole pipeline once on a purely linear simulation. The network must show no gain there (P-37). Use Route B only if the model still cannot predict corrected recordings well enough.

In simulation, `speaker_correction.simulated_takes.generate_simulated_takes(..., purely_linear=True)` gives that control: the same sources, rooms, positions and levels, with the simulated speakers' nonlinear terms switched off. Each take carries the distortion it was made with (`speaker_distortion`). The same fitting and training then run on it: `fit_forward_model`, `fit_linear_baseline`, `initialize_corrector` and `train_corrector`. `speaker_correction.simulated_scoring.score_simulated_corrector(takes, volume, methods, target)` scores each method on the simulator, not the forward model. Methods include bypass, the linear-only baseline and the trained corrector, and must share one lookahead. Each take is scored against its common target (P-33). Each row names the take, excerpt, drive level and position, and holds three numbers:

- the total waveform error;
- the energy of the speakers' known nonlinear contribution at the mic;
- the energy of that contribution plus the method's neural correction at the mic, which is what is left of the distortion when the network cancels it by pre-distorting the drive.

On the control, the speakers' nonlinear contribution is exactly zero, and the neural corrector's total error must not fall below the linear baseline's. With distortion, the three numbers show a neural gain on distortion apart from a rise in total error (D-15; [risks](../05-plan/risks.md#1-the-neural-part-makes-things-worse)).

## Training procedure for Route A (P-05)

1. Record a first dataset with no corrector.
2. Fit the model of the speaker and room to it.
3. Initialise the corrector: linear filters from the regularised least-squares solution, the shared network so that its correction starts at zero (D-30).
4. Train the linear and neural parts together through the frozen forward model.
5. Play and record with and without correction on the real system. Measure error on validation data (D-31).
6. If needed, add new training recordings, refit the model and go back to step 4. Use validation to decide when to stop. Refit before further training if the model misses the agreed tolerance (P-37). Keep the final test locked (D-31).

Step 3 sets the starting point. Both parts of the corrector can change during training (D-04). With the neural correction at zero, the full system starts at the linear baseline (P-05).

Tune the linear filters' length and smoothing on validation data for both systems. Use the same forward model, delay and output limits. Compare a simple polynomial stage, which uses powers of the input to add nonlinear correction, and a run that trains just the network with the linear filters frozen. William called the extra controls “probably okay” (P-32).

William notes that improving the linear part helps both systems. Claude distinguishes improving how the filters are fitted from reusing fitted weights. Joint training can fit filters that work well with the network and differ from the best filters on their own. Train the linear-only baseline separately, on its own (P-32).

What is built (Claude's choices, `speaker_correction.linear_baseline`). `fit_linear_baseline` plays the training takes one after another, each followed by silence, through the frozen forward model at every fitted position. It starts from the regularised least-squares fit to the model's room responses. It then makes Adam updates through the whole model, its drivers included, on the waveform and effort objective with the same regularisation and smoothing. After each update the cross paths are projected within the cap. It keeps the filters with the lowest objective, so with linear drivers it keeps the start. `tune_linear_baseline` fits each lookback, lookahead and smoothing in a search afresh and scores it on the validation takes through the same model. It refuses a lookahead beyond the delay limit. The fit reads the training portion and the score the validation portion; neither reads the locked test. The forward model predicts only where it was fitted, so validation here holds out kind of sound, source and day, not position.

`speaker_correction.joint_training` builds steps 3 and 4. `initialize_corrector(linear_filters, residual=...)` takes a trainable copy of the regularised least-squares filters and their alignment, sets a copy of the [residual](../GLOSSARY.md#residual) to give no correction, and proves on probe noise that the correction is exactly zero, so the corrector's drive equals `apply_linear`'s sample for sample. It also starts from the frozen linear-only baseline: a folder holding `linear-baseline.npz` and `baseline.json`, as Stage 3 freezes them in `results/stage-3/`, or the bundle `speaker_correction.baseline_bundle.read_baseline_bundle` reads from one. The npz holds the four paths with their lookahead, sample rate and alignment. The record holds the npz's SHA-256, each path's tap count and checksum, the timing, the fit and output configuration, the target's and forward model's checksums and the paired validation take IDs. A bundle whose files or filters disagree with its record is refused before the start is made, and the corrector's `baseline_sha256` names the npz it started from. The corrector trains its own copy, so the baseline and its files stay as frozen (Claude's format, for #262 to write). `build_residual(model=..., context_samples=..., model_options=..., seed=...)` is the one factory for neural candidates (D-13): the TCN and the polynomial stage of P-32 to start; later candidates are added to it. Given `context_samples`, the TCN plans its dilated layers to see exactly that many past samples: kernel 3 with the dilation doubling while it fits, then one layer of kernel 2 for the rest (Claude's choice). `initialize_corrector` also takes the starting `speaker_gains` and the power history's `power_time_constant_s` (0.8 s unless given). `apply_corrector` multiplies each speaker's full linear drive, cross-feed included, by that speaker's [gain](../GLOSSARY.md#speaker-gain) and passes it, with its own [running average](../GLOSSARY.md#running-average) of that scaled drive's power, through the one residual as its own sequence (D-30). It divides the correction by the same gain and adds it (P-30). The zero start holds whatever the gains. `train_corrector(corrector, forward_model, x, target, steps=..., seed=..., objective=...)` updates the filters, the gains (at their own learning rate) and the residual with Adam on the configured waveform error and effort penalty, through the frozen forward model at the target's positions. With a cross-feed cap, the shared projection follows every linear update. Training scores only its own input; validation and the locked test have their own entry points (D-31). Once the choices are frozen, `frozen_corrector.write_freeze_bundle` writes the trained corrector and its linear comparator as the [freeze bundle](freeze-bundle.md), and `load_frozen_corrector` reads it back. `candidate_profile.profile_candidate` records each candidate's architecture, configured and effective context, sample rate, parameter count and measured compute with its workload and device (D-13). Every training run returns that profile for its workload: the time of a training update measured during the run, the time of a forward pass, and the [receptive field](../GLOSSARY.md#receptive-field) measured on noise as long as the run's input, at its sample rate, on a copy with random weights; the training input itself is not read. A context longer than the input then reaches `frames - 1`. Compute is recorded, and no run is refused for it.

The queued experiment `experiments/known-distortion/` runs the whole procedure in simulation, as stage 1's positive control (P-09, P-03; `speaker_correction.known_distortion`). It uses one generated volume whose speakers carry a planted polynomial distortion and a bass roll-off. First the arrivals are read from each training position's solo sweeps and the speakers aligned at the reference position. The recovered arrivals are reported beside the planted ones. Each sweep pair is first passed through one zero-phase filter that whitens the sweep (Claude's choice). A bare exponential sweep keeps its energy in the bass, so its correlation is broad and the first lag within 20 dB comes early: 74 samples early at 48 kHz in this volume. Then the forward model is fitted, and the joint corrector starts at the aligned least-squares fit with a zero TCN. Its drive is checked against the fit's, and the objective on that start against the first loss training measures. It is trained through the model. The linear-only baseline is tuned on validation under the same lookahead, effort penalty and alignment. On fresh excerpts at the modelled positions, the error the model predicts for each method is set beside its error on the simulator. Bypass, linear and joint are scored on validation, then the choices are frozen and one locked batch is opened. Every take's total error is kept by excerpt, level and position, so the methods are paired. The distortion is reported in two numbers. The planted contribution is what the speakers' distortion adds at the mic for the method's drive. The distortion remaining is the mic signal less the distortion-free response to the method's own linear drive. A residual that pre-distorts the drive leaves the first and lowers the second. Its configuration is also the representative GPU workload the job runner's peak-memory reading is taken on (ADR 0004).

## Training data

- Takes with left alone, right alone and both together, for the acoustic sum test (D-16). Measure digital cross-feed separately (D-18).
- Ordinary stereo music and passages that distinguish left and right. Include each channel alone and both channels in [opposite polarity](../GLOSSARY.md#opposite-polarity) so the one mic can help separate left errors from right errors (D-32).
- Music, film, speech and multitones, at several levels below the Rokit's limiter (D-08, D-22).
- Several mic positions inside the listening volume (D-06). Make long music takes at one or two positions and short takes with sweeps elsewhere (P-14).
- Training recordings from more than one day (P-38).

## Held-out data

Keep three portions (D-31).

| Portion | Used for |
|---|---|
| Training | Fit the model and the corrector. |
| Validation | Choose settings, compare candidates and decide when to stop training. |
| Locked test | Compare the frozen methods once, at the end. |

Keep excerpts and alternate versions of the same source track together when making the split. Claude proposes this grouping to keep the final test independent. William notes that more sound can always be recorded. William notes that a small mic move gives another position. Claude notes that this is cheap and useful in the treble, where a centimetre matters. Nearby positions give nearly the same bass information. Reserve positions for validation and different ones for the final test before tuning the number or placement of training points (Q-04).

Keep three checks separate.

- **Position.** Check mic positions that were kept out of training.
- **Kind of sound.** Train on some kinds of sound, for example pop and classical, and test on others, such as speech or solo piano. If the correction holds up, it suggests the system learned the speakers and room. A drop suggests it learned the music.
- **Day.** The different-day test reflects the goal: good correction across days and temperatures. William says that if it fails on another day, the correction does not generalise well enough. Claude agrees. Report same-session and different-day results separately so a difference can be attributed to the day.

Claude's note on keeping both day checks: a change in room temperature shifts travel time slightly. That changes linear error in the treble for every method and can outweigh the distortion the network corrects. A different-day test alone could hide a real neural gain. A same-session test alone could overstate its value in use. Record training data on more than one day so the corrector can learn what holds across days (P-38).

Use the same test excerpts, positions, levels and measures for every method. Freeze all choices before looking at any of the final results.
