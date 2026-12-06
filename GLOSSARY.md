# Glossary

## Corrector

The whole program that runs on the connected computer in the proof of concept. It takes two channels of music and sends two altered channels to the DAC, the device that turns digital samples into analog audio. It contains the linear filters and neural networks. The [forward model](#forward-model) simulates the speakers and room during training only.

## FIR filter

A filter where each output sample is a weighted sum of a fixed window of input samples:

```
out[n] = w0·in[n] + w1·in[n-1] + ... + w(N-1)·in[n-N+1]
```

FIR stands for finite impulse response: feed in a single click and the output is the list of weights, then silence. In machine-learning terms it is a 1-D convolution layer with one kernel, no bias and no activation. It works entirely in the time domain.

## Tap

One of the weights `w0 ... w(N-1)` in an FIR filter. The starting lookback of 500 ms at 48,000 samples per second gives 24,000 taps. This duration reflects how long bass can ring in a domestic room.

## Linear

A system is linear if doubling the input doubles the output, and if playing two sounds together gives the sum of what each gives alone. A linear system can change the level and timing of each frequency. It cannot create frequencies that were not in the input.

Linear effects: frequency response, phase shift, group delay, pre-ringing, reflections, room modes, time-of-flight delay, and interference between two speakers. One FIR filter can describe all of them together.

## Nonlinear

Anything that breaks the rule above.

- **Harmonic distortion:** a 50 Hz tone comes out with some 100 Hz and 150 Hz added.
- **Intermodulation distortion:** two tones played together produce new tones at their sum and difference frequencies.
- **Compression:** the speaker gets less efficient as it plays louder, mostly because the voice coil heats up.

In a home system, nearly all of this comes from the speaker drivers. Air and the room are treated as linear at these levels. Any nonlinear behaviour is expected inside each speaker, in its driver, amplifier, limiter or port (A-01).

## Impulse response

What a mic records when the speaker plays a single click. It fully describes the linear behaviour of the path from DAC to mic. The mic signal is the input convolved with the impulse response, so a measured impulse response is an FIR filter that imitates the room.

## Lookback and lookahead

The corrector decides each output sample from a window of input samples.

- **Lookback** is how far into the past the window reaches. It costs compute and memory, but no delay.
- **Lookahead** is how far into the future it reaches. Files processed ahead of time already contain those samples. In real time, the corrector waits for those samples, which adds latency (D-33).

The two are set independently (D-07).

## Latency

The delay from a sample entering the corrector to its sound leaving the speaker. It is the sum of lookahead, the audio buffer size, and the delay of the DAC. Compute time does not add to it as long as each buffer is finished before the next one is due.

## Minimum phase

A system whose phase follows from its level curve, once any fixed delay is removed. A minimum-phase system can be inverted with no lookahead. Rooms and multi-way speakers can have other phase shifts that need lookahead to correct.

## Phase

The timing of a wave within its cycle, measured in degrees. A shift of 180° moves it by half a cycle. A device can change the phase of some frequencies more than others.

## All-pass filter

A filter that changes [phase](#phase) by frequency while keeping the level of every frequency the same.

## Vertical lobing

Uneven sound level as you move above or below a speaker's axis, the line pointing straight out from it. When the woofer and tweeter are stacked, their sound travels different distances to an off-axis point and can partly cancel near the frequency where the crossover splits the signal between them.

## Pre-ringing

A faint oscillation before a sharp sound. It is a side effect of a filter that uses lookahead to correct phase. It is a linear effect.

## Null

A frequency at which sound cancels at a given spot, usually because a reflection arrives half a period after the direct sound. Sending more power into a null mostly sends more power into the cancellation. Nulls also move when the mic moves.

## Fourier transform

A change of representation from samples in time to levels and phases per frequency. For a block of samples it is exact and reversible. The waveform loss works directly on samples. A masking experiment could analyse short blocks by frequency band. The transform also helps inspect results and speed up FIR filtering.

## Effort penalty

A term in the loss that charges the corrector for the energy of its output. It is how the boost cap works. See [training.md](03-architecture/training.md).

## Forward model

A simulation of the speakers and room. Given the signal sent to the DAC, it predicts what the mic will record. Route A trains the corrector through this model. The model is used only during training. See [training.md](03-architecture/training.md).

## TCN

Temporal convolutional network: a stack of 1-D convolution layers with nonlinear activations between them. Dilated kernels let a few layers cover thousands of samples.

## Receptive field

How many input samples one output sample of a network depends on: the present sample and its context, the past samples it can see. A [TCN](#tcn)'s is set by its kernels and dilations. Each candidate's is measured on its run's workload, noise as long as the run's input at its sample rate on a copy with random weights, and recorded with its compute (D-13). A context longer than the input then reaches the input's length less one.

## GRU

Gated recurrent unit: a recurrent network that carries a small state vector from sample to sample.

## Superposition

The property of a linear system that the response to two inputs together is the sum of the responses to each alone. For two speakers it means the mic signal with both playing equals the left-only signal plus the right-only signal.

## Sum test

Record left alone, right alone and both together. Add the two aligned solo recordings and compare their sum with the recording of both. A reproducible difference above the noise floor for the three-take comparison calls for the joint module (D-14, D-16). Claude proposes repeating and interleaving the takes and checking timing and capture first. Distortion each speaker makes on its own is already in the solo recordings.

## Shared weights

Both speakers use the same learned numbers in one network. Each speaker's signal and any memory run separately. Errors from both speakers change the same numbers in training (D-30).

## Residual

Here, the name of the corrector's neural stage: the [neural driver correction](03-architecture/corrector.md#structure) stage, built from the `Residual` candidates of `joint_training`. It takes a speaker's signal after the linear filters, cross-feed included, and gives a small correction that is added to that signal (D-14). One residual with [shared weights](#shared-weights) serves both speakers. Training starts it at zero correction, so the corrector starts exactly at the linear fit (P-05). See [training.md](03-architecture/training.md#training-procedure-for-route-a-p-05).

Elsewhere, in the loss and the analysis notes, "residual" means the error left over: `y - d` in the loss, or what is left after the aligned linear response. That error is not the neural stage, and the two meanings are not the same thing.

## Speaker gain

One learned number per speaker around the shared [residual](#residual) (P-30). The speaker's signal is multiplied by it on the way into the network, and the network's correction is divided by it on the way out. The rear volume knobs can differ, so the same digital signal can drive the two speakers at different real levels; the gain lets the one network see each speaker at its own level. The running average of power the network also sees is taken of the multiplied signal, separately for each speaker.

## Freeze bundle

The folder that holds the corrector and the linear filters it is compared against once the final choices are frozen (D-31): `configuration.json`, `linear-baseline.npz`, `corrector.pt` and an optional `matched-linear.npz`. Every file's SHA-256 is recorded. `load_frozen_corrector` reads it back for the Stage 6 parity work and the Stage 7 renderer. See [the freeze bundle](03-architecture/freeze-bundle.md).

## Held-out data

Recordings kept out of training. Validation data helps choose settings and when to stop. The locked test portion is opened once after choices are frozen. It checks positions and kinds of sound kept out of training. The different-day result reflects the goal of correction that holds across days. Report it separately from the same-session result (D-31). See [training.md](03-architecture/training.md#held-out-data).

## Opposite polarity

One channel carries a copy of the other with every sample's sign reversed. The two would sum to zero if they arrived at the same level and time. Together with solo-channel passages and ordinary stereo, this gives training information about the two speaker paths (D-32).

## Statistical significance

A difference larger than chance variation between recordings would plausibly produce under the test (P-31). A statistically significant gain can still be small.

## Cross-feed

Content from one channel played through the other channel's speaker. It can help cancel bass room modes and may shift a sound's apparent direction.

## Capped representation

How a cross path is stored when the cross-feed cap is on: as a few band-limited building blocks with nothing trainable above the cap's upper limit. Training changes only those values, so it cannot put cross-feed above the limit. See [cross-feed cap](03-architecture/cross-feed-cap.md#enforce-during-training).

## Phantom image

The apparent position of a sound created by two speakers. Equal signals arriving together can make the sound seem to come from between them.

## Minimum audible angle

The smallest change in a sound's direction that a listener can detect. It depends on the sound and where it comes from.

## Precedence effect

When similar sounds from different directions arrive close together, the earlier arrival has more influence on where the listener hears the sound. The later arrival can still pull the apparent position towards itself.

## First arrival

The moment a speaker's direct sound reaches a mic position, before any reflection. A reflection can be louder than the direct sound, so the first arrival is the earliest strong peak of the speaker's impulse response, not the strongest one. Its delay from playback is the travel time.

## Time alignment

Delaying the nearer speaker so that both speakers' first arrivals meet at the reference position, done before any filter is fitted (D-05). The fit and the score use the same alignment. The stereo target still uses each speaker's own first arrival (P-33).

## Room stretch

How much later or sooner a room's arrivals come in one measurement than in another, in proportion to their time after playback. When the speed of sound changes with temperature, every reflection's travel time scales by the same factor, about 0.18% per degree Celsius. Unlike [clock drift](#clock-drift), it happens in the air, so it shows even when playback and recording share one clock (P-10, P-17).

## Accepted stretch

A stretch of a long take, from one marker's sweep to the next, that the neighbour check found usable: neither marker at its ends failed the check, and each that is checked was. Fits and analyses of long takes use only these, so a sudden change in the room, such as a door opening, is not fitted as distortion (P-17). See [tracking drift](03-architecture/measurement.md#tracking-drift-p-10).

## Clock drift

The DAC and the ADC each count samples with their own clock. If the clocks are separate, they tick at slightly different rates, and the played and recorded signals slide apart over time.

## Input role

What a captured input is for in a take. The measurement mic records the room. The timing mic records on the playback clock, so the measurement mic's samples can be aligned to it (D-19, P-34). The level guard is a mic that only watches the level while the take plays (D-24, D-29). The loopback is the interface's output wired back to one of its inputs. The agreed setup captures the UMIK-1 as measurement mic and the M7 through the AudioBox as timing mic. In the XLR fallback the XLR mic through the AudioBox is the measurement mic and the UMIK-1 can stay as level guard.

## Transfer calibration

Calibrating one mic by comparing it with a calibrated mic at the same spot.

## Calibration file

The UMIK-1's calibration file from miniDSP, one for each serial number and angle: how many dB the mic reads above a perfect mic at each frequency, with a sensitivity factor for absolute [SPL](#spl). The upright mic uses its 90° file (P-16). The level curve corrects relative level only; absolute SPL also needs the sensitivity.

## SPL

Sound pressure level: how loud the sound is at a point, in decibels on an absolute scale.

## Full scale

The largest sample value a digital signal can hold. Anything larger is cut off. With fixed analog gain, full scale sets the loudest sound the system can make.

## True peak

The highest point of the waveform reconstructed from the digital samples. It can fall between samples and exceed the highest stored sample. The playback check compares it with full scale (P-35).

## Headroom

The gap between a signal's peaks and [full scale](#full-scale). Leave enough of it in uncorrected music for the largest boost allowed and for peak growth (P-01, P-40). Claude notes that a filter can also raise peaks by changing timing even if it boosts no frequency (P-36).

## dBFS

Decibels relative to full scale. 0 dBFS is full scale, and every level below it is a negative number. In this project a level in dBFS is an RMS level unless it is called a peak.

## RMS level

A measure of a signal's average power over a stretch of time, as opposed to its highest peak. RMS stands for root mean square: square the samples, average them, take the square root. A steady tone whose peaks touch full scale has an RMS level of −3 dBFS. Music that peaks at full scale usually has an RMS level of about −10 to −20 dBFS.

## Clipping

What happens when a signal asks for more than full scale: every sample beyond it is cut off at the largest value. The flattened peaks add distortion. A rare, short clip is usually hard to hear.

## Limiter

A stage that turns the gain down when the signal gets too loud. A hard ceiling is the simplest form: it cuts every sample off at a fixed value.

## Crossover

The part of a speaker that splits the signal between its drivers, and the frequency where it does so. The Rokit sends sound below 2.6 kHz to the woofer, the large driver, and sound above it to the tweeter, the small driver for high sounds.

## Time constant

How quickly something follows a change. After one time constant it has covered about 63% of the way to its new value, and after three about 95%. A tweeter's voice coil, the wire that carries the signal, has a time constant of roughly a second for heating and cooling.

## Running average

An average that is updated as the signal goes by. The first-order kind used here moves a fixed fraction of the way towards the present value at each sample. Its time constant says how far back it looks. With a time constant of 0.8 s it follows power roughly as a tweeter's coil temperature does.

## Playback history

Where each speaker's running averages stand after everything it has played in a session, kept separately for the left and the right speaker. It starts cold, at zero. The pre-check carries on from it, so sounds played one after another are judged as one sequence, and it falls during a rest. Only what actually plays is added to it: checking a sound, or refusing one, leaves it as it was.

## Exclusive access

A program opens an audio device so that the operating system refuses every other program that tries to play to it. On macOS this is Core Audio's "hog mode". Windows calls it WASAPI exclusive mode. On Linux, a raw ALSA hardware device works this way.

## Agent

An AI program that operates the computer.

## Remote Control

A Claude Code feature for watching and answering a session from a phone.

## NaN and infinity

Computers store numbers with a few special values. NaN means "not a number". It comes from undefined arithmetic such as dividing zero by zero. Infinity comes from a result too large to store. Any arithmetic with a NaN gives NaN again, so one such value can spread through every later calculation.

## Schroeder frequency

The frequency below which a room's sound is dominated by separate room modes, the standing waves that make some bass notes ring. Above it, so many reflections overlap that the sound field is more even. A common estimate is `2000 × sqrt(T60 / V)`, with `T60` the reverberation time in seconds and `V` the room volume in cubic metres. The reverberation time is how long a sound takes to fade by 60 dB after it stops. For example, a 40 m³ room with a reverberation time of 0.4 s gives about 200 Hz. It can also be measured in the room.

## Equal-loudness contour

A measured curve showing how much sound pressure each frequency needs in order to sound equally loud. The ear is most sensitive around 2 to 5 kHz. The curves change shape with loudness. Standardised as ISO 226.

## Auditory band

One of the overlapping frequency bands the ear resolves sound into. Its width is the equivalent rectangular bandwidth (ERB) measured by Glasberg and Moore: `24.7 × (4.37 f / 1000 + 1)` Hz at centre frequency `f`, about 27 Hz at 20 Hz, 133 Hz at 1 kHz and 2.2 kHz at 20 kHz. The auditory-band error weighting places one band per ERB from 20 Hz to 20 kHz, 41 bands at 48 kHz, and counts the error in each band relative to the target's energy in that band (Q-10).

## Masking

A loud sound can hide a quieter sound close to it in frequency and time. A small playback error may be inaudible during a cymbal crash and audible under a solo flute.

## Bass roll-off

How a speaker's level falls below the lowest frequencies it can make, over about an octave for the Rokits. The target follows the speakers' own roll-off, measured from the close-up recordings of each woofer and port, and is flat above it (P-41, D-03). In code, a `BassRolloff`: a minimum-phase filter with that level. See [near-field measurement](03-architecture/measurement.md#near-field-measurement).

## Repeatability floor

The difference between two recordings of the same signal with nothing changed. It comes from noise and room drift and shows how well the recordings can resolve a change under those conditions.

## Take manifest

The list, kept in the repository, of every recorded take: its file name and checksum, mic position, level, day, stimulus, and whether it belongs to training, validation or the locked test. The recordings themselves are kept outside the repository. See [ADR 0004](docs/adr/0004-recordings-and-training-runs.md).

## Take plan

The list of takes a collection session records, in order, each with the take ID, stimulus, level, mic position, day and portion that the [take manifest](#take-manifest) will hold for it. The agent runs it with `speaker-correction collect`, at one mic position at a time. See [unattended collection](03-architecture/measurement.md#moving-the-mics-p-25).

## Wake step

What plays in front of every take so that both speakers are out of standby when it starts: a short, quiet wake signal on both speakers, a wait, and the same signal on each speaker alone, which the UMIK-1 must hear above an awake threshold. The take's analysis span starts after it. See [moving the mics](03-architecture/measurement.md#moving-the-mics-p-25).

## Job runner

A small program on the Linux desktop that serves the queue of training and simulation experiments on the GPU, one job at a time, outside the agents' sandboxes, and commits each result. See [ADR 0004](docs/adr/0004-recordings-and-training-runs.md).

## Quiet reservation

What a collection session holds on the MacBook so that nothing trains while a take is recorded. While it is held no experiment starts, and it cannot be taken while one runs. Only the session's own release ends it. See [ADR 0004](docs/adr/0004-recordings-and-training-runs.md) and [the job runner doc](docs/agents/job-runner.md#quiet-during-a-collection-session).

## Runner pause

What a collection session holds on the desktop so that the [job runner](#job-runner) trains nothing while a take is recorded. Taking it stops the job running, which stays pending, and succeeds only once no experiment runs. Several sessions can hold it at once; each releases only its own hold, and it never expires. See [the job runner doc](docs/agents/job-runner.md#pausing-the-runner-for-a-collection-session).

## Desktop pause

What a collection session holds on the desktop as a whole: the [runner pause](#runner-pause) and Sandcastle's pause, taken by one command over SSH and released by one. It succeeds only once both are confirmed, and reports each worker as acquired (paused by this session), already paused or failed. The release undoes only what the session acquired. See [the Sandcastle doc](docs/agents/sandcastle.md#pausing-the-whole-desktop).

## Session admission

The check a collection session passes before its first take, supervised or unattended: it takes the MacBook's [quiet reservation](#quiet-reservation) and the [desktop pause](#desktop-pause), and records each worker's state. Nothing plays until both desktop workers are confirmed paused, or William explicitly verifies desktop quiet; otherwise the agent asks William a question naming each unconfirmed service. See [unattended collection](03-architecture/measurement.md#moving-the-mics-p-25).

## Session end

How a collection session lets both machines go back to work once playback and capture have ended: the [desktop pause](#desktop-pause) is resumed for what the session holds, and the MacBook's [quiet reservation](#quiet-reservation) is released. A session ends completed (its plan done), cancelled or failed; a mic move or a latched stop does not end it. A worker paused before the session stays paused. A worker that does not resume is named and stays recorded as held, and the end is run again once it is fixed. See [unattended collection](03-architecture/measurement.md#moving-the-mics-p-25).

## Playback gain

How loud the mic hears what is played: the mic's calibrated level in dB [SPL](#spl) minus the level of the signal sent to the speakers in [dBFS](#dbfs), over the same stretch of time. It is the sound level the same signal would make at 0 dBFS, so it stays put when the playback level changes, as long as the speakers stay below their [limiter](#limiter). The stop rule's expected ranges are ranges of it. See [the stop rule](rig/stop-rule.md).

## Expected range

The lowest and highest [playback gain](#playback-gain) the stop rule accepts for one kind of stimulus, choice of speakers and set of positions, read off supervised takes during commissioning. A level outside it stops playback (D-29, P-35). See [the stop rule](rig/stop-rule.md).
