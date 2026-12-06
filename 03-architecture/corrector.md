# The corrector

The [corrector](../GLOSSARY.md#corrector) is the whole program that runs on the connected computer for the proof of concept (D-11). Its linear filters and neural networks take two music channels and send two altered channels to the DAC, the device that turns digital samples into analog audio.

The [forward model](../GLOSSARY.md#forward-model) simulates the speakers and room during training only.

## Structure

William and Claude agree on Claude's order (D-14).

| Stage | Signal path |
|---|---|
| Linear room correction | Four filters: left-to-left, right-to-right and the two cross paths. They take the inputs after digital volume and preference EQ (D-21, D-03). |
| Neural driver correction | One stage per speaker acts on the full signal for that speaker, including cross-feed. Add its correction to that signal and send the result to the DAC. |

Train both stages together (D-04). At these levels, air and the room are linear. Nonlinear behaviour can come from inside a speaker: its driver, amplifier, limiter or port. The other channel matters to a speaker only through the cross-fed signal it receives. The neural stage sees that signal, which meets William's aim for each channel to know what the other is doing. The cap applies to the linear filters. A joint network could create nonlinear cross-feed and would need a cap inside the network.

The two Rokits are the same model. Use one network with [shared weights](../GLOSSARY.md#shared-weights) (D-30). Both speakers go through it separately, each with its own signal and memory. During training, errors from both speakers adjust the same weights. This halves what has to be learned and doubles the data for it. The linear filters stay separate per speaker and per path. They still correct linear differences between the units.

William's split test uses two runs from the same trained shared network (P-29). Give each speaker its own copy in one run. Keep the weights shared in the other run, the control. Train both for the same number of steps. Keep the split only if it beats the control on [validation data](training.md#held-out-data) by more than the repeatability floor. William reads that gain as a sign that the shared weights were compromising between the two speakers. If both runs improve equally, the extra training explains the gain.

Learn one gain number per speaker (P-30). Multiply the input by it and divide the output by it. The rear volume knobs can differ, so the same digital level can drive the speakers at different real levels. The gain lets the shared network work at each speaker's real drive level.

William's joint module is the fallback. It sees both raw channels and both corrected channels. Claude withdrew the simulation comparison. A simulator built with a linear room and independent speakers would favour the agreed order from the start. Run the [sum test](../GLOSSARY.md#sum-test) on real recordings (D-16, Q-25). If the recording of both matches the sum of the solo recordings within the noise floor for the sum test, there is no joint effect for the module to learn at that level of measurement. If the difference is reproducibly larger after timing and capture checks, add William's module. Claude proposes repeated, interleaved takes and an allowance for noise from all three recordings (D-16).

## Linear part

The filters handle all [linear effects](../GLOSSARY.md#linear) (D-17). These include reflections, room modes (frequencies that ring in the room), time alignment, interference between the speakers and linear active room treatment, which uses powered equipment to reduce room effects. The neural networks handle nonlinear effects.

Tune filter length and smoothing on validation data for both systems under the same delay and output limits (P-32). Use the same forward model. Compare with a simple polynomial stage and with the linear filters frozen to see where any gain comes from. Fit the linear-only baseline on its own. Joint training can change the filters to suit the network (P-32).

Claude proposes what smoothing means here: a charge on each tap's square that is zero at the target's moment and grows with the square of the distance from it, to its full size at both ends of the filter. It acts as a soft window. It shortens the filter where length gains little, and so smooths the frequency response, as a shorter window does. The charge is relative to the mic signal's energy, like the regularisation. Both are quadratic, so the fit stays regularised least squares (P-05). The baseline fits every candidate lookback and smoothing afresh and keeps the one with the lowest validation error. Fitted filters cannot be changed in place, so joint training changes only its own copy.

The filter has two lengths, set independently (D-07):

| Length | Purpose | Cost | Starting value |
|---|---|---|---|
| Lookback | Cancel what the room does after the sound has left the speaker | Compute only | 500 ms × 48,000 samples per second = 24,000 taps (proposed) |
| Lookahead | Correct phase that is not minimum phase | Latency in real time | 250 ms for files processed ahead of time (D-33) |

One time convention holds for every lookahead, so a lookahead sweep (Q-28) compares like with like. The target is the input delayed by the travel time plus the lookahead ([Target](training.md#target)). Each tap sits at an offset from the target's moment: the lookahead's taps at future offsets, before it, and the lookback's at past offsets, after it. Each length is given in milliseconds and counted in whole samples at the run's sample rate, and the fit reports both in samples. Changing the lookahead leaves the past offsets where they were. Fitting and scoring count every sample of the signal, starting from silence; before the target's delay the target is silence.

Room modes in the bass can ring for hundreds of milliseconds in a domestic room. That makes 500 ms a starting value. To cancel a ring, the filter must still be acting while it rings.

William says long lookahead may turn out to be unnecessary. Start generously because the files are processed ahead of time (P-24, D-33). William accepted Claude’s suggestion to start with 250 ms. A filter 500 ms long in total can then reach 250 ms either side. Train at several lookahead values and plot validation error against lookahead (Q-28). Choose the real-time limit when real-time playback is built.

How much lookahead buys what:

- A few milliseconds corrects crossover phase in the midrange and treble.
- Tens of milliseconds or more are needed to correct phase in the bass.

An [all-pass filter](../GLOSSARY.md#all-pass-filter) changes timing by frequency while leaving levels alone. The linear filters have free [taps](../GLOSSARY.md#tap), so they can take any linear shape their length allows, including all-pass behaviour. The optimiser can find that behaviour when it lowers the loss. For example, it could shift one speaker's phase where left and right cancel at the seat. The existing linear filters can do this on their own. Exact phase correction can require [lookahead](../GLOSSARY.md#lookback-and-lookahead) (D-33, Q-28). A fix for cancellation between speakers holds where their path difference stays stable relative to the wavelength across the volume. This limits the fix mainly to low frequencies. Cancellation between the woofer and tweeter inside one speaker is beyond this control because both share one input. See [Positions](measurement.md#positions).

## Neural part

### What it has to model

A driver's distortion comes from its physical state at each instant: where the cone is, how fast it is moving, and how much current is in the coil. The motor gets weaker and the suspension gets stiffer as the cone moves away from rest.

That state depends on the recent signal. A woofer's own resonance dies out within tens of milliseconds. The long tail of the room is linear and comes after the driver, so the linear filter owns it.

[goal.md](../01-idea/goal.md) lists the other places a network might beat a linear filter.

### Inputs

- **The signal, in calibrated units.** With fixed analog gain (D-21), a given sample value sent to the interface always gives the same voltage at the speaker input. See [signal-chain.md](../01-idea/signal-chain.md#level).
- **A running average of recent output power**, as a stand-in for voice-coil temperature. Heating changes over seconds to minutes, which is too slow to cover with context.

### Context

About 10 to 100 ms is expected to be enough for the driver. At 48 kHz that is 500 to 5,000 samples. This is an expectation, to be checked by trying longer contexts.

### Model choice (D-13)

The architecture is chosen by testing every candidate and taking the one that performs best. Compute is measured and recorded for each, and does not restrict the comparison. Whether the winner can run in real time on the target hardware is a separate, later question.

| Candidate | What it is | What to expect |
|---|---|---|
| TCN | Stacked dilated convolutions with activations between them | Fixed weights per time offset, like the physics. Cheap. |
| GRU or LSTM | Recurrent network carrying a state vector | Has a state, as the driver does. Cheap. |
| Transformer over samples | Attention over a window of past samples | Most flexible. Most expensive. |
| Physical driver model | A few learned curves inside the known equations of a driver | Needs the least data. Least "learn it from data". |

All of these use the past. They differ in how:

- A convolution gives each time offset a fixed weight. The sample from 4 ms ago always counts the same.
- A recurrent network folds the past into a state and updates it by a fixed rule.
- Attention recomputes, at every step, which past samples to weight, based on their content.

A room and a driver follow the first two patterns. A reflection off a wall arrives after the same delay and at the same strength whatever is playing. The driver's next state follows from its current state by the same law every time. Attention can learn such fixed patterns, and has to spend capacity to do so. The one place where content could matter is predicting the upcoming signal when lookahead is short (hypothesis H4 in [goal.md](../01-idea/goal.md)).

Claude proposes starting with a small network. The polynomial comparison is part of P-32. Use learning curves, which show how validation error changes with more data or training, to decide whether to grow the network. The expectation above is a prediction. D-13 says the test decides.

A transformer can represent a convolution when its attention depends only on relative position. A GRU is not a special case of a transformer: it carries state over unbounded time, while a transformer sees a fixed window.

### How accurate it must be

Driver distortion is small: around 40 to 60 dB below the music at normal levels (A-02). A network that tries to cancel it must be accurate to well below that level. A network that is wrong by more than the distortion it targets makes the sound worse. This is the main risk of the neural part (see [risks.md](../05-plan/risks.md)).

## Cross-feed and the stereo image

The corrector has four signal paths. Left in goes to left out and right in goes to right out. The two cross paths are left in to right out and right in to left out. Feed the corrector left-only music and read its right output. Whatever appears there is [cross-feed](../GLOSSARY.md#cross-feed). Reverse left and right to check the other path. Both measurements use the corrector's digital outputs (D-18). Enforce the cap on the linear filters. The per-speaker neural stage receives only its own speaker's signal, with any cross-feed already in it (D-14). See [enforce during training](cross-feed-cap.md#enforce-during-training).

One mic measures pressure at a point. The same pressure can come from one speaker or from both. Two ears can hear a guitar being pulled towards the centre even when the pressure at the mic matches the target.

William and Claude reaffirmed that cross-feed is measured at the corrector's output and the bass is exempt (D-18). William notes that bass is often mono. The limits must come from published hearing data or the physics of the setup, following D-12. William pointed out that the retired charge needed a cutoff, a slope and a weight (R-20).

The cap replaces the charge (D-18, D-25, D-26). The numerical limits are tested under P-19. A weight would set an exchange rate between accuracy of tone and accuracy of direction. Claude knows of no published exchange rate. The proposed cap comes from the [minimum audible angle](../GLOSSARY.md#minimum-audible-angle) and published measurements of how the [phantom image](../GLOSSARY.md#phantom-image) moves as the level difference between speakers changes. Set the cap where cross-feed would move a sound placed fully to one side by a just-noticeable angle. Train to minimise mic error within the cap.

No published study gives a clean level below which cross-feed is inaudible for two-speaker stereo. The available numbers are extrapolations. For example, with speakers at ±30°, the standard panning formulas predict that in-phase cross-feed about 30 to 33 dB below the direct channel would shift a sound inward by 1.5°. This combines a formula with a hearing threshold measured under different conditions. William asked for a worked-out method. See [cross-feed cap](cross-feed-cap.md).

The bass exemption stays in place. The research found that listeners could locate isolated bass sounds at 40 Hz in one room and from 31.5 Hz in a room without reflections. Compare runs with and without a bass cap as a check (Q-05). The [precedence effect](../GLOSSARY.md#precedence-effect) means sound arriving later from the other speaker pulls the image less. For a conservative first version, treat all cross-feed as arriving together. See [cross-feed localisation research](../06-research/cross-feed-localization.md).

With several mic positions, the speakers' relative phase at high frequencies can change over a few centimetres. Cancellation at one point can raise the error at another, so the optimiser can back off on its own. Claude expects the main band at risk to run from about 100 Hz to several hundred Hz. The speakers can stay in step across the volume there. Filling a dip from one speaker with sound from the other can reduce mic error and shift the image.

William and Claude agree on an upper limit (D-25): no cross path above about 514 Hz, with a taper from about 257 Hz, for a 30 cm cube at 1.2 m. Cross-feed only helps if the other speaker's sound arrives with the right timing. Moving the head 15 cm to one side changes the path difference by about 17 cm, a quarter of a wavelength at 514 Hz. Above that, a cross-feed tuned for the centre is useless or harmful at the edge of the volume. Above the limit the cross paths are simply not built. William notes this removes noise from the optimisation: fewer free values means fewer ways to fit noise or flukes at the measured points. Claude notes that a cross filter working only below about 500 Hz can run at a much lower sample rate, with far fewer values. The number is recomputed from the measured distance and volume. See [why stop near 514 Hz](cross-feed-cap.md#why-stop-near-514-hz).

The cap number below that limit is uncertain. The agreed order (D-26) is to train three times, first in simulation and then on recordings (Q-05). Use the strictest cap, the loosest cap and no cap. Compare the mic error. If all three are nearly equal, the corrector hardly uses cross-feed in the capped band. The exact number matters little, so use the strictest cap. If the errors differ clearly, the cap costs accuracy. Only then run the five-minute listening test (D-26). The no-cap run also shows where the optimiser puts cross-feed by frequency. If it puts almost none above the upper limit, the argument for D-25 holds.

## Analysing what the network learned

The linear filters and the network are separate. Their contributions are summed, so each can be inspected.

| Probe | What to look at |
|---|---|
| Linear filters | Plot their impulse and frequency responses. These show the correction the filters apply. |
| Scaling test | Feed the network a signal and then the same signal at double level. The part of the output that does not double is nonlinear. |
| Tone test | Feed a pure tone at each frequency and level of interest. Check which harmonics the network adds. Compare them with the measured driver distortion. They should be equal and opposite. |
| Level sweep | See how the network's contribution grows with level. |
| Ablation | Switch the network off. See which frequencies and levels get worse. |

## Time alignment

Done first, before any filter is fitted (D-05). Cross-correlate what was played with what was recorded to get each speaker's travel time to the reference position, then delay the nearer speaker to match. The fitted filter would absorb this delay anyway, but removing it first keeps the filter's taps for the real work. The agreed target uses the first arrival from each speaker at each measurement position and one common lookahead delay. Use the same timing reference for every method (P-33).

On the rig the two reference sweeps at `T0` give it: `uv run speaker-correction speaker-timing --left <take> --right <take>` reads the left speaker's sweep take and the right's through the [take manifest](../GLOSSARY.md#take-manifest). Each take is checked as `sweep_response.extract_sweep_response` checks it: the exact drive its reference makes, the sweep's frames on the playback clock, one speaker alone, nothing missing or clipped. The recording is divided by that exact sweep, so lag 0 of the response is the moment the drive went out on the playback clock, whenever the recording started. `alignment.first_arrival` reads each first arrival from that response, and `alignment.align_speakers` gives the delays. A plain cross-correlation with a log sweep is not enough: its spectrum falls with frequency, so the correlation spreads over hundreds of samples. The command writes `results/real-speaker-timing/result.json` with both take IDs, the sample rate, both first arrivals in samples and seconds, which speaker is nearer (or a tie) and both delays. It prints the `[speaker_timing]` table for the sitting to commit to [`rig/measured.toml`](../rig/measured.toml). The mic it reads (`--role`, the measurement mic by default) must be on the playback clock: the XLR mic, or the timing mic beside the UMIK-1 (`--role timing`). A short reference sweep has no markers to place the UMIK-1 on the playback grid, so the UMIK-1 is refused.
