status: pending

# Interface flatness: proposed policy

This is Claude's proposal for judging the AudioBox's electrical loopback against A-05: the analysis bands, the magnitude deviation each band may show once one overall gain is removed, the band coverage a verdict needs, and how the report tells a flatness failure from an unusable capture and from a band the loopback cannot assess. A-05 says to loop the interface's output to its input and check that it is flat, but gives no threshold ([assumptions](../04-decisions/assumptions.md)). So the threshold is William's choice.

It is **pending**: nothing in it binds until William approves it. He reads it, changes or accepts each part, removes the `status: pending` line and commits the file as the first step of the loopback sitting (#194), before the first loopback is captured. The take plan (#193) copies the approved values into its commands, and `check_interface_flatness` (#159) is given them explicitly. No code reads this file.

It was written before any loopback was captured: there is no rig data for it to fit. Its numbers come from `rig/interface-flatness-evidence.py`, which builds generated loopback captures and prints every number quoted here (`uv run --locked python rig/interface-flatness-evidence.py`, about 2 s). It plays nothing and reads no rig data. Items 1 to 5 below are the script's.

## In short

| Part | Proposal |
|---|---|
| What is judged | Each route on its own: one output channel wired to one input (left output to input 1, right output to input 2, as the plan names them). |
| Magnitude | The loopback's response from the sweep (the recording divided by the exact sweep that played, as `sweep_response` divides it), power-averaged over a sixth of an octave around each point of a grid of 48 points per octave from 20 Hz to 20 kHz, in dB. |
| One overall gain | The mean of that curve over the grid points from 250 Hz to 4 kHz. It is subtracted once from every band, and reported in dB (capture full scale per drive full scale), not judged. |
| Analysis bands | The repeatability floor's ten octave bands, centred on 31.25 Hz to 16 kHz, the lowest starting at 20 Hz and the highest ending at 20 kHz. |
| Deviation | Per band, the grid point farthest from 0 dB, with its sign and frequency, read on the mean of the route's two repeat takes. |
| Allowed deviation | **±0.5 dB** in the two edge bands (20 to 44.2 Hz and 11.3 to 20 kHz); **±0.25 dB** in the eight bands between (44.2 Hz to 11.3 kHz). A deviation exactly at the limit is within. |
| Assessed band | Every frequency of every point's smoothing window is resolved by the sweep; the noise can raise no point by more than a quarter of the band's limit; the two repeat takes agree within a quarter of the limit at every point. |
| Coverage | `flat` needs all ten bands assessed and within, on both routes. |
| Usable take | No sample of the input at its largest or smallest code, no missing frame, and the saved drive matches its sweep reference. An unusable take gives no reading. |
| Verdict | Per route and overall: `not_flat`, `flat` or `inconclusive` ([below](#how-the-report-tells-the-cases-apart)). |

## What the loopback says, and what it does not

The loopback measures the AudioBox's output converter (DAC), its output stage, the cable, its line input and its input converter (ADC) in series. It cannot split them: a flat loopback is read as both sides flat, and a deviation belongs to the pair.

- **The UMIK-1 is not in it.** In the agreed setup (D-19) the UMIK-1 measures the room through its own converter, which its calibration file covers (P-16). The AudioBox's input carries the timing mic. In the XLR fallback it carries the measurement mic; then its deviation goes into the training recordings, and the corrector would correct it (A-05). That is the case the limits are set for.
- **The output is in every take.** The DAC's response is part of what the corrector sees as the speakers' response, and is corrected with them. That is harmless while it stays the same (D-21). The loopback still matters for it: a deviation there points to a fault, a wrong setting or a resampler in the playback path.
- **The gain is not judged.** The loopback's overall gain depends on the input gain knob and the reference levels, and recordings are scaled by one constant (P-12). It is reported, so the sitting can see the level it captured at.
- **Phase is not judged.** Coupling at the bottom shifts phase well before it changes the level: the model that passes every band below still turns 17° at 20 Hz (item 3). It is the same in every take through the AudioBox, so comparing one input's sweeps with each other for timing (P-34) does not see it. A later issue can judge it if the XLR fallback is taken up.
- **Distortion is not judged here.** `measure_converter_distortion` (#171) reports it from the multitone takes.

## The bands

**Octave bands, 20 Hz to 20 kHz.** They are the bands of the [repeatability floor](../GLOSSARY.md#repeatability-floor) (`repeat_difference.octave_bands`), so the flatness result reads beside it band by band. Ten bands span the UMIK-1's calibrated range, 20 Hz to 20 kHz ([hardware on hand](../06-research/hardware-on-hand.md#minidsp-umik-1-and-macos)), which is what any correction is fitted over. The lowest octave band starts at 22.1 Hz; it is widened to 20 Hz so nothing in the calibrated range is left out. The highest ends at 22.6 kHz; it is cut at 20 kHz, above which nothing is corrected and the converters' own filters roll off.

**The worst point counts, not the band's average.** A dip narrower than an octave would vanish in a band average. Read point by point, a −3 dB dip at 1 kHz with Q 10 reads −2.0 dB and fails its band (item 3).

**A sixth of an octave of smoothing.** Single frequency bins of a measured response scatter with noise. Averaging the power over a sixth of an octave holds that down. It keeps what converters do to the response: coupling roll-offs, filter droop at the top and a shelf all span an octave or more. A narrow feature still shows, at reduced depth (the Q 10 dip above at two thirds of its depth).

**One gain from the middle, 250 Hz to 4 kHz.** These four octaves lie far from both ends, where coupling and the converters' filters act. A roll-off at an end then shows whole in its own band instead of being spread over all ten: two 10 Hz coupling stages move the gain by 0.003 dB and read −1.93 dB in the lowest band (item 3). A broad shelf does move the gain: −0.5 dB from 2 kHz moves it by 0.13 dB and reads +0.13 dB below 1.4 kHz and down to −0.37 dB above. It still fails three bands.

## The allowed deviations

**±0.25 dB from 44.2 Hz to 11.3 kHz.**

- *The maker's figures do not settle it.* The iTwo manual (§6.1) rates the mic preamp at ±3 dB from 10 Hz to 40 kHz and the headphone output at ±1 dB from 20 Hz to 30 kHz. It gives no response for the line input, the line outputs or the converters. A loopback within ±0.25 dB is therefore not promised, and the check is a real one.
- *A quarter of the mic's own tolerance.* miniDSP specifies the UMIK-1's calibration to ±1 dB from 20 to 20 kHz. In the XLR fallback, the interface's deviation adds to the mic's, and a transfer calibration against the UMIK-1 carries the UMIK-1's error too. At ±0.25 dB the interface adds a quarter of that tolerance at worst. As an independent error it raises ±1 dB to ±1.03 dB.
- *The loopback resolves it many times over.* At the planned sweep level the flat loopback reads within 0.0001 dB of flat in every band, and its two repeats agree within 0.0001 dB (item 1). Noise starts to matter only when the sweep is 50 dB lower: at −74 dBFS its bias reaches 0.08 dB (item 2). The limit is set by what the measurement chain may add, not by what the loopback can measure.
- *What it passes and fails* (item 3). Passes: two coupling stages at 3 Hz (−0.19 dB at 20 Hz, −0.04 dB above 44 Hz). Fails: two stages at 10 Hz (−0.43 dB in 44 to 88 Hz), a −0.5 dB shelf from 2 kHz (down to −0.37 dB in 1.4 to 11.3 kHz), a −1 dB dip at 3 kHz with Q 2 (−0.79 dB), and a −3 dB dip at 1 kHz with Q 10 (−2.0 dB).

**±0.5 dB in 20 to 44.2 Hz and 11.3 to 20 kHz.**

- *The converters depart from flat at the ends.* Coupling capacitors at the bottom and the anti-alias and reconstruction filters at the top act there, each on both converters of the loopback.
- *Less rides on the bottom band.* The Rokit is −10 dB at 45 Hz ([hardware on hand](../06-research/hardware-on-hand.md#krk-rokit-5-g3-rp5g3)), and held tones are kept at or above 45 Hz (P-28). At the top, the UMIK-1's file and its 90° mounting carry larger errors than ±0.5 dB.
- *Still half the mic's tolerance.*
- *What it passes and fails* (item 3). Two coupling stages at 5 Hz read −0.53 dB at 20 Hz and fail the lowest band by 0.03 dB; at 3 Hz they pass. A first-order pole at 22 kHz reads −1.01 dB in the top band (−0.94 dB at 20 kHz) and fails it.

**A risk William should weigh.** At 48 kHz the DAC's and ADC's filters are in series, and together they may droop by more than 0.5 dB near 20 kHz. That would fail the top band although nothing is wrong. The result reports it as `not_flat` with the band and its reading, and William decides there and then: accept the band narrowed to 16 kHz (a change to this file, recorded in the result), or treat it as A-05's failure.

**A quarter of the limit for the measurement's own uncertainty.** A band is assessed only when noise and the take-to-take difference are each at most a quarter of its limit (0.0625 dB in the inner bands, 0.125 dB at the edges). A `within` or `exceeds` is then not decided by the measurement's own scatter.

## Usable band coverage

A band is **unassessed**, and gives no verdict, in the first of these that applies:

1. **Not resolved by the sweep.** Some frequency in the smoothing window of one of its points is one the sweep does not resolve (`sweep_response.resolved`: its energy per octave more than 20 dB below its median). A sweep from 20 Hz to 20 kHz leaves the top band unassessed: the division ends at 20 kHz and the band reads −2.76 dB from that alone (item 5). So the plan sweeps from 10 Hz to 22 kHz, beyond both edges by more than the smoothing's half-width (a twelfth of an octave).
2. **Noise.** The noise could raise some point by more than a quarter of the limit. The noise response is the recording's silence before the sweep, as long as the analysed span (the sweep and its tail), divided by the sweep in the same way. At each point the bound is `10 log10(1 + P_noise / P_response)` over the smoothing window. Noise only adds power, so two repeats can agree and both read high. At −84 dBFS the top band reads +0.64 dB of pure noise bias, while the repeats agree within 0.08 dB (item 2). This check is needed as well as the repeats.
3. **Repeats disagree.** The two repeat takes' curves differ by more than a quarter of the limit at some point of the band. This catches what changes between takes: drift, a loose cable, a stray signal.
4. **Too few usable takes.** The route has fewer than two usable takes, so the repeats cannot be compared.

An unassessed band still reports its reading, its noise bound and its repeat difference, for diagnosis, marked as not judged.

**Coverage for a verdict.** `flat` needs all ten bands of the route assessed and within. Nothing is passed on a part of the range.

## How the report tells the cases apart

The report keeps three things apart, at three levels.

**1. Take: `usable` or `unusable`.** A take is unusable, with each reason named, when:

- **clipped**: any sample of the loopback input, anywhere in the take, is at its largest or smallest code (+8 388 607 or −8 388 608 at 24 bits; ±1.0 for floating-point samples), as the stop rule defines it ([stop rule](stop-rule.md#missing-and-clipped-capture));
- **missing**: a frame of the analysed span is absent or not a number, or the device reported an interruption;
- **mismatched**: the saved drive does not match its sweep reference, or the input is not on the playback clock (`SweepWindowError`, `NotOnPlaybackGrid`).

An unusable take gives no reading: no band from it is within, exceeds or unassessed. Clipping has to be read from the samples, because the response does not show it. A loopback driven 24 dB too hot clips 479,769 frames over its two takes, yet after the gain is removed it reads within 0.1 dB of flat in every band (item 4).

**2. Band of a route: `within`, `exceeds` or `unassessed` with its reason.** Each band row gives its edges, its limit, the worst signed deviation and its frequency, the noise bound, the repeat difference and the take IDs it was read from.

**3. Route and overall verdict.**

| Verdict | When |
|---|---|
| `not_flat` | An assessed band exceeds its limit. This is a flatness failure, whatever else is unassessed or unusable. |
| `flat` | All ten bands are assessed and within, from two usable takes. |
| `inconclusive` | Neither: no band exceeds, but a band is unassessed, or the route has fewer than two usable takes. The unassessed bands and the unusable takes are named, each with its reason. |

The overall verdict is `not_flat` if either route is; `flat` only if both are; `inconclusive` otherwise.

`results/rig-interface-flatness/result.json` (#159) keeps every take ID, the unusable ones among them with their reasons, the policy's values and whether this file was approved when the check ran. In the sitting, an `inconclusive` verdict is acted on before the wiring comes apart. For a clipped take, lower the drive or the input gain and take it again. For a missing take, take it again. For a band unassessed for noise, raise the sweep within the pre-check or add a repeat.

## What the plan needs from this

For #193, so that the policy can be applied:

- **The sweep.** 10 Hz to 22 kHz, 10 s, −24 dBFS RMS (the level-limits row for a 10 s sweep, peaks at −21 dBFS), pre-checked like every signal (P-27, P-35). The evidence uses this sweep.
- **The silence before it** at least as long as the sweep and its tail (`sweep_stimulus(..., lead_s=11.5, tail_s=1.0)` for the 10 s sweep), for the noise response.
- **Two repeat takes per route**, nothing changed between them.
- **The line input at its lowest gain.** At the iTwo's reference, 0 dBFS out is +10 dBu, and +10 dBu is the manual's maximum input level at unity gain (given for the mic preamp; there is none for the line input). A sweep peaking at −21 dBFS then reaches the input about 21 dB below that maximum. The evidence assumes noise 100 dB below the input's full scale, 5 dB worse than the converters' rated 105 dB (A-weighted).

## What William decides

1. The bands: octave bands from 20 Hz to 20 kHz, or another set.
2. The limits: ±0.25 dB inside, ±0.5 dB at the two edge bands.
3. The reading: a sixth of an octave of smoothing, the worst point per band, one gain from 250 Hz to 4 kHz.
4. The quarter-limit share for noise and repeat difference.
5. Coverage: all ten bands for `flat`.

What a `not_flat` verdict leads to is not decided here. The options are to measure the interface's response and remove it from recordings through the AudioBox, as the UMIK-1's file is removed, or to change the interface. The sitting reports the verdict, and William decides then.
