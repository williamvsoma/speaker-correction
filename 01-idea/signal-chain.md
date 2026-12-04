# Signal chain

## When listening

The corrector is a program on the connected computer for the proof of concept (D-11). Digital volume comes before the corrector (D-21). The audio interface turns the final digital signal into analog audio.

```
source ──> volume ──> preference EQ ──> corrector ──> DAC ──> amp ──> speaker ──> room ──> ears
   s                        x                 u
```

| Name | What it is |
|---|---|
| `s` | The original digital signal from the source |
| `x` | The signal we want the listener to hear: `s` after volume and preference EQ |
| `u` | The signal sent to the DAC, one per speaker |
| `y` | What the mic records at one position |
| `d` | The target for `y`: `x`, delayed |

## Order of the stages

**Preference EQ comes before the corrector (D-03).** The EQ changes `s` into `x`. The corrector's job is then to make the room deliver `x`, whatever `x` is. The corrector never needs to know the preference curve.

For the proof of concept, files are processed ahead of time (P-24). Check each processed file’s peak. A file above full scale is invalid and is not played (P-01). The playback pre-check refuses files that fail (P-27). If any version fails the pre-check, regenerate all versions of the excerpt at the same lower input level and count how many excerpts needed this (P-36). The [effort penalty](../03-architecture/training.md#effort-penalty-how-the-boost-cap-works-p-01) caps boost during training. Reconsider a limiter when real-time playback is built (R-19).

The audio interface plays to two KRK Rokit 5 G3 active monitors. Each has its own amplifier and rear volume knob. Inside each speaker, a crossover splits the signal between the woofer for lower frequencies and the tweeter for higher frequencies. The corrector sends one signal to each speaker. The interface also has mic inputs. William confirmed the interface is a PreSonus AudioBox iTwo and the timing mic is a PreSonus M7 in the twentieth round (Q-19, Q-20). See [hardware on hand](../06-research/hardware-on-hand.md) for background.

## Level

Gain is how much a stage multiplies the signal. Keep the three analog gain knobs fixed from measurement to listening (D-21). One is the interface's main output knob. The other two are on the backs of the speakers. William already leaves those set. Use digital volume before the corrector. Each digital sample sent to the interface then gives the speaker the same input voltage whenever it is played.

Keep the interface output knob at maximum and the rear gain knobs where William set them (P-18). The upper stop is repeatable and needs no tape. The sound level at full scale still needs estimating with the UMIK-1 (Q-06). Keep the level below the Rokit's limiter (D-22). A fault in the corrector can send full scale. The gain setting is the guard, because the converter cannot output more (D-27). Only the corrector plays to the interface (D-28).

The left and right speaker gains do not have to be equal. A mismatch is measured and corrected like any other difference between the speakers. Roughly equal is still better, because correcting a mismatch uses up headroom on one side. What matters is that the gains do not change after measurement and that the [full-scale level](../03-architecture/measurement.md#estimating-the-full-scale-level) is checked at the seat. At maximum volume, uncorrected music leaves room below full scale for the allowed boost and peak growth (P-01, P-40). See P-40 for Claude’s open note on the resulting maximum volume.

William reports no audible increase in hiss with the interface output knob at maximum (P-18).

William also asked about lifespan. A knob that stays put does not wear, and its position does not load the electronics. An accidental full-scale signal can stress the speakers. The gain setting addresses that risk (D-27). The other guards are in [runtime.md](../03-architecture/runtime.md#guarding-against-an-accidental-full-scale-signal).

A small knob error is tolerable. A 0.5 dB gain error after measurement changes the overall level of the linear correction. A 0.5 dB gain error is about 6%. The leftover distortion is roughly that error times one for second-order distortion and times two for third-order distortion. These are terms that grow with the square and cube of signal level. This gives about 18 to 24 dB of cancellation for an otherwise accurate correction. Published lab results are 10 to 20 dB. See [prior art](../06-research/prior-art.md).

Two ideas can be revisited if analog gain ever varies. One gives the network a repeatable knob setting and needs recordings at each setting (R-21). The other reuses the trained corrector by multiplying the input by the gain ratio and dividing the output by it. It assumes the knob changes only gain (R-22, A-11).

William confirmed that the interface's Mix knob stays fully at Playback. This keeps the mic inputs out of the speaker signal.

[Sound pressure level (SPL)](../02-concepts/glossary.md#spl) is used for calibration only. There is no mic while listening. During calibration, a mic reading shows how loud a digital sample is at the seat. This feeds the loudness-based error weighting and safety limits.

## When measuring

```
x ──> corrector (or none) ──> DAC ──> amp ──> speaker ──> room ──> mic ──> ADC ──> y
```

The mic, its preamp and the ADC are part of this loop. Their colouration and delay end up in `y`. If they are not calibrated out, the corrector will "correct" the microphone (A-05, N-01).
