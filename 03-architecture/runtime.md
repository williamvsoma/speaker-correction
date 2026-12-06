# Runtime

## Latency

```
latency = lookahead + true-peak hold + audio buffer + DAC delay
```

- **Lookahead** starts at 250 ms for the proof of concept, because files are processed ahead of time (D-33, P-24). Q-28 measures how much is needed.
- **True-peak hold** is 64 samples, 1.3 ms at 48 kHz, when the live path applies the true-peak pre-check (P-35, proposed as P-42). The waveform between two samples depends on the 64 samples after them, so a frame is verified only once those have arrived. The Rust core's `TruePeakCheck` holds the stream back by that much (`TRUE_PEAK_DELAY`) and releases only frames that passed. See [the true-peak reference](../runtime/reference/precheck/true-peak/README.md).
- **Audio buffer** is typically 64 to 256 samples, which is 1.3 to 5.3 ms at the agreed 48 kHz sample rate (D-23).
- **Compute time** adds nothing as long as each buffer is processed before the next is due. If compute is too slow, the fix is a larger buffer or a smaller model.

What different uses tolerate:

| Use | Tolerable latency |
|---|---|
| Music | Any |
| Video, with a player that can delay the picture | Any |
| Video, without that | A few tens of milliseconds |
| Games, live instruments | About 10 to 20 ms |

Choose the real-time budget when real-time playback is built (D-33). It depends on which of these uses the corrector must support. A possible answer is two modes: a long-lookahead mode for music and a short one for everything else.

## Compute

Rough estimates at 48 kHz, per speaker. They are for sizing. The FIR estimates use the starting lookback of 500 ms × 48,000 samples per second = 24,000 taps. The duration reflects how long bass can ring in a domestic room.

| Part | Multiply-adds per second | Note |
|---|---|---|
| FIR, 24,000 taps, computed directly | 1.2 billion | |
| FIR, 24,000 taps, fast convolution | Tens of millions | Exact same result as the direct sum |
| TCN, 10 layers, 16 channels | 0.4 billion | |
| GRU, 32 hidden units | 0.3 billion | |
| Transformer over samples, 50 ms context, 2 layers, width 32 | 15 billion | With cached keys and values |

Lookback length affects the FIR row only, and with fast convolution it is cheap. Limiting lookback is not needed for compute reasons at these sizes.

## Hardware

The proof of concept runs as a program on the connected desktop or laptop (D-11). It processes audio before sending it to the interface. A desktop or laptop has far more compute than a small board, so compute is unlikely to limit the proof of concept.

A small computer remains the target for a later physical box (Q-07). The FIR alone runs comfortably on a Raspberry Pi class computer. The TCN or GRU is plausible on one and needs testing. A sample-level transformer would need a GPU or a neural accelerator.

Choose the model on performance first (D-13). Then choose hardware to fit it, or shrink the model to fit the hardware.

### On the computer

For real-time listening, only the corrector plays to the interface (D-28). Music programs play to a virtual audio device, which acts as a software output. The corrector reads from it and plays to the interface. The system volume acts on the virtual output before the corrector. Everything else, such as alert sounds, plays through the computer's own speakers. Any program or system sound that went straight to the interface would bypass both the corrector and that volume control.

How to enforce this was raised by Claude and is to be verified when building:

- The corrector opens the interface with [exclusive access](../GLOSSARY.md#exclusive-access), so the operating system refuses other programs. On macOS this is Core Audio's "hog mode". Windows has WASAPI exclusive mode. On Linux, a raw ALSA hardware device is exclusive.
- The system's default output and alert output are set to devices other than the interface.

If the corrector crashes, the interface then receives silence.

For the research comparison, the corrector processes the files ahead of time (P-24) and never plays in real time. The measurement program alone plays to the interface. It plays the test sounds and the pre-processed files and records the mics. One program still plays to the interface. This is not a problem: it only changes which program the D-28 rule names. The way of enforcing exclusive access still has to be verified when building. See the [build checklist](../05-plan/build-checklist.md#playback-and-routing).

#### The corrector as the virtual device (P-24)

William and Claude agree to run the research comparison on music files processed ahead of time. The corrector does no real-time processing during the comparison. The corrector and the virtual audio device stay separate programs for the proof of concept. Building the corrector as its own virtual device is a possible later step, outside the current plan. This would mean making it an audio driver, the software that presents the device to other programs, processes what they play and passes it to the interface. See [P-24 in the decisions](../docs/adr/decisions.md#agreed).

## Safety

- **The Rokit's limiter.** Stay below the Rokit's built-in [limiter](../GLOSSARY.md#limiter) (D-22). Do not hunt for its threshold. Choose a ceiling: the loudest level wanted plus the corrector's boost margin. Raise the level in small steps and stop at the first sign of limiting or at the ceiling. Use short bursts below 2.6 kHz and music-shaped noise above it (P-28). If limiting shows up first, lower the ceiling (Q-06).
- **Headroom.** At the level check, note the loudest clean peak reached and the loudest music peak wanted. The gap, less the margin for peak growth, sets the boost cap (P-40, Q-09). Reserve enough [headroom](../GLOSSARY.md#headroom) in uncorrected music for both (P-01, P-36). The chosen ceiling stays below the Rokit’s built-in limiter (D-22).
- **Processed files.** Check [true peak](../GLOSSARY.md#true-peak) against full scale (P-35). The playback pre-check refuses files that exceed the peak or sustained limits (P-01, P-24, P-27). If any version fails, regenerate every version of that excerpt at one lower input level and record how many excerpts needed this (P-36). A limiter would add distortion to the comparison. Reconsider it for real-time playback (R-19).
- **Full-scale loudness.** The gain setting is the guard (D-27). At the fixed analog gain, full scale is the loudest the system can play, because the converter cannot output more. A program fault can reach full scale. See the guards below.
- **Hearing.** No measurement plays louder than the chosen ceiling. High-level measurements run with nobody in the room or with hearing protection. The UMIK-1's level reading shows how loud each run is (D-24). For context only, not medical advice: a common occupational guideline allows 85 dBA for eight hours and halves the time for every 3 dB more, which is about 15 minutes at 100 dBA. dBA is sound level weighted to match the ear's lower sensitivity to bass.
- **Low-frequency guard.** The effort penalty can be stricter below the speaker’s usable range.
- **Unattended recording.** An [agent](../GLOSSARY.md#agent) runs data collection while William is out of the room (P-25). The measurement program holds the interface with exclusive access, and the computer's own speakers are muted (P-26). Apply the [stop rule](measurement.md#stop-rule-d-29). Stop on a level outside the expected range or above the ceiling, or on a missing or clipped recording. Keep the stop in force until William or the agent clears it. Test it before the first unattended run (D-29, P-35). Keep all training recordings at or below the ceiling (D-22, D-24). The playback function checks every signal before it plays: its peak against full scale, and its sustained level in the woofer's and the tweeter's range against what the loudest music reaches (P-27). The starting values are in [level limits](level-limits.md) and are agreed until measurements on William's music replace them (P-28, Q-24). See [unattended collection](measurement.md#unattended-collection-run-by-an-agent-p-25-to-p-27-d-29) (N-07).
- **Bypass.** A way to switch the corrector out instantly. Use bypass when reclined (R-15). The Rust core's `Corrector` switches at the next block boundary while the stream stays open; off plays the plain stereo input, delayed by the lookahead. How it lines up with the corrected output: [the bypass reference](../runtime/reference/bypass/README.md).
- **Sustained pre-check at listening time.** The Rust core's `SustainedCheck` judges a candidate span of both speakers' signals against the four sustained limits, carried on from the [playback history](../GLOSSARY.md#playback-history), as the Python playback check does ([the sustained reference](../runtime/reference/precheck/sustained/README.md)). The limits are its input. Examining a span leaves the history as it was; a span becomes eligible for playback only when its passing verdict is admitted, and only then is it added to the history. A rest lets the averages fall. It covers the sustained part of the [check](level-limits.md#the-check) only: the peak and [true peak](../GLOSSARY.md#true-peak) checks, reading the measured limits for a real-device start (#366) and the output check (P-22) are not part of it. Whether the live path applies the pre-check is William's to confirm at plan approval.

### Guarding against an accidental full-scale signal

William asked how to prevent an accidental full-scale signal. These are the guards.

1. **Gain setting (agreed, D-27).** At the fixed gain, digital full scale is itself the hard ceiling. The converter cannot output more. William will set it at a reasonable level and notes it will still be quite loud.
2. **Only the corrector plays to the interface (agreed, D-28).** See [On the computer](#on-the-computer). If the corrector crashes, the interface receives silence.
3. **Output check (agreed, P-22).** Explained below.
4. **True peak on the live path (proposed, P-42).** The coding standard asks every signal produced for playback to be checked against the [level limits](level-limits.md#the-check); the specification asks the real-time corrector only for the output check (P-22). The Rust core's `TruePeakCheck` brings the pre-check's true peak to the live stream. It holds each channel back by 64 frames, so an overshoot between the two frames either side of a block boundary is read from samples on both sides, and reports the span it has verified and the span that passed. A frame is released only once it has passed; from the first refused frame on, both channels are silence until it is reset. A frame passes only if the frames up to it followed by silence also stay at or below full scale, so the cut at a refusal does not ring above full scale; a loud signal, such as a steady tone at 0.88 of full scale (−1.1 dB), can be refused although its own true peak passes. Its peak estimate matches Python's `true_peak` within 1e-9 over any partition into blocks ([the true-peak reference](../runtime/reference/precheck/true-peak/README.md)). It costs about 8 % of one core in a release build. William confirms at plan approval that the live path applies it. It does not check the sustained limits, which are `SustainedCheck`'s (above), and what plays in place of a refused stream is the Core Audio layer's to decide.
5. **Checked test signals (agreed, P-22).** Measurement signals are generated at fixed levels. Their peak is checked before they play. Every generator goes through `fixed_level.prepare_test_signal`: it sets each speaker's channel to the requested [RMS level](../GLOSSARY.md#rms-level) and runs the [pre-check](level-limits.md#the-check) on exactly those samples, from the playback history; a refused signal comes back as `SignalRefused`, naming each limit and its excess. Nothing is clipped to make a signal pass.

A separate software ceiling below full scale is rejected (R-17). If a lower ceiling were needed, turning the gain down does the same job more robustly. A muted start with fade-in is not a guard: with exclusive access a crash already gives silence, and a short fade at start only avoids a click when the corrector starts in the middle of music.

**The output check.** Numerical code, neural networks in particular, can occasionally produce a result that is not a number at all, or is infinite. "Not a number" is called [NaN](../GLOSSARY.md#nan-and-infinity). Dividing zero by zero gives one. In a network with memory, such as a recurrent network, one such value spreads to every later output. Sent to a converter, it can become loud garbage that continues until someone intervenes. A related failure: a network with memory can become unstable and produce loud output that is finite.

The check runs once per block of output. If any value is not finite, or the output is far louder than the input for more than a moment, the corrector switches to the plain uncorrected signal and resets the network's memory. It costs almost nothing, and it cannot alter the signal when all is well. The gain setting does not replace it. The gain makes such a fault bearable; it does not stop it. The Rust core's `Corrector` runs the nonfinite branch on every block: a block with any corrected sample not finite plays the uncorrected signal on both speakers, both residuals and power histories reset, and the next block is corrected again from rest ([the nonfinite reference](../runtime/reference/output-check/nonfinite/README.md)). The loudness branch is not built yet. Its metric, `speaker_correction.runtime_runaway`, compares each speaker's output level with the whole input's, held over the lookahead so that pre-ringing is not read as a fault. Its ratio, duration and quiet-input handling are proposed, pending William's approval, in [the runaway proposal](../results/runtime-output-check/proposal.md) and its `policy.toml`, with evidence from generated signals (`uv run speaker-correction runaway-evidence`).
