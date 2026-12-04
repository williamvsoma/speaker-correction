# Research index

**VERIFIED** means the linked source was read. **REPORTED** means the evidence comes from a secondary source. **NOT FOUND** marks a gap in this search.

## [Prior art](prior-art.md)

- **VERIFIED.** Loudspeaker predistortion, which alters the input to cancel distortion at the output, has been demonstrated with polynomial and neural models.
- **VERIFIED.** Room correction has been tested with several measurement points and with speakers working together. Joint nonlinear and room compensation also has a simulation precedent.
- **NOT FOUND.** A domestic stereo test showing that a neural residual beats a strong linear filter on both unseen music and unseen positions.

## [ISO 226 and error weighting](iso-226.md)

- **VERIFIED.** ISO 226 describes the levels at which isolated tones sound equally loud. Its 2023 update changes the 2003 curves by at most 0.6 dB.
- **VERIFIED.** Listening experiments and masking models address the audibility of errors more directly. Masking is when one sound makes another harder to hear.
- **VERIFIED.** Published differentiable losses can be tested during training. PEAQ provides a reference-based evaluation score, and listening tests can check whether a measured gain matters.

## [Measurement hardware](measurement-hardware.md)

- **VERIFIED.** Two UMIK-1 setups showed about 12 and 26 ppm of clock mismatch, equivalent to about 35 and 75 samples per minute at 48 kHz.
- **VERIFIED.** REW estimates mismatch from markers around a sweep. macOS Drift Correction resamples between devices. **NOT FOUND.** A published sub-sample accuracy bound for long takes on the proposed device pair.
- **VERIFIED.** Individual XLR calibration is available from about €78. A comparison with the UMIK-1 can transfer the magnitude response under controlled conditions.

## [Drift and spatial robustness](drift-and-spatial-robustness.md)

- **VERIFIED.** Repeated impulse responses differ over seconds and minutes. The differences grow at high frequencies and in later reflections.
- **VERIFIED.** A room-correction study tested grid density across a 30 cm cube. Its narrow sweet-spot filter performed worse at positions beyond the design zone.
- **NOT FOUND.** A decay rate or corrected-zone radius that can be assumed for this living room.

## Hardware, localisation and masking

For the current design, see D-18 and D-25 in [decisions.md](../04-decisions/decisions.md#agreed) and the BBC finding in the [second pass](cross-feed-localization.md#second-pass).

- [Hardware on hand](hardware-on-hand.md) — **VERIFIED.** The RP5G3 auto-mutes after 30 minutes, the AudioBox Mix knob at Playback removes direct mic monitoring, and macOS drift correction resamples independently clocked audio.
- [Cross-feed and localisation](cross-feed-localization.md) — **VERIFIED.** Stereo panning and listener tests inform a trial cross-feed cap. **NOT FOUND.** A directly measured threshold for hard-panned leakage in conventional stereo.
- [Masking versus response error](masking-vs-response-error.md) — **VERIFIED.** Coding masks estimate tolerable coding error. PEAQ also measures linear distortion, and listening tests show that broad response peaks can be audible at small levels.
- [Tweeter risk and sustained level](tweeter-sustained-level.md) — **VERIFIED.** A steady in-band tone heats a dome tweeter's voice coil within seconds, and carries about 15 to 30 dB more tweeter-band power than music at the same peak. A log sweep spends 29.5% of its length above 2.6 kHz. **NOT FOUND.** The RP5G3 tweeter rating, limiter threshold, or any tweeter failure statistics.

## Three findings that could change the plan

1. **VERIFIED evidence.** Clock mismatch and changes in the room can both show up as waveform error. First measure the repeatability floor by frequency at fixed positions, using one interface clock or a separately verified clock correction. Keep positions and a later session out of training. [Hardware](measurement-hardware.md), [Drift and spatial results](drift-and-spatial-robustness.md)
2. **VERIFIED evidence and NOT FOUND result.** Predistortion can reduce loudspeaker distortion under specific conditions. Evidence for the project's stereo comparison is still missing. Build the regularised multi-position linear baseline first and measure how much repeatable level-dependent error remains at intended listening levels before fitting the neural residual. [Prior art](prior-art.md)
3. **VERIFIED evidence.** ISO 226 measures equal loudness for isolated tones. Music can mask playback errors. Start with aligned waveform error, test reference-dependent masking as a separate loss, and use level-matched blind listening to check audible benefit. [ISO 226 and error weighting](iso-226.md)
