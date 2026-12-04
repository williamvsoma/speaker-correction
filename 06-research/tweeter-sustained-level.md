# Tweeter risk and sustained level

This note checks four claims made from memory about test signals and the RP5G3 tweeter. The owner doubted that a limit on sustained level was needed. The claims were:

- **(a)** A fixed analogue gain bounds the peak level, not the kind of signal.
- **(b)** Music peaking at full scale averages 10 to 20 dB below its peaks. A full-scale sine averages 3 dB below its peak. So the sine delivers roughly 7 to 17 dB more continuous power.
- **(c)** A sustained tone in the tweeter's range is a common way to damage a tweeter, because a tweeter tolerates much less continuous power than a woofer.
- **(d)** So the plan should limit sustained level as well as peak level, with a stricter limit above the 2.6 kHz crossover.

**VERIFIED** means the source was opened and read. **REPORTED** means a secondary source quotes it. **NOT FOUND** marks a gap. **Project inference** marks my own reasoning or arithmetic. Anything labelled that way is not a sourced fact.

Sources I could not read in full are named in the last section. Nothing is cited from a search snippet alone.

## Verdicts in brief

| Claim | Verdict |
|---|---|
| (a) Fixed gain bounds peak, not signal type | **Right.** It is true by definition. |
| (b) Sine gives 7 to 17 dB more power than music | **Right in size, understated for the tweeter band.** The range depends on how compressed the music is. In the band above 2.6 kHz the gap is larger. See Q3. |
| (c) Sustained tone is a common way to damage a tweeter | **Supported in kind, overstated as "common".** Several manufacturer and measurement sources warn about it. I found no failure statistics. Whether it applies to the RP5G3 depends on numbers KRK does not publish. |
| (d) Limit sustained level, stricter above the crossover | **Justified as cheap insurance, not as a proven need.** The reason is unattended running. See the last section. |

## Q1. Is (c) established?

- **VERIFIED.** EAW's application note names two common driver failures. Thermal failure is when the signal's heating exceeds what the voice coil can take. Excursion failure is when the cone or dome is pushed past its limits. The note says RMS level represents heating capacity, and peak level matters for excursion. [EAW, Understanding Loudspeaker Power Handling, p. 1](https://eaw.com/wp-content/uploads/2020/12/Power_Handling.pdf). The note is dated June 1997 in its footer. It is a manufacturer's note, not a standard.
- **VERIFIED.** Rane Note 135 says many loudspeakers are not designed to reproduce full-power sine waves or pink noise for extended periods, and sometimes not even for short ones. It says this is especially true of multi-way systems, which are built for music and speech. It puts a sine's crest factor at 3 dB and music's at 12 to 20 dB. [Rane Note 135, Setting Sound System Level Controls](https://www.ranecommercial.com/legacy/note135.html)
- **VERIFIED.** Rod Elliott's article says a tweeter's voice coil has little thermal mass and little airflow, so it heats quickly. He says the damage mechanism is excess continuous power, not the waveform itself. He puts the long-term average power most tweeters can take at about 10 W and says many struggle at that. These are his estimates, not test data. [Elliott, Why Do Tweeters Blow When Amplifiers Distort?](https://sound-au.com/tweeters.htm)
- **VERIFIED.** Room EQ Wizard (REW) help says its long sweeps raise the risk of overheating a tweeter. It warns that white noise and the J-test signal can damage tweeters. [REW, Making Measurements](https://www.roomeqwizard.com/help/help_en-GB/html/makingmeasurements.html), [REW, Signal Generator](https://www.roomeqwizard.com/help/help_en-GB/html/siggen.html)
- **VERIFIED.** IEC 60268-5 has a rated sinusoidal voltage and power characteristic. Audio Precision's summary lists its test duration as 1 hour. This confirms that the standard treats a steady sine as its own, separate stress case. [Audio Precision and GRAS note, p. 32](https://forums.melaudia.net/attachment.php?aid=33848). I opened only a preview of the standard itself, which lists the clause titles but not the test text. [IEC 60268-5:2003 preview](https://www.ateaudio.de/assets/info_iec60268-5_ed3.0_en.pdf)
- **NOT FOUND.** Any count or survey of how tweeters actually fail. "Common" rests on manufacturer cautions and forum reports, not on failure data.

### How fast can a dome tweeter overheat?

- **VERIFIED.** Peter Chapman of Bang & Olufsen built thermal protection into an active speaker. He gives the tweeter's voice-coil thermal time constant as 0.8 s. The tweeter had a copper coil, a neodymium magnet and ferrofluid in the gap. After a heat spike the coil temperature falls rapidly. [Chapman, AES preprint 5112, section 5.2.4](https://pcsound.dk/wp-content/uploads/2024/02/AES_paper_2000_5112.pdf)
- **VERIFIED.** In the same paper, the midrange and tweeter were the drivers that most often triggered gain reduction, because of their short time constants. A track containing a swept square wave sent about 120 W to the tweeter for several seconds at full volume. Gain reduction was set to start at about 125 °C of coil temperature. The copper coil could run to 200 °C. The neodymium magnet starts losing flux above roughly 90 °C. [Chapman, section 5.2](https://pcsound.dk/wp-content/uploads/2024/02/AES_paper_2000_5112.pdf)
- **VERIFIED.** The same paper's bass driver has a 7.4 s voice-coil constant, a 19.2 s gap constant and a 3240 s magnet constant. These are for a woofer, not a tweeter. They show that a second, much slower heating stage exists in a driver's structure. [Chapman, section 5.1.1.1](https://pcsound.dk/wp-content/uploads/2024/02/AES_paper_2000_5112.pdf)
- **VERIFIED.** A magazine article on dome tweeters says the coil withstands only a few watts and its thermal time constant is around a second. It says ferrofluid can triple that constant. [Inner Magazines, Tweeters, tweeters](https://www.inner-magazines.com/audiophilia/tweeters-tweeters/)
- **VERIFIED.** REW's author, John Mulcahy, says on a forum that a 256k sweep lasts about 5.5 s. He says it would take a very loud signal to overheat a tweeter in under 2 s. He says a longer sweep, 16 times as long, could overheat one if loud. This is a single expert's forum post, not a test. [AVNirvana, Can sweeps damage tweeters?](https://www.avnirvana.com/threads/can-sweeps-damage-tweeters.12902/)
- **VERIFIED.** The B&O speaker's amplifiers could deliver far more than its drivers' rated noise power. Its tweeter was rated 6 W, and its bass and midrange 39 W and 21 W. Chapman concludes that playing very loud even for a short period would burn some or all of the drive units without protection. [Chapman, sections 3 and 4](https://pcsound.dk/wp-content/uploads/2024/02/AES_paper_2000_5112.pdf)

**Answer.** The sources agree on the order of magnitude, not on a number. The voice coil of a dome tweeter reaches most of its final temperature within a few seconds. A tweeter driven well above its rating can overheat within seconds. **Project inference:** at a power near its rating the coil settles within roughly 3 to 10 s (a few time constants of 0.8 s to about 2.4 s). A slower rise in the magnet and frame then follows, over tens of seconds to minutes. The slow-stage numbers come from a woofer, so for a tweeter that part is a guess.

The ferrofluid caveat matters. I could not find out whether the RP5G3 tweeter has ferrofluid, a copper or aluminium coil, or a neodymium magnet. KRK does not say.

## Q2. Typical long-term power of a 1-inch dome, and whether the active design makes it safe

- **VERIFIED.** The RP5G3 has Class AB amplifiers. They are 30 W for the woofer and 20 W for the tweeter. The crossover is at 2.6 kHz. [KRK info sheet](https://cdn.shopify.com/s/files/1/0566/0809/6342/files/KRK-ROKIT-Powered-Generation-3-Series-Info-Sheet.pdf?v=1708098409), already recorded in [Hardware on hand](hardware-on-hand.md).
- **VERIFIED.** Typical figures vary by how they are defined.
  - Elliott puts the long-term average a typical tweeter can take at about 10 W, and says a tweeter in a 100 W "system power" speaker sees at most about 5 W at full undistorted output. [Elliott](https://sound-au.com/tweeters.htm)
  - The B&O 25 mm tweeter was rated 6 W rated noise power. [Chapman, section 3](https://pcsound.dk/wp-content/uploads/2024/02/AES_paper_2000_5112.pdf)
  - Datasheets for premium 1-inch domes quote far bigger numbers. A Scan-Speak datasheet example lists 150 W for the 100-hour noise test and 460 W long-term maximum. Scan-Speak says the figures describe the tweeter together with a 2.5 kHz second-order high-pass filter, not the tweeter alone. The power is counted at the filter input, so the tweeter itself dissipates a fraction of it. [Scan-Speak Technote 02, pp. 2–3](https://www.scan-speak.dk/datasheet/tech/Scan-Speak_Technote02_Powertest.pdf)
  - The SEAS 27TFC/T 1-inch dome is quoted at 150 W long-term with a 2.5 kHz second-order filter and 89 dB sensitivity at 2.83 V and 1 m. [audioXpress test bench](https://audioxpress.com/article/test-bench-the-27tfc-t-1-soft-dome-tweeter-from-the-seas-prestige-titan-line)
- **Project inference.** Datasheet watts for filtered pass-band noise are not comparable with the 20 W that an active amplifier sends straight to the tweeter. The comparable figure is the power the tweeter itself dissipates. That is probably several watts to low tens of watts for a 1-inch dome. This is why Elliott's and Chapman's small figures sit beside the datasheets' large ones. A 20 W amplifier on a 1-inch dome is therefore in the zone where a steady in-band tone could exceed the long-term rating. The data are too loose to say it would.
- **Project inference.** A rough illustration of the levels involved, using the SEAS 89 dB figure as a stand-in because the RP5G3 tweeter's sensitivity is not published. A full-scale in-band sine peaking at 95 dB SPL at 1.25 m would need about 3 W. The 89 dB figure is for roughly 1 W. At 100 dB it would need about 10 W. At 105 dB it would need more than the 20 W amplifier can give, so the amplifier or limiter would clip first. This ignores room gain and assumes free-field spreading. It suggests that the top of the plan's level range, with a steady tone, could put a typical tweeter near or above its long-term rating.
- **VERIFIED.** KRK describes precision limiters matched to the amplifiers in every Rokit, designed to keep sound free of distortion and balanced. It gives no thresholds, times or protection claims for the drivers. [KRK info sheet, p. 3](https://cdn.shopify.com/s/files/1/0566/0809/6342/files/KRK-ROKIT-Powered-Generation-3-Series-Info-Sheet.pdf?v=1708098409#page=3)
- **VERIFIED.** The KRK manual's troubleshooting page says direct sunlight, a hot room with poor airflow, or excessive use at maximum levels may put the unit into thermal protection. It says to switch off and let it cool. The text describes the unit, not the drivers, and says nothing about a tweeter. [KRK manual, PDF p. 7](https://cdn.shopify.com/s/files/1/0566/0809/6342/files/KRK-ROKIT-Powered-Generation-3-Series-Manual--EN-FR-ES.pdf?v=1708098408#page=7)
- **VERIFIED.** Ryan MacEvoy McCullough opened an RP5G3. He infers from a schematic of a different model (the G2 Rokit 6) that the limiter is a single transistor after the input buffer, running at all times. He says it takes signal off even at low levels. He does not say whether it is a peak, RMS or thermal limiter, and gives no thresholds. In a reply he says removing it leaves the voice coils more exposed to damage. His circuit reading is an inference from another model's schematic. [McCullough, Rokit 5 G3 limiter and stand-by mute removal](https://windowpaneaudio.wordpress.com/2019/05/09/rokit-5-g3-limiter-and-stand-by-mute-removal/)
- **Project inference.** Nothing I read shows the G3 limiter tracks voice-coil temperature. A simple transistor shunt, as McCullough describes, works on instantaneous level. It would bound peaks but not heating. Chapman's speaker needed a heat model and per-band gain reduction to be safe. The RP5G3 limiter, as far as published, is not that.
- **VERIFIED.** The active-speaker idea of "amplifier sized to the driver" is not guaranteed. Chapman describes active designs where the amplifier far exceeds the driver's long-term rating, to avoid clipping. In that case the protection has to do the work. [Chapman, sections 2 and 3](https://pcsound.dk/wp-content/uploads/2024/02/AES_paper_2000_5112.pdf)
- **NOT FOUND.** KRK's tweeter long-term rating, its coil and magnet construction, its sensitivity, and any statement of limiter threshold or timing. No independent report of an RP5G3 tweeter failing from a test tone, and none showing the limiter preventing it.

## Q3. How much music power is above about 2.6 kHz, and how large is the peak-to-average gap?

### Share of power above the crossover

| Source and basis | Share above the crossover |
|---|---|
| Pink noise, 20 Hz to 20 kHz (**Project inference**, my arithmetic: log(20000/2600) divided by log(1000)) | about 30% |
| Elliott's chart for "typical" music, 3 kHz crossover. He calls the figure approximate. [Elliott](https://sound-au.com/tweeters.htm) | about 15% |
| Mean spectrum of 12,345 popular tracks, my integration of the paper's fitted curve, 2.6 kHz to 15.7 kHz out of 94 Hz to 15.7 kHz (**Project inference**) | about 5% |

- **VERIFIED.** Elowsson and Friberg measured the long-term average spectrum of 12,345 popular tracks. Their fitted curve for 94 Hz to 15.7 kHz falls at about 5.0 dB per octave at 800 Hz and 7.6 dB per octave at 3.2 kHz. The paper gives the fit but no percentage above any frequency. I converted the fit to power per octave myself. I assumed their power spectral density is per hertz. The result is the 5% figure above. I could not check my reading against their figure. [Elowsson and Friberg, AES Convention Paper 9762, Table 1 and equations 5–6](https://www.diva-portal.org/smash/get/diva2:1108529/FULLTEXT02)
- **VERIFIED.** Elliott's figure comes from a chart he describes as approximate, for a 3 kHz crossover. With a 100 W amplifier he estimates about 15 W peak and about 1.5 W average reaching the tweeter. [Elliott](https://sound-au.com/tweeters.htm)
- **NOT FOUND.** The IEC 60268-1 programme-simulation noise levels (Table II). The one place I looked online described the table but did not print the values. I cannot say what share that noise puts above 2.6 kHz. [phonometry pull request 921](https://github.com/jmrplens/phonometry/pull/921)

**Answer.** About 5% to 15% of typical music power is above 2.6 kHz. A steady in-band sine puts all of its power there. The share depends on genre, as Elowsson and Friberg report that percussion-heavy tracks have more high-frequency energy. I would use 5% to 15% and treat anything more precise as unsourced.

### Peak-to-average ratio of music

- **VERIFIED.** A sine's peak is 3 dB above its RMS. [EAW p. 1](https://eaw.com/wp-content/uploads/2020/12/Power_Handling.pdf), [Rane Note 135](https://www.ranecommercial.com/legacy/note135.html)
- **VERIFIED.** Reported ranges for music differ.

| Source | Peak above average |
|---|---|
| EAW | 10 to 15 dB, "easily" |
| Rane Note 135 | 12 to 20 dB (crest factor 4 to 10) |
| Elliott | 10 to 20 dB. His test signal measured 8.56 dB. He says heavily compressed CDs may be about 6 dB in the worst cases. |

  [EAW p. 1](https://eaw.com/wp-content/uploads/2020/12/Power_Handling.pdf), [Rane Note 135](https://www.ranecommercial.com/legacy/note135.html), [Elliott](https://sound-au.com/tweeters.htm)
- **VERIFIED.** The standard power-test signals use much smaller ratios than raw music. EAW and Scan-Speak describe a crest factor of 6 dB for the pink-noise test. Audio Precision gives 1.8 to 2.2 (about 5 to 7 dB) for the IEC rated-noise signal. AES2-2012 changes the ratio to 12 dB. [EAW p. 2](https://eaw.com/wp-content/uploads/2020/12/Power_Handling.pdf), [Scan-Speak Technote 02](https://www.scan-speak.dk/datasheet/tech/Scan-Speak_Technote02_Powertest.pdf), [Audio Precision and GRAS note, p. 32](https://forums.melaudia.net/attachment.php?aid=33848), [AES2-2012, section 6.1](https://parkaudio.ua/DOCz/knowledgebase/aes02-2012-f.pdf)
- **VERIFIED.** The peak-to-average ratio of music rises with frequency. Meyer Sound says the crest factors of music and pink noise are similar below 500 Hz and diverge above it, and that pink noise as a stand-in for music could be off by 6 dB or more. Klippel's webinar slides show the same trend and cite an analysis of more than 100 CDs, which I read only as a slide (**REPORTED**). Klippel adds that crest factor varies widely between recordings and depends on observation time. [Meyer Sound, M-Noise](https://meyersound.com/news/m-noise-test-signal/), [Klippel LIVE #5, slides 16–17](https://www.klippel.de/fileadmin/klippel/Files/Know_How/Webinar/IEC*21/EN%20Handout/KLIPPEL%20LIVE%20Series1_Part5_Maximum%20SPL%20%E2%80%93%20Giving%20this%20Value%20Meaning.pdf)

**What this does to claim (b).**

- **Project inference.** Take music peaking at full scale with a peak-to-average ratio C, and a full-scale sine. The sine's average is 3 dB below the shared peak. The broadband gap is then C − 3 dB. For C of 10 to 20 dB that is 7 to 17 dB, as the assistant said. If modern, compressed masters sit nearer 6 to 10 dB, the gap is 3 to 7 dB.
- **Project inference.** In the band above 2.6 kHz the gap is larger, for two reasons. Music puts only about 5% to 15% of its power there, which is 8 to 13 dB below its total. And its crest factor is higher there. For C of 10 dB the in-band gap is about 15 dB at a 15% share and about 20 dB at a 5% share. For C of 20 dB it is 25 to 30 dB. So claim (b) understates the tweeter-band difference.

## Q4. What do measurement sources recommend or warn?

- **VERIFIED.** REW's help says that for speakers the tweeter overheating risk grows with sweep length, that great care is needed over SPL and power handling, and that long sweeps are not recommended. The sweep level control sets the RMS level relative to digital full scale, with a default of −12 dBFS, normally replaced by the level found during Check Levels. The default sweep length is 256k. [REW, Making Measurements](https://www.roomeqwizard.com/help/help_en-GB/html/makingmeasurements.html)
- **VERIFIED.** REW defines a full-scale sine as either 0 dBFS RMS (the AES definition) or −3.01 dBFS. The page does not say which is the default. A −12 dBFS RMS sweep therefore peaks at −9 or −12 dBFS, depending on the setting. [REW, Signal Generator](https://www.roomeqwizard.com/help/help_en-GB/html/siggen.html)
- **VERIFIED.** REW warns that white noise is not recommended for speakers because it has much more high-frequency energy than pink noise. It warns that the J-test signal could destroy tweeters. It has an SPL limit that stops the generator and a heavy-clipping stop, both needing REW's own input to be running. [REW, Signal Generator](https://www.roomeqwizard.com/help/help_en-GB/html/siggen.html)
- **VERIFIED.** Mulcahy says about 75 dB SPL is enough for acoustic measurements and very unlikely to damage any speaker. He says he has never seen damage in thousands of measurements at about that level. For a microphone placed close to the tweeter, he suggests dropping the sweep level by 20 dB. Again, one expert's forum post. [AVNirvana](https://www.avnirvana.com/threads/can-sweeps-damage-tweeters.12902/)
- **VERIFIED.** Audio Precision's loudspeaker note describes tone-burst testing for levels above the rated sinusoidal voltage. Its example is a 1 kHz sine, 40 ms at high level, then 160 ms at 20 dB lower, about a 25% duty cycle. [Audio Precision and GRAS note, p. 36](https://forums.melaudia.net/attachment.php?aid=33848)
- **VERIFIED.** B&K's distortion note says a tone burst puts a lot of short-term energy into a transducer without destroying it. It says transducers typically have two ratings, continuous power and short-term peak power. The cost is that a continuous sweep cannot be used. [B&K, Audio Distortion Measurements, pp. 14–15](https://www.bksv.com/media/doc/bo0385.pdf)
- **VERIFIED.** Farina's swept-sine paper recommends a single long log sweep for signal-to-noise and immunity to time variation. I searched the text for tweeter, damage and overheating. It has no warning about tweeter heating and no recommended level for loudspeakers. [Farina, AES 108th Convention, 2000](https://www.angelofarina.it/Public/Papers/134-AES00.PDF)
- **NOT FOUND.** A Klippel or Audio Precision note that sets a recommended sweep or tone level relative to full scale for tweeters. I found the burst method, not a level.

**Reading across.** Measurement practice puts the safe-level question on the user. The only quantitative guidance I found is Mulcahy's roughly 75 dB SPL for measurements and his 20 dB reduction near the driver. It also treats long sweeps as the risk, not short ones.

## Q5. How long does a log sweep spend above 2.6 kHz?

A log sweep spends equal time in each octave. From 20 Hz to 20 kHz is about 9.97 octaves. From 2.6 kHz to 20 kHz is about 2.94 octaves.

Fraction above 2.6 kHz = log(20000/2600) / log(20000/20) = **0.295**, so about 29.5% of any sweep length T.

| Sweep length T | Time above 2.6 kHz |
|---|---|
| 5.5 s (REW 256k at 48 kHz, 262144 / 48000) | 1.6 s |
| 10 s | 3.0 s |
| 30 s | 8.9 s |
| 60 s | 17.7 s |
| 87 s (16 times a 256k sweep) | 25.8 s |

All of this is **Project inference** (my arithmetic).

What it implies:

- **Project inference.** A sweep makes its tweeter-band dose a fixed share of T. At a time constant of about 1 s, a 10 s sweep is long enough for the coil to reach its final temperature for the level used. So sweep length changes how long the peak temperature is held, not how high it gets. The risk comes from level times duration above 2.6 kHz.
- **Project inference.** At REW's default −12 dBFS RMS, an in-band sine is 9 to 12 dB below a full-scale sine in peak level. That is 8 to 16 times less power than a full-scale sine. Against loud music peaking at full scale, it is still higher in the band by roughly 3 to 20 dB, using the figures in Q3. A single sweep is brief, so one sweep is low risk. Many back-to-back sweeps at a high level give a 30% duty cycle in the band, which is a long-term heating case.
- **Project inference.** A full-scale sine sweep at the plan's top level is not safe on the same grounds as a tone. The in-band part of a 60 s sweep is a steady sine for 18 s. That is several time constants, and longer than IEC's 1 s short-term test.

## What this means for the plan

**Is a sustained-level limit with a stricter limit above 2.6 kHz justified for this rig?** Yes, as a cheap, modest guard. It is not proven necessary, and it is not over-caution either.

Why it is justified:

1. **The mechanism is established.** Manufacturers, a standard and measurement experts all treat steady high-level in-band signals as the thermal worst case, and a tweeter's coil heats within seconds (Q1).
2. **The numbers are not on the rig's side.** A 1-inch dome probably tolerates several watts to low tens of watts of continuous in-band power (Q2). A 20 W amplifier can send more than that. The top of the plan's level range could put a steady tone near that region (the Q2 illustration).
3. **Nothing published shows the limiter helps.** KRK publishes no threshold or timing. The one teardown suggests a simple level circuit, not a heat model (Q2).
4. **The in-band gap between a sine and music is big,** about 15 to 30 dB (Q3). Music passes safely at the owner's normal listening level. A steady tone at the same peak level is a different dose.
5. **The run is unattended and agent-driven.** A software error that repeats a tone, loops a step, or skips a gain change would not be heard until later. Protection is cheap here because measurement does not need top level (Mulcahy's 75 dB SPL).

Why it is not a certainty:

- No RP5G3 tweeter rating, construction or limiter behaviour is published. The risk may be small or large. I cannot tell which.
- I found no failure statistics. "Common" in claim (c) is not shown.
- The owner's doubt is partly right. At moderate levels and with music, no extra limit is needed. The case is steady tones, narrow-band noise and long or repeated sweeps at high level.

### A source-backed way to choose a starting value

Both rules below are **Project inference**, built from the sources above. The numbers are starting points, not ratings.

**Rule 1, relative to music in the same band (preferred).**

- Define the tweeter-band level as the RMS of the signal after a high-pass filter at 2.6 kHz, over a rolling 10 s window. The window is several times the 0.8 s coil time constant (Chapman).
- Measure that level for the loudest music excerpt in the programme, scaled so its peak is at the plan's peak limit.
- Allow no other signal to exceed that level, plus a margin of about 3 dB.
- Why: the rig plays music at that level in normal use, so a signal with no more in-band dose than music adds no new thermal stress. It uses no unpublished KRK figure.
- Effect on test signals: for broadband music with a 10 dB crest factor and a 15% in-band share, a steady in-band sine would have to sit about 15 dB below full scale. At a 5% share it would be about 20 dB below.

**Rule 2, duty cycle for tones and bursts, if a tone is wanted above Rule 1's level.**

- IEC 60268-5 uses three schedules for noise: 1 s on and 1 min off, 1 min on and 2 min off, and continuous (Scan-Speak, Technote 02; Audio Precision note). Its sinusoidal test lasts 1 hour (Audio Precision). Audio Precision's burst example has a 25% duty cycle.
- Suggested start: bursts of at most 1 s, with at least 10 s of rest, so the coil cools by several time constants. Count in-band tones toward the rolling average in Rule 1.
- Keep the stepped-level tones to the range needed for the measurement and order them from low level to high. Stop the ramp at the cap.

**Where to enforce it.** Check the 10 s in-band RMS in the playback path, before the interface, as a hard limit independent of the plan. A pre-run check that computes the rolling in-band level of each file or generated signal would catch an error before the speakers do. Keep sweeps at or below the REW default, and avoid white noise.

**Confidence.**

- High that the thermal mechanism is real and that tones are harder on a tweeter than music at the same peak level.
- Moderate that a limit is worth having for this rig. It rests on four weak links: an unknown tweeter rating, an unknown limiter, a 20 W amplifier that may exceed the rating, and an unattended run.
- Low on any specific number. Rule 1's margin and Rule 2's burst times are judgement calls.

**What remains unknown.**

- The RP5G3 tweeter's long-term power, coil, magnet and ferrofluid.
- The tweeter's sensitivity. This would turn dBFS into watts. A level measurement with the UMIK-1 gives SPL per dBFS, not watts, so power into the tweeter would need a voltage measurement at its terminals.
- The limiter's threshold, timing and whether it responds to heat.
- The IEC 60268-1 programme-noise spectrum. I could not read the values. My 5% figure from Elowsson and Friberg rests on my own reading of their fit.
- Whether REW's sweep level uses the 0 dBFS or −3.01 dBFS full-scale sine convention.

## Sources not opened or only partly read

- **Not read, so not cited:** the IEC 60268-5 and IEC 60268-1 standards beyond the preview, Rane Notes 128 and 169, Peavey's spec-sheet note, the loudspeaker-protection patents, the Klippel heat-transfer paper and IEC tutorial, Audioholics, the Wikipedia pages and forum threads on DIY Audio, AudioKarma and Gearspace. Some appeared in search results with claims I could not check.
- **Read in part only.** The Klippel LIVE #5 handout, which is slides. The B&K and Audio Precision documents were read for the cited passages only.
- **Opened but not used.** The Klippel tweeter paper (its thermal example is a horn driver, not a dome) and the phonometry pull request (it names the IEC table but does not print its values).
- **Summarised by a fetch tool.** The Elliott, Inner Magazines, Meyer Sound, REW help pages, AVNirvana thread, McCullough teardown and audioXpress pages. I read the tool's extracts of them, not the pages as displayed.
