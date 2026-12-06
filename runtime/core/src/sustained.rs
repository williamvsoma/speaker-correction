//! The sustained part of the playback pre-check (level-limits.md, The check;
//! P-27, P-28): how hard a span loads each speaker's woofer and tweeter over
//! time, against the four sustained limits, carried on from the playback
//! history (GLOSSARY.md, Playback history).
//!
//! The Python playback check (`precheck.precheck`, `sustained`) is the
//! reference: `runtime/reference/precheck/sustained/`.

use core::f64::consts::{PI, SQRT_2};
use core::fmt;

use crate::math::{exp_m1, exp_nonpositive, log10, tan};

/// The Rokit's crossover, where the woofer band ends and the tweeter band
/// begins, in Hz.
pub const CROSSOVER_HZ: f64 = 2600.0;

/// The fast running average's time constant, in seconds: Chapman's tweeter
/// voice-coil constant.
pub const FAST_TIME_CONSTANT_S: f64 = 0.8;

/// The slow running average's time constant, in seconds: a stand-in for
/// everything slower than the voice coil.
pub const SLOW_TIME_CONSTANT_S: f64 = 20.0;

/// How much of a rest runs through the crossover filters sample by sample,
/// in seconds, as the Python `sustained.rest`; past it the averages fall by
/// their rule alone.
pub const RINGING_S: f64 = 1.0;

/// A driver band: below the crossover (the woofer's) or above it (the
/// tweeter's).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Band {
    Woofer = 0,
    Tweeter = 1,
}

/// One of the two running averages: the fast (0.8 s) or the slow (20 s).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Average {
    Fast = 0,
    Slow = 1,
}

/// The four sustained levels, in the order every array of four here keeps:
/// woofer fast, woofer slow, tweeter fast, tweeter slow.
pub const LEVELS: [(Band, Average); 4] = [
    (Band::Woofer, Average::Fast),
    (Band::Woofer, Average::Slow),
    (Band::Tweeter, Average::Fast),
    (Band::Tweeter, Average::Slow),
];

fn index(band: Band, average: Average) -> usize {
    match (band, average) {
        (Band::Woofer, Average::Fast) => 0,
        (Band::Woofer, Average::Slow) => 1,
        (Band::Tweeter, Average::Fast) => 2,
        (Band::Tweeter, Average::Slow) => 3,
    }
}

impl fmt::Display for Band {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Band::Woofer => "woofer",
            Band::Tweeter => "tweeter",
        })
    }
}

impl fmt::Display for Average {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Average::Fast => "fast",
            Average::Slow => "slow",
        })
    }
}

/// The four sustained limits, RMS levels in dBFS: the active limits the
/// pre-check compares with (P-28). They are an input. Under the measured
/// limits' contract (`precheck.load_sustained_limits`) all four are given
/// together, each a finite number, under the keys of `KEYS`; a missing one is
/// never filled in from the starting values. Reading them from
/// `rig/measured.toml` is the caller's: the core only compares with them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SustainedLimits {
    dbfs: [f64; 4],
}

impl SustainedLimits {
    /// Each limit's key in `rig/measured.toml`, in the order of `LEVELS`.
    pub const KEYS: [&'static str; 4] = [
        "sustained_limits.woofer_fast_dbfs",
        "sustained_limits.woofer_slow_dbfs",
        "sustained_limits.tweeter_fast_dbfs",
        "sustained_limits.tweeter_slow_dbfs",
    ];

    /// The four limits, in dBFS.
    ///
    /// # Errors
    ///
    /// `InvalidLimit`, naming the first limit that is not a finite number.
    pub fn new(
        woofer_fast_dbfs: f64,
        woofer_slow_dbfs: f64,
        tweeter_fast_dbfs: f64,
        tweeter_slow_dbfs: f64,
    ) -> Result<Self, InvalidLimit> {
        let dbfs = [
            woofer_fast_dbfs,
            woofer_slow_dbfs,
            tweeter_fast_dbfs,
            tweeter_slow_dbfs,
        ];
        for (key, &value) in Self::KEYS.iter().zip(&dbfs) {
            if !value.is_finite() {
                return Err(InvalidLimit { key, value });
            }
        }
        Ok(Self { dbfs })
    }

    /// The limit of one band's average, in dBFS.
    #[must_use]
    pub fn dbfs(&self, band: Band, average: Average) -> f64 {
        self.dbfs[index(band, average)]
    }
}

/// A sustained limit that is not a finite number of dBFS: nothing is judged
/// against it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InvalidLimit {
    /// The limit's key, as `SustainedLimits::KEYS` names it.
    pub key: &'static str,
    pub value: f64,
}

impl fmt::Display for InvalidLimit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} must be a finite level in dBFS, not {}",
            self.key, self.value
        )
    }
}

/// A second-order section, as scipy's `sosfilt` runs it (transposed direct
/// form II): b0, b1, b2, a1, a2, with a0 = 1.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Section {
    b: [f64; 3],
    a: [f64; 2],
}

impl Section {
    /// The second-order Butterworth low-pass (woofer) or high-pass (tweeter)
    /// at the crossover, by the bilinear transform with the corner prewarped,
    /// as scipy's `butter(2, 2600, btype, fs=rate, output="sos")`.
    fn crossover(band: Band, sample_rate: f64) -> Self {
        let k = tan(PI * CROSSOVER_HZ / sample_rate);
        let k2 = k * k;
        let norm = 1.0 / (1.0 + SQRT_2 * k + k2);
        let a = [2.0 * (k2 - 1.0) * norm, (1.0 - SQRT_2 * k + k2) * norm];
        let b = match band {
            Band::Woofer => [k2 * norm, 2.0 * k2 * norm, k2 * norm],
            Band::Tweeter => [norm, -2.0 * norm, norm],
        };
        Self { b, a }
    }

    fn step(&self, state: &mut [f64; 2], x: f64) -> f64 {
        let y = self.b[0] * x + state[0];
        state[0] = self.b[1] * x - self.a[0] * y + state[1];
        state[1] = self.b[2] * x - self.a[1] * y;
        y
    }
}

/// Where one speaker's sustained measurement stands after what it has
/// played: each band's crossover filter state and its four running
/// averages, as mean squares with full scale at 1.0 (not dBFS, so it carries
/// on exactly). Cold, at rest and zero, at the start of a session.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpeakerHistory {
    woofer_filter: [f64; 2],
    tweeter_filter: [f64; 2],
    averages: [f64; 4],
}

impl SpeakerHistory {
    /// A speaker that has played nothing.
    pub const COLD: Self = Self {
        woofer_filter: [0.0; 2],
        tweeter_filter: [0.0; 2],
        averages: [0.0; 4],
    };

    /// Where one band's average stands, a mean square (full scale 1.0).
    #[must_use]
    pub fn average(&self, band: Band, average: Average) -> f64 {
        self.averages[index(band, average)]
    }
}

/// The playback history: each speaker's, left (0) then right (1).
pub type PlaybackHistory = [SpeakerHistory; 2];

/// The sustained part of the playback pre-check for the two speakers, with
/// the playback history it carries on from (level-limits.md, The check).
///
/// For each speaker's signal on its own, never a sum or mix of the two: split
/// it at 2.6 kHz with a second-order Butterworth pair, square each band,
/// pass each band's power through the fast (0.8 s) and the slow (20 s)
/// first-order running average, and note the highest value each average
/// reaches over the span, as an RMS level in dBFS. A level above its limit
/// refuses the span; a level at its limit passes; no margin is added. A
/// sample that is not a finite number refuses it too.
///
/// **Only what plays is added to the history.** `examine` and `check` borrow
/// the check and leave its history as it was, whatever the verdict. A span
/// becomes eligible for playback only when `admit` takes its passing verdict:
/// the history then moves on to the verdict's projection, as if the span had
/// played. A refused verdict, or one examined from a history since moved on,
/// is not admitted and moves nothing. A span stopped part way still counts
/// whole: the strict side.
///
/// **Rests count.** `rest` lets both speakers' averages fall over silence
/// between spans, as the Python `sustained.rest` does: one second through the
/// filters as silent samples, then each average falls by
/// exp(−n / (time constant × sample rate)).
///
/// The limits are an input (`SustainedLimits`); the core never reads a file.
/// Nothing is allocated, here or while a span is examined.
#[derive(Clone, Debug)]
pub struct SustainedCheck {
    sample_rate: f64,
    limits: SustainedLimits,
    sections: [Section; 2],
    fractions: [f64; 2],
    history: PlaybackHistory,
}

impl SustainedCheck {
    /// The check at this sample rate against these limits, from a cold
    /// history.
    ///
    /// # Panics
    ///
    /// When the sample rate is not a finite number above twice the crossover.
    #[must_use]
    pub fn new(sample_rate: f64, limits: SustainedLimits) -> Self {
        assert!(
            sample_rate.is_finite() && sample_rate > 2.0 * CROSSOVER_HZ,
            "the sample rate must be a finite number above twice the {CROSSOVER_HZ} Hz \
             crossover, not {sample_rate}"
        );
        let fraction = |time_constant_s: f64| -exp_m1(-1.0 / (time_constant_s * sample_rate));
        Self {
            sample_rate,
            limits,
            sections: [
                Section::crossover(Band::Woofer, sample_rate),
                Section::crossover(Band::Tweeter, sample_rate),
            ],
            fractions: [
                fraction(FAST_TIME_CONSTANT_S),
                fraction(SLOW_TIME_CONSTANT_S),
            ],
            history: [SpeakerHistory::COLD; 2],
        }
    }

    #[must_use]
    pub fn sample_rate(&self) -> f64 {
        self.sample_rate
    }

    #[must_use]
    pub fn limits(&self) -> SustainedLimits {
        self.limits
    }

    /// The playback history: where each speaker stands after what was
    /// admitted and the rests since.
    #[must_use]
    pub fn history(&self) -> &PlaybackHistory {
        &self.history
    }

    /// The woofer's then the tweeter's crossover section, each
    /// [b0, b1, b2, a1, a2].
    #[must_use]
    pub fn crossover_sections(&self) -> [[f64; 5]; 2] {
        self.sections
            .map(|s| [s.b[0], s.b[1], s.b[2], s.a[0], s.a[1]])
    }

    /// The fraction of the way the fast then the slow average moves at each
    /// sample: 1 − exp(−1 / (time constant × sample rate)).
    #[must_use]
    pub fn fractions(&self) -> [f64; 2] {
        self.fractions
    }

    /// Start examining a candidate span from the history as it stands. The
    /// span may be given in blocks of any length (`Examination::feed`); the
    /// history does not move.
    #[must_use]
    pub fn examine(&self) -> Examination<'_> {
        Examination {
            check: self,
            state: self.history,
            highest: [[0.0; 4]; 2],
            finite: [true; 2],
            frames: 0,
        }
    }

    /// The verdict on one candidate span, the left and the right speaker's
    /// signal, from the history as it stands. The history does not move.
    ///
    /// # Panics
    ///
    /// When the two signals differ in length.
    #[must_use]
    pub fn check(&self, left: &[f32], right: &[f32]) -> SustainedVerdict {
        let mut examination = self.examine();
        examination.feed(left, right);
        examination.verdict()
    }

    /// Make the span this verdict judged eligible for playback: the history
    /// moves on to the verdict's projection.
    ///
    /// # Errors
    ///
    /// `NotAdmitted::Refused` when the verdict refuses the span, and
    /// `NotAdmitted::Stale` when it was examined from another history, at
    /// another rate or against other limits. The history does not move.
    pub fn admit(&mut self, verdict: &SustainedVerdict) -> Result<(), NotAdmitted> {
        if !verdict.plays() {
            return Err(NotAdmitted::Refused);
        }
        if verdict.start != self.history
            || verdict.limits != self.limits
            || verdict.sample_rate.to_bits() != self.sample_rate.to_bits()
        {
            return Err(NotAdmitted::Stale);
        }
        self.history = verdict.projected;
        Ok(())
    }

    /// Both speakers rest for this many frames of silence: the history falls
    /// as if that silence had played.
    pub fn rest(&mut self, frames: u64) {
        let ringing_frames = RINGING_S * self.sample_rate;
        let mut ringing = ringing_frames as u64;
        if (ringing as f64) < ringing_frames {
            ringing += 1;
        }
        let ringing = ringing.min(frames);
        let remaining = (frames - ringing) as f64;
        let falls = [FAST_TIME_CONSTANT_S, SLOW_TIME_CONSTANT_S]
            .map(|tau| exp_nonpositive(-remaining / (tau * self.sample_rate)));
        let mut history = self.history;
        for speaker in &mut history {
            let mut highest = [0.0; 4];
            for _ in 0..ringing {
                self.step(speaker, &mut highest, 0.0);
            }
            if remaining > 0.0 {
                for (k, (_, average)) in LEVELS.iter().enumerate() {
                    speaker.averages[k] *= falls[*average as usize];
                }
            }
        }
        self.history = history;
    }

    /// One sample of one speaker's signal through the crossover and the four
    /// averages, noting each average's highest value.
    fn step(&self, speaker: &mut SpeakerHistory, highest: &mut [f64; 4], x: f64) {
        let woofer = self.sections[0].step(&mut speaker.woofer_filter, x);
        let tweeter = self.sections[1].step(&mut speaker.tweeter_filter, x);
        let powers = [woofer * woofer, tweeter * tweeter];
        for (k, (band, average)) in LEVELS.iter().enumerate() {
            let a = self.fractions[*average as usize];
            let value = a * powers[*band as usize] + -(a - 1.0) * speaker.averages[k];
            speaker.averages[k] = value;
            if value > highest[k] {
                highest[k] = value;
            }
        }
    }
}

/// A candidate span under examination, from the history its check had when
/// it began. Fed in blocks of any length, it reaches the verdict the whole
/// span would.
pub struct Examination<'a> {
    check: &'a SustainedCheck,
    state: PlaybackHistory,
    highest: [[f64; 4]; 2],
    finite: [bool; 2],
    frames: u64,
}

impl Examination<'_> {
    /// The next block of the span: the left and the right speaker's signal.
    ///
    /// # Panics
    ///
    /// When the two signals differ in length.
    pub fn feed(&mut self, left: &[f32], right: &[f32]) {
        assert_eq!(
            left.len(),
            right.len(),
            "a span holds as many frames for each speaker"
        );
        for (speaker, signal) in [left, right].into_iter().enumerate() {
            if !self.finite[speaker] {
                continue;
            }
            if signal.iter().any(|x| !x.is_finite()) {
                self.finite[speaker] = false;
                continue;
            }
            for &x in signal {
                self.check.step(
                    &mut self.state[speaker],
                    &mut self.highest[speaker],
                    f64::from(x),
                );
            }
        }
        self.frames += left.len() as u64;
    }

    /// The verdict on the span fed so far.
    #[must_use]
    pub fn verdict(&self) -> SustainedVerdict {
        let level = |highest: f64| {
            if highest > 0.0 {
                10.0 * log10(highest)
            } else {
                f64::NEG_INFINITY
            }
        };
        let mut levels = [[f64::NAN; 4]; 2];
        for speaker in 0..2 {
            if self.finite[speaker] {
                levels[speaker] = self.highest[speaker].map(level);
            }
        }
        SustainedVerdict {
            sample_rate: self.check.sample_rate,
            limits: self.check.limits,
            start: self.check.history,
            projected: self.state,
            levels,
            finite: self.finite,
            frames: self.frames,
        }
    }
}

/// Whether a span passes the sustained part of the pre-check, with each
/// speaker's four maxima and the history it would leave.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SustainedVerdict {
    sample_rate: f64,
    limits: SustainedLimits,
    start: PlaybackHistory,
    projected: PlaybackHistory,
    levels: [[f64; 4]; 2],
    finite: [bool; 2],
    frames: u64,
}

impl SustainedVerdict {
    /// True when the span fails no limit on either speaker.
    #[must_use]
    pub fn plays(&self) -> bool {
        self.failures().next().is_none()
    }

    /// The highest value a speaker's band average reached over the span, an
    /// RMS level in dBFS: minus infinity when it stayed at zero (silence from
    /// a cold history, or no frames), NaN when a sample was not finite.
    #[must_use]
    pub fn level_dbfs(&self, speaker: usize, band: Band, average: Average) -> f64 {
        self.levels[speaker][index(band, average)]
    }

    /// The history each speaker would be in after the span: what `admit`
    /// carries forward. For inspection only while the span is refused.
    #[must_use]
    pub fn projected(&self) -> &PlaybackHistory {
        &self.projected
    }

    /// The frames examined.
    #[must_use]
    pub fn frames(&self) -> u64 {
        self.frames
    }

    /// Every limit the span fails, speaker by speaker, in the order of
    /// `LEVELS`.
    pub fn failures(&self) -> impl Iterator<Item = Failure> + '_ {
        (0..2).flat_map(move |speaker| {
            let not_finite = (!self.finite[speaker]).then_some(Failure::NotFinite { speaker });
            let exceeded = LEVELS.iter().filter_map(move |&(band, average)| {
                let measured_dbfs = self.level_dbfs(speaker, band, average);
                let limit_dbfs = self.limits.dbfs(band, average);
                (self.finite[speaker] && measured_dbfs > limit_dbfs).then_some(Failure::Exceeds {
                    speaker,
                    band,
                    average,
                    measured_dbfs,
                    limit_dbfs,
                })
            });
            not_finite.into_iter().chain(exceeded)
        })
    }
}

/// One limit a span fails on one speaker, left (0) or right (1): enough to
/// explain a refusal.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Failure {
    /// A sample is not a finite number: it has no level, and never plays.
    NotFinite { speaker: usize },
    /// A band's average rose above its limit.
    Exceeds {
        speaker: usize,
        band: Band,
        average: Average,
        /// The highest value the average reached, in dBFS.
        measured_dbfs: f64,
        limit_dbfs: f64,
    },
}

impl Failure {
    /// By how many decibels the limit is exceeded; infinite for a sample
    /// that is not finite.
    #[must_use]
    pub fn excess_db(&self) -> f64 {
        match self {
            Failure::NotFinite { .. } => f64::INFINITY,
            Failure::Exceeds {
                measured_dbfs,
                limit_dbfs,
                ..
            } => measured_dbfs - limit_dbfs,
        }
    }
}

impl fmt::Display for Failure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Failure::NotFinite { speaker } => {
                write!(f, "speaker {speaker}: a sample is not a finite number")
            }
            Failure::Exceeds {
                speaker,
                band,
                average,
                measured_dbfs,
                limit_dbfs,
            } => write!(
                f,
                "speaker {speaker}: {band} {average} average exceeds its limit by {:.2} dB \
                 (maximum {measured_dbfs:.2} dBFS, limit {limit_dbfs:.2} dBFS)",
                self.excess_db()
            ),
        }
    }
}

/// Why `SustainedCheck::admit` did not make a span eligible for playback.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NotAdmitted {
    /// The verdict refuses the span.
    Refused,
    /// The verdict was examined from another history, at another rate or
    /// against other limits: examine the span again.
    Stale,
}
