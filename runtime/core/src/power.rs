//! The power history (corrector.md, Inputs; GLOSSARY.md, Running average):
//! the stand-in for voice-coil temperature the residual sees beside each
//! speaker's gain-scaled drive.

/// One speaker's power history: the first-order running average of the
/// square of its gain-scaled drive, as the Python system's `running_power`
/// (and `sustained.running_average`). At each sample it moves the fraction
///
/// ```text
/// a = 1 − exp(−1 / (time constant × sample rate))
/// ```
///
/// of the way towards the present square: `p[n] = p[n−1] + a·(u[n]² − p[n−1])`.
///
/// It starts cold, at zero, as the Python system's does at the start of its
/// input, and `reset` returns it there. It is carried across blocks: a
/// stream cut into blocks of any length gives the history the whole file
/// would. The `Corrector` holds one per speaker, each fed only its own
/// speaker's drive. Allocates nothing.
#[derive(Clone, Debug)]
pub struct PowerHistory {
    sample_rate: f64,
    time_constant_s: f64,
    fraction: f64,
    power: f64,
}

impl PowerHistory {
    /// The power history at this sample rate, in samples per second, with
    /// this time constant, in seconds, at rest.
    ///
    /// # Panics
    ///
    /// When the sample rate is not a finite number above 0, or the time
    /// constant is not finite or shorter than one sample.
    #[must_use]
    pub fn new(sample_rate: f64, time_constant_s: f64) -> Self {
        assert!(
            sample_rate.is_finite() && sample_rate > 0.0,
            "the sample rate must be a finite number above 0, not {sample_rate}"
        );
        let samples = time_constant_s * sample_rate;
        assert!(
            samples.is_finite() && samples >= 1.0,
            "the power history's time constant must be finite and at least one sample, \
             not {time_constant_s} s at {sample_rate} Hz"
        );
        Self {
            sample_rate,
            time_constant_s,
            fraction: -exp_m1(-1.0 / samples),
            power: 0.0,
        }
    }

    /// The sample rate, in samples per second.
    #[must_use]
    pub fn sample_rate(&self) -> f64 {
        self.sample_rate
    }

    /// The time constant, in seconds.
    #[must_use]
    pub fn time_constant_s(&self) -> f64 {
        self.time_constant_s
    }

    /// The fraction of the way towards the present square the average moves
    /// at each sample.
    #[must_use]
    pub fn fraction(&self) -> f64 {
        self.fraction
    }

    /// Where the average stands: after the last sample given, or 0 at rest.
    #[must_use]
    pub fn power(&self) -> f64 {
        self.power
    }

    /// Take in the square of the next gain-scaled drive sample and give the
    /// average with it included: the power the residual sees beside that
    /// sample.
    pub fn step(&mut self, square: f64) -> f64 {
        self.power += self.fraction * (square - self.power);
        self.power
    }

    /// Back to rest: the average at zero, as built.
    pub fn reset(&mut self) {
        self.power = 0.0;
    }
}

/// e^x − 1 for x in [−1, 0], by its Taylor series: the core has no `std` and
/// so no `f64::exp_m1`. Every term shrinks by at least the step's own factor,
/// so the sum is within a few units in the last place of the true value.
fn exp_m1(x: f64) -> f64 {
    debug_assert!((-1.0..=0.0).contains(&x));
    let mut term = x;
    let mut sum = 0.0;
    let mut k = 1.0;
    while sum + term != sum {
        sum += term;
        k += 1.0;
        term *= x / k;
    }
    sum
}
