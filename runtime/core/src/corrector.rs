//! The corrector: the linear filters, then the shared residual between each
//! speaker's gains (D-14, D-30, P-30).

use crate::linear::LinearFilters;
use crate::residual::Residual;

/// The stereo corrector, as the Python system's `apply_corrector`: the four
/// linear filters with their lookahead and alignment (`LinearFilters`) give
/// each speaker's full linear drive v, cross-feed included; then, each
/// speaker on its own,
///
/// ```text
/// drive = v + residual(g·v) / g
/// ```
///
/// where g is that speaker's gain (GLOSSARY.md, Speaker gain): the drive is
/// multiplied by it on the way into the residual, and the residual's
/// correction divided by it on the way out (P-30). The residual is one
/// network (D-30); each speaker gets its own copy of it, the same weights
/// with its own state. The sum is taken in 64-bit and rounded to a 32-bit
/// float once. A residual that gives zero leaves the linear drive unchanged,
/// sample for sample (`runtime/reference/speaker-gain/`).
///
/// Blocks may be of any length, as for the linear filters; nothing is
/// allocated while it runs.
pub struct Corrector<R> {
    linear: LinearFilters,
    residuals: [R; 2],
    gains: [f64; 2],
}

impl<R: Residual + Clone> Corrector<R> {
    /// The corrector of these linear filters, this residual, and the left
    /// then the right speaker's gain.
    ///
    /// # Panics
    ///
    /// When a gain is not a finite number above 0.
    #[must_use]
    pub fn new(linear: LinearFilters, residual: R, speaker_gains: [f64; 2]) -> Self {
        assert!(
            speaker_gains.iter().all(|g| g.is_finite() && *g > 0.0),
            "each speaker's gain must be a finite number above 0, not {speaker_gains:?}"
        );
        Self {
            linear,
            residuals: [residual.clone(), residual],
            gains: speaker_gains,
        }
    }
}

impl<R: Residual> Corrector<R> {
    /// The left then the right speaker's gain.
    #[must_use]
    pub fn speaker_gains(&self) -> [f64; 2] {
        self.gains
    }

    /// The linear filters, with their lookahead and alignment.
    #[must_use]
    pub fn linear(&self) -> &LinearFilters {
        &self.linear
    }

    /// The left then the right speaker's copy of the residual.
    #[must_use]
    pub fn residuals(&self) -> &[R; 2] {
        &self.residuals
    }

    /// What the corrector adds to the latency: the linear filters' (the
    /// residual adds no delay).
    #[must_use]
    pub fn latency(&self) -> usize {
        self.linear.latency()
    }

    /// The drive frame the next output sample is, counted from rest.
    #[must_use]
    pub fn position(&self) -> usize {
        self.linear.position()
    }

    /// Put the corrector back to rest, as built: the linear filters and both
    /// speakers' residuals. Allocates nothing.
    pub fn reset(&mut self) {
        self.linear.reset();
        for residual in &mut self.residuals {
            residual.reset();
        }
    }

    /// Correct the next block of the stereo input, `[left, right]`, into the
    /// two drives, `[left, right]`.
    ///
    /// # Panics
    ///
    /// When the four slices differ in length.
    pub fn process(&mut self, input: [&[f32]; 2], output: [&mut [f32]; 2]) {
        let [left, right] = output;
        self.linear.process(input, [&mut *left, &mut *right]);
        for ((drive, residual), gain) in [left, right]
            .into_iter()
            .zip(&mut self.residuals)
            .zip(self.gains)
        {
            for sample in drive.iter_mut() {
                let linear = f64::from(*sample);
                let correction = residual.step(gain * linear) / gain;
                *sample = (linear + correction) as f32;
            }
        }
    }
}
