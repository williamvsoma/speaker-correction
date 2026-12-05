//! One FIR filter path, streamed block by block (GLOSSARY.md, FIR filter).

use alloc::vec;
use alloc::vec::Vec;

/// A causal FIR filter that keeps its own input history between blocks:
///
/// ```text
/// out[n] = w0·in[n] + w1·in[n-1] + ... + w(N-1)·in[n-N+1]
/// ```
///
/// with the input before the first block taken as silence. One path of the
/// four linear filters (D-14). Samples are 32-bit floats, full scale at 1.0;
/// each output sample is summed in 64-bit and rounded once, as the Python
/// reference is (`runtime/reference/linear/`).
///
/// The lookahead is the fit's time convention, not a shift: output sample n
/// answers to the target's moment n - lookahead, as in the Python system.
pub struct Fir {
    taps: Vec<f32>,
    /// The last `taps.len()` input samples, newest at `newest`.
    history: Vec<f32>,
    newest: usize,
}

impl Fir {
    /// A filter with these taps, `w0` first.
    ///
    /// # Panics
    ///
    /// When there are no taps, or a tap is not finite.
    #[must_use]
    pub fn new(taps: Vec<f32>) -> Self {
        assert!(!taps.is_empty(), "an FIR filter needs at least one tap");
        assert!(
            taps.iter().all(|tap| tap.is_finite()),
            "every tap must be finite"
        );
        let history = vec![0.0; taps.len()];
        Self {
            taps,
            history,
            newest: 0,
        }
    }

    /// The taps, `w0` first.
    #[must_use]
    pub fn taps(&self) -> &[f32] {
        &self.taps
    }

    /// Put the filter back to rest: its history silent, as before the first
    /// block. Allocates nothing.
    pub fn reset(&mut self) {
        self.history.fill(0.0);
        self.newest = 0;
    }

    /// Filter the next block of input. Blocks may be of any length; the
    /// output is the same however the input is cut into blocks.
    ///
    /// # Panics
    ///
    /// When `input` and `output` differ in length.
    pub fn process(&mut self, input: &[f32], output: &mut [f32]) {
        assert_eq!(
            input.len(),
            output.len(),
            "an FIR filter needs an output as long as its input"
        );
        for (&sample, out) in input.iter().zip(output.iter_mut()) {
            *out = self.step(sample) as f32;
        }
    }

    /// Take in one input sample and give its output sample, summed in 64-bit
    /// and not yet rounded, so that paths meeting at one speaker can be added
    /// before the one rounding.
    pub(crate) fn step(&mut self, sample: f32) -> f64 {
        let length = self.taps.len();
        self.newest = (self.newest + 1) % length;
        self.history[self.newest] = sample;
        // in[n-k] sits k places back from the newest, wrapping round.
        let (recent, earlier) = self.history.split_at(self.newest + 1);
        recent
            .iter()
            .rev()
            .chain(earlier.iter().rev())
            .zip(&self.taps)
            .map(|(&x, &w)| f64::from(x) * f64::from(w))
            .sum()
    }
}
