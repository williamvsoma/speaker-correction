//! The per-speaker neural driver correction (GLOSSARY.md, Residual): the
//! interface a chosen network implements, and a deterministic stand-in.

use alloc::vec::Vec;

/// The residual: the stage after the linear filters that corrects one
/// speaker's driver from its full drive, cross-feed included (D-14). One
/// network with shared weights serves both speakers (D-30); the `Corrector`
/// gives each speaker its own copy, so each has its own state.
///
/// It is given the speaker's drive already multiplied by the speaker gain
/// (P-30), one sample at a time in order, with that speaker's power history
/// (`PowerHistory`: the running average of the gain-scaled drive's square,
/// this sample included; corrector.md, Inputs), and gives the correction of
/// that sample on the same gain-scaled scale.
pub trait Residual {
    /// Take in the next gain-scaled drive sample and its speaker's power
    /// history at that sample, and give the sample's correction.
    fn step(&mut self, scaled: f64, power: f64) -> f64;

    /// Put the residual back to rest, as built: whatever it holds of earlier
    /// samples forgotten. Allocates nothing.
    fn reset(&mut self);
}

/// The polynomial candidate (P-32), the stand-in residual until a network is
/// chosen, as the Python system's `PolynomialResidual`: the correction of a
/// gain-scaled drive u is
///
/// ```text
/// a2·u² + a3·u³ + ...
/// ```
///
/// with no memory; like the Python one, it does not use the power history.
/// No coefficients, or all zero, give no correction.
#[derive(Clone, Debug)]
pub struct PolynomialResidual {
    coefficients: Vec<f64>,
}

impl PolynomialResidual {
    /// The polynomial with these coefficients, `a2` first.
    ///
    /// # Panics
    ///
    /// When a coefficient is not finite.
    #[must_use]
    pub fn new(coefficients: Vec<f64>) -> Self {
        assert!(
            coefficients.iter().all(|c| c.is_finite()),
            "every coefficient must be finite"
        );
        Self { coefficients }
    }

    /// The coefficients, `a2` first.
    #[must_use]
    pub fn coefficients(&self) -> &[f64] {
        &self.coefficients
    }
}

impl Residual for PolynomialResidual {
    fn step(&mut self, scaled: f64, _power: f64) -> f64 {
        let mut term = scaled;
        let mut correction = 0.0;
        for &coefficient in &self.coefficients {
            term *= scaled;
            correction += coefficient * term;
        }
        correction
    }

    fn reset(&mut self) {}
}
