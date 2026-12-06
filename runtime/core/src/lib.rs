//! The corrector's arithmetic on samples (ADR 0002).
//!
//! The core is `no_std` and depends on nothing: it talks to no audio device
//! and needs no macOS SDK, so it builds and tests on Linux, where the agents
//! work, and can be reused by a later physical box (Q-07). The layer that
//! talks to Core Audio wraps it on macOS.
//!
//! It allocates (`alloc`) only when a filter is built, never while it runs.
#![no_std]

extern crate alloc;

mod corrector;
mod export;
mod fir;
mod json;
mod linear;
mod math;
mod power;
mod residual;
mod sha256;
mod stereo;
mod sustained;
mod true_peak;

pub use corrector::{Corrector, OutputFault};
pub use export::{
    ExportRefused, ExportedPath, FORMAT_VERSION, LinearExport, MANIFEST, PATHS, Refusal,
};
pub use fir::Fir;
pub use linear::LinearFilters;
pub use power::PowerHistory;
pub use residual::{PolynomialResidual, Residual};
pub use sha256::sha256_hex;
pub use stereo::{LinearPaths, StereoFir};
pub use sustained::{
    Average, Band, CROSSOVER_HZ, Examination, FAST_TIME_CONSTANT_S, Failure, InvalidLimit, LEVELS,
    NotAdmitted, PlaybackHistory, RINGING_S, SLOW_TIME_CONSTANT_S, SpeakerHistory, SustainedCheck,
    SustainedLimits, SustainedVerdict,
};
pub use true_peak::{TRUE_PEAK_DELAY, TruePeakCheck};

/// Bypass: the corrector switched out. The output is the input, sample for
/// sample: off means bypass, not silence (ADR 0002).
///
/// # Panics
///
/// When `input` and `output` differ in length.
pub fn bypass(input: &[f32], output: &mut [f32]) {
    assert_eq!(
        input.len(),
        output.len(),
        "bypass needs an output as long as its input"
    );
    output.copy_from_slice(input);
}
