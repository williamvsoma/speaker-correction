//! The four linear filters on the stereo signal (D-14).

use alloc::vec::Vec;

use crate::Fir;

/// The taps of the four paths, `w0` first, each named by the input channel it
/// reads and the speaker it feeds. Paths may differ in length.
#[derive(Clone, Debug, PartialEq)]
pub struct Paths {
    pub left_to_left: Vec<f32>,
    pub right_to_right: Vec<f32>,
    pub left_to_right: Vec<f32>,
    pub right_to_left: Vec<f32>,
}

/// The linear room correction (D-14): four FIR paths, streamed block by block,
/// giving the two speaker drives
///
/// ```text
/// left drive  = left_to_left * left input + right_to_left * right input
/// right drive = right_to_right * right input + left_to_right * left input
/// ```
///
/// as the Python system's `apply_linear` does, with no alignment. Each drive
/// sample is summed over both its paths in 64-bit and rounded once.
pub struct LinearFilters {
    left_to_left: Fir,
    right_to_right: Fir,
    left_to_right: Fir,
    right_to_left: Fir,
}

impl LinearFilters {
    /// The four paths with these taps.
    ///
    /// # Panics
    ///
    /// When a path has no taps, or a tap is not finite.
    #[must_use]
    pub fn new(paths: Paths) -> Self {
        Self {
            left_to_left: Fir::new(paths.left_to_left),
            right_to_right: Fir::new(paths.right_to_right),
            left_to_right: Fir::new(paths.left_to_right),
            right_to_left: Fir::new(paths.right_to_left),
        }
    }

    /// Filter the next block of the stereo input, `[left, right]`, into the
    /// drives `[left, right]`. Blocks may be of any length; the output is the
    /// same however the input is cut into blocks.
    ///
    /// # Panics
    ///
    /// When the four slices differ in length.
    pub fn process(&mut self, input: [&[f32]; 2], output: [&mut [f32]; 2]) {
        let [left, right] = input;
        let [left_drive, right_drive] = output;
        assert!(
            right.len() == left.len()
                && left_drive.len() == left.len()
                && right_drive.len() == left.len(),
            "the linear filters need both inputs and both outputs of one length"
        );
        for (((&l, &r), left_out), right_out) in left
            .iter()
            .zip(right)
            .zip(left_drive.iter_mut())
            .zip(right_drive.iter_mut())
        {
            *left_out = (self.left_to_left.step(l) + self.right_to_left.step(r)) as f32;
            *right_out = (self.right_to_right.step(r) + self.left_to_right.step(l)) as f32;
        }
    }
}
