//! The four linear filters' stereo FIR (D-14), one path at a time.

use alloc::vec::Vec;

use crate::Fir;

/// The corrector's linear filters on a stereo signal, streamed block by
/// block. It holds the two direct paths so far:
///
/// ```text
/// left drive  = left_to_left * left input
/// right drive = right_to_right * right input
/// ```
///
/// each its own [`Fir`] with its own taps and history, as the Python system's
/// `apply_linear` computes them (`runtime/reference/linear/`). The cross
/// paths, left to right and right to left, are not here yet: the stereo FIR
/// matches the Python system only for filters whose cross paths are zero.
pub struct StereoFir {
    left_to_left: Fir,
    right_to_right: Fir,
}

impl StereoFir {
    /// A stereo FIR with these taps for each direct path, `w0` first.
    ///
    /// # Panics
    ///
    /// When a path has no taps, or a tap is not finite.
    #[must_use]
    pub fn new(left_to_left: Vec<f32>, right_to_right: Vec<f32>) -> Self {
        Self {
            left_to_left: Fir::new(left_to_left),
            right_to_right: Fir::new(right_to_right),
        }
    }

    /// The left-to-left path.
    #[must_use]
    pub fn left_to_left(&self) -> &Fir {
        &self.left_to_left
    }

    /// The right-to-right path.
    #[must_use]
    pub fn right_to_right(&self) -> &Fir {
        &self.right_to_right
    }

    /// Filter the next block: `input` and `output` are `[left, right]`. Blocks
    /// may be of any length; the output is the same however the input is cut.
    ///
    /// # Panics
    ///
    /// When the four channels are not all the same length.
    pub fn process(&mut self, input: [&[f32]; 2], output: [&mut [f32]; 2]) {
        let [left_in, right_in] = input;
        let [left_out, right_out] = output;
        let frames = left_in.len();
        assert!(
            right_in.len() == frames && left_out.len() == frames && right_out.len() == frames,
            "a stereo FIR needs inputs and outputs of the same length"
        );
        self.left_to_left.process(left_in, left_out);
        self.right_to_right.process(right_in, right_out);
    }
}
