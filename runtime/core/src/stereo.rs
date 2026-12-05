//! The four linear filters as one stereo FIR (D-14).

use alloc::vec::Vec;

use crate::fir::Fir;

/// The taps of the four linear filters (D-14), each `w0` first, named by the
/// input they take and the speaker they feed, as the Python system's
/// `LinearFilters` are.
pub struct LinearPaths {
    /// The left input to the left speaker.
    pub left_to_left: Vec<f32>,
    /// The right input to the right speaker.
    pub right_to_right: Vec<f32>,
    /// The left input to the right speaker: a cross path.
    pub left_to_right: Vec<f32>,
    /// The right input to the left speaker: a cross path.
    pub right_to_left: Vec<f32>,
}

/// The four linear filters run on a stereo input, block by block:
///
/// ```text
/// left drive  = left_to_left * left input + right_to_left * right input
/// right drive = right_to_right * right input + left_to_right * left input
/// ```
///
/// Each path keeps its own input history between blocks. The paths meeting at
/// one speaker are summed in 64-bit and the drive rounded to a 32-bit float
/// once, as the Python reference is (`runtime/reference/linear/`).
pub struct StereoFir {
    left_to_left: Fir,
    right_to_right: Fir,
    left_to_right: Fir,
    right_to_left: Fir,
}

impl StereoFir {
    /// The stereo FIR for these four paths. The paths may differ in length.
    ///
    /// # Panics
    ///
    /// When a path has no taps, or a tap is not finite.
    #[must_use]
    pub fn new(paths: LinearPaths) -> Self {
        Self {
            left_to_left: Fir::new(paths.left_to_left),
            right_to_right: Fir::new(paths.right_to_right),
            left_to_right: Fir::new(paths.left_to_right),
            right_to_left: Fir::new(paths.right_to_left),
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

    /// The left-to-right path.
    #[must_use]
    pub fn left_to_right(&self) -> &Fir {
        &self.left_to_right
    }

    /// The right-to-left path.
    #[must_use]
    pub fn right_to_left(&self) -> &Fir {
        &self.right_to_left
    }

    /// Put the four paths back to rest, their histories silent. Allocates
    /// nothing.
    pub fn reset(&mut self) {
        self.left_to_left.reset();
        self.right_to_right.reset();
        self.left_to_right.reset();
        self.right_to_left.reset();
    }

    /// Filter the next block of the stereo input, `[left, right]`, into the
    /// two drives, `[left, right]`. Blocks may be of any length; the output
    /// is the same however the input is cut into blocks.
    ///
    /// # Panics
    ///
    /// When the four slices differ in length.
    pub fn process(&mut self, input: [&[f32]; 2], output: [&mut [f32]; 2]) {
        let [left, right] = input;
        let [left_out, right_out] = output;
        assert!(
            right.len() == left.len()
                && left_out.len() == left.len()
                && right_out.len() == left.len(),
            "a stereo FIR needs two inputs and two outputs of one length"
        );
        for (((&l, &r), out_l), out_r) in left
            .iter()
            .zip(right)
            .zip(left_out.iter_mut())
            .zip(right_out.iter_mut())
        {
            let left_drive = self.left_to_left.step(l) + self.right_to_left.step(r);
            let right_drive = self.right_to_right.step(r) + self.left_to_right.step(l);
            *out_l = left_drive as f32;
            *out_r = right_drive as f32;
        }
    }
}
