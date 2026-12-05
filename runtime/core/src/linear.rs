//! The four linear filters with their lookahead and time alignment, as the
//! Python system's `LinearFilters` and `apply_linear` apply them (D-05, D-07).

use alloc::vec;
use alloc::vec::Vec;
use core::ops::Range;

use crate::stereo::{LinearPaths, StereoFir};

/// The stereo linear corrector: the four filters (`StereoFir`), then each
/// speaker's drive delayed by its time alignment, once.
///
/// Tap k of every path sits at offset k − `lookahead` from the target's
/// moment (corrector.md, Linear part): the first `lookahead` taps are future
/// samples, the rest the lookback. The lookahead and the lookback are set
/// independently (D-07): the lookback is whatever the longest path holds
/// after the lookahead. The alignment (D-05, from the fit's
/// `align_speakers`) delays the left and then the right speaker's drive after
/// the filters.
///
/// So speaker s's drive sample n answers to the target's moment
/// n − `delays()[s]`, where the delay is the lookahead plus that speaker's
/// alignment. Output frame n, streamed from rest, is the Python system's
/// drive frame n (`runtime/reference/timing/`). The first `alignment()[s]`
/// samples of speaker s are silent whatever the input.
///
/// Each path's history and each speaker's held samples carry over from one
/// `process` call to the next, so a device callback may feed blocks of any
/// size (`runtime/reference/streaming/`). A finite input's last moments come
/// out after it: followed by `latency()` frames of silence, every moment of
/// the input is answered on each speaker exactly once.
pub struct LinearFilters {
    filters: StereoFir,
    lookahead: usize,
    lookback: usize,
    alignment: [usize; 2],
    delay_lines: [DelayLine; 2],
    position: usize,
}

impl LinearFilters {
    /// The four filters with this lookahead, in samples, and this alignment,
    /// the left speaker's delay then the right's, in samples.
    ///
    /// # Panics
    ///
    /// When a path has no taps or a tap is not finite, or the lookahead does
    /// not leave the longest path at least the tap at the target's moment.
    #[must_use]
    pub fn new(paths: LinearPaths, lookahead: usize, alignment: [usize; 2]) -> Self {
        let longest = [
            paths.left_to_left.len(),
            paths.right_to_right.len(),
            paths.left_to_right.len(),
            paths.right_to_left.len(),
        ]
        .into_iter()
        .max()
        .unwrap_or(0);
        assert!(
            lookahead < longest,
            "the lookahead ({lookahead}) must be under the longest path's length ({longest})"
        );
        Self {
            filters: StereoFir::new(paths),
            lookahead,
            lookback: longest - 1 - lookahead,
            alignment,
            delay_lines: alignment.map(DelayLine::new),
            position: 0,
        }
    }

    /// How many samples ahead of the target's moment the filters reach.
    #[must_use]
    pub fn lookahead(&self) -> usize {
        self.lookahead
    }

    /// How many samples after the target's moment the longest path reaches.
    #[must_use]
    pub fn lookback(&self) -> usize {
        self.lookback
    }

    /// The time alignment: the left then the right speaker's drive delay, in
    /// samples, after the filters.
    #[must_use]
    pub fn alignment(&self) -> [usize; 2] {
        self.alignment
    }

    /// Each speaker's effective delay in samples, the lookahead plus its
    /// alignment: speaker s's drive sample n answers to the target's moment
    /// n − `delays()[s]`.
    #[must_use]
    pub fn delays(&self) -> [usize; 2] {
        self.alignment.map(|delay| self.lookahead + delay)
    }

    /// The larger of the two delays: what these filters add to the latency,
    /// before the audio buffer and the DAC (runtime.md, Latency).
    #[must_use]
    pub fn latency(&self) -> usize {
        let [left, right] = self.delays();
        left.max(right)
    }

    /// The output frames of each speaker, out of `frames` streamed from rest,
    /// that answer to a target's moment within the input: from its delay to
    /// `frames`, answering to the moments 0 to `frames` − delay.
    #[must_use]
    pub fn valid_span(&self, frames: usize) -> [Range<usize>; 2] {
        self.delays().map(|delay| delay.min(frames)..frames)
    }

    /// The four filters, without the alignment.
    #[must_use]
    pub fn filters(&self) -> &StereoFir {
        &self.filters
    }

    /// The drive frame the next output sample is, counted from rest: how many
    /// frames have been processed since the filters were built or last reset.
    /// A block given to `process` comes out as drive frames `position()` to
    /// `position()` + its length, so blocks follow each other with no gap and
    /// no frame twice.
    #[must_use]
    pub fn position(&self) -> usize {
        self.position
    }

    /// Put the filters back to rest, as built: every path's history and each
    /// speaker's held samples silent, and the position at drive frame 0. The
    /// next block starts again with the startup, each speaker's first
    /// `alignment()` samples silent. Allocates nothing.
    pub fn reset(&mut self) {
        self.filters.reset();
        for line in &mut self.delay_lines {
            line.reset();
        }
        self.position = 0;
    }

    /// Correct the next block of the stereo input, `[left, right]`, into the
    /// two drives, `[left, right]`. Blocks may be of any length; the output
    /// is the same however the input is cut into blocks.
    ///
    /// # Panics
    ///
    /// When the four slices differ in length.
    pub fn process(&mut self, input: [&[f32]; 2], output: [&mut [f32]; 2]) {
        let [left_out, right_out] = output;
        self.filters
            .process(input, [&mut *left_out, &mut *right_out]);
        let [left_line, right_line] = &mut self.delay_lines;
        left_line.process(left_out);
        right_line.process(right_out);
        self.position += left_out.len();
    }
}

/// A delay of a whole number of samples, in place, keeping the samples still
/// to come between blocks. Silence before the first block.
pub(crate) struct DelayLine {
    held: Vec<f32>,
    next: usize,
}

impl DelayLine {
    pub(crate) fn new(delay: usize) -> Self {
        Self {
            held: vec![0.0; delay],
            next: 0,
        }
    }

    pub(crate) fn reset(&mut self) {
        self.held.fill(0.0);
        self.next = 0;
    }

    pub(crate) fn process(&mut self, samples: &mut [f32]) {
        if self.held.is_empty() {
            return;
        }
        for sample in samples {
            core::mem::swap(sample, &mut self.held[self.next]);
            self.next = (self.next + 1) % self.held.len();
        }
    }
}
