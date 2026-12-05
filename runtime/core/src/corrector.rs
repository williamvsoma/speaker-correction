//! The corrector with its on and off control (ADR 0002, R-15).

use crate::bypass;
use crate::linear::{DelayLine, LinearFilters};

/// The corrector as the stream runs it: the linear filters, and a switch that
/// turns the correction off and on while the stereo stream stays open. Off
/// means bypass, not silence (ADR 0002): the plain stereo input, the music
/// after the digital volume (D-21), each channel to its own speaker.
///
/// **Bypass.** Each channel delayed by the lookahead, `bypass_delay()`, and
/// nothing more: no path across and no alignment, the Python system's
/// `no_stereo_correction(lookahead)`. Speaker s's drive frame n is then input
/// frame n − lookahead, bit for bit (`runtime/reference/bypass/`).
///
/// **The switch** takes effect at the block boundary: `switch` between two
/// calls to `process` applies to the whole of the next block, from drive
/// frame `position()`. A block is never half corrected, and the stream goes
/// on through a switch with no block omitted or repeated.
///
/// **The filters keep running in bypass,** so switching back on gives the
/// whole-file corrected output at once, with no new startup. As bypass has
/// the lookahead's delay and corrected speaker s the lookahead plus its
/// alignment, switching off leaves out that alignment's moments of the input
/// on speaker s, and switching on plays them again.
///
/// **Every block gives the uncorrected signal** for its drive frames beside
/// the output, on or off: what the output check (P-22) compares the output
/// with and falls back to.
pub struct Corrector {
    filters: LinearFilters,
    plain: [DelayLine; 2],
    on: bool,
}

impl Corrector {
    /// The corrector for these filters, switched on, at rest.
    #[must_use]
    pub fn new(filters: LinearFilters) -> Self {
        let delay = filters.lookahead();
        Self {
            filters,
            plain: [DelayLine::new(delay), DelayLine::new(delay)],
            on: true,
        }
    }

    /// Whether the next block is corrected.
    #[must_use]
    pub fn is_on(&self) -> bool {
        self.on
    }

    /// Switch the correction on or off from the next block on.
    pub fn switch(&mut self, on: bool) {
        self.on = on;
    }

    /// Bypass's delay on both speakers, in samples: the lookahead.
    #[must_use]
    pub fn bypass_delay(&self) -> usize {
        self.filters.lookahead()
    }

    /// The linear filters.
    #[must_use]
    pub fn filters(&self) -> &LinearFilters {
        &self.filters
    }

    /// The drive frame the next output sample is, counted from rest.
    #[must_use]
    pub fn position(&self) -> usize {
        self.filters.position()
    }

    /// Put the filters and bypass's held samples back to rest, at drive frame
    /// 0. The switch stays where it is. Allocates nothing.
    pub fn reset(&mut self) {
        self.filters.reset();
        for line in &mut self.plain {
            line.reset();
        }
    }

    /// The next block of the stereo input, `[left, right]`, into the two
    /// drives, `[left, right]`, corrected or bypassed as the switch stands,
    /// and the uncorrected signal for the same drive frames into
    /// `uncorrected`, `[left, right]`, either way. Allocates nothing.
    ///
    /// # Panics
    ///
    /// When the six slices differ in length.
    pub fn process(
        &mut self,
        input: [&[f32]; 2],
        output: [&mut [f32]; 2],
        uncorrected: [&mut [f32]; 2],
    ) {
        let length = input[0].len();
        assert!(
            input[1].len() == length
                && output.iter().all(|channel| channel.len() == length)
                && uncorrected.iter().all(|channel| channel.len() == length),
            "a corrector needs inputs, outputs and uncorrected buffers of one length"
        );
        let [left_out, right_out] = output;
        self.filters
            .process(input, [&mut *left_out, &mut *right_out]);
        for (((line, channel), plain), out) in self
            .plain
            .iter_mut()
            .zip(input)
            .zip(uncorrected)
            .zip([left_out, right_out])
        {
            plain.copy_from_slice(channel);
            line.process(plain);
            if !self.on {
                bypass(plain, out);
            }
        }
    }
}
