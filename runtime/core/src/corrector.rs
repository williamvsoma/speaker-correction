//! The corrector: the linear filters, then the shared residual between each
//! speaker's gains (D-14, D-30, P-30), with its on and off control (ADR 0002,
//! R-15).

use crate::bypass;
use crate::linear::{DelayLine, LinearFilters};
use crate::power::PowerHistory;
use crate::residual::Residual;

/// The stereo corrector as the stream runs it, as the Python system's
/// `apply_corrector`: the four linear filters with their lookahead and
/// alignment (`LinearFilters`) give each speaker's full linear drive v,
/// cross-feed included; then, each speaker on its own,
///
/// ```text
/// drive = v + residual(g·v, power(g·v)) / g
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
/// **The power history.** power(g·v) is that speaker's `PowerHistory`: the
/// running average of the square of its own gain-scaled drive, this sample
/// included (corrector.md, Inputs). Each speaker has its own, carried
/// across blocks, so a stream cut into blocks of any length gives the
/// Python system's whole-file history (`runtime/reference/recent-power/`).
/// Both start cold at zero, and `reset` returns them there.
///
/// A switch turns the correction off and on while the stereo stream stays
/// open. Off means bypass, not silence (ADR 0002): the plain stereo input,
/// the music after the digital volume (D-21), each channel to its own
/// speaker.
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
/// **The filters, the residuals and the power histories keep running in
/// bypass,** so switching
/// back on gives the whole-file corrected output at once, with no new
/// startup. As bypass has the lookahead's delay and corrected speaker s the
/// lookahead plus its alignment, switching off leaves out that alignment's
/// moments of the input on speaker s, and switching on plays them again.
///
/// **Every block gives the uncorrected signal** for its drive frames beside
/// the output, on or off: what the output check (P-22) compares the output
/// with and falls back to.
///
/// Blocks may be of any length, as for the linear filters; nothing is
/// allocated while it runs.
pub struct Corrector<R> {
    filters: LinearFilters,
    residuals: [R; 2],
    gains: [f64; 2],
    histories: [PowerHistory; 2],
    plain: [DelayLine; 2],
    on: bool,
}

impl<R: Residual + Clone> Corrector<R> {
    /// The corrector of these linear filters, this residual, the left then
    /// the right speaker's gain, and a power history (its sample rate and
    /// time constant) each speaker gets a copy of, switched on, at rest.
    ///
    /// # Panics
    ///
    /// When a gain is not a finite number above 0.
    #[must_use]
    pub fn new(
        filters: LinearFilters,
        residual: R,
        speaker_gains: [f64; 2],
        power_history: PowerHistory,
    ) -> Self {
        assert!(
            speaker_gains.iter().all(|g| g.is_finite() && *g > 0.0),
            "each speaker's gain must be a finite number above 0, not {speaker_gains:?}"
        );
        let delay = filters.lookahead();
        let mut history = power_history;
        history.reset();
        Self {
            filters,
            residuals: [residual.clone(), residual],
            gains: speaker_gains,
            histories: [history.clone(), history],
            plain: [DelayLine::new(delay), DelayLine::new(delay)],
            on: true,
        }
    }
}

impl<R: Residual> Corrector<R> {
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

    /// The left then the right speaker's gain.
    #[must_use]
    pub fn speaker_gains(&self) -> [f64; 2] {
        self.gains
    }

    /// The left then the right speaker's power history.
    #[must_use]
    pub fn power_histories(&self) -> &[PowerHistory; 2] {
        &self.histories
    }

    /// Where the left then the right speaker's power history stands: after
    /// the last drive frame given, or 0 at rest.
    #[must_use]
    pub fn powers(&self) -> [f64; 2] {
        [self.histories[0].power(), self.histories[1].power()]
    }

    /// The linear filters, with their lookahead and alignment.
    #[must_use]
    pub fn filters(&self) -> &LinearFilters {
        &self.filters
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
        self.filters.latency()
    }

    /// The drive frame the next output sample is, counted from rest.
    #[must_use]
    pub fn position(&self) -> usize {
        self.filters.position()
    }

    /// Put the corrector back to rest, at drive frame 0: the linear filters,
    /// both speakers' residuals, both power histories (to zero) and bypass's
    /// held samples. The switch stays where it is. Allocates nothing.
    pub fn reset(&mut self) {
        self.filters.reset();
        self.reset_residuals();
        for line in &mut self.plain {
            line.reset();
        }
    }

    /// Put both speakers' residuals and power histories back to rest (to
    /// zero), as the output check does after a fault (P-22): whatever the
    /// network holds of earlier samples, and its recent power, forgotten.
    /// The linear filters, bypass's held samples, the position and the switch
    /// stay as they are, so the next block follows on with no gap and its
    /// correction starts from rest. Allocates nothing.
    pub fn reset_residuals(&mut self) {
        for residual in &mut self.residuals {
            residual.reset();
        }
        for history in &mut self.histories {
            history.reset();
        }
    }

    /// The next block of the stereo input, `[left, right]`, into the two
    /// drives, `[left, right]`, corrected or bypassed as the switch stands,
    /// and the uncorrected signal for the same drive frames into
    /// `uncorrected`, `[left, right]`, either way. Allocates nothing.
    ///
    /// **The output check** (P-22, the nonfinite branch): when any corrected
    /// sample of the block, either speaker, is NaN or infinite, the whole
    /// block, both speakers, is the uncorrected signal instead, both
    /// residuals and power histories are reset (`reset_residuals`), and the
    /// fault is returned. The next block is corrected again, from rest. A
    /// block whose corrected samples are all finite is left as it is,
    /// sample for sample, and `None` is returned. The check runs on the
    /// corrected samples in bypass too, so a fault there resets the residuals
    /// before the correction is switched back on.
    ///
    /// # Panics
    ///
    /// When the six slices differ in length.
    pub fn process(
        &mut self,
        input: [&[f32]; 2],
        output: [&mut [f32]; 2],
        mut uncorrected: [&mut [f32]; 2],
    ) -> Option<OutputFault> {
        let length = input[0].len();
        assert!(
            input[1].len() == length
                && output.iter().all(|channel| channel.len() == length)
                && uncorrected.iter().all(|channel| channel.len() == length),
            "a corrector needs inputs, outputs and uncorrected buffers of one length"
        );
        let block_start = self.position();
        let [left_out, right_out] = output;
        self.filters
            .process(input, [&mut *left_out, &mut *right_out]);
        let mut outputs = [left_out, right_out];
        let mut nonfinite = [0; 2];
        for (speaker, out) in outputs.iter_mut().enumerate() {
            let gain = self.gains[speaker];
            let residual = &mut self.residuals[speaker];
            let history = &mut self.histories[speaker];
            for sample in out.iter_mut() {
                let linear = f64::from(*sample);
                let scaled = gain * linear;
                let power = history.step(scaled * scaled);
                let correction = residual.step(scaled, power) / gain;
                *sample = (linear + correction) as f32;
                nonfinite[speaker] += usize::from(!sample.is_finite());
            }
        }
        for ((line, channel), plain) in self.plain.iter_mut().zip(input).zip(&mut uncorrected) {
            plain.copy_from_slice(channel);
            line.process(plain);
        }
        let fault = (nonfinite != [0, 0]).then_some(OutputFault::Nonfinite {
            block_start,
            samples: nonfinite,
        });
        if fault.is_some() {
            self.reset_residuals();
        }
        if fault.is_some() || !self.on {
            for (plain, out) in uncorrected.iter().zip(outputs) {
                bypass(plain, out);
            }
        }
        fault
    }
}

/// What the output check (P-22) found wrong with a block, and acted on: the
/// block went out uncorrected and the residuals were reset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputFault {
    /// Some corrected sample was NaN or infinite (GLOSSARY.md, NaN and
    /// infinity).
    Nonfinite {
        /// The block's first drive frame, counted from rest.
        block_start: usize,
        /// How many of the left then the right speaker's corrected samples in
        /// the block were not finite.
        samples: [usize; 2],
    },
}
