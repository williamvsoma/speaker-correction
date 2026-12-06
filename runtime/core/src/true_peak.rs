//! The true-peak pre-check on the block path (P-35, P-27): the Python
//! system's `true_peak`, read as the stream arrives.

use alloc::vec;
use alloc::vec::Vec;
use core::f64::consts::PI;

/// Points read per sample interval, the stored sample included, as Python's
/// `true_peak.OVERSAMPLING`.
const OVERSAMPLING: usize = 16;

/// Samples on each side that the truncated sinc reaches, as Python's
/// `true_peak.HALF_LENGTH`.
const HALF_LENGTH: usize = 64;

/// The Kaiser window's shape, as Python's `true_peak.KAISER_BETA`.
const KAISER_BETA: f64 = 10.0;

/// The samples one point between two frames is computed from.
const WIDTH: usize = 2 * HALF_LENGTH;

/// Digital full scale (D-27).
const FULL_SCALE: f64 = 1.0;

/// Frames the true-peak check holds the stream back: the samples after a
/// frame that the waveform up to the next frame depends on. 64 frames,
/// 1.3 ms at 48 kHz, added to the runtime latency (runtime.md, Latency).
pub const TRUE_PEAK_DELAY: usize = HALF_LENGTH;

/// The true-peak pre-check (P-35) of the stereo drive as it streams, the
/// Python system's `true_peak` read block by block
/// (`runtime/reference/precheck/true-peak/`).
///
/// The waveform a converter reconstructs is read as Python reads it: the
/// ideal one, a sinc through every sample with silence before the stream, at
/// each stored sample and at each sixteenth between two, from a sinc
/// truncated to 64 samples each side under a Kaiser window (β = 10). The
/// waveform from frame n to frame n + 1 depends on the samples up to frame
/// n + 64 and none later, so an overshoot that straddles a block boundary is
/// read from samples on both sides of it.
///
/// **The hold.** The check holds each channel back by `delay()` frames: the
/// output frame m is the stream's frame m − 64, and silence before the
/// stream. When frame n leaves, frame n + 64 has arrived, so every point of
/// the waveform up to frame n + 1, and the ringing before the stream, has
/// been read: frame n is **verified** (`verified()` counts them). It
/// **passes** when no point read so far, up to frame n + 1, on either
/// channel, is above full scale or not a number. Only passed frames leave as
/// they came, bit for bit; from the first frame refused on either channel
/// on, both channels leave as silence, and stay so until `reset`. A span is
/// never available for playback before it has passed. What plays instead of
/// a refused stream is the Core Audio layer's to decide.
///
/// It allocates when built, never while it runs. Blocks may be of any
/// length.
#[derive(Clone, Debug)]
pub struct TruePeakCheck {
    /// For each sixteenth f from 1/16 to 15/16, the sinc taps that give the
    /// waveform at n + f from frames n − 63 to n + 64, oldest first.
    taps: Vec<[f64; WIDTH]>,
    /// Each channel's last `WIDTH` samples, twice over so they read in
    /// order from `cursor + 1`.
    held: [Vec<f64>; 2],
    cursor: usize,
    received: usize,
    peaks: [f64; 2],
    refused: [Option<usize>; 2],
}

impl Default for TruePeakCheck {
    fn default() -> Self {
        Self::new()
    }
}

impl TruePeakCheck {
    /// The check at rest: silence before the stream, nothing received.
    #[must_use]
    pub fn new() -> Self {
        let taps = (1..OVERSAMPLING)
            .map(|step| interpolator(step as f64 / OVERSAMPLING as f64))
            .collect();
        Self {
            taps,
            held: [vec![0.0; 2 * WIDTH], vec![0.0; 2 * WIDTH]],
            cursor: WIDTH - 1,
            received: 0,
            peaks: [0.0; 2],
            refused: [None; 2],
        }
    }

    /// The frames the stream is held back by: `TRUE_PEAK_DELAY`.
    #[must_use]
    pub fn delay(&self) -> usize {
        TRUE_PEAK_DELAY
    }

    /// Frames received since rest.
    #[must_use]
    pub fn position(&self) -> usize {
        self.received
    }

    /// The verified span: the stream's frames from 0 to this one, every point
    /// of their waveform read. It is `delay()` behind `position()`.
    #[must_use]
    pub fn verified(&self) -> usize {
        self.received.saturating_sub(TRUE_PEAK_DELAY)
    }

    /// The passed span: the verified frames from 0 to this one, up to the
    /// first refused frame on either channel. Only these leave as they came.
    #[must_use]
    pub fn passed(&self) -> usize {
        self.refused
            .iter()
            .flatten()
            .fold(self.verified(), |passed, &frame| passed.min(frame))
    }

    /// The left then the right channel's first refused frame: the first
    /// whose waveform up to the next frame passes full scale (0 when the
    /// ringing before the stream does), or `None` while none has.
    #[must_use]
    pub fn refused(&self) -> [Option<usize>; 2] {
        self.refused
    }

    /// The left then the right channel's peak estimate: the highest
    /// magnitude of the waveform read so far, in full scale; infinite once a
    /// sample is not a number or infinite.
    #[must_use]
    pub fn peaks(&self) -> [f64; 2] {
        self.peaks
    }

    /// Back to rest: nothing received or held, no peak, nothing refused.
    pub fn reset(&mut self) {
        for held in &mut self.held {
            held.fill(0.0);
        }
        self.cursor = WIDTH - 1;
        self.received = 0;
        self.peaks = [0.0; 2];
        self.refused = [None; 2];
    }

    /// The next block of the stereo stream, `[left, right]`, into `output`,
    /// `[left, right]`, held back by `delay()` frames: each output frame is
    /// the stream's frame `delay()` earlier when it has passed, and silence
    /// otherwise. Allocates nothing.
    ///
    /// # Panics
    ///
    /// When the four slices differ in length.
    pub fn process(&mut self, input: [&[f32]; 2], output: [&mut [f32]; 2]) {
        let length = input[0].len();
        assert!(
            input[1].len() == length && output.iter().all(|channel| channel.len() == length),
            "a true-peak check needs inputs and outputs of one length"
        );
        let [left_out, right_out] = output;
        for frame in 0..length {
            self.cursor = (self.cursor + 1) % WIDTH;
            // The frame whose waveform up to the next one is now final, from
            // −HALF_LENGTH before the stream.
            let verified = self.received as isize - HALF_LENGTH as isize;
            let mut leaving = [0.0; 2];
            for (channel, held) in self.held.iter_mut().enumerate() {
                let sample = f64::from(input[channel][frame]);
                held[self.cursor] = sample;
                held[self.cursor + WIDTH] = sample;
                // Oldest first: frames verified − 63 to verified + 64.
                let window = &held[self.cursor + 1..=self.cursor + WIDTH];
                leaving[channel] = window[HALF_LENGTH - 1];
                let mut highest = leaving[channel].abs();
                for taps in &self.taps {
                    let point = window
                        .iter()
                        .zip(taps)
                        .map(|(x, h)| x * h)
                        .sum::<f64>()
                        .abs();
                    highest = if highest.is_nan() || point.is_nan() {
                        f64::NAN
                    } else {
                        highest.max(point)
                    };
                }
                let reading = if highest.is_finite() {
                    highest
                } else {
                    f64::INFINITY
                };
                self.peaks[channel] = self.peaks[channel].max(reading);
                if reading > FULL_SCALE && self.refused[channel].is_none() {
                    self.refused[channel] = Some(verified.max(0) as usize);
                }
            }
            self.received += 1;
            let passes = verified >= 0 && self.passed() > verified as usize;
            for (out, sample) in [&mut *left_out, &mut *right_out].into_iter().zip(leaving) {
                out[frame] = if passes { sample as f32 } else { 0.0 };
            }
        }
    }
}

/// Taps that give the waveform `fraction` of a sample after frame n from
/// frames n − 63 to n + 64, oldest first: Python's
/// `true_peak._interpolator(fraction)` reversed.
fn interpolator(fraction: f64) -> [f64; WIDTH] {
    let sine = sin_pi(fraction);
    let mut taps = [0.0; WIDTH];
    for (j, tap) in taps.iter_mut().enumerate() {
        // Frame n − 63 + j meets offset 127 − j of Python's taps: k + fraction
        // with k = 63 − j.
        let k = HALF_LENGTH as isize - 1 - j as isize;
        let offset = k as f64 + fraction;
        // sin(π(k + f)) = (−1)^k sin(πf).
        let sign = if k.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
        let sinc = sign * sine / (PI * offset);
        let ratio = offset / HALF_LENGTH as f64;
        let window = bessel_i0(KAISER_BETA * sqrt(1.0 - ratio * ratio)) / bessel_i0(KAISER_BETA);
        *tap = sinc * window;
    }
    taps
}

/// sin(πf) for f in (0, 1), by its Taylor series about 0 after folding f
/// into (0, 1/2]: the core has no `std` and so no `f64::sin`.
fn sin_pi(fraction: f64) -> f64 {
    debug_assert!(0.0 < fraction && fraction < 1.0);
    let x = PI * fraction.min(1.0 - fraction);
    let mut term = x;
    let mut sum = 0.0;
    let mut k = 1.0;
    while sum + term != sum {
        sum += term;
        term *= -x * x / ((k + 1.0) * (k + 2.0));
        k += 2.0;
    }
    sum
}

/// The square root of x in (0, 1], by Newton's method from 1, which stays
/// above the root and falls to it.
fn sqrt(x: f64) -> f64 {
    debug_assert!(0.0 < x && x <= 1.0);
    let mut root = 1.0;
    loop {
        let next = 0.5 * (root + x / root);
        if next >= root {
            return root;
        }
        root = next;
    }
}

/// The modified Bessel function of the first kind, order 0, by its power
/// series Σ ((x/2)²)^k / (k!)², every term positive.
fn bessel_i0(x: f64) -> f64 {
    let quarter = x * x / 4.0;
    let mut term = 1.0;
    let mut sum = 0.0;
    let mut k = 0.0;
    while sum + term != sum {
        sum += term;
        k += 1.0;
        term *= quarter / (k * k);
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_series_match_known_values() {
        assert!((sin_pi(0.5) - 1.0).abs() < 1e-15);
        assert!((sin_pi(1.0 / 6.0) - 0.5).abs() < 1e-15);
        assert!((sin_pi(0.9375) - sin_pi(0.0625)).abs() < 1e-17);
        assert!((sqrt(0.25) - 0.5).abs() < 1e-16);
        assert!((sqrt(2e-3) * sqrt(2e-3) - 2e-3).abs() < 1e-18);
        // I0(10), from tables.
        assert!((bessel_i0(10.0) / 2_815.716_628_466_254 - 1.0).abs() < 1e-14);
        assert!((bessel_i0(0.0) - 1.0).abs() < f64::EPSILON);
    }

    #[test]
    fn half_way_between_samples_the_taps_are_symmetric() {
        let taps = interpolator(0.5);
        for j in 0..WIDTH {
            assert!((taps[j] - taps[WIDTH - 1 - j]).abs() < 1e-15);
        }
    }

    #[test]
    fn a_nonfinite_sample_is_refused_with_an_infinite_peak() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut check = TruePeakCheck::new();
            let mut input = [0.0_f32; 300];
            input[100] = bad;
            let mut out = [[1.0_f32; 300]; 2];
            let [l, r] = &mut out;
            check.process([&input, &[0.0; 300]], [l, r]);
            assert_eq!(check.peaks()[0], f64::INFINITY, "{bad}");
            assert_eq!(check.refused(), [Some(100 - 64), None], "{bad}");
            assert!(out.iter().flatten().all(|s| s.to_bits() == 0), "{bad}");
        }
    }
}
