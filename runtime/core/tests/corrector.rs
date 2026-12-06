//! The corrector's speaker gains around the residual (P-30), on small
//! made-up signals. Nothing plays.

use speaker_correction_core::{
    Corrector, LinearFilters, LinearPaths, OutputFault, PolynomialResidual, PowerHistory, Residual,
};

/// Each path a single tap: left_to_left 1, right_to_right 1, and the cross
/// paths as given; no lookahead, no alignment.
fn filters(left_to_right: f32, right_to_left: f32) -> LinearFilters {
    LinearFilters::new(
        LinearPaths {
            left_to_left: vec![1.0],
            right_to_right: vec![1.0],
            left_to_right: vec![left_to_right],
            right_to_left: vec![right_to_left],
        },
        0,
        [0, 0],
    )
}

/// The power history's time constant in these tests: 4 samples at 48 kHz, so
/// it moves the fraction 1 − e^(−1/4) of the way at each sample.
const RATE: f64 = 48_000.0;
const TAU: f64 = 4.0 / RATE;

fn history() -> PowerHistory {
    PowerHistory::new(RATE, TAU)
}

/// A residual that gives the drive it was given, and records it and the
/// power beside it: its state.
#[derive(Clone, Default)]
struct Recording {
    seen: Vec<f64>,
    powers: Vec<f64>,
}

impl Residual for Recording {
    fn step(&mut self, scaled: f64, power: f64) -> f64 {
        self.seen.push(scaled);
        self.powers.push(power);
        scaled
    }

    fn reset(&mut self) {
        self.seen.clear();
        self.powers.clear();
    }
}

/// The power history of `scaled` from rest, as the Python system's
/// `running_power`.
fn running_power(scaled: &[f64]) -> Vec<f64> {
    let fraction = -(-1.0 / (TAU * RATE)).exp_m1();
    let mut average = 0.0;
    scaled
        .iter()
        .map(|u| {
            average += fraction * (u * u - average);
            average
        })
        .collect()
}

fn close(actual: &[f64], expected: &[f64]) -> bool {
    actual.len() == expected.len()
        && actual
            .iter()
            .zip(expected)
            .all(|(a, e)| (a - e).abs() <= 1e-15 * e.abs())
}

fn recording(cross: f32, gains: [f64; 2]) -> Corrector<Recording> {
    Corrector::new(filters(cross, 0.0), Recording::default(), gains, history())
}

fn run<R: Residual>(corrector: &mut Corrector<R>, left: &[f32], right: &[f32]) -> [Vec<f32>; 2] {
    let (mut l, mut r) = (vec![f32::NAN; left.len()], vec![f32::NAN; right.len()]);
    let (mut pl, mut pr) = (vec![f32::NAN; left.len()], vec![f32::NAN; right.len()]);
    corrector.process([left, right], [&mut l, &mut r], [&mut pl, &mut pr]);
    [l, r]
}

#[test]
fn each_speaker_is_multiplied_by_its_own_gain_on_the_way_in() {
    let mut corrector = Corrector::new(
        filters(0.0, 0.0),
        Recording::default(),
        [0.5, 4.0],
        history(),
    );
    let [left, right] = run(&mut corrector, &[0.25, -0.5], &[0.125, 0.75]);
    let [l, r] = corrector.residuals();
    assert_eq!(l.seen, [0.125, -0.25]);
    assert_eq!(r.seen, [0.5, 3.0]);
    // An identity residual's correction, divided by the gain, is the drive again.
    assert_eq!(left, [0.5, -1.0]);
    assert_eq!(right, [0.25, 1.5]);
}

#[test]
fn the_correction_is_divided_by_the_same_gain_on_the_way_out() {
    // u² of g·v, divided by g: g·v².
    let residual = PolynomialResidual::new(vec![1.0]);
    let mut corrector = Corrector::new(filters(0.0, 0.0), residual, [0.5, 4.0], history());
    let [left, right] = run(&mut corrector, &[0.5], &[0.5]);
    assert_eq!(left, [0.5 + 0.5 * 0.25]);
    assert_eq!(right, [0.5 + 4.0 * 0.25]);
}

#[test]
fn the_residual_sees_each_speakers_full_drive_cross_feed_included() {
    // Only the left input plays; the right speaker's drive is the cross path's.
    let mut corrector = Corrector::new(
        filters(0.5, 0.0),
        Recording::default(),
        [1.0, 2.0],
        history(),
    );
    let _ = run(&mut corrector, &[0.25], &[0.0]);
    assert_eq!(corrector.residuals()[1].seen, [2.0 * 0.5 * 0.25]);
}

#[test]
fn each_speaker_has_its_own_state_and_a_reset_clears_both() {
    let mut corrector = Corrector::new(
        filters(0.0, 0.0),
        Recording::default(),
        [1.0, 1.0],
        history(),
    );
    let _ = run(&mut corrector, &[0.25, 0.5, 0.75], &[-0.25, -0.5, -0.75]);
    let [l, r] = corrector.residuals();
    assert_eq!(l.seen, [0.25, 0.5, 0.75]);
    assert_eq!(r.seen, [-0.25, -0.5, -0.75]);
    corrector.reset();
    assert!(corrector.residuals().iter().all(|r| r.seen.is_empty()));
    assert_eq!(corrector.position(), 0);
}

#[test]
fn the_polynomial_gives_a2_u_squared_plus_a3_u_cubed() {
    let mut residual = PolynomialResidual::new(vec![0.5, -0.75]);
    assert_eq!(residual.step(2.0, 0.0), 0.5 * 4.0 - 0.75 * 8.0);
    assert_eq!(
        residual.step(2.0, 0.5),
        0.5 * 4.0 - 0.75 * 8.0,
        "it ignores the power"
    );
    assert_eq!(residual.step(0.0, 0.0), 0.0);
    assert_eq!(PolynomialResidual::new(vec![]).step(0.3, 0.0), 0.0);
    assert_eq!(residual.coefficients(), [0.5, -0.75]);
}

#[test]
fn a_zero_residual_leaves_the_linear_drive_unchanged() {
    let input = [[0.1, -0.3, 0.7f32], [0.2, 0.9, -0.4]];
    let mut linear = filters(0.3, -0.2);
    let (mut l, mut r) = ([0.0f32; 3], [0.0f32; 3]);
    linear.process([&input[0], &input[1]], [&mut l, &mut r]);
    let zero = PolynomialResidual::new(vec![0.0, 0.0]);
    let mut corrector = Corrector::new(filters(0.3, -0.2), zero, [0.625, 1.75], history());
    assert_eq!(
        run(&mut corrector, &input[0], &input[1]),
        [l.to_vec(), r.to_vec()]
    );
}

#[test]
#[should_panic(expected = "gain must be a finite number above 0")]
fn a_zero_gain_is_refused() {
    let _ = Corrector::new(
        filters(0.0, 0.0),
        PolynomialResidual::new(vec![]),
        [0.0, 1.0],
        history(),
    );
}

#[test]
#[should_panic(expected = "gain must be a finite number above 0")]
fn a_negative_or_infinite_gain_is_refused() {
    let _ = Corrector::new(
        filters(0.0, 0.0),
        PolynomialResidual::new(vec![]),
        [-1.0, f64::INFINITY],
        history(),
    );
}

#[test]
#[should_panic(expected = "every coefficient must be finite")]
fn a_coefficient_not_finite_is_refused() {
    let _ = PolynomialResidual::new(vec![f64::NAN]);
}

#[test]
fn each_speakers_call_is_given_the_power_history_of_its_own_gain_scaled_drive() {
    // Distinct signals and gains on the two sides: a shared history, or one
    // taken of the drive before the gain, gives other powers.
    let mut corrector = recording(0.0, [0.5, 4.0]);
    let _ = run(
        &mut corrector,
        &[0.25, -0.5, 0.0, 0.0],
        &[0.0, 0.125, 0.75, -0.25],
    );
    let [l, r] = corrector.residuals();
    assert_eq!(l.seen, [0.125, -0.25, 0.0, 0.0]);
    assert_eq!(r.seen, [0.0, 0.5, 3.0, -1.0]);
    assert!(close(&l.powers, &running_power(&l.seen)), "{:?}", l.powers);
    assert!(close(&r.powers, &running_power(&r.seen)), "{:?}", r.powers);
    assert_eq!(r.powers[0], 0.0, "the right speaker is silent at first");
    assert!(l.powers[0] > 0.0, "the present sample is in its own power");
    assert_eq!(corrector.powers(), [l.powers[3], r.powers[3]]);
}

#[test]
fn the_power_history_includes_the_cross_feed() {
    // Only the left input plays; the right speaker's power is the cross path's.
    let mut corrector = recording(0.5, [1.0, 2.0]);
    let _ = run(&mut corrector, &[0.25], &[0.0]);
    let u = 2.0 * 0.5 * 0.25;
    assert!(close(
        &corrector.residuals()[1].powers,
        &running_power(&[u])
    ));
}

#[test]
fn the_power_history_carries_across_blocks() {
    let left = [0.25, -0.5, 0.75, 0.0, 0.0, 0.5, -0.25];
    let right = [0.0, 0.125, -0.75, 0.5, 0.25, 0.0, 0.0];
    let mut whole = recording(0.0, [0.5, 4.0]);
    let _ = run(&mut whole, &left, &right);
    let mut blocks = recording(0.0, [0.5, 4.0]);
    for (start, end) in [(0, 1), (1, 4), (4, 4), (4, 7)] {
        let _ = run(&mut blocks, &left[start..end], &right[start..end]);
    }
    for speaker in 0..2 {
        assert_eq!(
            blocks.residuals()[speaker].powers,
            whole.residuals()[speaker].powers
        );
    }
}

#[test]
fn a_reset_returns_both_power_histories_to_zero() {
    let mut corrector = recording(0.0, [0.5, 4.0]);
    let _ = run(&mut corrector, &[0.25, -0.5], &[0.125, 0.75]);
    assert!(corrector.powers().iter().all(|&p| p > 0.0));
    let first = corrector.residuals().clone();
    corrector.reset();
    assert_eq!(corrector.powers(), [0.0, 0.0]);
    let _ = run(&mut corrector, &[0.25, -0.5], &[0.125, 0.75]);
    for (again, first) in corrector.residuals().iter().zip(&first) {
        assert_eq!(again.powers, first.powers);
    }
}

#[test]
fn the_power_history_keeps_running_in_bypass() {
    let mut on = recording(0.0, [0.5, 4.0]);
    let mut off = recording(0.0, [0.5, 4.0]);
    off.switch(false);
    let _ = run(&mut on, &[0.25, -0.5], &[0.125, 0.75]);
    let _ = run(&mut off, &[0.25, -0.5], &[0.125, 0.75]);
    assert_eq!(on.powers(), off.powers());
}

#[test]
fn the_power_histories_are_the_one_given() {
    let corrector = Corrector::new(
        filters(0.0, 0.0),
        PolynomialResidual::new(vec![]),
        [1.0, 1.0],
        PowerHistory::new(44_100.0, 0.8),
    );
    for history in corrector.power_histories() {
        assert_eq!(history.sample_rate(), 44_100.0);
        assert_eq!(history.time_constant_s(), 0.8);
        assert_eq!(history.power(), 0.0);
    }
}

/// The identity residual, recording what it sees, that gives NaN for a drive
/// at or above 0.9 instead.
#[derive(Clone, Default)]
struct Spiky {
    seen: Recording,
}

impl Residual for Spiky {
    fn step(&mut self, scaled: f64, power: f64) -> f64 {
        let correction = self.seen.step(scaled, power);
        if scaled >= 0.9 { f64::NAN } else { correction }
    }

    fn reset(&mut self) {
        self.seen.reset();
    }
}

/// One block through the corrector: the output, the uncorrected signal and
/// what the check found.
fn checked<R: Residual>(
    corrector: &mut Corrector<R>,
    left: &[f32],
    right: &[f32],
) -> ([Vec<f32>; 2], [Vec<f32>; 2], Option<OutputFault>) {
    let (mut l, mut r) = (vec![f32::NAN; left.len()], vec![f32::NAN; right.len()]);
    let (mut pl, mut pr) = (vec![f32::NAN; left.len()], vec![f32::NAN; right.len()]);
    let fault = corrector.process([left, right], [&mut l, &mut r], [&mut pl, &mut pr]);
    ([l, r], [pl, pr], fault)
}

#[test]
fn a_nan_on_one_speaker_sends_both_uncorrected_and_resets_both() {
    let mut corrector = Corrector::new(filters(0.0, 0.0), Spiky::default(), [1.0, 1.0], history());
    let (out, _, fault) = checked(&mut corrector, &[0.25, 0.5], &[0.125, 0.25]);
    assert_eq!(fault, None);
    assert_eq!(out, [vec![0.5, 1.0], vec![0.25, 0.5]]);
    let (out, plain, fault) = checked(&mut corrector, &[0.25, -0.5], &[0.95, 0.25]);
    assert_eq!(
        fault,
        Some(OutputFault::Nonfinite {
            block_start: 2,
            samples: [0, 1]
        })
    );
    assert_eq!(out, plain);
    assert_eq!(out, [vec![0.25, -0.5], vec![0.95, 0.25]]);
    assert!(corrector.residuals().iter().all(|r| r.seen.seen.is_empty()));
    assert_eq!(corrector.powers(), [0.0, 0.0]);
    // The next block is corrected again, from rest, and the stream goes on.
    let (out, _, fault) = checked(&mut corrector, &[0.25], &[-0.125]);
    assert_eq!(fault, None);
    assert_eq!(out, [vec![0.5], vec![-0.25]]);
    assert_eq!(corrector.residuals()[1].seen.seen, [-0.125]);
    assert!(close(
        &corrector.residuals()[1].seen.powers,
        &running_power(&[-0.125])
    ));
    assert_eq!(corrector.position(), 5);
}

#[test]
fn a_correction_too_large_for_the_output_is_a_fault() {
    // 1e40 · 0.25 is finite in 64-bit but infinite once rounded to the 32-bit output.
    let residual = PolynomialResidual::new(vec![1e40]);
    let mut corrector = Corrector::new(filters(0.0, 0.0), residual, [1.0, 1.0], history());
    let (out, _, fault) = checked(&mut corrector, &[0.5, 0.0], &[0.0, -0.5]);
    assert_eq!(
        fault,
        Some(OutputFault::Nonfinite {
            block_start: 0,
            samples: [1, 1]
        })
    );
    assert_eq!(out, [vec![0.5, 0.0], vec![0.0, -0.5]]);
}

#[test]
fn a_finite_block_is_not_a_fault_however_large() {
    let residual = PolynomialResidual::new(vec![1e30]);
    let mut corrector = Corrector::new(filters(0.0, 0.0), residual, [1.0, 1.0], history());
    let (out, _, fault) = checked(&mut corrector, &[0.5], &[-0.5]);
    assert_eq!(fault, None);
    assert_eq!(
        out,
        [
            vec![(0.5 + 1e30 * 0.25) as f32],
            vec![(-0.5 + 1e30 * 0.25) as f32]
        ]
    );
}

#[test]
fn reset_residuals_keeps_the_filters_and_the_position() {
    let mut corrector = recording(0.5, [1.0, 2.0]);
    let _ = run(&mut corrector, &[0.25, -0.5], &[0.125, 0.75]);
    corrector.reset_residuals();
    assert_eq!(corrector.powers(), [0.0, 0.0]);
    assert!(corrector.residuals().iter().all(|r| r.seen.is_empty()));
    assert_eq!(corrector.position(), 2);
}
