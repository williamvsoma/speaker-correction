//! The corrector's speaker gains around the residual (P-30), on small
//! made-up signals. Nothing plays.

use speaker_correction_core::{
    Corrector, LinearFilters, LinearPaths, PolynomialResidual, Residual,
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

/// A residual that gives what it was given, and records it: its state.
#[derive(Clone, Default)]
struct Recording {
    seen: Vec<f64>,
}

impl Residual for Recording {
    fn step(&mut self, scaled: f64) -> f64 {
        self.seen.push(scaled);
        scaled
    }

    fn reset(&mut self) {
        self.seen.clear();
    }
}

fn run<R: Residual>(corrector: &mut Corrector<R>, left: &[f32], right: &[f32]) -> [Vec<f32>; 2] {
    let (mut l, mut r) = (vec![f32::NAN; left.len()], vec![f32::NAN; right.len()]);
    let (mut pl, mut pr) = (vec![f32::NAN; left.len()], vec![f32::NAN; right.len()]);
    corrector.process([left, right], [&mut l, &mut r], [&mut pl, &mut pr]);
    [l, r]
}

#[test]
fn each_speaker_is_multiplied_by_its_own_gain_on_the_way_in() {
    let mut corrector = Corrector::new(filters(0.0, 0.0), Recording::default(), [0.5, 4.0]);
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
    let mut corrector = Corrector::new(filters(0.0, 0.0), residual, [0.5, 4.0]);
    let [left, right] = run(&mut corrector, &[0.5], &[0.5]);
    assert_eq!(left, [0.5 + 0.5 * 0.25]);
    assert_eq!(right, [0.5 + 4.0 * 0.25]);
}

#[test]
fn the_residual_sees_each_speakers_full_drive_cross_feed_included() {
    // Only the left input plays; the right speaker's drive is the cross path's.
    let mut corrector = Corrector::new(filters(0.5, 0.0), Recording::default(), [1.0, 2.0]);
    let _ = run(&mut corrector, &[0.25], &[0.0]);
    assert_eq!(corrector.residuals()[1].seen, [2.0 * 0.5 * 0.25]);
}

#[test]
fn each_speaker_has_its_own_state_and_a_reset_clears_both() {
    let mut corrector = Corrector::new(filters(0.0, 0.0), Recording::default(), [1.0, 1.0]);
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
    assert_eq!(residual.step(2.0), 0.5 * 4.0 - 0.75 * 8.0);
    assert_eq!(residual.step(0.0), 0.0);
    assert_eq!(PolynomialResidual::new(vec![]).step(0.3), 0.0);
    assert_eq!(residual.coefficients(), [0.5, -0.75]);
}

#[test]
fn a_zero_residual_leaves_the_linear_drive_unchanged() {
    let input = [[0.1, -0.3, 0.7f32], [0.2, 0.9, -0.4]];
    let mut linear = filters(0.3, -0.2);
    let (mut l, mut r) = ([0.0f32; 3], [0.0f32; 3]);
    linear.process([&input[0], &input[1]], [&mut l, &mut r]);
    let zero = PolynomialResidual::new(vec![0.0, 0.0]);
    let mut corrector = Corrector::new(filters(0.3, -0.2), zero, [0.625, 1.75]);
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
    );
}

#[test]
#[should_panic(expected = "gain must be a finite number above 0")]
fn a_negative_or_infinite_gain_is_refused() {
    let _ = Corrector::new(
        filters(0.0, 0.0),
        PolynomialResidual::new(vec![]),
        [-1.0, f64::INFINITY],
    );
}

#[test]
#[should_panic(expected = "every coefficient must be finite")]
fn a_coefficient_not_finite_is_refused() {
    let _ = PolynomialResidual::new(vec![f64::NAN]);
}
