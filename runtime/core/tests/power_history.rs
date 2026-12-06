//! The power history (GLOSSARY.md, Running average; corrector.md, Inputs): the
//! first-order running average of a speaker's gain-scaled drive's square, on
//! small made-up signals. Nothing plays.

use speaker_correction_core::PowerHistory;

/// The fraction of the way the average moves at each sample, as the Python
/// system computes it: 1 − exp(−1 / (time constant × sample rate)).
fn python_fraction(sample_rate: f64, time_constant_s: f64) -> f64 {
    -(-1.0 / (time_constant_s * sample_rate)).exp_m1()
}

#[test]
fn it_moves_the_pythons_fraction_of_the_way_at_each_sample() {
    for (rate, tau) in [
        (48_000.0, 0.8),
        (48_000.0, 20.0),
        (48_000.0, 0.004),
        (44_100.0, 0.01),
        (48_000.0, 1.0 / 48_000.0),
        (96_000.0, 3.0e-5),
    ] {
        let history = PowerHistory::new(rate, tau);
        let expected = python_fraction(rate, tau);
        let error = (history.fraction() - expected).abs() / expected;
        assert!(
            error < 4.0 * f64::EPSILON,
            "rate {rate}, time constant {tau}: {:e} against {expected:e}",
            history.fraction()
        );
        assert_eq!(history.sample_rate(), rate);
        assert_eq!(history.time_constant_s(), tau);
    }
}

#[test]
fn it_starts_cold_at_zero_and_follows_the_first_order_average() {
    let mut history = PowerHistory::new(48_000.0, 0.004);
    assert_eq!(history.power(), 0.0);
    let a = history.fraction();
    let mut average = 0.0f64;
    for &square in &[0.25, 0.0, 1.0, 0.5, 0.0, 0.0] {
        average += a * (square - average);
        assert_eq!(history.step(square), average);
        assert_eq!(history.power(), average);
    }
}

#[test]
fn after_one_time_constant_of_a_steady_input_it_has_covered_about_63_percent() {
    let mut history = PowerHistory::new(48_000.0, 0.01);
    let mut power = 0.0;
    for _ in 0..480 {
        power = history.step(1.0);
    }
    assert!((power - (1.0 - (-1.0f64).exp())).abs() < 1e-3, "{power}");
}

#[test]
fn a_reset_returns_it_to_zero() {
    let mut history = PowerHistory::new(48_000.0, 0.004);
    history.step(0.5);
    assert!(history.power() > 0.0);
    history.reset();
    assert_eq!(history.power(), 0.0);
    let mut fresh = PowerHistory::new(48_000.0, 0.004);
    assert_eq!(history.step(0.3), fresh.step(0.3));
}

#[test]
#[should_panic(expected = "time constant")]
fn a_time_constant_under_one_sample_is_refused() {
    let _ = PowerHistory::new(48_000.0, 0.5 / 48_000.0);
}

#[test]
#[should_panic(expected = "time constant")]
fn a_time_constant_not_finite_is_refused() {
    let _ = PowerHistory::new(48_000.0, f64::NAN);
}

#[test]
#[should_panic(expected = "sample rate")]
fn a_sample_rate_not_above_zero_is_refused() {
    let _ = PowerHistory::new(0.0, 0.8);
}
