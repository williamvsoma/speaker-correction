//! The few functions of a float the core needs. It has no `std`, and so no
//! `f64::exp_m1`, `ln` or `tan`; these are its own, each within a few units
//! in the last place of the true value over the range it is used on.

use core::f64::consts::{LN_2, LN_10, SQRT_2};

/// e^x − 1 for x in [−1, 0], by its Taylor series. Every term shrinks by at
/// least the step's own factor, so the sum is within a few units in the last
/// place of the true value.
pub(crate) fn exp_m1(x: f64) -> f64 {
    debug_assert!((-1.0..=0.0).contains(&x));
    let mut term = x;
    let mut sum = 0.0;
    let mut k = 1.0;
    while sum + term != sum {
        sum += term;
        k += 1.0;
        term *= x / k;
    }
    sum
}

/// e^x for x ≤ 0: e^(x/n) to the power n, with n the whole number of steps
/// that brings x/n into [−1, 0]. Its relative error grows with n, about a unit
/// in the last place per step, as e^x's own sensitivity to a rounding of x
/// does; below x = −746, e^x is 0 in a float anyway.
pub(crate) fn exp_nonpositive(x: f64) -> f64 {
    debug_assert!(x <= 0.0);
    if x < -746.0 {
        return 0.0;
    }
    let mut steps = 1u64;
    while x / (steps as f64) < -1.0 {
        steps += 1;
    }
    let mut base = 1.0 + exp_m1(x / steps as f64);
    let mut result = 1.0;
    while steps > 0 {
        if steps & 1 == 1 {
            result *= base;
        }
        base *= base;
        steps >>= 1;
    }
    result
}

/// 2^54: lifts a subnormal x into the normal range, exactly.
const TWO_TO_54: f64 = 18_014_398_509_481_984.0;

/// The natural logarithm of a finite x above 0: x = m·2^e with m in
/// [√½, √2), and ln m = 2·atanh((m − 1)/(m + 1)) by its series.
pub(crate) fn ln(x: f64) -> f64 {
    debug_assert!(x.is_finite() && x > 0.0);
    let (mut x, mut exponent) = (x, 0i64);
    if x < f64::MIN_POSITIVE {
        x *= TWO_TO_54;
        exponent -= 54;
    }
    let bits = x.to_bits();
    exponent += ((bits >> 52) & 0x7ff) as i64 - 1023;
    let mut mantissa = f64::from_bits((bits & ((1u64 << 52) - 1)) | (1023u64 << 52));
    if mantissa >= SQRT_2 {
        mantissa /= 2.0;
        exponent += 1;
    }
    let t = (mantissa - 1.0) / (mantissa + 1.0);
    let t2 = t * t;
    let mut power = t;
    let mut sum = 0.0;
    let mut k = 1.0;
    while sum + power / k != sum {
        sum += power / k;
        power *= t2;
        k += 2.0;
    }
    exponent as f64 * LN_2 + 2.0 * sum
}

/// The base-10 logarithm of a finite x above 0.
pub(crate) fn log10(x: f64) -> f64 {
    ln(x) / LN_10
}

/// tan x for x in [0, π/2), from the Taylor series of sin and cos.
pub(crate) fn tan(x: f64) -> f64 {
    debug_assert!((0.0..core::f64::consts::FRAC_PI_2).contains(&x));
    let x2 = x * x;
    let (mut sin, mut sin_term) = (0.0, x);
    let (mut cos, mut cos_term) = (0.0, 1.0);
    let mut k = 0.0;
    while sin + sin_term != sin || cos + cos_term != cos {
        sin += sin_term;
        cos += cos_term;
        sin_term *= -x2 / ((k + 2.0) * (k + 3.0));
        cos_term *= -x2 / ((k + 1.0) * (k + 2.0));
        k += 2.0;
    }
    sin / cos
}

#[cfg(test)]
mod tests {
    extern crate std;

    use super::{exp_nonpositive, ln, log10, tan};

    fn relative(a: f64, b: f64) -> f64 {
        ((a - b) / b).abs()
    }

    #[test]
    fn ln_and_log10_are_within_a_few_units_in_the_last_place() {
        for x in [
            1e-300, 1e-200, 4.6e-21, 1e-6, 0.0259, 0.5, 0.7072, 1.0, 1.5, 2.0, 10.0, 1e10, 5e-324,
            2.2e-308,
        ] {
            assert!(
                relative(ln(x), x.ln()) < 4.0 * f64::EPSILON || x == 1.0,
                "ln {x}"
            );
            if x != 1.0 {
                assert!(
                    relative(log10(x), x.log10()) < 4.0 * f64::EPSILON,
                    "log10 {x}"
                );
            }
        }
        assert_eq!(ln(1.0), 0.0);
    }

    #[test]
    fn exp_of_a_nonpositive_number_is_within_a_unit_in_the_last_place_per_step() {
        for x in [0.0f64, -1e-9, -0.3, -1.0, -1.5, -37.5, -100.0, -700.0] {
            let steps = x.abs().ceil().max(1.0);
            assert!(
                relative(exp_nonpositive(x), x.exp()) < 2.0 * steps * f64::EPSILON,
                "exp {x}"
            );
        }
        assert_eq!(exp_nonpositive(-1e6), 0.0);
    }

    #[test]
    fn tan_is_within_a_few_units_in_the_last_place() {
        for x in [0.0, 1e-3, 0.17, 0.37, 1.0, 1.5] {
            let error = if x == 0.0 {
                tan(x).abs()
            } else {
                relative(tan(x), x.tan())
            };
            assert!(error < 4.0 * f64::EPSILON, "tan {x}");
        }
    }
}
