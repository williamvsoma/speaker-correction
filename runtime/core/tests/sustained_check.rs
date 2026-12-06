//! The sustained part of the playback pre-check (level-limits.md, The
//! check) on small made-up signals: the limits are an input under the
//! measured limits' contract, a refused or stale verdict never moves the
//! playback history, and a sample that is not finite never plays. Fixture
//! limits only; nothing reads `rig/measured.toml`, and nothing plays.

use speaker_correction_core::{
    Average, Band, Failure, LEVELS, NotAdmitted, SpeakerHistory, SustainedCheck, SustainedLimits,
};

const RATE: f64 = 48_000.0;

/// Fixture limits, not the starting values (−11, −14, −24, −27).
fn fixture() -> SustainedLimits {
    SustainedLimits::new(-12.0, -20.0, -30.0, -33.0).unwrap()
}

fn tone(frequency: f64, amplitude: f64, frames: usize) -> Vec<f32> {
    (0..frames)
        .map(|n| {
            (amplitude * (2.0 * std::f64::consts::PI * frequency * n as f64 / RATE).sin()) as f32
        })
        .collect()
}

#[test]
fn the_limits_are_the_four_given_each_under_its_key() {
    let limits = fixture();
    assert_eq!(limits.dbfs(Band::Woofer, Average::Fast), -12.0);
    assert_eq!(limits.dbfs(Band::Woofer, Average::Slow), -20.0);
    assert_eq!(limits.dbfs(Band::Tweeter, Average::Fast), -30.0);
    assert_eq!(limits.dbfs(Band::Tweeter, Average::Slow), -33.0);
    assert_eq!(
        SustainedLimits::KEYS,
        [
            "sustained_limits.woofer_fast_dbfs",
            "sustained_limits.woofer_slow_dbfs",
            "sustained_limits.tweeter_fast_dbfs",
            "sustained_limits.tweeter_slow_dbfs",
        ]
    );
    assert_eq!(SustainedCheck::new(RATE, limits).limits(), limits);
}

#[test]
fn a_limit_that_is_not_finite_is_refused_naming_its_key() {
    for (k, bad) in [
        (0, f64::NAN),
        (1, f64::INFINITY),
        (2, f64::NEG_INFINITY),
        (3, f64::NAN),
    ] {
        let mut values = [-12.0, -20.0, -30.0, -33.0];
        values[k] = bad;
        let error = SustainedLimits::new(values[0], values[1], values[2], values[3]).unwrap_err();
        assert_eq!(error.key, SustainedLimits::KEYS[k]);
        assert!(
            error.to_string().contains(SustainedLimits::KEYS[k]),
            "{error}"
        );
    }
}

#[test]
fn the_fixture_limits_drive_the_verdict() {
    // A 5 kHz tone at −26 dBFS RMS held 1 s: the tweeter fast average reaches
    // about −28 dBFS. The starting limit (−24) would pass it; the fixture's
    // −30 refuses it, and a fixture of −20 passes it.
    let signal = tone(5000.0, 0.0708, 48_000);
    let strict = SustainedCheck::new(RATE, fixture()).check(&signal, &signal);
    assert!(!strict.plays());
    assert!(strict.failures().any(|f| matches!(
        f,
        Failure::Exceeds {
            band: Band::Tweeter,
            average: Average::Fast,
            ..
        }
    )));
    let lenient = SustainedLimits::new(-12.0, -20.0, -20.0, -20.0).unwrap();
    assert!(
        SustainedCheck::new(RATE, lenient)
            .check(&signal, &signal)
            .plays()
    );
}

#[test]
fn a_level_at_its_limit_passes_and_just_above_is_refused() {
    let left = tone(300.0, 0.5, 4800);
    let right = tone(7000.0, 0.1, 4800);
    let measured = SustainedCheck::new(RATE, fixture()).check(&left, &right);
    let level = |s, (b, a)| measured.level_dbfs(s, b, a);
    let highest = LEVELS.map(|l| level(0, l).max(level(1, l)));
    let at = SustainedLimits::new(highest[0], highest[1], highest[2], highest[3]).unwrap();
    assert!(SustainedCheck::new(RATE, at).check(&left, &right).plays());
    let below =
        SustainedLimits::new(highest[0], highest[1], highest[2] - 1e-9, highest[3]).unwrap();
    let verdict = SustainedCheck::new(RATE, below).check(&left, &right);
    let failures: Vec<Failure> = verdict.failures().collect();
    assert_eq!(failures.len(), 1, "{failures:?}");
    assert!(failures[0].excess_db() > 0.0 && failures[0].excess_db() < 1e-6);
}

#[test]
fn each_speaker_is_judged_on_its_own_signal() {
    // Opposite polarity on the two speakers cancels in a sum; each speaker
    // alone is still loud.
    let left = tone(300.0, 0.9, 9600);
    let right: Vec<f32> = left.iter().map(|x| -x).collect();
    let verdict = SustainedCheck::new(RATE, fixture()).check(&left, &right);
    let speakers: Vec<usize> = verdict
        .failures()
        .map(|f| match f {
            Failure::Exceeds { speaker, .. } | Failure::NotFinite { speaker } => speaker,
        })
        .collect();
    assert!(
        speakers.contains(&0) && speakers.contains(&1),
        "{speakers:?}"
    );
    // A silent speaker from a cold history reads minus infinity.
    let quiet = SustainedCheck::new(RATE, fixture()).check(&left, &vec![0.0; 9600]);
    for (band, average) in LEVELS {
        assert_eq!(quiet.level_dbfs(1, band, average), f64::NEG_INFINITY);
    }
}

#[test]
fn a_sample_that_is_not_finite_never_plays_and_moves_nothing() {
    let mut check = SustainedCheck::new(RATE, fixture());
    let mut left = tone(300.0, 0.01, 480);
    left[100] = f32::NAN;
    let right = tone(300.0, 0.01, 480);
    let verdict = check.check(&left, &right);
    assert!(!verdict.plays());
    let failures: Vec<Failure> = verdict.failures().collect();
    assert_eq!(failures, [Failure::NotFinite { speaker: 0 }]);
    assert_eq!(failures[0].excess_db(), f64::INFINITY);
    assert!(verdict.level_dbfs(0, Band::Woofer, Average::Fast).is_nan());
    assert!(
        verdict
            .level_dbfs(1, Band::Woofer, Average::Fast)
            .is_finite()
    );
    assert_eq!(check.admit(&verdict), Err(NotAdmitted::Refused));
    assert_eq!(*check.history(), [SpeakerHistory::COLD; 2]);
    left[100] = f32::INFINITY;
    assert!(!check.check(&right, &left).plays());
}

#[test]
fn a_verdict_examined_from_another_history_is_stale() {
    let mut check = SustainedCheck::new(RATE, fixture());
    let span = tone(300.0, 0.1, 480);
    let first = check.check(&span, &span);
    let second = check.check(&span, &span);
    check.admit(&first).unwrap();
    let after = *check.history();
    assert_eq!(check.admit(&second), Err(NotAdmitted::Stale));
    assert_eq!(*check.history(), after);

    let verdict = check.check(&span, &span);
    check.rest(1);
    assert_eq!(check.admit(&verdict), Err(NotAdmitted::Stale));

    let other = SustainedCheck::new(RATE, SustainedLimits::new(0.0, 0.0, 0.0, 0.0).unwrap());
    let elsewhere = other.check(&span, &span);
    let mut fresh = SustainedCheck::new(RATE, fixture());
    assert_eq!(fresh.admit(&elsewhere), Err(NotAdmitted::Stale));
}

#[test]
fn a_rest_lets_the_averages_fall_and_no_rest_leaves_them() {
    let mut check = SustainedCheck::new(RATE, fixture());
    let span = tone(300.0, 0.3, 4800);
    let verdict = check.check(&span, &span);
    check.admit(&verdict).unwrap();
    let hot = *check.history();
    check.rest(0);
    assert_eq!(*check.history(), hot);
    check.rest(10 * 48_000);
    let cooled = check.history()[0];
    for (band, average) in LEVELS {
        assert!(cooled.average(band, average) < hot[0].average(band, average));
    }
    // The fast average falls faster than the slow.
    let fall = |b, a| cooled.average(b, a) / hot[0].average(b, a);
    assert!(fall(Band::Woofer, Average::Fast) < fall(Band::Woofer, Average::Slow));
    // A day of silence: cold for any sound.
    check.rest(24 * 3600 * 48_000);
    for (band, average) in LEVELS {
        assert!(check.history()[1].average(band, average) < 1e-300);
    }
}

#[test]
#[should_panic(expected = "as many frames")]
fn signals_of_unequal_length_are_refused() {
    let _ = SustainedCheck::new(RATE, fixture()).check(&[0.0; 3], &[0.0; 4]);
}

#[test]
#[should_panic(expected = "sample rate")]
fn a_rate_at_or_below_twice_the_crossover_is_refused() {
    let _ = SustainedCheck::new(5200.0, fixture());
}
