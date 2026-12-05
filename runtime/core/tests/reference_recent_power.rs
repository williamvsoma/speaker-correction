//! Each speaker's power history in the Rust corrector, against the Python
//! system's (ADR 0002, corrector.md Inputs): `runtime/reference/recent-power/`,
//! written by `uv run speaker-correction runtime-reference`. The power each
//! speaker's residual call is given must be the Python feature at every drive
//! frame, and the output of a stand-in residual that uses it the Python
//! output, however the stream is cut into blocks. The two channels differ, so
//! a history shared by the speakers, or one taken in the wrong units, shows.
//! Generated samples only: nothing plays.

use speaker_correction_core::{Corrector, LinearFilters, LinearPaths, PowerHistory, Residual};

const INPUT: &[u8] = include_bytes!("../../reference/recent-power/input.f32");
const POWER: &[u8] = include_bytes!("../../reference/recent-power/power.f32");
const EXPECTED: &[u8] = include_bytes!("../../reference/recent-power/expected.f32");
const LEFT_TO_LEFT: &[u8] = include_bytes!("../../reference/recent-power/left_to_left.f32");
const RIGHT_TO_RIGHT: &[u8] = include_bytes!("../../reference/recent-power/right_to_right.f32");
const LEFT_TO_RIGHT: &[u8] = include_bytes!("../../reference/recent-power/left_to_right.f32");
const RIGHT_TO_LEFT: &[u8] = include_bytes!("../../reference/recent-power/right_to_left.f32");
const METADATA: &str = include_str!("../../reference/recent-power/metadata.json");

/// The output tolerance `metadata.json` states, in full scale.
const TOLERANCE: f32 = 1e-6;
/// The power tolerance it states, relative to the larger of the power and
/// `POWER_FLOOR`.
const POWER_TOLERANCE: f64 = 1e-5;
const POWER_FLOOR: f64 = 1e-6;
const CHANNELS: [&str; 2] = ["left", "right"];

fn samples(bytes: &[u8]) -> Vec<f32> {
    let (whole, rest) = bytes.as_chunks::<4>();
    assert!(rest.is_empty(), "whole 32-bit samples");
    whole.iter().copied().map(f32::from_le_bytes).collect()
}

/// Interleaved frames, left then right, as two channels.
fn deinterleave(bytes: &[u8]) -> [Vec<f32>; 2] {
    let interleaved = samples(bytes);
    assert_eq!(interleaved.len() % 2, 0, "whole stereo frames");
    let channel = |c: usize| interleaved.iter().skip(c).step_by(2).copied().collect();
    [channel(0), channel(1)]
}

/// The text after the first `"key": ` in metadata.json, up to the end of its
/// value: the line for a number, the closing bracket for a list.
fn metadata(key: &str) -> &'static str {
    let needle = format!("\"{key}\": ");
    let start = METADATA
        .find(&needle)
        .unwrap_or_else(|| panic!("{key} is in metadata.json"))
        + needle.len();
    let rest = &METADATA[start..];
    if rest.starts_with('[') {
        let end = rest
            .find(']')
            .unwrap_or_else(|| panic!("{key}'s list is closed"));
        return &rest[..=end];
    }
    rest.lines().next().unwrap().trim_end_matches(',')
}

fn number(key: &str) -> usize {
    metadata(key).parse().unwrap()
}

fn float(key: &str) -> f64 {
    metadata(key).parse().unwrap()
}

/// Every number in a flat metadata list, in order.
fn floats(key: &str) -> Vec<f64> {
    metadata(key)
        .trim_matches(|c| c == '[' || c == ']')
        .split(',')
        .map(|s| s.trim().parse().unwrap())
        .collect()
}

fn pair(key: &str) -> [usize; 2] {
    let values = floats(key);
    assert_eq!(values.len(), 2, "{key} is two numbers");
    [values[0], values[1]].map(|v| v as usize)
}

fn gains() -> [f64; 2] {
    floats("speaker_gains").try_into().unwrap()
}

fn history() -> PowerHistory {
    PowerHistory::new(float("sample_rate"), float("power_time_constant_s"))
}

/// The stand-in residual of the reference: its correction of a gain-scaled
/// drive u with power history p is c·u·p. It records every power it is given:
/// its state, cleared by a reset.
#[derive(Clone)]
struct PowerStandIn {
    coefficient: f64,
    powers: Vec<f64>,
}

impl PowerStandIn {
    fn new() -> Self {
        Self {
            coefficient: float("coefficient"),
            powers: Vec::new(),
        }
    }
}

impl Residual for PowerStandIn {
    fn step(&mut self, scaled: f64, power: f64) -> f64 {
        self.powers.push(power);
        self.coefficient * scaled * power
    }

    fn reset(&mut self) {
        self.powers.clear();
    }
}

fn linear_filters() -> LinearFilters {
    LinearFilters::new(
        LinearPaths {
            left_to_left: samples(LEFT_TO_LEFT),
            right_to_right: samples(RIGHT_TO_RIGHT),
            left_to_right: samples(LEFT_TO_RIGHT),
            right_to_left: samples(RIGHT_TO_LEFT),
        },
        number("lookahead"),
        pair("alignment"),
    )
}

fn corrector_with(gains: [f64; 2], history: PowerHistory) -> Corrector<PowerStandIn> {
    Corrector::new(linear_filters(), PowerStandIn::new(), gains, history)
}

fn corrector() -> Corrector<PowerStandIn> {
    corrector_with(gains(), history())
}

/// The input and the tail of silence through the corrector, in blocks whose
/// sizes `sizes` gives in turn, from where it stands; the emitted drives.
fn stream(
    corrector: &mut Corrector<PowerStandIn>,
    sizes: &mut impl Iterator<Item = usize>,
) -> [Vec<f32>; 2] {
    let tail = corrector.latency();
    let padded: [Vec<f32>; 2] = deinterleave(INPUT).map(|mut channel| {
        channel.resize(channel.len() + tail, 0.0);
        channel
    });
    let frames = padded[0].len();
    let mut drives = [vec![f32::NAN; frames], vec![f32::NAN; frames]];
    let (mut pl, mut pr) = (vec![f32::NAN; frames], vec![f32::NAN; frames]);
    let mut start = 0;
    while start < frames {
        let end = (start + sizes.next().unwrap()).min(frames);
        let [left, right] = &mut drives;
        corrector.process(
            [&padded[0][start..end], &padded[1][start..end]],
            [&mut left[start..end], &mut right[start..end]],
            [&mut pl[start..end], &mut pr[start..end]],
        );
        start = end;
    }
    drives
}

/// The powers each speaker's residual call was given, from rest.
fn powers(corrector: &Corrector<PowerStandIn>) -> [&[f64]; 2] {
    let [left, right] = corrector.residuals();
    [&left.powers, &right.powers]
}

/// The first power of either speaker further than the tolerance from the
/// Python feature, named by its speaker and drive frame.
fn first_power_mismatch(actual: [&[f64]; 2], expected: &[Vec<f32>; 2]) -> Option<String> {
    for (speaker, name) in CHANNELS.iter().enumerate() {
        if actual[speaker].len() != expected[speaker].len() {
            return Some(format!(
                "{name} speaker: {} powers given, {} expected",
                actual[speaker].len(),
                expected[speaker].len()
            ));
        }
        for (frame, (&a, &e)) in actual[speaker].iter().zip(&expected[speaker]).enumerate() {
            let e = f64::from(e);
            let difference = (a - e).abs() / e.abs().max(POWER_FLOOR);
            if difference > POWER_TOLERANCE || difference.is_nan() {
                return Some(format!(
                    "{name} speaker's power, drive frame {frame}: Rust {a:e}, Python {e:e}, \
                     relative difference {difference:e}"
                ));
            }
        }
    }
    None
}

/// The first output sample of either speaker further than the tolerance from
/// the expected one.
fn first_mismatch(actual: &[Vec<f32>; 2], expected: &[Vec<f32>; 2]) -> Option<String> {
    for (speaker, name) in CHANNELS.iter().enumerate() {
        assert_eq!(actual[speaker].len(), expected[speaker].len());
        for (frame, (&a, &e)) in actual[speaker].iter().zip(&expected[speaker]).enumerate() {
            let difference = (a - e).abs();
            if difference > TOLERANCE || difference.is_nan() {
                return Some(format!(
                    "{name} speaker, drive frame {frame}: Rust {a:e}, Python {e:e}, \
                     difference {difference:e} over the tolerance {TOLERANCE:e}"
                ));
            }
        }
    }
    None
}

fn assert_matches(corrector: &Corrector<PowerStandIn>, drives: &[Vec<f32>; 2], what: &str) {
    if let Some(mismatch) = first_power_mismatch(powers(corrector), &deinterleave(POWER)) {
        panic!("{what}: {mismatch}");
    }
    if let Some(mismatch) = first_mismatch(drives, &deinterleave(EXPECTED)) {
        panic!("{what}: {mismatch}");
    }
}

#[test]
fn the_files_are_what_the_metadata_says() {
    assert_eq!(metadata("sample_format"), "\"float32 little-endian\"");
    assert_eq!(metadata("tolerance").parse::<f32>().unwrap(), TOLERANCE);
    assert_eq!(float("power_tolerance"), POWER_TOLERANCE);
    let frames = number("frames");
    let [left, right] = deinterleave(INPUT);
    assert_eq!((left.len(), right.len()), (frames, frames));
    for file in [POWER, EXPECTED] {
        let [left, right] = deinterleave(file);
        assert_eq!(
            (left.len(), right.len()),
            (number("emitted"), number("emitted"))
        );
    }
    assert_eq!(number("emitted"), frames + number("tail"));
    assert_eq!(corrector().latency(), number("tail"));
}

#[test]
fn the_power_history_moves_the_pythons_fraction() {
    let fraction = history().fraction();
    let python = float("power_fraction");
    assert!(
        (fraction - python).abs() <= 4.0 * f64::EPSILON * python,
        "Rust {fraction:e}, Python {python:e}"
    );
}

#[test]
fn the_two_speakers_powers_differ() {
    // Each speaker's history leads somewhere: a shared one could match neither.
    let [left, right] = deinterleave(POWER);
    let ratios: Vec<f32> = left
        .iter()
        .zip(&right)
        .filter(|(l, _)| **l > 0.0)
        .map(|(l, r)| r / l)
        .collect();
    assert!(
        ratios.iter().any(|&r| r > 10.0),
        "the right leads somewhere"
    );
    assert!(ratios.iter().any(|&r| r < 0.2), "the left leads somewhere");
}

#[test]
fn every_power_and_sample_matches_python_in_blocks_of_any_size() {
    for size in [64, 192, 480, 1, 7, usize::MAX] {
        let mut corrector = corrector();
        let drives = stream(&mut corrector, &mut core::iter::repeat(size));
        assert_matches(&corrector, &drives, &format!("in blocks of {size}"));
    }
    let partition: Vec<usize> = floats("partition").iter().map(|&s| s as usize).collect();
    let mut corrector = corrector();
    let drives = stream(&mut corrector, &mut partition.iter().copied().cycle());
    assert_matches(&corrector, &drives, "in a changing partition");
}

#[test]
fn every_block_size_from_1_to_100_gives_the_same_powers() {
    let mut whole = corrector();
    let _ = stream(&mut whole, &mut core::iter::once(usize::MAX));
    for size in 1..=100 {
        let mut corrector = corrector();
        let _ = stream(&mut corrector, &mut core::iter::repeat(size));
        assert_eq!(
            powers(&corrector),
            powers(&whole),
            "in blocks of {size}: the same powers as in one block, bit for bit"
        );
    }
}

#[test]
fn where_each_history_stands_is_the_last_power_given() {
    let mut corrector = corrector();
    let _ = stream(&mut corrector, &mut core::iter::repeat(64));
    let [left, right] = powers(&corrector);
    assert_eq!(
        corrector.powers(),
        [*left.last().unwrap(), *right.last().unwrap()]
    );
    assert!(corrector.powers().iter().all(|&p| p > 0.0));
}

#[test]
fn a_reset_returns_both_histories_to_zero_and_the_same_powers_follow() {
    let mut corrector = corrector();
    // Stop part of the way through, while both speakers play, as a restart
    // for the output check may.
    let frames = 2000;
    let [left, right] = deinterleave(INPUT);
    let (mut l, mut r) = (vec![0.0; frames], vec![0.0; frames]);
    let (mut pl, mut pr) = (vec![0.0; frames], vec![0.0; frames]);
    corrector.process(
        [&left[..frames], &right[..frames]],
        [&mut l, &mut r],
        [&mut pl, &mut pr],
    );
    assert!(corrector.powers().iter().all(|&p| p > 1e-3));

    corrector.reset();

    assert_eq!(
        corrector.powers(),
        [0.0, 0.0],
        "the documented rest: cold, 0"
    );
    assert!(corrector.power_histories().iter().all(|h| h.power() == 0.0));
    assert_eq!(corrector.position(), 0);
    let drives = stream(&mut corrector, &mut core::iter::repeat(192));
    assert_matches(&corrector, &drives, "after a reset, in blocks of 192");
}

#[test]
fn without_a_reset_the_histories_carry_into_the_next_stream() {
    let mut corrector = corrector();
    let _ = stream(&mut corrector, &mut core::iter::repeat(64));
    let emitted = number("emitted");
    let _ = stream(&mut corrector, &mut core::iter::repeat(64));
    let [left, right] = powers(&corrector);
    let again = [&left[emitted..], &right[emitted..]];
    let mismatch = first_power_mismatch(again, &deinterleave(POWER));
    assert!(
        mismatch.is_some_and(|m| m.contains("drive frame 0")),
        "the second stream starts warm"
    );
}

#[test]
fn a_feature_left_out_or_in_the_wrong_units_is_caught() {
    let [left, right] = gains();
    for (gains, history, what) in [
        ([right, left], history(), "the gains swapped"),
        ([1.0, 1.0], history(), "no gains"),
        (
            gains(),
            PowerHistory::new(44_100.0, float("power_time_constant_s")),
            "the time constant at another sample rate",
        ),
        (
            gains(),
            PowerHistory::new(float("sample_rate"), 0.8),
            "the corrector's starting time constant",
        ),
    ] {
        let mut corrector = corrector_with(gains, history);
        let drives = stream(&mut corrector, &mut core::iter::repeat(64));
        let python = deinterleave(POWER);
        for speaker in 0..2 {
            let mut one = [&[][..], &[][..]];
            one[speaker] = powers(&corrector)[speaker];
            let mut expected = [Vec::new(), Vec::new()];
            expected[speaker].clone_from(&python[speaker]);
            assert!(
                first_power_mismatch(one, &expected).is_some(),
                "{what}: {} speaker's powers not caught",
                CHANNELS[speaker]
            );
        }
        assert!(
            first_mismatch(&drives, &deinterleave(EXPECTED)).is_some(),
            "{what}"
        );
    }
}
