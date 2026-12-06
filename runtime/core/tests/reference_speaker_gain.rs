//! The Rust corrector with its speaker gains around a stand-in residual,
//! against the Python system's output (ADR 0002, P-30):
//! `runtime/reference/speaker-gain/`, written by
//! `uv run speaker-correction runtime-reference`. Each speaker's full linear
//! drive, cross-feed included, is multiplied by its gain on the way into the
//! residual, and the correction divided by the same gain on the way out and
//! added to the linear drive. Every emitted sample of both speakers must be
//! the expected one's, however the stream is cut into blocks. Generated
//! samples only: nothing plays.

use speaker_correction_core::{
    Corrector, LinearFilters, LinearPaths, PolynomialResidual, PowerHistory,
};

const INPUT: &[u8] = include_bytes!("../../reference/speaker-gain/input.f32");
const LINEAR: &[u8] = include_bytes!("../../reference/speaker-gain/linear.f32");
const EXPECTED: &[u8] = include_bytes!("../../reference/speaker-gain/expected.f32");
const LEFT_TO_LEFT: &[u8] = include_bytes!("../../reference/speaker-gain/left_to_left.f32");
const RIGHT_TO_RIGHT: &[u8] = include_bytes!("../../reference/speaker-gain/right_to_right.f32");
const LEFT_TO_RIGHT: &[u8] = include_bytes!("../../reference/speaker-gain/left_to_right.f32");
const RIGHT_TO_LEFT: &[u8] = include_bytes!("../../reference/speaker-gain/right_to_left.f32");
const METADATA: &str = include_str!("../../reference/speaker-gain/metadata.json");

/// The tolerance `metadata.json` states, in full scale.
const TOLERANCE: f32 = 1e-6;
/// How far a wrong placement of the gains must move some sample of a speaker
/// for the reference to catch it.
const OBSERVABLE: f32 = 1000.0 * TOLERANCE;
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

fn coefficients() -> Vec<f64> {
    floats("coefficients")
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

fn corrector_with(gains: [f64; 2], coefficients: Vec<f64>) -> Corrector<PolynomialResidual> {
    Corrector::new(
        linear_filters(),
        PolynomialResidual::new(coefficients),
        gains,
        PowerHistory::new(48_000.0, 0.8),
    )
}

fn corrector() -> Corrector<PolynomialResidual> {
    corrector_with(gains(), coefficients())
}

fn input() -> [Vec<f32>; 2] {
    deinterleave(INPUT)
}

/// The input and `tail` frames of silence through `process`, in blocks whose
/// sizes `sizes` gives in turn, from rest; the emitted drives.
fn stream<P>(mut process: P, tail: usize, sizes: &mut impl Iterator<Item = usize>) -> [Vec<f32>; 2]
where
    P: FnMut([&[f32]; 2], [&mut [f32]; 2]),
{
    let padded: [Vec<f32>; 2] = input().map(|mut channel| {
        channel.resize(channel.len() + tail, 0.0);
        channel
    });
    let frames = padded[0].len();
    let mut drives = [vec![f32::NAN; frames], vec![f32::NAN; frames]];
    let mut start = 0;
    while start < frames {
        let end = (start + sizes.next().unwrap()).min(frames);
        let [left, right] = &mut drives;
        process(
            [&padded[0][start..end], &padded[1][start..end]],
            [&mut left[start..end], &mut right[start..end]],
        );
        start = end;
    }
    drives
}

fn corrected(
    corrector: &mut Corrector<PolynomialResidual>,
    sizes: &mut impl Iterator<Item = usize>,
) -> [Vec<f32>; 2] {
    let tail = corrector.latency();
    stream(
        |i, o| {
            let length = i[0].len();
            let (mut pl, mut pr) = (vec![f32::NAN; length], vec![f32::NAN; length]);
            corrector.process(i, o, [&mut pl, &mut pr]);
        },
        tail,
        sizes,
    )
}

/// The largest difference on each speaker.
fn largest_differences(actual: &[Vec<f32>; 2], expected: &[Vec<f32>; 2]) -> [f32; 2] {
    [0, 1].map(|s| {
        assert_eq!(
            actual[s].len(),
            expected[s].len(),
            "as many frames as expected"
        );
        actual[s]
            .iter()
            .zip(&expected[s])
            .map(|(a, e)| (a - e).abs())
            .fold(0.0, f32::max)
    })
}

/// The first sample of either speaker further than the tolerance from the
/// expected one, named by its speaker and drive frame.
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

fn assert_matches(actual: &[Vec<f32>; 2], expected: &[Vec<f32>; 2], what: &str) {
    if let Some(mismatch) = first_mismatch(actual, expected) {
        panic!("{what}: {mismatch}");
    }
}

#[test]
fn the_files_are_what_the_metadata_says() {
    assert_eq!(metadata("sample_format"), "\"float32 little-endian\"");
    assert_eq!(metadata("tolerance").parse::<f32>().unwrap(), TOLERANCE);
    let frames = number("frames");
    let [left, right] = input();
    assert_eq!((left.len(), right.len()), (frames, frames));
    for file in [LINEAR, EXPECTED] {
        let [left, right] = deinterleave(file);
        assert_eq!(
            (left.len(), right.len()),
            (number("emitted"), number("emitted"))
        );
    }
    assert_eq!(number("emitted"), frames + number("tail"));
}

#[test]
fn the_gains_are_unequal_and_neither_is_one() {
    let [left, right] = gains();
    assert_ne!(left, right);
    assert!(left != 1.0 && right != 1.0);
    assert_ne!(left * right, 1.0, "neither is the other's inverse");
    let corrector = corrector();
    assert_eq!(corrector.speaker_gains(), gains());
    assert_eq!(corrector.latency(), number("latency"));
}

#[test]
fn every_sample_matches_python_with_the_gains_around_the_stand_in() {
    let expected = deinterleave(EXPECTED);
    for size in [64, 192, 480, 1, 7, usize::MAX] {
        let actual = corrected(&mut corrector(), &mut core::iter::repeat(size));
        assert_matches(&actual, &expected, &format!("in blocks of {size}"));
    }
    let partition = [1, 64, 333, 7, 480, 2, 128, 5];
    let actual = corrected(&mut corrector(), &mut partition.iter().copied().cycle());
    assert_matches(&actual, &expected, "in a changing partition");
}

#[test]
fn the_correction_is_large_on_both_sides() {
    // The reference would catch nothing if the stand-in hardly moved the drive.
    let differences = largest_differences(&deinterleave(EXPECTED), &deinterleave(LINEAR));
    assert!(
        differences.iter().all(|&d| d > OBSERVABLE),
        "{differences:?}"
    );
}

#[test]
fn the_linear_part_alone_matches_the_pythons_linear_drive() {
    let mut filters = linear_filters();
    let tail = filters.latency();
    let actual = stream(
        |i, o| filters.process(i, o),
        tail,
        &mut core::iter::repeat(64),
    );
    assert_matches(&actual, &deinterleave(LINEAR), "the linear filters alone");
}

#[test]
fn a_zero_residual_leaves_the_linear_drive_unchanged_on_both_sides() {
    let mut filters = linear_filters();
    let tail = filters.latency();
    let linear = stream(
        |i, o| filters.process(i, o),
        tail,
        &mut core::iter::repeat(64),
    );
    for zero in [vec![0.0, 0.0], vec![0.0], vec![]] {
        let actual = corrected(
            &mut corrector_with(gains(), zero.clone()),
            &mut core::iter::repeat(64),
        );
        assert_eq!(actual, linear, "zero residual {zero:?}: sample for sample");
        assert_matches(&actual, &deinterleave(LINEAR), "zero residual");
    }
}

#[test]
fn gains_left_out_swapped_or_shared_are_caught() {
    let expected = deinterleave(EXPECTED);
    let [left, right] = gains();
    for (wrong, what, caught) in [
        ([1.0, 1.0], "no gains", [true, true]),
        ([right, left], "swapped gains", [true, true]),
        ([1.0 / left, 1.0 / right], "inverted gains", [true, true]),
        ([left, left], "the left gain on both", [false, true]),
        ([right, right], "the right gain on both", [true, false]),
    ] {
        let actual = corrected(
            &mut corrector_with(wrong, coefficients()),
            &mut core::iter::repeat(64),
        );
        let differences = largest_differences(&actual, &expected);
        for speaker in 0..2 {
            assert_eq!(
                differences[speaker] > OBSERVABLE,
                caught[speaker],
                "{what}: {} speaker differs by {:e}",
                CHANNELS[speaker],
                differences[speaker]
            );
            if !caught[speaker] {
                assert!(differences[speaker] <= TOLERANCE, "{what}");
            }
        }
    }
}

#[test]
fn a_reset_corrector_gives_the_same_samples_again() {
    let mut corrector = corrector();
    let first = corrected(&mut corrector, &mut core::iter::repeat(64));
    assert_eq!(corrector.position(), number("emitted"));
    corrector.reset();
    assert_eq!(corrector.position(), 0);
    let again = corrected(&mut corrector, &mut core::iter::repeat(333));
    assert_eq!(first, again);
}
