//! The Rust FIR filter against the Python system's output (ADR 0002): the
//! reference files in `runtime/reference/linear/`, written by
//! `uv run speaker-correction runtime-reference`. The input is stereo,
//! interleaved left then right, 32-bit little-endian floats; only the
//! left-to-left path is active. Every output sample must be within the stated
//! tolerance of the expected one. Generated samples only: nothing plays.

use speaker_correction_core::Fir;

const INPUT: &[u8] = include_bytes!("../../reference/linear/input.f32");
const EXPECTED: &[u8] = include_bytes!("../../reference/linear/expected.f32");
const LEFT_TO_LEFT: &[u8] = include_bytes!("../../reference/linear/left_to_left.f32");
const RIGHT_TO_RIGHT: &[u8] = include_bytes!("../../reference/linear/right_to_right.f32");
const LEFT_TO_RIGHT: &[u8] = include_bytes!("../../reference/linear/left_to_right.f32");
const RIGHT_TO_LEFT: &[u8] = include_bytes!("../../reference/linear/right_to_left.f32");
const METADATA: &str = include_str!("../../reference/linear/metadata.json");

/// The tolerance `metadata.json` states, in full scale.
const TOLERANCE: f32 = 1e-6;

/// The impulse at the left input's frame 0, a power of two so its output is
/// the taps exactly scaled.
const IMPULSE_AMPLITUDE: f32 = 0.5;

/// Where the left input's seeded noise starts, after the impulse has rung out.
const SEEDED_START: usize = 64;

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

/// The metadata's value for `key`, the text after `"key": ` to the line's end.
fn metadata(key: &str) -> &'static str {
    let needle = format!("\"{key}\": ");
    let start = METADATA.find(&needle).expect("the key is in metadata.json") + needle.len();
    METADATA[start..]
        .lines()
        .next()
        .unwrap()
        .trim_end_matches(',')
}

/// The first sample of any channel further than the tolerance from the
/// expected one, named by its channel and sample.
fn first_mismatch(actual: &[Vec<f32>; 2], expected: &[Vec<f32>; 2]) -> Option<String> {
    for (channel, name) in CHANNELS.iter().enumerate() {
        assert_eq!(
            actual[channel].len(),
            expected[channel].len(),
            "{name} channel: as many samples as expected"
        );
        for (sample, (&a, &e)) in actual[channel].iter().zip(&expected[channel]).enumerate() {
            let difference = (a - e).abs();
            if difference > TOLERANCE || difference.is_nan() {
                return Some(format!(
                    "{name} channel, sample {sample}: Rust {a:e}, Python {e:e}, \
                     difference {difference:e} over the tolerance {TOLERANCE:e}"
                ));
            }
        }
    }
    None
}

/// The four paths (D-14), streamed in uneven blocks as a callback would:
/// left drive = left_to_left * left + right_to_left * right, and the right
/// drive the other way round.
fn corrected(input: &[Vec<f32>; 2], blocks: &[usize]) -> [Vec<f32>; 2] {
    let [left, right] = input;
    let mut paths = [LEFT_TO_LEFT, RIGHT_TO_LEFT, RIGHT_TO_RIGHT, LEFT_TO_RIGHT]
        .map(|taps| Fir::new(samples(taps)));
    let mut output = [vec![0.0; left.len()], vec![0.0; left.len()]];
    let mut scratch = vec![0.0; left.len()];
    let mut start = 0;
    let mut sizes = blocks.iter().copied().cycle();
    while start < left.len() {
        let end = (start + sizes.next().unwrap()).min(left.len());
        for (path, (from, to)) in
            paths
                .iter_mut()
                .zip([(left, 0), (right, 0), (right, 1), (left, 1)])
        {
            path.process(&from[start..end], &mut scratch[start..end]);
            for (out, add) in output[to][start..end].iter_mut().zip(&scratch[start..end]) {
                *out += add;
            }
        }
        start = end;
    }
    output
}

#[test]
fn the_files_are_what_the_metadata_says() {
    assert_eq!(metadata("sample_format"), "\"float32 little-endian\"");
    assert_eq!(metadata("layout"), "\"interleaved frames\"");
    assert_eq!(metadata("tolerance").parse::<f32>().unwrap(), TOLERANCE);
    let frames: usize = metadata("frames").parse().unwrap();
    let [left, right] = deinterleave(INPUT);
    assert_eq!((left.len(), right.len()), (frames, frames));
    assert_eq!(samples(EXPECTED).len(), 2 * frames);
}

#[test]
fn every_output_sample_matches_the_python_reference() {
    let input = deinterleave(INPUT);
    let expected = deinterleave(EXPECTED);

    for blocks in [&[input[0].len()][..], &[1], &[7, 64, 333, 2]] {
        let actual = corrected(&input, blocks);
        if let Some(mismatch) = first_mismatch(&actual, &expected) {
            panic!("in blocks of {blocks:?}: {mismatch}");
        }
    }
}

#[test]
fn the_impulse_gives_back_every_tap_in_order_and_scale() {
    let input = deinterleave(INPUT);
    let taps = samples(LEFT_TO_LEFT);
    assert_eq!(input[0][0], IMPULSE_AMPLITUDE);
    assert!(input[0][1..SEEDED_START].iter().all(|&s| s == 0.0));

    let mut fir = Fir::new(taps.clone());
    let mut output = vec![0.0; SEEDED_START];
    fir.process(&input[0][..SEEDED_START], &mut output);

    let expected = deinterleave(EXPECTED);
    for (k, &tap) in taps.iter().enumerate() {
        assert_eq!(output[k], IMPULSE_AMPLITUDE * tap, "tap {k}");
        assert!(
            (expected[0][k] - IMPULSE_AMPLITUDE * tap).abs() <= TOLERANCE,
            "the reference's tap {k}"
        );
    }
    assert!(
        output[taps.len()..].iter().all(|&s| s == 0.0),
        "then silence"
    );
}

#[test]
fn a_mismatch_names_its_channel_and_sample() {
    let expected = deinterleave(EXPECTED);
    let mut actual = expected.clone();
    actual[1][1234] += 2.0 * TOLERANCE;

    assert_eq!(
        first_mismatch(&actual, &expected)
            .unwrap()
            .split(':')
            .next(),
        Some("right channel, sample 1234")
    );
    assert_eq!(first_mismatch(&expected, &expected), None);
}

fn taps_reversed() -> Vec<f32> {
    let mut taps = samples(LEFT_TO_LEFT);
    taps.reverse();
    taps
}

#[test]
fn reversed_or_rescaled_taps_are_caught() {
    let input = deinterleave(INPUT);
    let expected = deinterleave(EXPECTED);
    for taps in [
        taps_reversed(),
        samples(LEFT_TO_LEFT).iter().map(|t| t * 1.01).collect(),
    ] {
        let mut fir = Fir::new(taps);
        let mut left = vec![0.0; input[0].len()];
        fir.process(&input[0], &mut left);
        let actual = [left, vec![0.0; input[1].len()]];
        assert!(first_mismatch(&actual, &expected).is_some());
    }
}
