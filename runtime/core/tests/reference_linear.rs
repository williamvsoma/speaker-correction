//! The Rust stereo FIR against the Python system's output (ADR 0002): the
//! reference files in `runtime/reference/linear/`, written by
//! `uv run speaker-correction runtime-reference`. Each fixture holds a stereo
//! input, interleaved left then right, 32-bit little-endian floats, the four
//! paths' taps (D-14) and the expected drives:
//!
//! - the top folder: left_to_left alone, the right input noise;
//! - `left_to_right/`: left_to_right alone, on left-only input, through a
//!   filter of its own;
//! - `combined/`: left_to_left and left_to_right together, on the stereo input.
//!
//! Every output sample of both channels must be within the stated tolerance of
//! the expected one. Generated samples only: nothing plays.

use speaker_correction_core::{LinearPaths, StereoFir};

/// One fixture folder's files.
struct Fixture {
    name: &'static str,
    input: &'static [u8],
    expected: &'static [u8],
    left_to_left: &'static [u8],
    right_to_right: &'static [u8],
    left_to_right: &'static [u8],
    right_to_left: &'static [u8],
    metadata: &'static str,
}

macro_rules! fixture {
    ($name:literal, $folder:literal) => {
        Fixture {
            name: $name,
            input: include_bytes!(concat!("../../reference/linear/", $folder, "input.f32")),
            expected: include_bytes!(concat!("../../reference/linear/", $folder, "expected.f32")),
            left_to_left: include_bytes!(concat!(
                "../../reference/linear/",
                $folder,
                "left_to_left.f32"
            )),
            right_to_right: include_bytes!(concat!(
                "../../reference/linear/",
                $folder,
                "right_to_right.f32"
            )),
            left_to_right: include_bytes!(concat!(
                "../../reference/linear/",
                $folder,
                "left_to_right.f32"
            )),
            right_to_left: include_bytes!(concat!(
                "../../reference/linear/",
                $folder,
                "right_to_left.f32"
            )),
            metadata: include_str!(concat!("../../reference/linear/", $folder, "metadata.json")),
        }
    };
}

const LEFT_TO_LEFT: Fixture = fixture!("left_to_left", "");
const LEFT_TO_RIGHT: Fixture = fixture!("left_to_right", "left_to_right/");
const COMBINED: Fixture = fixture!("combined", "combined/");
const FIXTURES: [&Fixture; 3] = [&LEFT_TO_LEFT, &LEFT_TO_RIGHT, &COMBINED];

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

impl Fixture {
    /// The metadata's value for `key`, the text after `"key": ` to the line's end.
    fn metadata(&self, key: &str) -> &'static str {
        let needle = format!("\"{key}\": ");
        let start = self
            .metadata
            .find(&needle)
            .expect("the key is in metadata.json")
            + needle.len();
        self.metadata[start..]
            .lines()
            .next()
            .unwrap()
            .trim_end_matches(',')
    }

    fn paths(&self) -> LinearPaths {
        LinearPaths {
            left_to_left: samples(self.left_to_left),
            right_to_right: samples(self.right_to_right),
            left_to_right: samples(self.left_to_right),
            right_to_left: samples(self.right_to_left),
        }
    }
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

/// The stereo FIR's drives for `input`, streamed in uneven blocks as a
/// callback would.
fn corrected(paths: LinearPaths, input: &[Vec<f32>; 2], blocks: &[usize]) -> [Vec<f32>; 2] {
    let [left, right] = input;
    let mut fir = StereoFir::new(paths);
    let mut output = [vec![0.0; left.len()], vec![0.0; left.len()]];
    let [left_out, right_out] = &mut output;
    let mut start = 0;
    let mut sizes = blocks.iter().copied().cycle();
    while start < left.len() {
        let end = (start + sizes.next().unwrap()).min(left.len());
        fir.process(
            [&left[start..end], &right[start..end]],
            [&mut left_out[start..end], &mut right_out[start..end]],
        );
        start = end;
    }
    output
}

#[test]
fn the_files_are_what_the_metadata_says() {
    for fixture in FIXTURES {
        assert_eq!(fixture.metadata("fixture"), format!("\"{}\"", fixture.name));
        assert_eq!(
            fixture.metadata("sample_format"),
            "\"float32 little-endian\""
        );
        assert_eq!(fixture.metadata("layout"), "\"interleaved frames\"");
        assert_eq!(
            fixture.metadata("tolerance").parse::<f32>().unwrap(),
            TOLERANCE
        );
        let frames: usize = fixture.metadata("frames").parse().unwrap();
        let [left, right] = deinterleave(fixture.input);
        assert_eq!(
            (left.len(), right.len()),
            (frames, frames),
            "{}",
            fixture.name
        );
        assert_eq!(
            samples(fixture.expected).len(),
            2 * frames,
            "{}",
            fixture.name
        );
    }
}

#[test]
fn every_output_sample_of_every_fixture_matches_the_python_reference() {
    for fixture in FIXTURES {
        let input = deinterleave(fixture.input);
        let expected = deinterleave(fixture.expected);

        for blocks in [&[input[0].len()][..], &[1], &[7, 64, 333, 2]] {
            let actual = corrected(fixture.paths(), &input, blocks);
            if let Some(mismatch) = first_mismatch(&actual, &expected) {
                panic!("{} in blocks of {blocks:?}: {mismatch}", fixture.name);
            }
        }
    }
}

#[test]
fn the_impulse_gives_back_every_tap_in_order_and_scale() {
    let input = deinterleave(LEFT_TO_LEFT.input);
    let taps = samples(LEFT_TO_LEFT.left_to_left);
    assert_eq!(input[0][0], IMPULSE_AMPLITUDE);
    assert!(input[0][1..SEEDED_START].iter().all(|&s| s == 0.0));

    let output = corrected(LEFT_TO_LEFT.paths(), &input, &[SEEDED_START]);

    let expected = deinterleave(LEFT_TO_LEFT.expected);
    for (k, &tap) in taps.iter().enumerate() {
        assert_eq!(output[0][k], IMPULSE_AMPLITUDE * tap, "tap {k}");
        assert!(
            (expected[0][k] - IMPULSE_AMPLITUDE * tap).abs() <= TOLERANCE,
            "the reference's tap {k}"
        );
    }
    assert!(
        output[0][taps.len()..SEEDED_START]
            .iter()
            .all(|&s| s == 0.0),
        "then silence"
    );
}

#[test]
fn the_left_to_right_response_reaches_the_right_output_and_nothing_the_left() {
    let input = deinterleave(LEFT_TO_RIGHT.input);
    let taps = samples(LEFT_TO_RIGHT.left_to_right);
    assert!(input[1].iter().all(|&s| s == 0.0), "left-only input");
    assert_eq!(input[0][0], IMPULSE_AMPLITUDE);

    let output = corrected(LEFT_TO_RIGHT.paths(), &input, &[7, 64, 333, 2]);

    assert!(
        output[0].iter().all(|&s| s == 0.0),
        "the left output is silent"
    );
    for (k, &tap) in taps.iter().enumerate() {
        assert_eq!(output[1][k], IMPULSE_AMPLITUDE * tap, "tap {k}");
    }
    assert!(
        output[1][taps.len()..SEEDED_START]
            .iter()
            .all(|&s| s == 0.0),
        "then silence until the noise"
    );
    assert!(output[1][SEEDED_START..].iter().any(|&s| s != 0.0));
}

#[test]
fn the_cross_path_taps_are_not_the_direct_paths() {
    let direct = samples(LEFT_TO_LEFT.left_to_left);
    let cross = samples(LEFT_TO_RIGHT.left_to_right);
    assert_eq!(direct.len(), cross.len());
    assert!(cross.iter().all(|tap| !direct.contains(tap)));
    assert_eq!(samples(COMBINED.left_to_left), direct);
    assert_eq!(samples(COMBINED.left_to_right), cross);
}

#[test]
fn the_cross_contribution_sent_to_the_wrong_output_is_caught() {
    let input = deinterleave(LEFT_TO_RIGHT.input);
    let expected = deinterleave(LEFT_TO_RIGHT.expected);
    let cross = samples(LEFT_TO_RIGHT.left_to_right);
    let silent = vec![0.0; cross.len()];
    let to_the_left = LinearPaths {
        left_to_left: cross.clone(),
        right_to_right: silent.clone(),
        left_to_right: silent.clone(),
        right_to_left: silent,
    };

    let actual = corrected(to_the_left, &input, &[input[0].len()]);

    assert_eq!(
        first_mismatch(&actual, &expected)
            .unwrap()
            .split(':')
            .next(),
        Some("left channel, sample 0")
    );
}

#[test]
fn the_combined_fixture_gives_each_output_its_own_paths_taps() {
    let input = deinterleave(COMBINED.input);
    assert!(
        input[1].iter().any(|&s| s != 0.0),
        "the right input is noise"
    );

    let output = corrected(COMBINED.paths(), &input, &[SEEDED_START]);

    let pairs = [
        samples(COMBINED.left_to_left),
        samples(COMBINED.left_to_right),
    ];
    for (channel, taps) in pairs.iter().enumerate() {
        for (k, &tap) in taps.iter().enumerate() {
            assert_eq!(
                output[channel][k],
                IMPULSE_AMPLITUDE * tap,
                "{} channel, tap {k}",
                CHANNELS[channel]
            );
        }
    }
}

#[test]
fn a_mismatch_names_its_channel_and_sample() {
    let expected = deinterleave(LEFT_TO_LEFT.expected);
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

#[test]
fn reversed_or_rescaled_taps_are_caught() {
    for (fixture, slot) in [
        (&LEFT_TO_LEFT, 0),
        (&LEFT_TO_RIGHT, 1),
        (&COMBINED, 0),
        (&COMBINED, 1),
    ] {
        let input = deinterleave(fixture.input);
        let expected = deinterleave(fixture.expected);
        let taps = samples([fixture.left_to_left, fixture.left_to_right][slot]);
        let reversed: Vec<f32> = taps.iter().rev().copied().collect();
        let rescaled: Vec<f32> = taps.iter().map(|t| t * 1.01).collect();
        for wrong in [reversed, rescaled] {
            let mut paths = fixture.paths();
            if slot == 0 {
                paths.left_to_left = wrong;
            } else {
                paths.left_to_right = wrong;
            }
            let actual = corrected(paths, &input, &[input[0].len()]);
            assert!(
                first_mismatch(&actual, &expected).is_some(),
                "{} path {slot}",
                fixture.name
            );
        }
    }
}
