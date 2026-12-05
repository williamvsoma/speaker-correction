//! The Rust linear filters against the Python system's output (ADR 0002): the
//! reference files in `runtime/reference/linear/`, written by
//! `uv run speaker-correction runtime-reference`. Each fixture's input is
//! stereo, interleaved left then right, 32-bit little-endian floats:
//!
//! - `left_to_left` (the folder itself): only the left-to-left path active;
//! - `right_to_left/`: right-only input, only the right-to-left path active;
//! - `combined/`: noise on both inputs through every path supported so far.
//!
//! Every output sample of both channels must be within the stated tolerance of
//! the expected one. Generated samples only: nothing plays.

use speaker_correction_core::{Fir, LinearFilters, Paths};

/// The tolerance `metadata.json` states, in full scale.
const TOLERANCE: f32 = 1e-6;

/// The impulse at frame 0 of a fixture's impulse channel, a power of two so
/// its output is the taps exactly scaled.
const IMPULSE_AMPLITUDE: f32 = 0.5;

/// Where the impulse channel's seeded noise starts, after the impulse has rung
/// out.
const SEEDED_START: usize = 64;

const CHANNELS: [&str; 2] = ["left", "right"];
const LEFT: usize = 0;
const RIGHT: usize = 1;

/// One fixture's files, as bytes.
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
const RIGHT_TO_LEFT: Fixture = fixture!("right_to_left", "right_to_left/");
const COMBINED: Fixture = fixture!("combined", "combined/");
const FIXTURES: [&Fixture; 3] = [&LEFT_TO_LEFT, &RIGHT_TO_LEFT, &COMBINED];

impl Fixture {
    fn input(&self) -> [Vec<f32>; 2] {
        deinterleave(self.input)
    }

    fn expected(&self) -> [Vec<f32>; 2] {
        deinterleave(self.expected)
    }

    fn paths(&self) -> Paths {
        Paths {
            left_to_left: samples(self.left_to_left),
            right_to_right: samples(self.right_to_right),
            left_to_right: samples(self.left_to_right),
            right_to_left: samples(self.right_to_left),
        }
    }

    /// The metadata's value for `key`, the text after `"key": ` to the line's
    /// end.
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
}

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

/// The input through the linear filters, streamed in uneven blocks as a
/// callback would.
fn corrected(paths: Paths, input: &[Vec<f32>; 2], blocks: &[usize]) -> [Vec<f32>; 2] {
    let [left, right] = input;
    let mut filters = LinearFilters::new(paths);
    let mut output = [vec![0.0; left.len()], vec![0.0; right.len()]];
    let [left_out, right_out] = &mut output;
    let mut start = 0;
    let mut sizes = blocks.iter().copied().cycle();
    while start < left.len() {
        let end = (start + sizes.next().unwrap()).min(left.len());
        filters.process(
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
        let [left, right] = fixture.input();
        assert_eq!(
            (left.len(), right.len()),
            (frames, frames),
            "{}",
            fixture.name
        );
        assert_eq!(samples(fixture.expected).len(), 2 * frames);
    }
}

#[test]
fn every_output_sample_of_every_fixture_matches_the_python_reference() {
    for fixture in FIXTURES {
        let input = fixture.input();
        let expected = fixture.expected();
        for blocks in [&[input[LEFT].len()][..], &[1], &[7, 64, 333, 2]] {
            let actual = corrected(fixture.paths(), &input, blocks);
            if let Some(mismatch) = first_mismatch(&actual, &expected) {
                panic!(
                    "{} fixture, in blocks of {blocks:?}: {mismatch}",
                    fixture.name
                );
            }
        }
    }
}

/// The fixture's one active path, fed an impulse on `from` alone, gives back
/// every tap in order and scale on `to` alone, in Rust as in the reference.
fn impulse_reaches_only(fixture: &Fixture, taps: &[f32], from: usize, to: usize) {
    let input = fixture.input();
    assert_eq!(input[from][0], IMPULSE_AMPLITUDE);
    assert!(input[from][1..SEEDED_START].iter().all(|&s| s == 0.0));

    let head = [
        input[LEFT][..SEEDED_START].to_vec(),
        input[RIGHT][..SEEDED_START].to_vec(),
    ];
    let output = corrected(fixture.paths(), &head, &[SEEDED_START]);
    let expected = fixture.expected();
    for (k, &tap) in taps.iter().enumerate() {
        assert_eq!(output[to][k], IMPULSE_AMPLITUDE * tap, "tap {k}");
        assert!(
            (expected[to][k] - IMPULSE_AMPLITUDE * tap).abs() <= TOLERANCE,
            "the reference's tap {k}"
        );
    }
    assert!(
        output[to][taps.len()..].iter().all(|&s| s == 0.0),
        "then silence"
    );
    let other = 1 - to;
    if fixture.input()[other].iter().all(|&s| s == 0.0) {
        assert!(
            output[other].iter().all(|&s| s == 0.0),
            "nothing on the {} speaker",
            CHANNELS[other]
        );
    }
}

#[test]
fn the_left_impulse_gives_back_every_left_to_left_tap_in_order_and_scale() {
    impulse_reaches_only(
        &LEFT_TO_LEFT,
        &LEFT_TO_LEFT.paths().left_to_left,
        LEFT,
        LEFT,
    );
    let mut fir = Fir::new(LEFT_TO_LEFT.paths().left_to_left);
    let mut output = vec![0.0; SEEDED_START];
    fir.process(&LEFT_TO_LEFT.input()[LEFT][..SEEDED_START], &mut output);
    assert_eq!(output[0], IMPULSE_AMPLITUDE * fir.taps()[0]);
}

#[test]
fn the_right_impulse_reaches_the_left_speaker_through_right_to_left_alone() {
    let input = RIGHT_TO_LEFT.input();
    assert!(input[LEFT].iter().all(|&s| s == 0.0), "right-only input");
    impulse_reaches_only(
        &RIGHT_TO_LEFT,
        &RIGHT_TO_LEFT.paths().right_to_left,
        RIGHT,
        LEFT,
    );

    let output = corrected(RIGHT_TO_LEFT.paths(), &input, &[input[LEFT].len()]);
    assert!(
        output[RIGHT].iter().all(|&s| s == 0.0),
        "the right speaker stays silent over the whole fixture"
    );
    assert!(output[LEFT][SEEDED_START..].iter().any(|&s| s != 0.0));
}

#[test]
fn a_mismatch_names_its_channel_and_sample() {
    let expected = LEFT_TO_LEFT.expected();
    let mut actual = expected.clone();
    actual[RIGHT][1234] += 2.0 * TOLERANCE;

    assert_eq!(
        first_mismatch(&actual, &expected)
            .unwrap()
            .split(':')
            .next(),
        Some("right channel, sample 1234")
    );
    assert_eq!(first_mismatch(&expected, &expected), None);
}

fn mismatch(fixture: &Fixture, paths: Paths) -> Option<String> {
    let input = fixture.input();
    first_mismatch(
        &corrected(paths, &input, &[input[LEFT].len()]),
        &fixture.expected(),
    )
}

#[test]
fn reversed_or_rescaled_taps_are_caught() {
    for fixture in FIXTURES {
        let mut reversed = fixture.paths();
        reversed.left_to_left.reverse();
        reversed.right_to_left.reverse();
        let mut rescaled = fixture.paths();
        for tap in rescaled
            .left_to_left
            .iter_mut()
            .chain(&mut rescaled.right_to_left)
        {
            *tap *= 1.01;
        }
        assert!(mismatch(fixture, reversed).is_some(), "{}", fixture.name);
        assert!(mismatch(fixture, rescaled).is_some(), "{}", fixture.name);
    }
}

#[test]
fn right_to_left_sent_to_the_wrong_speaker_or_with_the_wrong_taps_is_caught() {
    let right_to_left = RIGHT_TO_LEFT.paths().right_to_left;
    let silent = || vec![0.0; right_to_left.len()];

    // Fed the right input but sent to the right speaker: right_to_right.
    let to_the_right = Paths {
        left_to_left: silent(),
        right_to_right: right_to_left.clone(),
        left_to_right: silent(),
        right_to_left: silent(),
    };
    let found = mismatch(&RIGHT_TO_LEFT, to_the_right).unwrap();
    assert!(found.starts_with("left channel, sample 0:"), "{found}");

    // Sent to the left speaker but fed the left input: left_to_left.
    let from_the_left = Paths {
        left_to_left: right_to_left.clone(),
        right_to_right: silent(),
        left_to_right: silent(),
        right_to_left: silent(),
    };
    assert!(mismatch(&RIGHT_TO_LEFT, from_the_left).is_some());
    assert!(mismatch(&COMBINED, swapped_inputs()).is_some());
}

/// The combined fixture's two active paths with their taps swapped.
fn swapped_inputs() -> Paths {
    let paths = COMBINED.paths();
    Paths {
        left_to_left: paths.right_to_left,
        right_to_left: paths.left_to_left,
        ..paths
    }
}

#[test]
fn the_combined_left_drive_is_the_sum_of_both_paths() {
    let input = COMBINED.input();
    let both = corrected(COMBINED.paths(), &input, &[input[LEFT].len()]);
    let alone = |keep: fn(&mut Paths) -> &mut Vec<f32>| {
        let mut paths = COMBINED.paths();
        let taps = core::mem::take(keep(&mut paths));
        let silent = vec![0.0; taps.len()];
        let mut only = Paths {
            left_to_left: silent.clone(),
            right_to_right: silent.clone(),
            left_to_right: silent.clone(),
            right_to_left: silent,
        };
        *keep(&mut only) = taps;
        corrected(only, &input, &[input[LEFT].len()])
    };
    let left_to_left = alone(|p| &mut p.left_to_left);
    let right_to_left = alone(|p| &mut p.right_to_left);

    for n in 0..input[LEFT].len() {
        let sum = left_to_left[LEFT][n] + right_to_left[LEFT][n];
        assert!((both[LEFT][n] - sum).abs() <= TOLERANCE, "sample {n}");
    }
    for part in [&left_to_left, &right_to_left] {
        assert!(
            part[LEFT].iter().any(|&s| s.abs() > 0.1),
            "each contributes"
        );
        assert!(part[RIGHT].iter().all(|&s| s == 0.0));
    }
    assert!(
        both[RIGHT].iter().all(|&s| s == 0.0),
        "right speaker silent"
    );
}
