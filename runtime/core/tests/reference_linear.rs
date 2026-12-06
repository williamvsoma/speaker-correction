//! The Rust stereo FIR against the Python system's output (ADR 0002): the
//! reference fixtures in `runtime/reference/linear/<fixture>/`, written by
//! `uv run speaker-correction runtime-reference`. Inputs are stereo,
//! interleaved left then right, 32-bit little-endian floats. The
//! `left_to_left` and `right_to_right` fixtures each have one direct path
//! active; `left_to_right` and `right_to_left` each have a cross path alone,
//! on input from that path's channel only, through a filter of its own;
//! `combined` has every path at once. Every output sample of both channels must be within the stated
//! tolerance of the expected one. Generated samples only: nothing plays.

use speaker_correction_core::{LinearPaths, StereoFir};

/// One fixture's files, as `runtime/reference/linear/<name>/` holds them.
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
    ($name:literal) => {
        Fixture {
            name: $name,
            input: include_bytes!(concat!("../../reference/linear/", $name, "/input.f32")),
            expected: include_bytes!(concat!("../../reference/linear/", $name, "/expected.f32")),
            left_to_left: include_bytes!(concat!(
                "../../reference/linear/",
                $name,
                "/left_to_left.f32"
            )),
            right_to_right: include_bytes!(concat!(
                "../../reference/linear/",
                $name,
                "/right_to_right.f32"
            )),
            left_to_right: include_bytes!(concat!(
                "../../reference/linear/",
                $name,
                "/left_to_right.f32"
            )),
            right_to_left: include_bytes!(concat!(
                "../../reference/linear/",
                $name,
                "/right_to_left.f32"
            )),
            metadata: include_str!(concat!("../../reference/linear/", $name, "/metadata.json")),
        }
    };
}

const LEFT_TO_LEFT: Fixture = fixture!("left_to_left");
const RIGHT_TO_RIGHT: Fixture = fixture!("right_to_right");
const LEFT_TO_RIGHT: Fixture = fixture!("left_to_right");
const RIGHT_TO_LEFT: Fixture = fixture!("right_to_left");
const COMBINED: Fixture = fixture!("combined");
const FIXTURES: [&Fixture; 5] = [
    &LEFT_TO_LEFT,
    &RIGHT_TO_RIGHT,
    &LEFT_TO_RIGHT,
    &RIGHT_TO_LEFT,
    &COMBINED,
];

/// The tolerance `metadata.json` states, in full scale.
const TOLERANCE: f32 = 1e-6;

/// The impulse at frame 0 of a single-path fixture's input, a power of two so
/// its output is the taps exactly scaled.
const IMPULSE_AMPLITUDE: f32 = 0.5;

/// Where the impulse channel's seeded noise starts, after the impulse has
/// rung out.
const SEEDED_START: usize = 64;

const LEFT: usize = 0;
const RIGHT: usize = 1;
const CHANNELS: [&str; 2] = ["left", "right"];

/// Uneven block sizes, cycled, as a callback would deliver them.
const BLOCKINGS: [&[usize]; 3] = [&[4096], &[1], &[7, 64, 333, 2]];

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
    /// The metadata's value for `key`, the text after the first `"key": ` to
    /// the line's end.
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

    /// Whether the metadata marks `path` active.
    fn active(&self, path: &str) -> bool {
        let start = self
            .metadata
            .find(&format!("\"{path}\": {{"))
            .expect("the path is listed");
        let entry = &self.metadata[start..];
        let entry = &entry[..entry.find('}').unwrap()];
        entry.contains("\"active\": true")
    }

    fn input(&self) -> [Vec<f32>; 2] {
        deinterleave(self.input)
    }

    fn expected(&self) -> [Vec<f32>; 2] {
        deinterleave(self.expected)
    }

    fn paths(&self) -> LinearPaths {
        LinearPaths {
            left_to_left: samples(self.left_to_left),
            right_to_right: samples(self.right_to_right),
            left_to_right: samples(self.left_to_right),
            right_to_left: samples(self.right_to_left),
        }
    }

    fn stereo_fir(&self) -> StereoFir {
        StereoFir::new(self.paths())
    }
}

/// A stereo FIR with these direct paths and silent cross paths.
fn direct(left_to_left: Vec<f32>, right_to_right: Vec<f32>) -> StereoFir {
    StereoFir::new(LinearPaths {
        left_to_left,
        right_to_right,
        left_to_right: vec![0.0],
        right_to_left: vec![0.0],
    })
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

/// The stereo FIR run over the input, streamed in blocks cut by `blocks`.
fn corrected(mut fir: StereoFir, input: &[Vec<f32>; 2], blocks: &[usize]) -> [Vec<f32>; 2] {
    let [left, right] = input;
    let frames = left.len();
    let (mut left_out, mut right_out) = (vec![f32::NAN; frames], vec![f32::NAN; frames]);
    let mut start = 0;
    let mut sizes = blocks.iter().copied().cycle();
    while start < frames {
        let end = (start + sizes.next().unwrap()).min(frames);
        fir.process(
            [&left[start..end], &right[start..end]],
            [&mut left_out[start..end], &mut right_out[start..end]],
        );
        start = end;
    }
    [left_out, right_out]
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
        assert_eq!(
            samples(fixture.expected).len(),
            2 * frames,
            "{}",
            fixture.name
        );
    }
}

#[test]
fn the_fixtures_exercise_each_path_alone_and_together() {
    let active = |fixture: &Fixture| {
        [
            "left_to_left",
            "right_to_right",
            "left_to_right",
            "right_to_left",
        ]
        .map(|p| fixture.active(p))
    };
    assert_eq!(active(&LEFT_TO_LEFT), [true, false, false, false]);
    assert_eq!(active(&RIGHT_TO_RIGHT), [false, true, false, false]);
    assert_eq!(active(&LEFT_TO_RIGHT), [false, false, true, false]);
    assert_eq!(active(&RIGHT_TO_LEFT), [false, false, false, true]);
    assert_eq!(active(&COMBINED), [true, true, true, true]);
    for fixture in FIXTURES {
        for (path, taps) in [
            ("left_to_left", fixture.left_to_left),
            ("right_to_right", fixture.right_to_right),
            ("left_to_right", fixture.left_to_right),
            ("right_to_left", fixture.right_to_left),
        ] {
            let nonzero = samples(taps).iter().any(|&t| t != 0.0);
            assert_eq!(nonzero, fixture.active(path), "{} {path}", fixture.name);
        }
    }
}

#[test]
fn every_output_sample_of_both_channels_matches_the_python_reference() {
    for fixture in FIXTURES {
        let input = fixture.input();
        let expected = fixture.expected();
        for blocks in BLOCKINGS {
            let actual = corrected(fixture.stereo_fir(), &input, blocks);
            if let Some(mismatch) = first_mismatch(&actual, &expected) {
                panic!(
                    "{} fixture, in blocks of {blocks:?}: {mismatch}",
                    fixture.name
                );
            }
        }
    }
}

/// A single-path fixture's impulse, on input channel `from`, comes out on
/// output channel `to` as every tap in order, halved, then silence until the
/// noise starts.
fn assert_impulse_gives_back_the_taps(fixture: &Fixture, from: usize, to: usize, taps: &[u8]) {
    let input = fixture.input();
    let taps = samples(taps);
    assert_eq!(input[from][0], IMPULSE_AMPLITUDE);
    assert!(input[from][1..SEEDED_START].iter().all(|&s| s == 0.0));

    let output = corrected(fixture.stereo_fir(), &input, &[SEEDED_START]);
    let expected = fixture.expected();
    for (k, &tap) in taps.iter().enumerate() {
        assert_eq!(
            output[to][k],
            IMPULSE_AMPLITUDE * tap,
            "{} tap {k}",
            fixture.name
        );
        assert!(
            (expected[to][k] - IMPULSE_AMPLITUDE * tap).abs() <= TOLERANCE,
            "the reference's tap {k}"
        );
    }
    assert!(
        output[to][taps.len()..SEEDED_START]
            .iter()
            .all(|&s| s == 0.0),
        "then silence"
    );
}

#[test]
fn the_left_impulse_gives_back_every_left_to_left_tap_on_the_left() {
    assert_impulse_gives_back_the_taps(&LEFT_TO_LEFT, LEFT, LEFT, LEFT_TO_LEFT.left_to_left);
}

#[test]
fn the_right_impulse_gives_back_every_right_to_right_tap_on_the_right() {
    assert_impulse_gives_back_the_taps(
        &RIGHT_TO_RIGHT,
        RIGHT,
        RIGHT,
        RIGHT_TO_RIGHT.right_to_right,
    );
}

#[test]
fn the_left_impulse_gives_back_every_left_to_right_tap_on_the_right() {
    assert_impulse_gives_back_the_taps(&LEFT_TO_RIGHT, LEFT, RIGHT, LEFT_TO_RIGHT.left_to_right);
}

#[test]
fn the_right_impulse_gives_back_every_right_to_left_tap_on_the_left() {
    assert_impulse_gives_back_the_taps(&RIGHT_TO_LEFT, RIGHT, LEFT, RIGHT_TO_LEFT.right_to_left);
}

#[test]
fn right_only_input_reaches_the_right_output_only() {
    let input = RIGHT_TO_RIGHT.input();
    assert!(input[LEFT].iter().all(|&s| s == 0.0), "right-only input");

    let output = corrected(RIGHT_TO_RIGHT.stereo_fir(), &input, &[7, 64, 333, 2]);

    assert!(
        output[LEFT].iter().all(|&s| s == 0.0),
        "the left output is silent"
    );
    assert!(output[RIGHT].iter().any(|&s| s != 0.0));
}

#[test]
fn the_left_to_right_response_reaches_the_right_output_and_nothing_the_left() {
    let input = LEFT_TO_RIGHT.input();
    assert!(input[RIGHT].iter().all(|&s| s == 0.0), "left-only input");

    let output = corrected(LEFT_TO_RIGHT.stereo_fir(), &input, &[7, 64, 333, 2]);

    assert!(
        output[LEFT].iter().all(|&s| s == 0.0),
        "the left output is silent"
    );
    assert!(output[RIGHT][SEEDED_START..].iter().any(|&s| s != 0.0));
}

#[test]
fn the_right_to_left_response_reaches_the_left_output_and_nothing_the_right() {
    let input = RIGHT_TO_LEFT.input();
    assert!(input[LEFT].iter().all(|&s| s == 0.0), "right-only input");

    let output = corrected(RIGHT_TO_LEFT.stereo_fir(), &input, &[7, 64, 333, 2]);

    assert!(
        output[RIGHT].iter().all(|&s| s == 0.0),
        "the right output is silent"
    );
    assert!(output[LEFT][SEEDED_START..].iter().any(|&s| s != 0.0));
}

#[test]
fn the_right_to_left_taps_are_not_any_other_path() {
    let cross = samples(RIGHT_TO_LEFT.right_to_left);
    let peak = |taps: &[f32]| {
        (0..taps.len())
            .max_by(|&a, &b| taps[a].abs().total_cmp(&taps[b].abs()))
            .unwrap()
    };
    for other in [
        samples(LEFT_TO_LEFT.left_to_left),
        samples(RIGHT_TO_RIGHT.right_to_right),
        samples(LEFT_TO_RIGHT.left_to_right),
    ] {
        assert_eq!(other.len(), cross.len());
        assert!(
            cross.iter().all(|tap| !other.contains(tap)),
            "no tap shared"
        );
        assert_ne!(peak(&other), peak(&cross), "a peak of its own");
    }
    assert_eq!(samples(COMBINED.right_to_left), cross);
}

#[test]
fn the_cross_path_taps_are_not_the_direct_paths() {
    let cross = samples(LEFT_TO_RIGHT.left_to_right);
    let peak = |taps: &[f32]| {
        (0..taps.len())
            .max_by(|&a, &b| taps[a].abs().total_cmp(&taps[b].abs()))
            .unwrap()
    };
    let left_to_left = samples(LEFT_TO_LEFT.left_to_left);
    assert_eq!(left_to_left.len(), cross.len());
    assert!(cross.iter().all(|tap| !left_to_left.contains(tap)));
    for direct in [left_to_left, samples(RIGHT_TO_RIGHT.right_to_right)] {
        assert_ne!(peak(&direct), peak(&cross), "the cross path peaks later");
        assert!(
            direct.iter().zip(&cross).all(|(d, c)| d != c),
            "no tap in the same place"
        );
    }
    assert_eq!(
        samples(COMBINED.left_to_left),
        samples(LEFT_TO_LEFT.left_to_left)
    );
    assert_eq!(
        samples(COMBINED.right_to_right),
        samples(RIGHT_TO_RIGHT.right_to_right)
    );
    assert_eq!(samples(COMBINED.left_to_right), cross);
}

#[test]
fn the_cross_contribution_sent_to_the_wrong_output_is_caught() {
    let input = LEFT_TO_RIGHT.input();
    let expected = LEFT_TO_RIGHT.expected();
    let to_the_left = direct(samples(LEFT_TO_RIGHT.left_to_right), vec![0.0]);

    let actual = corrected(to_the_left, &input, &[4096]);

    assert_eq!(
        first_mismatch(&actual, &expected)
            .unwrap()
            .split(':')
            .next(),
        Some("left channel, sample 0")
    );
}

#[test]
fn the_right_to_left_contribution_sent_to_the_wrong_output_is_caught() {
    let input = RIGHT_TO_LEFT.input();
    let expected = RIGHT_TO_LEFT.expected();
    let to_the_right = direct(vec![0.0], samples(RIGHT_TO_LEFT.right_to_left));

    let actual = corrected(to_the_right, &input, &[4096]);

    assert_eq!(
        first_mismatch(&actual, &expected)
            .unwrap()
            .split(':')
            .next(),
        Some("left channel, sample 0")
    );
}

#[test]
fn the_combined_left_output_adds_the_left_to_left_and_right_to_left_outputs() {
    let combined = corrected(COMBINED.stereo_fir(), &COMBINED.input(), &[7, 64, 333, 2]);
    let direct = corrected(LEFT_TO_LEFT.stereo_fir(), &LEFT_TO_LEFT.input(), &[4096]);
    let cross = corrected(RIGHT_TO_LEFT.stereo_fir(), &RIGHT_TO_LEFT.input(), &[4096]);

    assert_eq!(COMBINED.input()[RIGHT], RIGHT_TO_LEFT.input()[RIGHT]);
    for (k, &sample) in combined[LEFT].iter().enumerate() {
        let sum = direct[LEFT][k] + cross[LEFT][k];
        assert!((sample - sum).abs() <= TOLERANCE, "left sample {k}");
    }
    let (l2l, r2l) = (
        samples(COMBINED.left_to_left),
        samples(COMBINED.right_to_left),
    );
    for k in 0..l2l.len() {
        assert_eq!(
            combined[LEFT][k],
            IMPULSE_AMPLITUDE * (l2l[k] + r2l[k]),
            "both impulses' taps on the left, tap {k}"
        );
    }
}

#[test]
fn the_combined_right_output_adds_the_right_to_right_and_left_to_right_outputs() {
    let combined = corrected(COMBINED.stereo_fir(), &COMBINED.input(), &[7, 64, 333, 2]);
    let direct = corrected(
        RIGHT_TO_RIGHT.stereo_fir(),
        &RIGHT_TO_RIGHT.input(),
        &[4096],
    );
    let cross = corrected(LEFT_TO_RIGHT.stereo_fir(), &LEFT_TO_RIGHT.input(), &[4096]);

    for (k, &sample) in combined[RIGHT].iter().enumerate() {
        let sum = direct[RIGHT][k] + cross[RIGHT][k];
        assert!((sample - sum).abs() <= TOLERANCE, "right sample {k}");
    }
    let (r2r, l2r) = (
        samples(COMBINED.right_to_right),
        samples(COMBINED.left_to_right),
    );
    for k in 0..r2r.len() {
        assert_eq!(
            combined[RIGHT][k],
            IMPULSE_AMPLITUDE * (r2r[k] + l2r[k]),
            "both impulses' taps on the right, tap {k}"
        );
    }
}

#[test]
fn a_mismatch_names_its_channel_and_sample() {
    let expected = RIGHT_TO_RIGHT.expected();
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

fn reversed(bytes: &[u8]) -> Vec<f32> {
    let mut taps = samples(bytes);
    taps.reverse();
    taps
}

fn rescaled(bytes: &[u8]) -> Vec<f32> {
    samples(bytes).iter().map(|t| t * 1.01).collect()
}

#[test]
fn reversed_rescaled_or_swapped_right_to_right_taps_are_caught() {
    let input = RIGHT_TO_RIGHT.input();
    let expected = RIGHT_TO_RIGHT.expected();
    let silent = vec![0.0; samples(RIGHT_TO_RIGHT.left_to_left).len()];
    let theirs = RIGHT_TO_RIGHT.right_to_right;
    for fir in [
        direct(silent.clone(), reversed(theirs)),
        direct(silent.clone(), rescaled(theirs)),
        direct(silent.clone(), samples(LEFT_TO_LEFT.left_to_left)),
        direct(samples(theirs), silent),
    ] {
        let actual = corrected(fir, &input, &[4096]);
        assert!(first_mismatch(&actual, &expected).is_some());
    }
}

#[test]
fn reversed_or_rescaled_left_to_left_taps_are_caught() {
    let input = LEFT_TO_LEFT.input();
    let expected = LEFT_TO_LEFT.expected();
    let silent = vec![0.0; samples(LEFT_TO_LEFT.right_to_right).len()];
    let theirs = LEFT_TO_LEFT.left_to_left;
    for fir in [
        direct(reversed(theirs), silent.clone()),
        direct(rescaled(theirs), silent.clone()),
        direct(silent, samples(theirs)),
    ] {
        let actual = corrected(fir, &input, &[4096]);
        assert!(first_mismatch(&actual, &expected).is_some());
    }
}

#[test]
fn reversed_or_rescaled_left_to_right_taps_are_caught() {
    for fixture in [&LEFT_TO_RIGHT, &COMBINED] {
        let input = fixture.input();
        let expected = fixture.expected();
        for wrong in [
            reversed(fixture.left_to_right),
            rescaled(fixture.left_to_right),
        ] {
            let paths = LinearPaths {
                left_to_right: wrong,
                ..fixture.paths()
            };
            let actual = corrected(StereoFir::new(paths), &input, &[4096]);
            assert!(
                first_mismatch(&actual, &expected).is_some(),
                "{}",
                fixture.name
            );
        }
    }
}

#[test]
fn reversed_or_rescaled_right_to_left_taps_are_caught() {
    for fixture in [&RIGHT_TO_LEFT, &COMBINED] {
        let input = fixture.input();
        let expected = fixture.expected();
        for wrong in [
            reversed(fixture.right_to_left),
            rescaled(fixture.right_to_left),
        ] {
            let paths = LinearPaths {
                right_to_left: wrong,
                ..fixture.paths()
            };
            let actual = corrected(StereoFir::new(paths), &input, &[4096]);
            assert!(
                first_mismatch(&actual, &expected).is_some(),
                "{}",
                fixture.name
            );
        }
    }
}

#[test]
fn swapping_the_cross_paths_in_the_combined_fixture_is_caught() {
    let paths = LinearPaths {
        left_to_right: samples(COMBINED.right_to_left),
        right_to_left: samples(COMBINED.left_to_right),
        ..COMBINED.paths()
    };
    let actual = corrected(StereoFir::new(paths), &COMBINED.input(), &[4096]);
    assert!(first_mismatch(&actual, &COMBINED.expected()).is_some());
}

#[test]
fn swapping_the_direct_paths_in_the_combined_fixture_is_caught() {
    let paths = LinearPaths {
        left_to_left: samples(COMBINED.right_to_right),
        right_to_right: samples(COMBINED.left_to_left),
        ..COMBINED.paths()
    };
    let actual = corrected(StereoFir::new(paths), &COMBINED.input(), &[4096]);
    assert!(first_mismatch(&actual, &COMBINED.expected()).is_some());
}
