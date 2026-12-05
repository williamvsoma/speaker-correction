//! The Rust stereo FIR against the Python system's output (ADR 0002): the
//! reference fixtures in `runtime/reference/linear/<fixture>/`, written by
//! `uv run speaker-correction runtime-reference`. Inputs are stereo,
//! interleaved left then right, 32-bit little-endian floats. The
//! `left_to_left` and `right_to_right` fixtures each have one direct path
//! active; `combined` has both at once. Every output sample of both channels
//! must be within the stated tolerance of the expected one. Generated samples
//! only: nothing plays.

use speaker_correction_core::StereoFir;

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
const COMBINED: Fixture = fixture!("combined");
const FIXTURES: [&Fixture; 3] = [&LEFT_TO_LEFT, &RIGHT_TO_RIGHT, &COMBINED];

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

    fn stereo_fir(&self) -> StereoFir {
        StereoFir::new(samples(self.left_to_left), samples(self.right_to_right))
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
fn the_fixtures_exercise_the_direct_paths_alone_and_together() {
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
    assert_eq!(active(&COMBINED), [true, true, false, false]);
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

/// A single-path fixture's impulse comes out on that path's own output as
/// every tap in order, halved, then silence until the noise starts.
fn assert_impulse_gives_back_the_taps(fixture: &Fixture, channel: usize, taps: &[u8]) {
    let input = fixture.input();
    let taps = samples(taps);
    assert_eq!(input[channel][0], IMPULSE_AMPLITUDE);
    assert!(input[channel][1..SEEDED_START].iter().all(|&s| s == 0.0));

    let output = corrected(fixture.stereo_fir(), &input, &[SEEDED_START]);
    let expected = fixture.expected();
    for (k, &tap) in taps.iter().enumerate() {
        assert_eq!(
            output[channel][k],
            IMPULSE_AMPLITUDE * tap,
            "{} tap {k}",
            fixture.name
        );
        assert!(
            (expected[channel][k] - IMPULSE_AMPLITUDE * tap).abs() <= TOLERANCE,
            "the reference's tap {k}"
        );
    }
    assert!(
        output[channel][taps.len()..SEEDED_START]
            .iter()
            .all(|&s| s == 0.0),
        "then silence"
    );
}

#[test]
fn the_left_impulse_gives_back_every_left_to_left_tap_on_the_left() {
    assert_impulse_gives_back_the_taps(&LEFT_TO_LEFT, LEFT, LEFT_TO_LEFT.left_to_left);
}

#[test]
fn the_right_impulse_gives_back_every_right_to_right_tap_on_the_right() {
    assert_impulse_gives_back_the_taps(&RIGHT_TO_RIGHT, RIGHT, RIGHT_TO_RIGHT.right_to_right);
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
fn the_combined_output_is_each_single_path_output_on_its_own_channel() {
    let combined = corrected(COMBINED.stereo_fir(), &COMBINED.input(), &[7, 64, 333, 2]);
    let left = corrected(LEFT_TO_LEFT.stereo_fir(), &LEFT_TO_LEFT.input(), &[4096]);
    let right = corrected(
        RIGHT_TO_RIGHT.stereo_fir(),
        &RIGHT_TO_RIGHT.input(),
        &[4096],
    );

    assert_eq!(combined[LEFT], left[LEFT]);
    assert_eq!(combined[RIGHT], right[RIGHT]);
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
        StereoFir::new(silent.clone(), reversed(theirs)),
        StereoFir::new(silent.clone(), rescaled(theirs)),
        StereoFir::new(silent.clone(), samples(LEFT_TO_LEFT.left_to_left)),
        StereoFir::new(samples(theirs), silent),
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
        StereoFir::new(reversed(theirs), silent.clone()),
        StereoFir::new(rescaled(theirs), silent.clone()),
        StereoFir::new(silent, samples(theirs)),
    ] {
        let actual = corrected(fir, &input, &[4096]);
        assert!(first_mismatch(&actual, &expected).is_some());
    }
}

#[test]
fn swapping_the_direct_paths_in_the_combined_fixture_is_caught() {
    let fir = StereoFir::new(
        samples(COMBINED.right_to_right),
        samples(COMBINED.left_to_left),
    );
    let actual = corrected(fir, &COMBINED.input(), &[4096]);
    assert!(first_mismatch(&actual, &COMBINED.expected()).is_some());
}
