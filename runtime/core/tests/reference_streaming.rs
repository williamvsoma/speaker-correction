//! The Rust core fed block by block against the Python system's whole-file
//! output (ADR 0002): `runtime/reference/streaming/`, written by
//! `uv run speaker-correction runtime-reference`. The four paths are all
//! active and end at unequal offsets, the two speakers are delayed unequally,
//! and impulses sit on both sides of block boundaries. Every emitted sample of
//! both speakers, and its drive frame, must be the expected one's, however
//! the stream is cut into blocks, from the startup to the end of the input and
//! its tail. Generated samples only: nothing plays.

use speaker_correction_core::{LinearFilters, LinearPaths};

const INPUT: &[u8] = include_bytes!("../../reference/streaming/input.f32");
const EXPECTED: &[u8] = include_bytes!("../../reference/streaming/expected.f32");
const LEFT_TO_LEFT: &[u8] = include_bytes!("../../reference/streaming/left_to_left.f32");
const RIGHT_TO_RIGHT: &[u8] = include_bytes!("../../reference/streaming/right_to_right.f32");
const LEFT_TO_RIGHT: &[u8] = include_bytes!("../../reference/streaming/left_to_right.f32");
const RIGHT_TO_LEFT: &[u8] = include_bytes!("../../reference/streaming/right_to_left.f32");
const METADATA: &str = include_str!("../../reference/streaming/metadata.json");

/// The tolerance `metadata.json` states, in full scale.
const TOLERANCE: f32 = 1e-6;
const IMPULSE_AMPLITUDE: f32 = 0.5;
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
        let mut depth = 0;
        for (i, c) in rest.char_indices() {
            match c {
                '[' => depth += 1,
                ']' => depth -= 1,
                _ => {}
            }
            if depth == 0 {
                return &rest[..=i];
            }
        }
        panic!("{key}'s list is closed");
    }
    rest.lines().next().unwrap().trim_end_matches(',')
}

fn number(key: &str) -> usize {
    metadata(key).parse().unwrap()
}

/// Every whole number in a metadata list, nested or not, in order.
fn numbers(key: &str) -> Vec<usize> {
    metadata(key)
        .split(|c: char| !c.is_ascii_digit())
        .filter(|s| !s.is_empty())
        .map(|s| s.parse().unwrap())
        .collect()
}

fn pair(key: &str) -> [usize; 2] {
    let values = numbers(key);
    assert_eq!(values.len(), 2, "{key} is two numbers");
    [values[0], values[1]]
}

fn paths() -> LinearPaths {
    LinearPaths {
        left_to_left: samples(LEFT_TO_LEFT),
        right_to_right: samples(RIGHT_TO_RIGHT),
        left_to_right: samples(LEFT_TO_RIGHT),
        right_to_left: samples(RIGHT_TO_LEFT),
    }
}

fn filters() -> LinearFilters {
    LinearFilters::new(paths(), number("lookahead"), pair("alignment"))
}

fn input() -> [Vec<f32>; 2] {
    deinterleave(INPUT)
}

fn expected() -> [Vec<f32>; 2] {
    deinterleave(EXPECTED)
}

/// What a stream emitted: each block's first drive frame as the core gave it
/// (`position()` before the call) and its samples, left and right.
struct Emitted {
    blocks: Vec<(usize, [Vec<f32>; 2])>,
}

impl Emitted {
    /// The emitted samples laid out by the drive frame each block was given:
    /// every frame must be emitted exactly once, in order.
    fn drives(&self) -> [Vec<f32>; 2] {
        let mut drives = [Vec::new(), Vec::new()];
        for (first, [left, right]) in &self.blocks {
            assert_eq!(
                *first,
                drives[0].len(),
                "a block starts at the drive frame after the last one: no gap, no frame twice"
            );
            drives[0].extend_from_slice(left);
            drives[1].extend_from_slice(right);
        }
        drives
    }
}

/// Feed the core the input, then `tail` frames of silence, as a device
/// callback would: in blocks whose sizes `sizes` gives in turn, the last one
/// cut short where the frames end.
fn stream(
    filters: &mut LinearFilters,
    input: &[Vec<f32>; 2],
    tail: usize,
    sizes: &mut impl Iterator<Item = usize>,
) -> Emitted {
    let frames = input[0].len();
    let padded: [Vec<f32>; 2] = input.clone().map(|mut channel| {
        channel.resize(frames + tail, 0.0);
        channel
    });
    let mut blocks = Vec::new();
    let mut start = 0;
    while start < frames + tail {
        let end = (start + sizes.next().unwrap()).min(frames + tail);
        let first = filters.position();
        let (mut left, mut right) = (vec![f32::NAN; end - start], vec![f32::NAN; end - start]);
        filters.process(
            [&padded[0][start..end], &padded[1][start..end]],
            [&mut left, &mut right],
        );
        assert_eq!(filters.position(), first + (end - start));
        blocks.push((first, [left, right]));
        start = end;
    }
    Emitted { blocks }
}

/// The input and its tail streamed from rest through a fresh core.
fn streamed(sizes: &mut impl Iterator<Item = usize>) -> [Vec<f32>; 2] {
    let mut filters = filters();
    let tail = filters.latency();
    stream(&mut filters, &input(), tail, sizes).drives()
}

/// The first sample of either speaker further than the tolerance from the
/// expected one, named by its speaker and drive frame.
fn first_mismatch(actual: &[Vec<f32>; 2], expected: &[Vec<f32>; 2]) -> Option<String> {
    for (speaker, name) in CHANNELS.iter().enumerate() {
        assert_eq!(
            actual[speaker].len(),
            expected[speaker].len(),
            "{name} speaker: as many drive frames emitted as expected"
        );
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

fn assert_matches(actual: &[Vec<f32>; 2], what: &str) {
    if let Some(mismatch) = first_mismatch(actual, &expected()) {
        panic!("{what}: {mismatch}");
    }
}

#[test]
fn the_files_are_what_the_metadata_says() {
    assert_eq!(metadata("sample_format"), "\"float32 little-endian\"");
    assert_eq!(metadata("layout"), "\"interleaved frames\"");
    assert_eq!(metadata("tolerance").parse::<f32>().unwrap(), TOLERANCE);
    let frames = number("frames");
    let [left, right] = input();
    assert_eq!((left.len(), right.len()), (frames, frames));
    let [left, right] = expected();
    let emitted = number("emitted");
    assert_eq!((left.len(), right.len()), (emitted, emitted));
    assert_eq!(emitted, frames + number("tail"));
}

#[test]
fn the_four_paths_are_active_and_end_at_unequal_offsets() {
    let paths = paths();
    let lengths = [
        paths.left_to_left.len(),
        paths.right_to_right.len(),
        paths.left_to_right.len(),
        paths.right_to_left.len(),
    ];
    for (i, length) in lengths.iter().enumerate() {
        assert!(lengths[..i].iter().all(|other| other != length));
    }
    for taps in [
        &paths.left_to_left,
        &paths.right_to_right,
        &paths.left_to_right,
        &paths.right_to_left,
    ] {
        assert!(taps.iter().all(|&t| t != 0.0), "every path active");
    }
    let filters = filters();
    assert_eq!(filters.lookback(), number("lookback"));
    assert_eq!(
        filters.lookback(),
        lengths.iter().max().unwrap() - 1 - filters.lookahead()
    );
}

#[test]
fn the_core_states_the_delays_latency_startup_and_valid_span_the_metadata_records() {
    let filters = filters();
    let [left, right] = filters.delays();
    assert_ne!(left, right, "the speakers are delayed unequally");
    assert_eq!(filters.delays(), pair("delays"));
    assert_eq!(filters.latency(), number("latency"));
    assert_eq!(filters.latency(), number("tail"));
    assert_eq!(filters.alignment(), pair("startup"));
    assert_eq!(filters.position(), number("rust_output_origin"));
    // Over the input and its tail, speaker s's frames from its delay answer to
    // every target moment of the input once.
    let frames = number("frames");
    let valid = numbers("valid");
    for (speaker, delay) in filters.delays().into_iter().enumerate() {
        assert_eq!(
            [valid[2 * speaker], valid[2 * speaker + 1]],
            [delay, frames + delay]
        );
        assert!(frames + delay <= number("emitted"));
    }
    // Over the input alone, the core's valid span stops short of the end.
    let [left, right] = filters.valid_span(frames);
    assert_eq!([left.start, left.end], [filters.delays()[0], frames]);
    assert_eq!([right.start, right.end], [filters.delays()[1], frames]);
}

#[test]
fn every_emitted_sample_matches_python_in_each_device_block_size() {
    for size in numbers("block_sizes") {
        let actual = streamed(&mut core::iter::repeat(size));
        assert_matches(&actual, &format!("in blocks of {size}"));
    }
}

#[test]
fn every_emitted_sample_matches_python_with_a_changing_partition() {
    let partition = numbers("partition");
    let actual = streamed(&mut partition.iter().copied().cycle());
    assert_matches(&actual, &format!("in blocks of {partition:?} in turn"));
}

#[test]
fn every_emitted_sample_matches_python_whole_one_at_a_time_and_every_size_to_100() {
    assert_matches(
        &streamed(&mut core::iter::repeat(usize::MAX)),
        "in one block",
    );
    for size in 1..=100 {
        let actual = streamed(&mut core::iter::repeat(size));
        assert_matches(&actual, &format!("in blocks of {size}"));
    }
}

#[test]
fn a_boundary_falls_between_each_pair_of_impulses_for_every_block_size() {
    let boundaries = numbers("boundaries");
    let [left, right] = input();
    for size in numbers("block_sizes") {
        for &boundary in &boundaries {
            assert_eq!(boundary % size, 0, "{boundary} starts a block of {size}");
            let before = [left[boundary - 1], right[boundary - 1]];
            let after = [left[boundary], right[boundary]];
            assert!(
                before.contains(&IMPULSE_AMPLITUDE) && after.contains(&IMPULSE_AMPLITUDE),
                "an impulse on each side of {boundary}"
            );
            assert_ne!(
                before.iter().position(|&s| s == IMPULSE_AMPLITUDE),
                after.iter().position(|&s| s == IMPULSE_AMPLITUDE),
                "the two channels' impulses either side of {boundary}"
            );
        }
        let frames = number("frames");
        assert_ne!(frames % size, 0, "the input ends inside a block of {size}");
    }
}

#[test]
fn a_boundary_moved_anywhere_around_the_impulses_changes_nothing() {
    // A first block of every length from 1 to 64, then blocks of 64: the
    // boundaries fall at every place relative to the impulses.
    for first in 1..=64 {
        let mut sizes = core::iter::once(first).chain(core::iter::repeat(64));
        assert_matches(
            &streamed(&mut sizes),
            &format!("a block of {first}, then 64"),
        );
    }
}

#[test]
fn the_startup_is_silent_and_the_tail_brings_out_the_last_moments() {
    let actual = streamed(&mut core::iter::repeat(64));
    let filters = filters();
    let frames = number("frames");
    let [input_left, input_right] = input();
    assert!(input_left[0] != 0.0 && input_right[0] != 0.0);
    for (speaker, name) in CHANNELS.iter().enumerate() {
        let startup = filters.alignment()[speaker];
        let drive = &actual[speaker];
        assert!(
            drive[..startup].iter().all(|&s| s == 0.0),
            "{name}: the startup is silent"
        );
        assert_ne!(
            drive[startup], 0.0,
            "{name}: the first moment's answer follows"
        );
        // The input's last moment is answered at frames - 1 + delay, which the
        // tail brings out.
        let last = frames - 1 + filters.delays()[speaker];
        assert!(last < drive.len(), "{name}: the last moment is emitted");
        assert_ne!(drive[last], 0.0, "{name}: the last moment's answer");
    }
    // Without the tail the stream stops short of the last moments.
    let mut short = self::filters();
    let emitted = stream(&mut short, &input(), 0, &mut core::iter::repeat(64)).drives();
    assert_eq!(emitted[1].len(), frames);
    assert_eq!(short.position(), frames);
}

#[test]
fn a_reset_core_starts_again_at_the_startup_and_gives_the_same_samples() {
    let mut filters = filters();
    let input = input();
    // Stop between the impulses either side of the first boundary, with the
    // filters and the alignment holding signal.
    let boundary = numbers("boundaries")[0];
    let part: [Vec<f32>; 2] = input
        .clone()
        .map(|channel| channel[..boundary + 3].to_vec());
    let _ = stream(&mut filters, &part, 0, &mut core::iter::repeat(7));
    assert_eq!(filters.position(), boundary + 3);

    filters.reset();

    assert_eq!(filters.position(), 0);
    for size in [1, 64, 333] {
        let latency = filters.latency();
        let actual = stream(&mut filters, &input, latency, &mut core::iter::repeat(size)).drives();
        assert_matches(&actual, &format!("after a reset, in blocks of {size}"));
        filters.reset();
    }
}

#[test]
fn a_core_not_reset_carries_its_held_samples_into_the_next_stream() {
    // What the reset clears: without it the next stream's startup is not silent.
    let mut filters = filters();
    let input = input();
    let boundary = numbers("boundaries")[0];
    let part: [Vec<f32>; 2] = input
        .clone()
        .map(|channel| channel[..boundary + 3].to_vec());
    let _ = stream(&mut filters, &part, 0, &mut core::iter::repeat(64));
    let latency = filters.latency();
    let carried = stream(&mut filters, &input, latency, &mut core::iter::repeat(64));
    assert_eq!(
        carried.blocks[0].0,
        boundary + 3,
        "its frames go on counting"
    );
    let [left, right] = carried.blocks.iter().fold(
        [Vec::new(), Vec::new()],
        |[mut l, mut r], (_, [left, right])| {
            l.extend_from_slice(left);
            r.extend_from_slice(right);
            [l, r]
        },
    );
    let right_startup = filters.alignment()[1];
    assert!(right_startup > 0);
    assert!(
        right[..right_startup].iter().any(|&s| s != 0.0),
        "the right speaker's held samples come out in place of its silent startup"
    );
    let mismatch = first_mismatch(&[left, right], &expected()).expect("a carried stream differs");
    assert!(
        mismatch.starts_with("left speaker, drive frame 0"),
        "{mismatch}"
    );
}
