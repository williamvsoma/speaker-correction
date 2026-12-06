//! The corrector's on and off control at the block boundary against the
//! Python system's output (ADR 0002, R-15): `runtime/reference/bypass/`,
//! written by `uv run speaker-correction runtime-reference`. A fake stream
//! keeps feeding blocks, as a device callback would, while the corrector is
//! switched off and back on: every drive frame is emitted once, corrected
//! frames are the whole-file corrected output, bypass frames the plain
//! volume-adjusted input at the lookahead's delay, and every block gives the
//! uncorrected signal for the output check (P-22). Generated samples only:
//! nothing plays.

use speaker_correction_core::{
    Corrector, LinearFilters, LinearPaths, PolynomialResidual, PowerHistory,
};

const INPUT: &[u8] = include_bytes!("../../reference/bypass/input.f32");
const EXPECTED: &[u8] = include_bytes!("../../reference/bypass/expected.f32");
const BYPASS: &[u8] = include_bytes!("../../reference/bypass/bypass.f32");
const SWITCHED: &[u8] = include_bytes!("../../reference/bypass/switched.f32");
const LEFT_TO_LEFT: &[u8] = include_bytes!("../../reference/bypass/left_to_left.f32");
const RIGHT_TO_RIGHT: &[u8] = include_bytes!("../../reference/bypass/right_to_right.f32");
const LEFT_TO_RIGHT: &[u8] = include_bytes!("../../reference/bypass/left_to_right.f32");
const RIGHT_TO_LEFT: &[u8] = include_bytes!("../../reference/bypass/right_to_left.f32");
const METADATA: &str = include_str!("../../reference/bypass/metadata.json");

/// The tolerance `metadata.json` states for corrected samples, in full scale.
const TOLERANCE: f32 = 1e-6;
const CHANNELS: [&str; 2] = ["left", "right"];

fn samples(bytes: &[u8]) -> Vec<f32> {
    let (whole, rest) = bytes.as_chunks::<4>();
    assert!(rest.is_empty(), "whole 32-bit samples");
    whole.iter().copied().map(f32::from_le_bytes).collect()
}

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

/// The linear filters with a residual that gives zero and unity gains: the
/// corrected output is the linear drive.
fn corrector() -> Corrector<PolynomialResidual> {
    let paths = LinearPaths {
        left_to_left: samples(LEFT_TO_LEFT),
        right_to_right: samples(RIGHT_TO_RIGHT),
        left_to_right: samples(LEFT_TO_RIGHT),
        right_to_left: samples(RIGHT_TO_LEFT),
    };
    Corrector::new(
        LinearFilters::new(paths, number("lookahead"), pair("alignment")),
        PolynomialResidual::new(vec![]),
        [1.0, 1.0],
        PowerHistory::new(48_000.0, 0.8),
    )
}

/// The drive frames at which the stream is switched off, then on.
fn switches() -> [usize; 2] {
    pair("switches")
}

/// One block as the fake stream got it: its first drive frame, whether the
/// correction was on for it, the output and the uncorrected signal.
struct Block {
    first: usize,
    on: bool,
    output: [Vec<f32>; 2],
    uncorrected: [Vec<f32>; 2],
}

/// A fake stream: the input and its tail fed in blocks whose sizes `sizes`
/// gives in turn, never stopping. Before each block, every switch in
/// `requests` (drive frame, on) whose frame the stream has reached is passed
/// to the corrector, as the menu-bar toggle would between two callbacks.
fn stream(
    corrector: &mut Corrector<PolynomialResidual>,
    requests: &[(usize, bool)],
    sizes: &mut impl Iterator<Item = usize>,
) -> Vec<Block> {
    let [mut left, mut right] = deinterleave(INPUT);
    let total = number("emitted");
    left.resize(total, 0.0);
    right.resize(total, 0.0);
    let mut requests = requests.iter().peekable();
    let mut blocks = Vec::new();
    let mut start = 0;
    while start < total {
        while let Some(&&(frame, on)) = requests.peek() {
            if frame > start {
                break;
            }
            corrector.switch(on);
            requests.next();
        }
        let end = (start + sizes.next().unwrap()).min(total);
        let first = corrector.position();
        let on = corrector.is_on();
        let length = end - start;
        let mut output = [vec![f32::NAN; length], vec![f32::NAN; length]];
        let mut uncorrected = [vec![f32::NAN; length], vec![f32::NAN; length]];
        {
            let [out_l, out_r] = &mut output;
            let [plain_l, plain_r] = &mut uncorrected;
            corrector.process(
                [&left[start..end], &right[start..end]],
                [out_l, out_r],
                [plain_l, plain_r],
            );
        }
        assert_eq!(corrector.position(), first + length);
        blocks.push(Block {
            first,
            on,
            output,
            uncorrected,
        });
        start = end;
    }
    blocks
}

/// The blocks' samples laid out by drive frame: every frame exactly once.
fn joined(blocks: &[Block], part: impl Fn(&Block) -> &[Vec<f32>; 2]) -> [Vec<f32>; 2] {
    let mut drives = [Vec::new(), Vec::new()];
    for block in blocks {
        assert_eq!(
            block.first,
            drives[0].len(),
            "a block starts at the drive frame after the last one: none omitted, none twice"
        );
        let [left, right] = part(block);
        drives[0].extend_from_slice(left);
        drives[1].extend_from_slice(right);
    }
    assert_eq!(drives[0].len(), number("emitted"), "every frame emitted");
    drives
}

/// The first sample of either speaker off by more than `tolerance`.
fn first_mismatch(
    actual: &[Vec<f32>; 2],
    wanted: &[Vec<f32>; 2],
    tolerance: f32,
) -> Option<String> {
    for (speaker, name) in CHANNELS.iter().enumerate() {
        assert_eq!(actual[speaker].len(), wanted[speaker].len());
        for (frame, (&a, &w)) in actual[speaker].iter().zip(&wanted[speaker]).enumerate() {
            let difference = (a - w).abs();
            if difference > tolerance || difference.is_nan() {
                return Some(format!(
                    "{name} speaker, drive frame {frame}: Rust {a:e}, Python {w:e}"
                ));
            }
        }
    }
    None
}

fn assert_close(actual: &[Vec<f32>; 2], wanted: &[Vec<f32>; 2], what: &str) {
    if let Some(mismatch) = first_mismatch(actual, wanted, TOLERANCE) {
        panic!("{what}: {mismatch}");
    }
}

fn assert_bits(actual: &[Vec<f32>; 2], wanted: &[Vec<f32>; 2], what: &str) {
    for speaker in 0..2 {
        let a: Vec<u32> = actual[speaker].iter().map(|s| s.to_bits()).collect();
        let w: Vec<u32> = wanted[speaker].iter().map(|s| s.to_bits()).collect();
        if let Some(frame) = a.iter().zip(&w).position(|(a, w)| a != w) {
            panic!(
                "{what}: {} speaker, drive frame {frame}: Rust {:e}, Python {:e}",
                CHANNELS[speaker], actual[speaker][frame], wanted[speaker][frame]
            );
        }
        assert_eq!(a.len(), w.len());
    }
}

fn off_and_on() -> [(usize, bool); 2] {
    let [off, on] = switches();
    [(off, false), (on, true)]
}

#[test]
fn the_files_are_what_the_metadata_says() {
    assert_eq!(metadata("tolerance").parse::<f32>().unwrap(), TOLERANCE);
    let frames = number("frames");
    let emitted = number("emitted");
    assert_eq!(emitted, frames + number("tail"));
    for (bytes, length) in [
        (INPUT, frames),
        (EXPECTED, emitted),
        (BYPASS, emitted),
        (SWITCHED, emitted),
    ] {
        let [left, right] = deinterleave(bytes);
        assert_eq!((left.len(), right.len()), (length, length));
    }
    assert!(METADATA.contains("{\n      \"frame\": 960,\n      \"to\": \"off\""));
    assert!(METADATA.contains("{\n      \"frame\": 1920,\n      \"to\": \"on\""));
}

#[test]
fn the_bypass_delay_is_the_lookahead_and_the_corrected_delays_the_metadatas() {
    let corrector = corrector();
    assert_eq!(corrector.bypass_delay(), number("bypass_delay"));
    assert_eq!(corrector.bypass_delay(), corrector.filters().lookahead());
    assert_eq!(corrector.filters().delays(), pair("delays"));
    assert!(corrector.is_on(), "a corrector starts on");
    assert_eq!(corrector.position(), 0);
}

#[test]
fn switched_off_and_on_in_each_device_block_size_the_stream_is_pythons() {
    for size in [64, 192, 480] {
        let blocks = stream(
            &mut corrector(),
            &off_and_on(),
            &mut core::iter::repeat(size),
        );
        let output = joined(&blocks, |b| &b.output);
        let what = format!("switched in blocks of {size}");
        assert_close(&output, &deinterleave(SWITCHED), &what);
        // The bypass frames are the input itself, bit for bit.
        let [off, on] = switches();
        let bypass = deinterleave(BYPASS);
        for speaker in 0..2 {
            for frame in off..on {
                assert_eq!(
                    output[speaker][frame].to_bits(),
                    bypass[speaker][frame].to_bits(),
                    "{what}: {} speaker, bypass frame {frame}",
                    CHANNELS[speaker]
                );
            }
        }
        // Each block wholly on or off, switched exactly at the frames asked.
        for block in &blocks {
            assert_eq!(block.on, !(off..on).contains(&block.first), "{what}");
        }
    }
}

#[test]
fn every_block_gives_the_uncorrected_signal_for_the_output_check() {
    for size in [1, 64, 333] {
        for requests in [&off_and_on()[..], &[], &[(0, false)]] {
            let blocks = stream(&mut corrector(), requests, &mut core::iter::repeat(size));
            let uncorrected = joined(&blocks, |b| &b.uncorrected);
            assert_bits(
                &uncorrected,
                &deinterleave(BYPASS),
                &format!("uncorrected, blocks of {size}, switches {requests:?}"),
            );
        }
    }
}

#[test]
fn bypass_plays_the_plain_input_at_the_lookaheads_delay_not_silence() {
    let blocks = stream(&mut corrector(), &[(0, false)], &mut core::iter::repeat(64));
    assert!(blocks.iter().all(|block| !block.on));
    let output = joined(&blocks, |b| &b.output);
    assert_bits(&output, &deinterleave(BYPASS), "off throughout");
    let input = deinterleave(INPUT);
    let delay = number("bypass_delay");
    for speaker in 0..2 {
        assert!(output[speaker][..delay].iter().all(|&s| s == 0.0));
        assert_eq!(
            output[speaker][delay..delay + input[speaker].len()],
            input[speaker]
        );
        assert!(output[speaker].iter().any(|&s| s != 0.0), "not silence");
    }
}

#[test]
fn on_throughout_the_stream_is_the_corrected_whole_file_output() {
    let blocks = stream(
        &mut corrector(),
        &[],
        &mut [7, 64, 333, 2].into_iter().cycle(),
    );
    assert_close(
        &joined(&blocks, |b| &b.output),
        &deinterleave(EXPECTED),
        "on throughout",
    );
}

#[test]
fn a_switch_takes_effect_at_the_first_block_starting_at_or_after_it() {
    let expected = deinterleave(EXPECTED);
    let bypass = deinterleave(BYPASS);
    let [off, on] = switches();
    let partition = numbers("partition");
    let mut cases: Vec<(String, Vec<usize>)> = (1..=100)
        .map(|size| (format!("blocks of {size}"), vec![size]))
        .collect();
    cases.push((format!("blocks of {partition:?} in turn"), partition));
    for (what, sizes) in cases {
        let blocks = stream(
            &mut corrector(),
            &off_and_on(),
            &mut sizes.into_iter().cycle(),
        );
        let first_at_or_after = |frame: usize| {
            blocks
                .iter()
                .map(|b| b.first)
                .find(|&first| first >= frame)
                .unwrap()
        };
        let (took_off, took_on) = (first_at_or_after(off), first_at_or_after(on));
        let mut wanted = expected.clone();
        for speaker in 0..2 {
            wanted[speaker][took_off..took_on].copy_from_slice(&bypass[speaker][took_off..took_on]);
        }
        for block in &blocks {
            assert_eq!(
                block.on,
                !(took_off..took_on).contains(&block.first),
                "{what}: block at {}",
                block.first
            );
        }
        assert_close(&joined(&blocks, |b| &b.output), &wanted, &what);
    }
}

#[test]
fn switching_back_on_needs_no_new_startup() {
    // The filters run through bypass: the first corrected frame after it is
    // the whole-file one, not a stream from rest.
    let [_, on] = switches();
    let blocks = stream(&mut corrector(), &off_and_on(), &mut core::iter::repeat(64));
    let output = joined(&blocks, |b| &b.output);
    let expected = deinterleave(EXPECTED);
    for speaker in 0..2 {
        assert!((output[speaker][on] - expected[speaker][on]).abs() <= TOLERANCE);
        assert_ne!(output[speaker][on], 0.0);
    }
}

#[test]
fn a_reset_puts_bypass_back_to_rest_too() {
    let mut corrector = corrector();
    corrector.switch(false);
    let _ = stream(&mut corrector, &[], &mut core::iter::repeat(100));
    corrector.reset();
    assert_eq!(corrector.position(), 0);
    assert!(!corrector.is_on(), "a reset leaves the switch where it was");
    let blocks = stream(&mut corrector, &[], &mut core::iter::repeat(5));
    assert_bits(
        &joined(&blocks, |b| &b.output),
        &deinterleave(BYPASS),
        "off after a reset",
    );
}

#[test]
#[should_panic(expected = "one length")]
fn an_uncorrected_buffer_of_another_length_is_refused() {
    let mut corrector = corrector();
    let input = [0.0; 4];
    let (mut l, mut r, mut pl, mut pr) = ([0.0; 4], [0.0; 4], [0.0; 4], [0.0; 3]);
    corrector.process([&input, &input], [&mut l, &mut r], [&mut pl, &mut pr]);
}
