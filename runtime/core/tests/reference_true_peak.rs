//! The true-peak pre-check on the block path (P-35, P-27) against the Python
//! system's: `runtime/reference/precheck/true-peak/`, written by
//! `uv run speaker-correction runtime-reference`. For a safe signal, a stored
//! sample above full scale and an overshoot between the two frames either
//! side of a block boundary, each channel's peak estimate must be within the
//! stated tolerance of Python's true peak, and its verdict and first refused
//! frame Python's, whatever the partition into blocks. No frame is released
//! before it is verified, and none from the first refused frame on.
//! Generated samples only: no audio device; the overshoot scenarios are
//! refused by design and nothing plays.

use speaker_correction_core::{TRUE_PEAK_DELAY, TruePeakCheck};

const FOLDER: &str = "../../reference/precheck/true-peak/";
const SAFE: &[u8] = include_bytes!("../../reference/precheck/true-peak/safe.f32");
const SAMPLE_OVERSHOOT: &[u8] =
    include_bytes!("../../reference/precheck/true-peak/sample-overshoot.f32");
const INTERSAMPLE_OVERSHOOT: &[u8] =
    include_bytes!("../../reference/precheck/true-peak/intersample-overshoot.f32");
const LOUD_TONE_OVERSHOOT: &[u8] =
    include_bytes!("../../reference/precheck/true-peak/loud-tone-overshoot.f32");
const METADATA: &str = include_str!("../../reference/precheck/true-peak/metadata.json");

const SCENARIOS: [(&str, &[u8]); 4] = [
    ("safe", SAFE),
    ("sample-overshoot", SAMPLE_OVERSHOOT),
    ("intersample-overshoot", INTERSAMPLE_OVERSHOOT),
    ("loud-tone-overshoot", LOUD_TONE_OVERSHOOT),
];
const CHANNELS: [&str; 2] = ["left", "right"];

/// Partitions into blocks, repeated until the stream ends: the boundary at
/// frame 1200 falls between blocks for all but 7, 64 and the changing one.
const PARTITIONS: [&[usize]; 9] = [
    &[1],
    &[7],
    &[64],
    &[240],
    &[256],
    &[1200],
    &[2528],
    &[1, 63, 240, 997],
    &[1199, 2, 500],
];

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

/// The text after the first `"key": ` in `text`, to the end of its line.
fn value<'a>(text: &'a str, key: &str) -> &'a str {
    let needle = format!("\"{key}\": ");
    let start = text
        .find(&needle)
        .unwrap_or_else(|| panic!("{key} is in {FOLDER}metadata.json"))
        + needle.len();
    text[start..].lines().next().unwrap().trim_end_matches(',')
}

fn number(key: &str) -> usize {
    value(METADATA, key).parse().unwrap()
}

/// A scenario's part of metadata.json, from its name to its closing brace.
fn scenario(name: &str) -> &'static str {
    let start = METADATA
        .find(&format!("\"{name}\": {{"))
        .unwrap_or_else(|| panic!("scenario {name} is in metadata.json"));
    let rest = &METADATA[start..];
    &rest[..rest.find("\n    }").unwrap()]
}

/// What Python recorded for one channel of a scenario.
struct Expected {
    true_peak: f64,
    refused: bool,
    first_refused_frame: Option<usize>,
}

fn expected(name: &str) -> ([Expected; 2], usize) {
    let text = scenario(name);
    let channel = |c: usize| {
        let part = text.split("\"true_peak\": ").nth(c + 1).unwrap();
        let part = &format!("\"true_peak\": {part}");
        let frame = value(part, "first_refused_frame");
        Expected {
            true_peak: value(part, "true_peak").parse().unwrap(),
            refused: value(part, "verdict") == "\"refused\"",
            first_refused_frame: (frame != "null").then(|| frame.parse().unwrap()),
        }
    };
    (
        [channel(0), channel(1)],
        value(text, "passed").parse().unwrap(),
    )
}

fn tolerance() -> f64 {
    value(METADATA, "peak_tolerance").parse().unwrap()
}

/// The scenario followed by its tail of silence.
fn stream(bytes: &[u8]) -> [Vec<f32>; 2] {
    let tail = number("tail");
    deinterleave(bytes).map(|mut channel| {
        channel.resize(channel.len() + tail, 0.0);
        channel
    })
}

/// What a sink would receive: every block's output, and after each block the
/// frames received, verified and passed.
struct Run {
    output: [Vec<f32>; 2],
    history: Vec<(usize, usize, usize)>,
    check: TruePeakCheck,
}

fn run(input: &[Vec<f32>; 2], partition: &[usize]) -> Run {
    let mut check = TruePeakCheck::new();
    let frames = input[0].len();
    let mut output = [vec![f32::NAN; frames], vec![f32::NAN; frames]];
    let mut history = Vec::new();
    let mut start = 0;
    for &length in partition.iter().cycle() {
        if start == frames {
            break;
        }
        let end = (start + length).min(frames);
        let [left, right] = &mut output;
        check.process(
            [&input[0][start..end], &input[1][start..end]],
            [&mut left[start..end], &mut right[start..end]],
        );
        history.push((check.position(), check.verified(), check.passed()));
        start = end;
    }
    Run {
        output,
        history,
        check,
    }
}

#[test]
fn the_delay_is_the_references() {
    assert_eq!(TRUE_PEAK_DELAY, number("delay"));
    assert_eq!(TruePeakCheck::new().delay(), number("delay"));
    assert_eq!(number("tail"), 2 * TRUE_PEAK_DELAY);
}

#[test]
fn every_partition_gives_pythons_peak_verdict_and_first_refused_frame() {
    for (name, bytes) in SCENARIOS {
        let input = stream(bytes);
        let (channels, passed) = expected(name);
        for partition in PARTITIONS {
            let check = run(&input, partition).check;
            for (c, want) in channels.iter().enumerate() {
                let peak = check.peaks()[c];
                assert!(
                    (peak - want.true_peak).abs() <= tolerance(),
                    "{name}, {} speaker, blocks {partition:?}: Rust peak {peak}, Python {}",
                    CHANNELS[c],
                    want.true_peak,
                );
                assert_eq!(
                    peak > 1.0,
                    want.refused,
                    "{name}, {} speaker, blocks {partition:?}: verdict",
                    CHANNELS[c],
                );
                assert_eq!(
                    check.refused()[c],
                    want.first_refused_frame,
                    "{name}, {} speaker, blocks {partition:?}: first refused frame",
                    CHANNELS[c],
                );
            }
            assert_eq!(check.passed(), passed, "{name}, blocks {partition:?}");
        }
    }
}

#[test]
fn a_frame_is_released_only_once_verified_and_passed() {
    let delay = number("delay");
    for (name, bytes) in SCENARIOS {
        let input = stream(bytes);
        let (_, passed) = expected(name);
        for partition in PARTITIONS {
            let Run {
                output, history, ..
            } = run(&input, partition);
            for &(received, verified, now_passed) in &history {
                assert_eq!(verified, received.saturating_sub(delay));
                assert!(now_passed <= verified && now_passed <= passed);
            }
            for c in 0..2 {
                for (m, &sample) in output[c].iter().enumerate() {
                    // Output frame m is stream frame m - delay: silence before
                    // the stream, the input bit for bit while passed, silence
                    // from the first refused frame on.
                    let want = match m.checked_sub(delay) {
                        Some(n) if n < passed => input[c][n],
                        _ => 0.0,
                    };
                    assert_eq!(
                        sample.to_bits(),
                        want.to_bits(),
                        "{name}, {} speaker, blocks {partition:?}, output frame {m}",
                        CHANNELS[c],
                    );
                }
            }
        }
    }
}

#[test]
fn the_overshoot_across_the_boundary_is_refused_before_either_side_is_released() {
    let boundary = number("boundary");
    let input = stream(INTERSAMPLE_OVERSHOOT);
    let check = run(&input, &[boundary]).check;
    assert_eq!(check.refused(), [Some(boundary - 1), None]);
    // Each half alone, with silence after, plays: the overshoot is in
    // neither block.
    for half in [0..boundary, boundary..input[0].len()] {
        let mut alone = [vec![0.0; input[0].len()], vec![0.0; input[0].len()]];
        for c in 0..2 {
            alone[c][half.clone()].copy_from_slice(&input[c][half.clone()]);
        }
        let mut check = TruePeakCheck::new();
        let mut out = [vec![0.0; input[0].len()], vec![0.0; input[0].len()]];
        let [l, r] = &mut out;
        check.process([&alone[0], &alone[1]], [l, r]);
        assert_eq!(check.refused(), [None, None], "half {half:?} alone");
    }
}

/// The true peak of what the check let out, read by a fresh check over it
/// and a tail of silence: the ringing after its last frame included.
fn output_peaks(output: &[Vec<f32>; 2]) -> [f64; 2] {
    let tail = number("tail");
    let mut check = TruePeakCheck::new();
    let frames = output[0].len() + tail;
    let input = output.clone().map(|mut channel| {
        channel.resize(frames, 0.0);
        channel
    });
    let mut out = [vec![0.0; frames], vec![0.0; frames]];
    let [l, r] = &mut out;
    check.process([&input[0], &input[1]], [l, r]);
    check.peaks()
}

#[test]
fn no_scenario_is_let_out_with_an_overshoot() {
    for (name, bytes) in SCENARIOS {
        let input = stream(bytes);
        for partition in PARTITIONS {
            let peaks = output_peaks(&run(&input, partition).output);
            for c in 0..2 {
                assert!(
                    peaks[c] <= 1.0,
                    "{name}, {} speaker, blocks {partition:?}: output true peak {}",
                    CHANNELS[c],
                    peaks[c],
                );
            }
        }
    }
}

#[test]
fn a_loud_tone_refused_mid_stream_is_cut_without_an_overshoot() {
    // 0.95 cos(0.02 pi n + 0.2856), rising over 1,000 frames, with a stored
    // sample of 1.5 at frame 3,000. Its own waveform passes full scale only
    // near that sample, from frame 2,997; a cut there rings to 1.083.
    let frames = 5000 + number("tail");
    let left: Vec<f32> = (0..frames)
        .map(|n| {
            if n == 3000 {
                return 1.5;
            }
            if n >= 5000 {
                return 0.0;
            }
            let rise = (n as f64 / 1000.0).min(1.0);
            (0.95 * (std::f64::consts::PI * 0.02 * n as f64 + 0.2856).cos() * rise * rise) as f32
        })
        .collect();
    let input = [left, vec![0.0; frames]];
    for partition in [
        &[1][..],
        &[7],
        &[64],
        &[256],
        &[1000, 3],
        &[1, 63, 240, 997],
    ] {
        let Run { output, check, .. } = run(&input, partition);
        let refused = check.refused()[0].expect("the tone is refused");
        assert!(
            refused < 2997,
            "blocks {partition:?}: refused from {refused}"
        );
        assert_eq!(check.refused()[1], None);
        let peaks = output_peaks(&output);
        assert!(
            peaks[0] <= 1.0 && peaks[1] <= 1.0,
            "blocks {partition:?}: output true peak {peaks:?}",
        );
    }
}

#[test]
fn reset_returns_the_check_to_rest() {
    let input = stream(SAMPLE_OVERSHOOT);
    let mut check = run(&input, &[240]).check;
    assert!(check.refused()[1].is_some());
    check.reset();
    assert_eq!(check.position(), 0);
    assert_eq!(check.verified(), 0);
    assert_eq!(check.passed(), 0);
    assert_eq!(check.refused(), [None, None]);
    assert_eq!(check.peaks(), [0.0, 0.0]);
    let safe = stream(SAFE);
    let again = run(&safe, &[240]).check;
    let frames = safe[0].len();
    let mut out = [vec![0.0; frames], vec![0.0; frames]];
    let [l, r] = &mut out;
    check.process([&safe[0], &safe[1]], [l, r]);
    assert_eq!(check.peaks(), again.peaks());
    assert_eq!(check.passed(), again.passed());
}
