//! The sustained part of the playback pre-check in Rust, against the Python
//! playback check (level-limits.md, The check; ADR 0002):
//! `runtime/reference/precheck/sustained/`, written by
//! `uv run speaker-correction runtime-reference`. Candidate spans whose left
//! and right signals differ, and rests short and long between them, are
//! judged against fixture limits; each of the four limits refuses one. The
//! verdict, each speaker's four maxima and the playback history after every
//! step must be the Python ones, however a span is cut into blocks, and a
//! refused span must leave the history as it was. Generated samples only:
//! nothing plays.

use speaker_correction_core::{
    Average, Band, Failure, LEVELS, NotAdmitted, PlaybackHistory, SustainedCheck, SustainedLimits,
    SustainedVerdict,
};

const INPUT: &[u8] = include_bytes!("../../reference/precheck/sustained/input.f32");
const STEPS: &str = include_str!("../../reference/precheck/sustained/steps.tsv");
const METADATA: &str = include_str!("../../reference/precheck/sustained/metadata.json");

/// The tolerances `metadata.json` states: a maximum in dB, an average
/// relative to the Python one.
const LEVEL_TOLERANCE_DB: f64 = 1e-6;
const AVERAGE_TOLERANCE: f64 = 1e-9;
const CHANNELS: [&str; 2] = ["left", "right"];
/// Changing block lengths, as the streaming references cut a stream.
const PARTITIONS: [&[usize]; 6] = [
    &[1],
    &[7],
    &[64],
    &[480],
    &[usize::MAX],
    &[1, 2, 3, 61, 256, 13, 480, 1024],
];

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
        return &rest[..=rest.find(']').unwrap()];
    }
    rest.lines().next().unwrap().trim_end_matches(',')
}

fn float(key: &str) -> f64 {
    metadata(key).parse().unwrap()
}

fn floats(key: &str) -> Vec<f64> {
    metadata(key)
        .trim_matches(|c: char| c == '[' || c == ']' || c.is_whitespace())
        .split(',')
        .map(|s| s.trim().parse().unwrap())
        .collect()
}

fn limits() -> SustainedLimits {
    SustainedLimits::new(
        float("woofer_fast_dbfs"),
        float("woofer_slow_dbfs"),
        float("tweeter_fast_dbfs"),
        float("tweeter_slow_dbfs"),
    )
    .unwrap()
}

fn new_check() -> SustainedCheck {
    SustainedCheck::new(float("sample_rate"), limits())
}

/// Interleaved frames, left then right, as two channels.
fn input() -> [Vec<f32>; 2] {
    let (whole, rest) = INPUT.as_chunks::<4>();
    assert!(rest.is_empty(), "whole 32-bit samples");
    let interleaved: Vec<f32> = whole.iter().copied().map(f32::from_le_bytes).collect();
    let channel = |c: usize| interleaved.iter().skip(c).step_by(2).copied().collect();
    [channel(0), channel(1)]
}

#[derive(Debug)]
enum Kind {
    Candidate {
        start: usize,
        plays: bool,
        /// (speaker, band, average) of each failure, in Python's order.
        failures: Vec<(usize, Band, Average)>,
        /// Each speaker's four maxima in dBFS, in the order of `LEVELS`.
        maxima: [[f64; 4]; 2],
    },
    Rest,
}

#[derive(Debug)]
struct Step {
    name: String,
    frames: usize,
    kind: Kind,
    /// Each speaker's four averages after the step, mean squares.
    after: [[f64; 4]; 2],
}

fn four(values: &[&str]) -> [[f64; 4]; 2] {
    let v: Vec<f64> = values.iter().map(|s| s.parse().unwrap()).collect();
    [[v[0], v[1], v[2], v[3]], [v[4], v[5], v[6], v[7]]]
}

fn steps() -> Vec<Step> {
    let mut lines = STEPS.lines();
    let header: Vec<&str> = lines.next().unwrap().split('\t').collect();
    assert_eq!(
        header.len(),
        22,
        "name, kind, start, frames, plays, failures, 8 + 8"
    );
    lines
        .map(|line| {
            let c: Vec<&str> = line.split('\t').collect();
            assert_eq!(c.len(), header.len(), "{line}");
            let kind = match c[1] {
                "rest" => Kind::Rest,
                "candidate" => Kind::Candidate {
                    start: c[2].parse().unwrap(),
                    plays: c[4] == "yes",
                    failures: if c[5] == "none" {
                        Vec::new()
                    } else {
                        c[5].split(';').map(failure).collect()
                    },
                    maxima: four(&c[6..14]),
                },
                other => panic!("unknown kind {other}"),
            };
            Step {
                name: c[0].to_string(),
                frames: c[3].parse().unwrap(),
                kind,
                after: four(&c[14..22]),
            }
        })
        .collect()
}

fn failure(text: &str) -> (usize, Band, Average) {
    let parts: Vec<&str> = text.split(':').collect();
    let speaker = CHANNELS.iter().position(|c| *c == parts[0]).unwrap();
    let band = match parts[1] {
        "woofer" => Band::Woofer,
        "tweeter" => Band::Tweeter,
        other => panic!("{other}"),
    };
    let average = match parts[2] {
        "fast" => Average::Fast,
        "slow" => Average::Slow,
        other => panic!("{other}"),
    };
    (speaker, band, average)
}

fn failures_of(verdict: &SustainedVerdict) -> Vec<(usize, Band, Average)> {
    verdict
        .failures()
        .map(|f| match f {
            Failure::Exceeds {
                speaker,
                band,
                average,
                ..
            } => (speaker, band, average),
            Failure::NotFinite { .. } => panic!("the reference's samples are finite"),
        })
        .collect()
}

/// A span fed to the check in blocks of the partition's lengths, cycled.
fn examine(
    check: &SustainedCheck,
    left: &[f32],
    right: &[f32],
    partition: &[usize],
) -> SustainedVerdict {
    let mut examination = check.examine();
    let (mut at, mut k) = (0, 0);
    while at < left.len() {
        let end = at + partition[k % partition.len()].min(left.len() - at);
        examination.feed(&left[at..end], &right[at..end]);
        at = end;
        k += 1;
    }
    examination.verdict()
}

fn assert_maxima(verdict: &SustainedVerdict, maxima: &[[f64; 4]; 2], what: &str) {
    for (speaker, expected) in maxima.iter().enumerate() {
        for (k, &(band, average)) in LEVELS.iter().enumerate() {
            let rust = verdict.level_dbfs(speaker, band, average);
            let python = expected[k];
            let matches = if python.is_infinite() {
                rust == python
            } else {
                (rust - python).abs() <= LEVEL_TOLERANCE_DB
            };
            assert!(
                matches,
                "{what}: {} {band} {average} maximum: Rust {rust} dBFS, Python {python} dBFS",
                CHANNELS[speaker]
            );
        }
    }
}

fn assert_history(history: &PlaybackHistory, after: &[[f64; 4]; 2], what: &str) {
    for (speaker, expected) in after.iter().enumerate() {
        for (k, &(band, average)) in LEVELS.iter().enumerate() {
            let rust = history[speaker].average(band, average);
            let python = expected[k];
            let error = if python == 0.0 {
                rust.abs()
            } else {
                (rust - python).abs() / python.abs()
            };
            assert!(
                error <= AVERAGE_TOLERANCE,
                "{what}: {} {band} {average} average after: Rust {rust:e}, Python {python:e}",
                CHANNELS[speaker]
            );
        }
    }
}

/// Run the whole reference: each candidate examined in blocks of the
/// partition and admitted when it plays, each rest rested.
fn run(partition: &[usize]) {
    let [left, right] = input();
    let mut check = new_check();
    for step in steps() {
        let what = format!("blocks {partition:?}, {}", step.name);
        match &step.kind {
            Kind::Rest => check.rest(step.frames as u64),
            Kind::Candidate {
                start,
                plays,
                failures,
                maxima,
            } => {
                let span = *start..start + step.frames;
                let before = *check.history();
                let verdict = examine(&check, &left[span.clone()], &right[span], partition);
                assert_eq!(
                    *check.history(),
                    before,
                    "{what}: examining moved the history"
                );
                assert_eq!(verdict.plays(), *plays, "{what}: verdict");
                assert_eq!(failures_of(&verdict), *failures, "{what}: failures");
                assert_eq!(verdict.frames(), step.frames as u64);
                assert_maxima(&verdict, maxima, &what);
                let admitted = check.admit(&verdict);
                if *plays {
                    assert_eq!(admitted, Ok(()), "{what}");
                } else {
                    assert_eq!(admitted, Err(NotAdmitted::Refused), "{what}");
                    assert_eq!(
                        *check.history(),
                        before,
                        "{what}: a refusal moved the history"
                    );
                }
            }
        }
        assert_history(check.history(), &step.after, &what);
    }
}

#[test]
fn the_crossover_and_the_averages_are_the_pythons() {
    let check = new_check();
    let [woofer, tweeter] = check.crossover_sections();
    for (rust, python, name) in [
        (woofer, floats("woofer_section"), "woofer"),
        (tweeter, floats("tweeter_section"), "tweeter"),
    ] {
        for (r, p) in rust.iter().zip(&python) {
            assert!(
                (r - p).abs() <= 8.0 * f64::EPSILON * p.abs(),
                "{name} section: Rust {rust:?}, Python {python:?}"
            );
        }
    }
    let [fast, slow] = check.fractions();
    for (rust, python) in [
        (fast, float("fast_fraction")),
        (slow, float("slow_fraction")),
    ] {
        assert!(
            (rust - python).abs() <= 4.0 * f64::EPSILON * python,
            "{rust} {python}"
        );
    }
}

#[test]
fn the_reference_covers_both_speakers_both_bands_both_averages_and_rests() {
    let steps = steps();
    let mut failed = Vec::new();
    for step in &steps {
        if let Kind::Candidate { failures, .. } = &step.kind {
            failed.extend(failures.iter().copied());
        }
    }
    for (band, average) in LEVELS {
        assert!(
            failed.iter().any(|&(_, b, a)| (b, a) == (band, average)),
            "{band} {average} refuses some candidate"
        );
    }
    assert!(failed.iter().any(|&(s, ..)| s == 0));
    assert!(failed.iter().any(|&(s, ..)| s == 1));
    let rests: Vec<usize> = steps
        .iter()
        .filter(|s| matches!(s.kind, Kind::Rest))
        .map(|s| s.frames)
        .collect();
    assert!(
        rests.iter().any(|&f| f > 48_000),
        "a rest longer than the ringing"
    );
    assert!(
        rests.iter().any(|&f| f < 48_000),
        "a rest within the ringing"
    );
}

#[test]
fn whole_spans_give_the_python_verdicts_maxima_and_history() {
    run(&[usize::MAX]);
}

#[test]
fn spans_fed_in_blocks_of_any_length_give_the_same() {
    for partition in PARTITIONS {
        run(partition);
    }
}

/// The live path: each block of a span checked and admitted before the
/// next. A span the Python check passes plays block after block, its blocks'
/// maxima are its own and the history after it is the Python one. A span it
/// refuses has a block refused before its end.
#[test]
fn spans_checked_and_admitted_block_by_block_match_where_they_play() {
    let [left, right] = input();
    for block in [64usize, 480, 4096] {
        let mut check = new_check();
        for step in steps() {
            let what = format!("live blocks of {block}, {}", step.name);
            match &step.kind {
                Kind::Rest => check.rest(step.frames as u64),
                Kind::Candidate {
                    start,
                    plays,
                    maxima,
                    ..
                } => {
                    let before = check.clone();
                    let mut highest = [[f64::NEG_INFINITY; 4]; 2];
                    let mut refused = false;
                    for at in (*start..start + step.frames).step_by(block) {
                        let end = (at + block).min(start + step.frames);
                        let verdict = check.check(&left[at..end], &right[at..end]);
                        for (s, row) in highest.iter_mut().enumerate() {
                            for (k, &(band, average)) in LEVELS.iter().enumerate() {
                                row[k] = row[k].max(verdict.level_dbfs(s, band, average));
                            }
                        }
                        if check.admit(&verdict).is_err() {
                            refused = true;
                            break;
                        }
                    }
                    assert_eq!(!refused, *plays, "{what}");
                    if *plays {
                        for (s, row) in maxima.iter().enumerate() {
                            for k in 0..4 {
                                let (r, p) = (highest[s][k], row[k]);
                                assert!(
                                    r == p || (r - p).abs() <= LEVEL_TOLERANCE_DB,
                                    "{what}: {} level {k}: Rust {r}, Python {p}",
                                    CHANNELS[s]
                                );
                            }
                        }
                    } else {
                        // The reference goes on from the history before the
                        // refused span, as the Python check does.
                        check = before;
                    }
                }
            }
            assert_history(check.history(), &step.after, &what);
        }
    }
}

#[test]
fn examining_a_refused_span_leaves_the_history_bit_for_bit() {
    let [left, right] = input();
    let mut check = new_check();
    for step in steps() {
        match &step.kind {
            Kind::Rest => check.rest(step.frames as u64),
            Kind::Candidate { start, plays, .. } => {
                let span = *start..start + step.frames;
                let before = *check.history();
                for _ in 0..3 {
                    let verdict = check.check(&left[span.clone()], &right[span.clone()]);
                    if !*plays {
                        assert_ne!(*verdict.projected(), before, "{}", step.name);
                        assert_eq!(check.admit(&verdict), Err(NotAdmitted::Refused));
                    }
                    assert_eq!(*check.history(), before, "{}", step.name);
                }
                if *plays {
                    let verdict = check.check(&left[span.clone()], &right[span]);
                    check.admit(&verdict).unwrap();
                }
            }
        }
    }
}
