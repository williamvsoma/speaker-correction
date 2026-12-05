//! The Rust lookahead and time alignment against the Python system's output
//! (ADR 0002): the cases in `runtime/reference/timing/<case>/`, written by
//! `uv run speaker-correction runtime-reference`. Each case is the four
//! filters, all active, with its own lookahead and lookback and a fitted
//! alignment; the input is an impulse on each channel, then seeded noise on
//! both. Every output sample of both channels must be within the stated
//! tolerance of the expected one, and each speaker's delay, startup and valid
//! span must be the metadata's. Generated samples only: nothing plays.

use speaker_correction_core::{LinearFilters, LinearPaths};

/// One case's files, as `runtime/reference/timing/<name>/` holds them.
struct Case {
    name: &'static str,
    input: &'static [u8],
    expected: &'static [u8],
    left_to_left: &'static [u8],
    right_to_right: &'static [u8],
    left_to_right: &'static [u8],
    right_to_left: &'static [u8],
    metadata: &'static str,
}

macro_rules! case {
    ($name:literal) => {
        Case {
            name: $name,
            input: include_bytes!(concat!("../../reference/timing/", $name, "/input.f32")),
            expected: include_bytes!(concat!("../../reference/timing/", $name, "/expected.f32")),
            left_to_left: include_bytes!(concat!(
                "../../reference/timing/",
                $name,
                "/left_to_left.f32"
            )),
            right_to_right: include_bytes!(concat!(
                "../../reference/timing/",
                $name,
                "/right_to_right.f32"
            )),
            left_to_right: include_bytes!(concat!(
                "../../reference/timing/",
                $name,
                "/left_to_right.f32"
            )),
            right_to_left: include_bytes!(concat!(
                "../../reference/timing/",
                $name,
                "/right_to_left.f32"
            )),
            metadata: include_str!(concat!("../../reference/timing/", $name, "/metadata.json")),
        }
    };
}

const ZERO_LOOKAHEAD: Case = case!("zero_lookahead");
const LEFT_DELAYED: Case = case!("left_delayed");
const RIGHT_DELAYED: Case = case!("right_delayed");
const CASES: [&Case; 3] = [&ZERO_LOOKAHEAD, &LEFT_DELAYED, &RIGHT_DELAYED];

/// The tolerance `metadata.json` states, in full scale.
const TOLERANCE: f32 = 1e-6;

/// Each input channel's impulse: the left at frame 0, the right at 128.
const IMPULSE_AMPLITUDE: f32 = 0.5;
const IMPULSE_FRAMES: [usize; 2] = [0, 128];

const LEFT: usize = 0;
const RIGHT: usize = 1;
const CHANNELS: [&str; 2] = ["left", "right"];

/// Uneven block sizes, cycled, as a callback would deliver them.
const BLOCKINGS: [&[usize]; 4] = [&[4096], &[1], &[7, 64, 333, 2], &[3, 5]];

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

impl Case {
    /// The text after the first `"key": ` in metadata.json, up to the end of
    /// its value: the line for a number or string, the closing bracket for a
    /// list.
    fn metadata(&self, key: &str) -> &'static str {
        let needle = format!("\"{key}\": ");
        let start = self
            .metadata
            .find(&needle)
            .unwrap_or_else(|| panic!("{}: {key} is in metadata.json", self.name))
            + needle.len();
        let rest = &self.metadata[start..];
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
            panic!("{}: {key}'s list is closed", self.name);
        }
        rest.lines().next().unwrap().trim_end_matches(',')
    }

    fn number(&self, key: &str) -> usize {
        self.metadata(key).parse().unwrap()
    }

    /// Every whole number in a metadata list, nested or not, in order.
    fn numbers(&self, key: &str) -> Vec<i64> {
        self.metadata(key)
            .split(|c: char| !(c.is_ascii_digit() || c == '-'))
            .filter(|s| !s.is_empty())
            .map(|s| s.parse().unwrap())
            .collect()
    }

    fn pair(&self, key: &str) -> [usize; 2] {
        let values = self.numbers(key);
        assert_eq!(values.len(), 2, "{}: {key} is two numbers", self.name);
        [values[0], values[1]].map(|v| usize::try_from(v).unwrap())
    }

    fn lookahead(&self) -> usize {
        self.number("lookahead")
    }

    fn alignment(&self) -> [usize; 2] {
        self.pair("alignment")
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

    /// The case's filters with the alignment it states.
    fn filters(&self) -> LinearFilters {
        self.filters_aligned(self.alignment())
    }

    fn filters_aligned(&self, alignment: [usize; 2]) -> LinearFilters {
        LinearFilters::new(self.paths(), self.lookahead(), alignment)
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

/// The filters run over the input from rest, streamed in blocks cut by
/// `blocks`: output frame n is the Rust output's frame n.
fn corrected(mut filters: LinearFilters, input: &[Vec<f32>; 2], blocks: &[usize]) -> [Vec<f32>; 2] {
    let [left, right] = input;
    let frames = left.len();
    let (mut left_out, mut right_out) = (vec![f32::NAN; frames], vec![f32::NAN; frames]);
    let mut start = 0;
    let mut sizes = blocks.iter().copied().cycle();
    while start < frames {
        let end = (start + sizes.next().unwrap()).min(frames);
        filters.process(
            [&left[start..end], &right[start..end]],
            [&mut left_out[start..end], &mut right_out[start..end]],
        );
        start = end;
    }
    [left_out, right_out]
}

#[test]
fn the_files_are_what_the_metadata_says() {
    for case in CASES {
        assert_eq!(case.metadata("case"), format!("\"{}\"", case.name));
        assert_eq!(case.metadata("sample_format"), "\"float32 little-endian\"");
        assert_eq!(case.metadata("layout"), "\"interleaved frames\"");
        assert_eq!(
            case.metadata("tolerance").parse::<f32>().unwrap(),
            TOLERANCE
        );
        let frames = case.number("frames");
        let [left, right] = case.input();
        assert_eq!((left.len(), right.len()), (frames, frames), "{}", case.name);
        assert_eq!(samples(case.expected).len(), 2 * frames, "{}", case.name);
        let taps = case.number("taps");
        assert_eq!(taps, case.lookahead() + case.number("lookback") + 1);
        let paths = case.paths();
        for path in [
            &paths.left_to_left,
            &paths.right_to_right,
            &paths.left_to_right,
            &paths.right_to_left,
        ] {
            assert_eq!(path.len(), taps, "{}", case.name);
            assert!(
                path.iter().any(|&t| t != 0.0),
                "{}: every path active",
                case.name
            );
        }
    }
}

#[test]
fn the_cases_use_zero_and_positive_lookahead_and_delay_each_speaker_in_turn() {
    assert_eq!(ZERO_LOOKAHEAD.lookahead(), 0);
    assert_eq!(ZERO_LOOKAHEAD.alignment(), [0, 0]);
    assert!(LEFT_DELAYED.lookahead() > 0);
    let [left, right] = LEFT_DELAYED.alignment();
    assert!(
        left > 0 && right == 0,
        "left_delayed delays the left speaker"
    );
    let [left, right] = RIGHT_DELAYED.alignment();
    assert!(
        left == 0 && right > 0,
        "right_delayed delays the right speaker"
    );
}

#[test]
fn the_lookahead_and_the_lookback_vary_independently_across_the_cases() {
    let reach = |case: &Case| {
        let filters = case.filters();
        (filters.lookahead(), filters.lookback())
    };
    assert_eq!(reach(&ZERO_LOOKAHEAD), (0, 31));
    assert_eq!(reach(&LEFT_DELAYED), (9, 31));
    assert_eq!(reach(&RIGHT_DELAYED), (9, 19));
    for case in CASES {
        assert_eq!(
            case.filters().lookback(),
            case.number("lookback"),
            "{}",
            case.name
        );
    }
}

#[test]
fn the_rust_path_exposes_the_delays_startup_and_valid_span_the_metadata_records() {
    for case in CASES {
        let filters = case.filters();
        let frames = case.number("frames");

        assert_eq!(filters.delays(), case.pair("delays"), "{}", case.name);
        assert_eq!(filters.alignment(), case.pair("startup"), "{}", case.name);
        let [left, right] = filters.valid_span(frames);
        let valid: Vec<i64> = [left.start, left.end, right.start, right.end]
            .map(|n| i64::try_from(n).unwrap())
            .to_vec();
        assert_eq!(valid, case.numbers("valid"), "{}", case.name);
        assert_eq!(
            case.numbers("python_span"),
            [0, i64::try_from(frames).unwrap()]
        );
        assert_eq!(case.number("rust_output_origin"), 0, "{}", case.name);
    }
}

#[test]
fn every_sample_of_every_case_matches_python_however_it_is_blocked() {
    for case in CASES {
        let input = case.input();
        let expected = case.expected();
        for blocks in BLOCKINGS {
            let actual = corrected(case.filters(), &input, blocks);
            if let Some(mismatch) = first_mismatch(&actual, &expected) {
                panic!("{} in blocks of {blocks:?}: {mismatch}", case.name);
            }
        }
    }
}

#[test]
fn each_speakers_startup_is_silent_and_its_impulses_land_where_its_delay_says() {
    for case in CASES {
        let actual = corrected(case.filters(), &case.input(), &[64]);
        let alignment = case.alignment();
        let delays = case.filters().delays();
        let paths = case.paths();
        // Each speaker's own path and the path crossing to it.
        let feeds = [
            (&paths.left_to_left, &paths.right_to_left),
            (&paths.right_to_right, &paths.left_to_right),
        ];
        for (speaker, (own, crossing)) in feeds.into_iter().enumerate() {
            let drive = &actual[speaker];
            let name = format!("{}, {} speaker", case.name, CHANNELS[speaker]);
            assert!(
                drive[..alignment[speaker]].iter().all(|&s| s == 0.0),
                "{name}: the startup is silent"
            );
            let other = 1 - speaker;
            for (impulse, taps) in [
                (IMPULSE_FRAMES[speaker], own),
                (IMPULSE_FRAMES[other], crossing),
            ] {
                let start = impulse + alignment[speaker];
                for (k, &tap) in taps.iter().enumerate() {
                    assert_eq!(
                        drive[start + k],
                        IMPULSE_AMPLITUDE * tap,
                        "{name}: tap {k} of the impulse at frame {impulse}"
                    );
                }
            }
            // The tap at the target's moment lands at the impulse plus the delay.
            let target_tap = own[case.lookahead()];
            assert_eq!(
                drive[IMPULSE_FRAMES[speaker] + delays[speaker]],
                IMPULSE_AMPLITUDE * target_tap,
                "{name}"
            );
        }
    }
}

#[test]
fn an_alignment_applied_twice_or_not_at_all_is_caught() {
    for case in [&LEFT_DELAYED, &RIGHT_DELAYED] {
        let input = case.input();
        let expected = case.expected();
        let alignment = case.alignment();
        let delayed = if alignment[LEFT] > 0 { LEFT } else { RIGHT };

        for wrong in [alignment.map(|d| 2 * d), [0, 0]] {
            let actual = corrected(case.filters_aligned(wrong), &input, &[64]);
            let mismatch = first_mismatch(&actual, &expected)
                .unwrap_or_else(|| panic!("{}: alignment {wrong:?} not caught", case.name));
            assert!(
                mismatch.starts_with(CHANNELS[delayed]),
                "{}: alignment {wrong:?} caught on the delayed speaker: {mismatch}",
                case.name
            );
        }
    }
}

#[test]
fn the_alignment_sent_to_the_other_speaker_is_caught() {
    for case in [&LEFT_DELAYED, &RIGHT_DELAYED] {
        let [left, right] = case.alignment();
        let actual = corrected(case.filters_aligned([right, left]), &case.input(), &[64]);
        assert!(
            first_mismatch(&actual, &case.expected()).is_some(),
            "{}: swapped alignment not caught",
            case.name
        );
    }
}

#[test]
fn a_lookahead_counted_into_the_drive_as_a_delay_is_caught() {
    // The lookahead is the taps' own convention, not an extra delay.
    let case = &LEFT_DELAYED;
    let lookahead = case.lookahead();
    let alignment = case.alignment().map(|d| d + lookahead);
    let actual = corrected(case.filters_aligned(alignment), &case.input(), &[64]);
    assert!(first_mismatch(&actual, &case.expected()).is_some());
}
