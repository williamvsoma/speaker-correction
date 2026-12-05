//! The four linear filters with their lookahead and time alignment: the
//! delays they expose, where an impulse lands, block boundaries and refusals.
//! Generated samples only: nothing plays.

use speaker_correction_core::{LinearFilters, LinearPaths};

/// Paths with `lookahead` future taps and `lookback` past ones each: the
/// direct paths a 1 at the target's moment (tap `lookahead`), the cross paths
/// a 0.5 one sample after it.
fn paths(lookahead: usize, lookback: usize) -> LinearPaths {
    let taps = lookahead + lookback + 1;
    let at = |tap: usize, value: f32| {
        let mut path = vec![0.0; taps];
        path[tap] = value;
        path
    };
    LinearPaths {
        left_to_left: at(lookahead, 1.0),
        right_to_right: at(lookahead, -1.0),
        left_to_right: at(lookahead + 1, 0.5),
        right_to_left: at(lookahead + 1, -0.5),
    }
}

fn run(filters: &mut LinearFilters, left: &[f32], right: &[f32]) -> [Vec<f32>; 2] {
    let mut output = [vec![9.0; left.len()], vec![9.0; left.len()]];
    let [l, r] = &mut output;
    filters.process([left, right], [l, r]);
    output
}

fn click(frames: usize, at: usize) -> Vec<f32> {
    let mut signal = vec![0.0; frames];
    signal[at] = 1.0;
    signal
}

fn first_nonzero(signal: &[f32]) -> Option<usize> {
    signal.iter().position(|&s| s != 0.0)
}

#[test]
fn the_delays_are_the_lookahead_plus_each_speakers_alignment() {
    let filters = LinearFilters::new(paths(9, 31), 9, [7, 0]);

    assert_eq!(filters.lookahead(), 9);
    assert_eq!(filters.lookback(), 31);
    assert_eq!(filters.alignment(), [7, 0]);
    assert_eq!(filters.delays(), [16, 9]);
    assert_eq!(filters.latency(), 16);
}

#[test]
fn the_lookahead_and_the_lookback_vary_independently() {
    for lookback in [1, 5, 31] {
        for lookahead in [0, 3, 9] {
            let filters = LinearFilters::new(paths(lookahead, lookback), lookahead, [0, 0]);
            assert_eq!(filters.lookahead(), lookahead);
            assert_eq!(filters.lookback(), lookback);
            assert_eq!(filters.delays(), [lookahead, lookahead]);
        }
    }
}

#[test]
fn a_click_lands_on_each_speaker_at_its_delay() {
    let mut filters = LinearFilters::new(paths(4, 6), 4, [0, 3]);
    let silence = vec![0.0; 20];

    let [left, right] = run(&mut filters, &click(20, 0), &silence);

    // left_to_left's target tap at the left delay, left_to_right's one sample
    // after the right delay.
    assert_eq!(first_nonzero(&left), Some(4));
    assert_eq!(left[4], 1.0);
    assert_eq!(first_nonzero(&right), Some(4 + 3 + 1));
    assert_eq!(right[8], 0.5);
}

#[test]
fn a_right_click_lands_at_the_right_delay_and_crosses_at_the_left_one() {
    let mut filters = LinearFilters::new(paths(4, 6), 4, [5, 0]);
    let silence = vec![0.0; 20];

    let [left, right] = run(&mut filters, &silence, &click(20, 0));

    assert_eq!(first_nonzero(&right), Some(4));
    assert_eq!(right[4], -1.0);
    assert_eq!(first_nonzero(&left), Some(4 + 5 + 1));
    assert_eq!(left[10], -0.5);
}

#[test]
fn the_startup_is_silent_for_as_long_as_each_speakers_alignment() {
    let mut filters = LinearFilters::new(paths(0, 3), 0, [6, 2]);
    let loud = vec![0.5; 12];

    let [left, right] = run(&mut filters, &loud, &loud);

    assert_eq!(first_nonzero(&left), Some(6));
    assert_eq!(first_nonzero(&right), Some(2));
}

#[test]
fn the_alignment_is_applied_once() {
    // An alignment applied twice would move the click to twice its delay.
    let mut aligned = LinearFilters::new(paths(2, 2), 2, [5, 0]);
    let [left, _] = run(&mut aligned, &click(32, 0), &[0.0; 32]);

    assert_eq!(first_nonzero(&left), Some(2 + 5));
    assert_eq!(left[2 + 2 * 5], 0.0);
}

#[test]
fn the_valid_span_starts_at_each_speakers_delay() {
    let filters = LinearFilters::new(paths(9, 19), 9, [0, 5]);

    assert_eq!(filters.valid_span(100), [9..100, 14..100]);
    assert_eq!(filters.valid_span(10), [9..10, 10..10]);
}

#[test]
fn blocks_do_not_matter() {
    let frames = 50;
    let left: Vec<f32> = (0..frames)
        .map(|n| ((n * 7) % 11) as f32 / 11.0 - 0.5)
        .collect();
    let right: Vec<f32> = (0..frames)
        .map(|n| ((n * 5) % 13) as f32 / 13.0 - 0.5)
        .collect();
    let whole = run(
        &mut LinearFilters::new(paths(3, 4), 3, [2, 0]),
        &left,
        &right,
    );

    let mut filters = LinearFilters::new(paths(3, 4), 3, [2, 0]);
    let mut pieces = [Vec::new(), Vec::new()];
    for (start, end) in [(0, 1), (1, 2), (2, 9), (9, 30), (30, 50)] {
        let [l, r] = run(&mut filters, &left[start..end], &right[start..end]);
        pieces[0].extend(l);
        pieces[1].extend(r);
    }

    assert_eq!(pieces, whole);
}

#[test]
#[should_panic(expected = "lookahead")]
fn a_lookahead_beyond_the_longest_path_is_refused() {
    let _ = LinearFilters::new(paths(2, 2), 5, [0, 0]);
}

#[test]
#[should_panic(expected = "one length")]
fn mismatched_lengths_are_refused() {
    let mut filters = LinearFilters::new(paths(1, 1), 1, [1, 0]);
    let mut output = [vec![0.0; 3], vec![0.0; 2]];
    let [l, r] = &mut output;
    filters.process([&[0.0; 3], &[0.0; 3]], [l, r]);
}

#[test]
fn the_position_counts_the_frames_processed_and_a_reset_brings_back_the_startup() {
    let mut filters = LinearFilters::new(paths(2, 3), 2, [3, 0]);
    assert_eq!(filters.position(), 0);
    let _ = run(&mut filters, &click(5, 0), &click(5, 4));
    let _ = run(&mut filters, &[], &[]);
    let _ = run(&mut filters, &click(2, 1), &click(2, 0));
    assert_eq!(filters.position(), 7);

    filters.reset();

    assert_eq!(filters.position(), 0);
    let [left, right] = run(&mut filters, &[0.0; 8], &[0.0; 8]);
    assert_eq!(left, [0.0; 8], "nothing held from before the reset");
    assert_eq!(right, [0.0; 8]);
    let [left, _] = run(&mut filters, &click(8, 0), &[0.0; 8]);
    assert_eq!(first_nonzero(&left), Some(8 + 3 + 2 - 8));
}
