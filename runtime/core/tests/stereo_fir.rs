//! The stereo FIR on its own: which input reaches which output, across block
//! boundaries, and what it refuses. Generated samples only: nothing plays.

use speaker_correction_core::{Fir, LinearPaths, StereoFir};

/// A stereo FIR with these direct paths and silent cross paths.
fn direct(left_to_left: Vec<f32>, right_to_right: Vec<f32>) -> StereoFir {
    StereoFir::new(LinearPaths {
        left_to_left,
        right_to_right,
        left_to_right: vec![0.0],
        right_to_left: vec![0.0],
    })
}

#[test]
fn each_input_reaches_its_own_speaker_through_its_own_path() {
    let mut fir = direct(vec![0.5, 0.25], vec![-0.75, 0.125, 1.0]);
    let (mut left, mut right) = ([f32::NAN; 4], [f32::NAN; 4]);

    fir.process(
        [&[1.0, 0.0, 0.0, 0.0], &[0.0, 2.0, 0.0, 0.0]],
        [&mut left, &mut right],
    );

    assert_eq!(left, [0.5, 0.25, 0.0, 0.0]);
    assert_eq!(right, [0.0, -1.5, 0.25, 2.0]);
    assert_eq!(fir.left_to_left().taps(), [0.5, 0.25]);
    assert_eq!(fir.right_to_right().taps(), [-0.75, 0.125, 1.0]);
}

#[test]
fn right_only_input_leaves_the_left_output_silent() {
    let mut fir = direct(vec![1.0, -0.5], vec![0.25, 0.5]);
    let (mut left, mut right) = ([f32::NAN; 3], [f32::NAN; 3]);

    fir.process([&[0.0; 3], &[0.5, -1.0, 0.25]], [&mut left, &mut right]);

    assert_eq!(left, [0.0; 3]);
    assert_eq!(right, [0.125, 0.0, -0.4375]);
}

#[test]
fn each_path_matches_its_own_fir_however_the_blocks_are_cut() {
    let left_in = [0.5, -0.25, 0.75, 0.125, -1.0, 0.0, 0.5];
    let right_in = [-0.5, 0.375, 0.0, 0.25, 0.5, -0.125, 1.0];
    let (left_taps, right_taps) = (vec![1.0, 0.5, -0.25], vec![0.125, -1.0, 0.5, 0.25]);
    let mut alone = ([0.0; 7], [0.0; 7]);
    Fir::new(left_taps.clone()).process(&left_in, &mut alone.0);
    Fir::new(right_taps.clone()).process(&right_in, &mut alone.1);

    let mut fir = direct(left_taps, right_taps);
    let (mut left, mut right) = ([0.0; 7], [0.0; 7]);
    for (from, to) in [(0, 1), (1, 1), (1, 4), (4, 7)] {
        fir.process(
            [&left_in[from..to], &right_in[from..to]],
            [&mut left[from..to], &mut right[from..to]],
        );
    }

    assert_eq!((left, right), alone);
}

#[test]
#[should_panic(expected = "one length")]
fn the_stereo_fir_refuses_channels_of_different_lengths() {
    direct(vec![1.0], vec![1.0]).process([&[0.0; 4], &[0.0; 3]], [&mut [0.0; 4], &mut [0.0; 4]]);
}

#[test]
#[should_panic(expected = "one length")]
fn the_stereo_fir_refuses_an_output_of_another_length() {
    direct(vec![1.0], vec![1.0]).process([&[0.0; 4], &[0.0; 4]], [&mut [0.0; 4], &mut [0.0; 3]]);
}

#[test]
#[should_panic(expected = "finite")]
fn the_stereo_fir_refuses_a_nan_right_to_right_tap() {
    let _ = direct(vec![1.0], vec![f32::NAN]);
}

#[test]
fn a_reset_stereo_fir_starts_both_paths_again_from_rest() {
    let left_in = [0.5, -0.25, 0.75, 0.125];
    let right_in = [-0.5, 0.375, 0.0, 0.25];
    let (left_taps, right_taps) = (vec![1.0, 0.5, -0.25], vec![0.125, -1.0, 0.5, 0.25]);
    let mut fresh = ([0.0; 4], [0.0; 4]);
    direct(left_taps.clone(), right_taps.clone())
        .process([&left_in, &right_in], [&mut fresh.0, &mut fresh.1]);

    let mut fir = direct(left_taps, right_taps);
    let mut scratch = ([0.0; 2], [0.0; 2]);
    fir.process(
        [&[1.0, 1.0], &[-1.0, 1.0]],
        [&mut scratch.0, &mut scratch.1],
    );
    fir.reset();
    let mut again = ([0.0; 4], [0.0; 4]);
    fir.process([&left_in, &right_in], [&mut again.0, &mut again.1]);

    assert_eq!(again, fresh);
}
