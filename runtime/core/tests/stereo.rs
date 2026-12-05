//! The four linear filters as one stereo FIR: which input reaches which
//! speaker, block boundaries and refusals. Generated samples only: nothing
//! plays.

use speaker_correction_core::{LinearPaths, StereoFir};

fn paths() -> LinearPaths {
    LinearPaths {
        left_to_left: vec![1.0, 0.5],
        right_to_right: vec![0.25],
        left_to_right: vec![0.0, -0.75, 0.125],
        right_to_left: vec![0.0, 0.0, 0.0, 2.0],
    }
}

fn run(fir: &mut StereoFir, left: &[f32], right: &[f32]) -> [Vec<f32>; 2] {
    let mut output = [vec![9.0; left.len()], vec![9.0; left.len()]];
    let [l, r] = &mut output;
    fir.process([left, right], [l, r]);
    output
}

#[test]
fn a_left_click_reaches_the_left_through_left_to_left_and_the_right_through_left_to_right() {
    let output = run(
        &mut StereoFir::new(paths()),
        &[1.0, 0.0, 0.0, 0.0, 0.0],
        &[0.0; 5],
    );

    assert_eq!(output[0], [1.0, 0.5, 0.0, 0.0, 0.0]);
    assert_eq!(output[1], [0.0, -0.75, 0.125, 0.0, 0.0]);
}

#[test]
fn a_right_click_reaches_the_right_through_right_to_right_and_the_left_through_right_to_left() {
    let output = run(
        &mut StereoFir::new(paths()),
        &[0.0; 5],
        &[1.0, 0.0, 0.0, 0.0, 0.0],
    );

    assert_eq!(output[0], [0.0, 0.0, 0.0, 2.0, 0.0]);
    assert_eq!(output[1], [0.25, 0.0, 0.0, 0.0, 0.0]);
}

#[test]
fn the_paths_meeting_at_a_speaker_add() {
    let output = run(
        &mut StereoFir::new(paths()),
        &[0.5, 0.0, 0.0, 0.0],
        &[0.5, 0.0, 0.0, 0.0],
    );

    assert_eq!(output[0], [0.5, 0.25, 0.0, 1.0]);
    assert_eq!(output[1], [0.125, -0.375, 0.0625, 0.0]);
}

#[test]
fn the_history_carries_across_blocks() {
    let left = [0.5, -0.25, 0.75, 0.125, -1.0, 0.0, 0.5];
    let right = [0.0, 0.25, -0.5, 1.0, 0.125, -0.75, 0.0];
    let whole = run(&mut StereoFir::new(paths()), &left, &right);

    let mut fir = StereoFir::new(paths());
    let mut blocks = [vec![0.0; 7], vec![0.0; 7]];
    for (from, to) in [(0, 1), (1, 1), (1, 4), (4, 7)] {
        let [l, r] = &mut blocks;
        fir.process(
            [&left[from..to], &right[from..to]],
            [&mut l[from..to], &mut r[from..to]],
        );
    }

    assert_eq!(whole, blocks);
}

#[test]
#[should_panic(expected = "one length")]
fn a_stereo_fir_refuses_inputs_of_two_lengths() {
    let mut fir = StereoFir::new(paths());
    fir.process([&[0.0; 4], &[0.0; 3]], [&mut [0.0; 4], &mut [0.0; 4]]);
}

#[test]
#[should_panic(expected = "one length")]
fn a_stereo_fir_refuses_an_output_of_another_length() {
    let mut fir = StereoFir::new(paths());
    fir.process([&[0.0; 4], &[0.0; 4]], [&mut [0.0; 4], &mut [0.0; 5]]);
}

#[test]
#[should_panic(expected = "at least one tap")]
fn every_path_needs_a_tap() {
    let _ = StereoFir::new(LinearPaths {
        left_to_right: vec![],
        ..paths()
    });
}
