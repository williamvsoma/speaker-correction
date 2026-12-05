//! One FIR filter path on its own: what a click, a block boundary and a bad
//! filter do. Generated samples only: nothing plays.

use speaker_correction_core::Fir;

#[test]
fn a_click_gives_back_the_taps_then_silence() {
    let mut fir = Fir::new(vec![0.25, -0.5, 0.125]);
    let mut output = [1.0; 5];

    fir.process(&[1.0, 0.0, 0.0, 0.0, 0.0], &mut output);

    assert_eq!(output, [0.25, -0.5, 0.125, 0.0, 0.0]);
    assert_eq!(fir.taps(), [0.25, -0.5, 0.125]);
}

#[test]
fn the_history_carries_across_blocks() {
    let input = [0.5, -0.25, 0.75, 0.125, -1.0, 0.0, 0.5];
    let taps = vec![1.0, 0.5, -0.25, 0.125];
    let mut whole = [0.0; 7];
    Fir::new(taps.clone()).process(&input, &mut whole);

    let mut fir = Fir::new(taps);
    let mut blocks = [0.0; 7];
    for (from, to) in [(0, 1), (1, 1), (1, 4), (4, 7)] {
        fir.process(&input[from..to], &mut blocks[from..to]);
    }

    assert_eq!(whole, blocks);
    assert_eq!(whole[3], 0.125 + 0.5 * 0.75 - 0.25 * -0.25 + 0.125 * 0.5);
}

#[test]
#[should_panic(expected = "at least one tap")]
fn a_filter_needs_a_tap() {
    let _ = Fir::new(vec![]);
}

#[test]
#[should_panic(expected = "finite")]
fn a_filter_refuses_a_nan_tap() {
    let _ = Fir::new(vec![1.0, f32::NAN]);
}

#[test]
#[should_panic(expected = "as long as its input")]
fn a_filter_refuses_an_output_of_another_length() {
    Fir::new(vec![1.0]).process(&[0.0; 4], &mut [0.0; 3]);
}

#[test]
fn a_reset_filter_forgets_its_history_and_starts_again_from_rest() {
    let input = [0.5, -0.25, 0.75, 0.125, -1.0];
    let taps = vec![1.0, 0.5, -0.25, 0.125];
    let mut fresh = [0.0; 5];
    Fir::new(taps.clone()).process(&input, &mut fresh);

    let mut fir = Fir::new(taps);
    let mut first = [0.0; 3];
    fir.process(&[1.0, -1.0, 0.5], &mut first);
    fir.reset();
    let mut again = [0.0; 5];
    fir.process(&input, &mut again);

    assert_eq!(again, fresh);
}
