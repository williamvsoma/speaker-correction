//! Bypass, the corrector switched out, as the menu-bar toggle's off state
//! (ADR 0002). Generated samples only: no audio device is opened.

use speaker_correction_core::bypass;

#[test]
fn bypass_gives_back_every_sample_unchanged() {
    let input = [0.0, 0.5, -0.25, 1.0, -1.0, f32::MIN_POSITIVE, -0.0];
    let mut output = [0.75; 7];

    bypass(&input, &mut output);

    assert_eq!(
        input.map(f32::to_bits),
        output.map(f32::to_bits),
        "bit for bit"
    );
}

#[test]
fn bypass_is_not_silence() {
    let input = [0.1; 64];
    let mut output = [0.0; 64];

    bypass(&input, &mut output);

    assert!(output.iter().all(|&sample| sample == 0.1));
}

#[test]
#[should_panic(expected = "as long as its input")]
fn bypass_refuses_an_output_of_another_length() {
    bypass(&[0.0; 4], &mut [0.0; 3]);
}
