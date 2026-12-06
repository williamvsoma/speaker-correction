//! The output check's nonfinite branch (P-22) against the Python system's:
//! `runtime/reference/output-check/nonfinite/`, written by
//! `uv run speaker-correction runtime-reference`. A stand-in residual with
//! memory turns NaN, +inf or -inf on either speaker; the sink must get the
//! uncorrected block and see the fault, both speakers' residual memory and
//! power history must go back to rest, and the blocks after must be the
//! Python corrector rerun from that reset state. Finite blocks pass the check
//! as they are. Generated samples only: no audio device, no fitted network,
//! nothing plays.

use speaker_correction_core::{
    Corrector, LinearFilters, LinearPaths, OutputFault, PowerHistory, Residual,
};

const FOLDER: &str = "../../reference/output-check/nonfinite/";
const INPUT: &[u8] = include_bytes!("../../reference/output-check/nonfinite/input.f32");
const UNCORRECTED: &[u8] = include_bytes!("../../reference/output-check/nonfinite/uncorrected.f32");
const NORMAL: &[u8] = include_bytes!("../../reference/output-check/nonfinite/normal.f32");
const EXPECTED_NAN: &[u8] =
    include_bytes!("../../reference/output-check/nonfinite/expected-nan.f32");
const EXPECTED_INF: &[u8] =
    include_bytes!("../../reference/output-check/nonfinite/expected-inf.f32");
const EXPECTED_NEG_INF: &[u8] =
    include_bytes!("../../reference/output-check/nonfinite/expected-neg-inf.f32");
const LEFT_TO_LEFT: &[u8] =
    include_bytes!("../../reference/output-check/nonfinite/left_to_left.f32");
const RIGHT_TO_RIGHT: &[u8] =
    include_bytes!("../../reference/output-check/nonfinite/right_to_right.f32");
const LEFT_TO_RIGHT: &[u8] =
    include_bytes!("../../reference/output-check/nonfinite/left_to_right.f32");
const RIGHT_TO_LEFT: &[u8] =
    include_bytes!("../../reference/output-check/nonfinite/right_to_left.f32");
const METADATA: &str = include_str!("../../reference/output-check/nonfinite/metadata.json");

/// The tolerance `metadata.json` states for corrected samples, in full scale.
const TOLERANCE: f32 = 1e-6;
const CHANNELS: [&str; 2] = ["left", "right"];
const SCENARIOS: [(&str, &[u8]); 3] = [
    ("nan", EXPECTED_NAN),
    ("inf", EXPECTED_INF),
    ("neg-inf", EXPECTED_NEG_INF),
];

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

/// The text after the first `"key": ` in `text`, up to the end of its value:
/// the line for a number or string, the closing bracket for a flat list.
fn value<'a>(text: &'a str, key: &str) -> &'a str {
    let needle = format!("\"{key}\": ");
    let start = text
        .find(&needle)
        .unwrap_or_else(|| panic!("{key} is in {FOLDER}metadata.json"))
        + needle.len();
    let rest = &text[start..];
    if rest.starts_with('[') {
        let end = rest
            .find(']')
            .unwrap_or_else(|| panic!("{key}'s list is closed"));
        return &rest[..=end];
    }
    rest.lines().next().unwrap().trim_end_matches(',')
}

fn number(key: &str) -> usize {
    value(METADATA, key).parse().unwrap()
}

fn float(key: &str) -> f64 {
    value(METADATA, key).parse().unwrap()
}

fn floats(text: &str, key: &str) -> Vec<f64> {
    value(text, key)
        .trim_matches(|c| c == '[' || c == ']')
        .split(',')
        .map(|s| s.trim().parse().unwrap())
        .collect()
}

fn pair(text: &str, key: &str) -> [usize; 2] {
    let values = floats(text, key);
    assert_eq!(values.len(), 2, "{key} is two numbers");
    [values[0], values[1]].map(|v| v as usize)
}

/// A scenario's part of metadata.json: from its name to its last fault.
fn scenario(name: &str) -> &'static str {
    let start = METADATA
        .find(&format!("\"{name}\": {{"))
        .unwrap_or_else(|| panic!("scenario {name} is in metadata.json"));
    let rest = &METADATA[start..];
    &rest[..rest.find("\n    }").unwrap()]
}

/// The scenario's fault value: NaN, +inf or -inf.
fn fault_value(name: &str) -> f64 {
    value(scenario(name), "fault_value")
        .trim_matches('"')
        .parse()
        .unwrap()
}

/// The faults the Python check found, in order.
fn expected_faults(name: &str) -> Vec<OutputFault> {
    scenario(name)
        .split("\"block\": ")
        .skip(1)
        .map(|fault| OutputFault::Nonfinite {
            block_start: value(fault, "start").parse().unwrap(),
            samples: pair(fault, "nonfinite"),
        })
        .collect()
}

/// The stand-in residual of the reference: correction c·u·p + k·m, with m a
/// leaky memory of u that turns to the fault value wherever |u| reaches the
/// trigger. A reset returns m to 0; `forgets` false keeps it (a residual
/// whose reset does not clear its memory).
#[derive(Clone)]
struct FaultStandIn {
    coefficient: f64,
    fraction: f64,
    weight: f64,
    trigger: f64,
    fault: Option<f64>,
    memory: f64,
    forgets: bool,
}

impl FaultStandIn {
    fn new(fault: Option<f64>) -> Self {
        Self {
            coefficient: float("coefficient"),
            fraction: float("memory_fraction"),
            weight: float("memory_weight"),
            trigger: float("trigger"),
            fault,
            memory: 0.0,
            forgets: true,
        }
    }
}

impl Residual for FaultStandIn {
    fn step(&mut self, scaled: f64, power: f64) -> f64 {
        self.memory = (1.0 - self.fraction) * self.memory + self.fraction * scaled;
        if let Some(fault) = self.fault
            && scaled.abs() >= self.trigger
        {
            self.memory = fault;
        }
        self.coefficient * scaled * power + self.weight * self.memory
    }

    fn reset(&mut self) {
        if self.forgets {
            self.memory = 0.0;
        }
    }
}

fn corrector(residual: FaultStandIn) -> Corrector<FaultStandIn> {
    let filters = LinearFilters::new(
        LinearPaths {
            left_to_left: samples(LEFT_TO_LEFT),
            right_to_right: samples(RIGHT_TO_RIGHT),
            left_to_right: samples(LEFT_TO_RIGHT),
            right_to_left: samples(RIGHT_TO_LEFT),
        },
        number("lookahead"),
        pair(METADATA, "alignment"),
    );
    let gains = floats(METADATA, "speaker_gains");
    Corrector::new(
        filters,
        residual,
        [gains[0], gains[1]],
        PowerHistory::new(float("sample_rate"), float("power_time_constant_s")),
    )
}

/// A fake sink: what a device would be sent, block by block, and the faults
/// it was told of, with what the corrector's residuals and power histories
/// held right after each faulted block.
#[derive(Default)]
struct Sink {
    played: [Vec<f32>; 2],
    uncorrected: [Vec<f32>; 2],
    faults: Vec<OutputFault>,
    after_fault: Vec<([f64; 2], [f64; 2])>,
}

/// The input and its tail of silence through the corrector in blocks of
/// `block` frames, switched off for the blocks `off` holds, into a sink.
fn stream(corrector: &mut Corrector<FaultStandIn>, block: usize, off: &[usize]) -> Sink {
    let tail = corrector.latency();
    let input: [Vec<f32>; 2] = deinterleave(INPUT).map(|mut channel| {
        channel.resize(channel.len() + tail, 0.0);
        channel
    });
    let frames = input[0].len();
    let mut sink = Sink::default();
    let mut out = [vec![f32::NAN; block], vec![f32::NAN; block]];
    let mut plain = [vec![f32::NAN; block], vec![f32::NAN; block]];
    for (index, start) in (0..frames).step_by(block).enumerate() {
        let end = (start + block).min(frames);
        let length = end - start;
        corrector.switch(!off.contains(&index));
        let [ol, or] = &mut out;
        let [pl, pr] = &mut plain;
        let fault = corrector.process(
            [&input[0][start..end], &input[1][start..end]],
            [&mut ol[..length], &mut or[..length]],
            [&mut pl[..length], &mut pr[..length]],
        );
        for speaker in 0..2 {
            sink.played[speaker].extend_from_slice(&out[speaker][..length]);
            sink.uncorrected[speaker].extend_from_slice(&plain[speaker][..length]);
        }
        if let Some(fault) = fault {
            sink.faults.push(fault);
            let [left, right] = corrector.residuals();
            sink.after_fault
                .push(([left.memory, right.memory], corrector.powers()));
        }
    }
    sink
}

/// The first sample of either speaker further than the tolerance from the
/// expected one, or not finite, named by its speaker and drive frame.
fn first_mismatch(actual: &[Vec<f32>; 2], expected: &[Vec<f32>; 2]) -> Option<String> {
    for (speaker, name) in CHANNELS.iter().enumerate() {
        if actual[speaker].len() != expected[speaker].len() {
            return Some(format!(
                "{name} speaker: {} frames, {} expected",
                actual[speaker].len(),
                expected[speaker].len()
            ));
        }
        for (frame, (&a, &e)) in actual[speaker].iter().zip(&expected[speaker]).enumerate() {
            if !a.is_finite() || (a - e).abs() > TOLERANCE {
                return Some(format!(
                    "{name} speaker, drive frame {frame}: Rust {a:e}, Python {e:e}"
                ));
            }
        }
    }
    None
}

fn start(fault: &OutputFault) -> usize {
    let OutputFault::Nonfinite { block_start, .. } = fault;
    *block_start
}

#[test]
fn the_reference_states_its_scenarios_and_tolerance() {
    assert_eq!(float("tolerance") as f32, TOLERANCE);
    assert!(fault_value("nan").is_nan());
    assert_eq!(fault_value("inf"), f64::INFINITY);
    assert_eq!(fault_value("neg-inf"), f64::NEG_INFINITY);
    for (name, _) in SCENARIOS {
        let faults = expected_faults(name);
        assert_eq!(faults.len(), 3, "{name}: a left, a right and a both fault");
        let speakers: Vec<[bool; 2]> = faults
            .iter()
            .map(|OutputFault::Nonfinite { samples, .. }| samples.map(|count| count > 0))
            .collect();
        assert_eq!(
            speakers,
            [[true, false], [false, true], [true, true]],
            "{name}"
        );
    }
}

#[test]
fn finite_blocks_pass_the_check_as_they_are() {
    let normal = deinterleave(NORMAL);
    let block = number("block");
    for size in [block, 1, 7, 64, 480, normal[0].len()] {
        let mut checked = corrector(FaultStandIn::new(None));
        let sink = stream(&mut checked, size, &[]);
        assert!(
            sink.faults.is_empty(),
            "blocks of {size}: {:?}",
            sink.faults
        );
        if let Some(problem) = first_mismatch(&sink.played, &normal) {
            panic!("blocks of {size}: {problem}");
        }
        assert_eq!(
            sink.uncorrected,
            deinterleave(UNCORRECTED),
            "blocks of {size}"
        );
    }
}

#[test]
fn the_check_leaves_a_finite_block_bit_for_bit() {
    // The faulting stand-in, before its first fault, gives the never-faulting
    // one's samples exactly: the check took nothing from them.
    let block = number("block");
    let mut normal = corrector(FaultStandIn::new(None));
    let normal = stream(&mut normal, block, &[]);
    for (name, _) in SCENARIOS {
        let mut checked = corrector(FaultStandIn::new(Some(fault_value(name))));
        let sink = stream(&mut checked, block, &[]);
        let first = start(&sink.faults[0]);
        for speaker in 0..2 {
            let before = &sink.played[speaker][..first];
            assert!(
                before
                    .iter()
                    .zip(&normal.played[speaker][..first])
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "{name}: {} speaker before the first fault",
                CHANNELS[speaker]
            );
        }
    }
}

#[test]
fn a_nonfinite_block_goes_out_uncorrected_and_the_sink_sees_the_fault() {
    let block = number("block");
    let uncorrected = deinterleave(UNCORRECTED);
    for (name, expected) in SCENARIOS {
        let mut checked = corrector(FaultStandIn::new(Some(fault_value(name))));
        let sink = stream(&mut checked, block, &[]);
        assert_eq!(sink.faults, expected_faults(name), "{name}");
        for fault in &sink.faults {
            let first = start(fault);
            let last = (first + block).min(uncorrected[0].len());
            for speaker in 0..2 {
                assert!(
                    sink.played[speaker][first..last]
                        .iter()
                        .zip(&uncorrected[speaker][first..last])
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "{name}: {} speaker, the block from {first} is the uncorrected one",
                    CHANNELS[speaker]
                );
            }
        }
        if let Some(problem) = first_mismatch(&sink.played, &deinterleave(expected)) {
            panic!("{name}: {problem}");
        }
    }
}

#[test]
fn a_fault_resets_both_speakers_memory_and_recent_power() {
    let block = number("block");
    for (name, _) in SCENARIOS {
        let mut checked = corrector(FaultStandIn::new(Some(fault_value(name))));
        let sink = stream(&mut checked, block, &[]);
        assert_eq!(sink.after_fault.len(), 3, "{name}");
        for (memory, powers) in &sink.after_fault {
            assert_eq!(*memory, [0.0, 0.0], "{name}: the network's memory");
            assert_eq!(*powers, [0.0, 0.0], "{name}: the power histories");
        }
        // The stream went on with no gap: the drive frame after the last
        // block is the emitted length.
        assert_eq!(checked.position(), number("emitted"));
    }
}

#[test]
fn the_blocks_after_a_reset_are_the_corrector_rerun_from_rest() {
    // The reset is what makes them match: after each fault the expected
    // output departs from the unreset normal one by more than the tolerance,
    // and the Rust output follows the expected one.
    let block = number("block");
    let normal = deinterleave(NORMAL);
    for (name, expected) in SCENARIOS {
        let expected = deinterleave(expected);
        let mut checked = corrector(FaultStandIn::new(Some(fault_value(name))));
        let sink = stream(&mut checked, block, &[]);
        for fault in &sink.faults {
            let reset = start(fault) + block;
            let next = reset..reset + block;
            let departs = (0..2).any(|s| {
                expected[s][next.clone()]
                    .iter()
                    .zip(&normal[s][next.clone()])
                    .any(|(e, n)| (e - n).abs() > 10.0 * TOLERANCE)
            });
            assert!(departs, "{name}: the block from {reset} shows the reset");
            for speaker in 0..2 {
                for frame in next.clone() {
                    let (a, e) = (sink.played[speaker][frame], expected[speaker][frame]);
                    assert!(
                        (a - e).abs() <= TOLERANCE,
                        "{name}: {} speaker, drive frame {frame}: Rust {a:e}, Python {e:e}",
                        CHANNELS[speaker]
                    );
                }
            }
        }
    }
}

#[test]
fn a_residual_that_does_not_forget_faults_every_block_after() {
    // What the reset prevents: NaN and infinity stay in a network's memory,
    // so without it every later block would fault and play uncorrected.
    let block = number("block");
    let mut stand_in = FaultStandIn::new(Some(f64::NAN));
    stand_in.forgets = false;
    let mut checked = corrector(stand_in);
    let sink = stream(&mut checked, block, &[]);
    let first = start(&sink.faults[0]);
    let emitted = number("emitted");
    let after = (first..emitted).step_by(block).count();
    assert_eq!(sink.faults.len(), after);
    assert!(first_mismatch(&sink.played, &deinterleave(EXPECTED_NAN)).is_some());
}

#[test]
fn a_fault_in_bypass_resets_before_the_correction_is_switched_back_on() {
    // Off over each faulted block: the sink gets bypass, the uncorrected block,
    // either way, the fault is still seen and reset, and on again the stream
    // is the expected one.
    let block = number("block");
    for (name, expected) in SCENARIOS {
        let faults = expected_faults(name);
        let off: Vec<usize> = faults.iter().map(|fault| start(fault) / block).collect();
        let mut checked = corrector(FaultStandIn::new(Some(fault_value(name))));
        let sink = stream(&mut checked, block, &off);
        assert_eq!(sink.faults, faults, "{name}");
        if let Some(problem) = first_mismatch(&sink.played, &deinterleave(expected)) {
            panic!("{name}: {problem}");
        }
    }
}
