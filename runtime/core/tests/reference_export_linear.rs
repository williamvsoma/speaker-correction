//! The Rust corrector loading a real Python runtime export, version 1, the
//! linear form (runtime/export-format.md, ADR 0002), against the Python
//! system's output: `runtime/reference/export-linear/`, written by
//! `uv run speaker-correction runtime-reference`. `export/` is the generated
//! Stage 1 fit as `export_linear` writes it; the loader reads it as the
//! runtime would, and the filters it builds must give every emitted sample of
//! `expected.f32`, however the stream is cut into blocks. Each check of the
//! format is shown to refuse a broken export before any filter is built.
//! Generated samples only: nothing plays.

use std::collections::BTreeMap;
use std::path::PathBuf;

use speaker_correction_core::{
    ExportRefused, FORMAT_VERSION, LinearExport, LinearFilters, MANIFEST, PATHS, Refusal,
    sha256_hex,
};

const INPUT: &[u8] = include_bytes!("../../reference/export-linear/input.f32");
const EXPECTED: &[u8] = include_bytes!("../../reference/export-linear/expected.f32");
const METADATA: &str = include_str!("../../reference/export-linear/metadata.json");

/// The tolerance `metadata.json` states, in full scale.
const TOLERANCE: f32 = 1e-6;
const CHANNELS: [&str; 2] = ["left", "right"];
/// The rate the export was fitted at, and the runtime here runs at.
const RATE: u32 = 48_000;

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

/// The text after the first `"key": ` in metadata.json, up to the end of its
/// value: the line for a number or a string, the closing bracket for a list.
fn metadata(key: &str) -> &'static str {
    let needle = format!("\"{key}\": ");
    let start = METADATA
        .find(&needle)
        .unwrap_or_else(|| panic!("{key} is in metadata.json"))
        + needle.len();
    let rest = &METADATA[start..];
    if rest.starts_with('[') {
        let end = rest.find(']').unwrap();
        return &rest[..=end];
    }
    rest.lines().next().unwrap().trim_end_matches(',')
}

fn number(key: &str) -> usize {
    metadata(key).parse().unwrap()
}

fn pair(key: &str) -> [usize; 2] {
    let values: Vec<usize> = metadata(key)
        .trim_matches(|c: char| c == '[' || c == ']' || c.is_whitespace())
        .split(',')
        .map(|s| s.trim().parse().unwrap())
        .collect();
    values.try_into().unwrap()
}

/// The export's files as read from `export/`, by name, so a test can break
/// one in memory and give the loader the rest unchanged.
#[derive(Clone)]
struct Files(BTreeMap<String, Vec<u8>>);

impl Files {
    fn committed() -> Self {
        let folder =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../reference/export-linear/export");
        let mut files = BTreeMap::new();
        for name in [MANIFEST.to_string()]
            .into_iter()
            .chain(PATHS.map(|p| format!("{p}.f64")))
        {
            let bytes = std::fs::read(folder.join(&name))
                .unwrap_or_else(|e| panic!("{name} is in the export: {e}"));
            files.insert(name, bytes);
        }
        Self(files)
    }

    fn manifest(&self) -> String {
        String::from_utf8(self.0[MANIFEST].clone()).unwrap()
    }

    fn set_manifest(&mut self, text: &str) {
        self.0
            .insert(MANIFEST.to_string(), text.as_bytes().to_vec());
    }

    /// The manifest with `from` replaced by `to`, once; `from` must be there.
    fn edit(mut self, from: &str, to: &str) -> Self {
        let text = self.manifest();
        assert!(text.contains(from), "the manifest holds {from}");
        self.set_manifest(&text.replacen(from, to, 1));
        self
    }

    /// The path's taps replaced by `bytes`, with the manifest's SHA-256 of the
    /// file made to agree, so only what is checked after the checksum fails.
    fn with_taps(mut self, path: &str, bytes: Vec<u8>) -> Self {
        let file = format!("{path}.f64");
        let old = sha256_hex(&self.0[&file]);
        let new = sha256_hex(&bytes);
        self.0.insert(file, bytes);
        self.edit(&old, &new)
    }

    fn taps(&self, path: &str) -> Vec<f64> {
        let (whole, rest) = self.0[&format!("{path}.f64")].as_chunks::<8>();
        assert!(rest.is_empty());
        whole.iter().copied().map(f64::from_le_bytes).collect()
    }

    fn without(mut self, name: &str) -> Self {
        self.0.remove(name);
        self
    }

    fn read_at(&self, rate: u32) -> Result<LinearExport, ExportRefused> {
        LinearExport::read(rate, |name| self.0.get(name).cloned())
    }

    fn read(&self) -> Result<LinearExport, ExportRefused> {
        self.read_at(RATE)
    }
}

fn export() -> LinearExport {
    Files::committed()
        .read()
        .unwrap_or_else(|refused| panic!("the committed export loads: {refused}"))
}

fn taps_as_bytes(taps: &[f64]) -> Vec<u8> {
    taps.iter().flat_map(|t| t.to_le_bytes()).collect()
}

/// The input and `tail` frames of silence through the filters, in blocks
/// whose sizes `sizes` gives in turn, from rest; the emitted drives.
fn stream(filters: &mut LinearFilters, sizes: &mut impl Iterator<Item = usize>) -> [Vec<f32>; 2] {
    let tail = filters.latency();
    let padded: [Vec<f32>; 2] = deinterleave(INPUT).map(|mut channel| {
        channel.resize(channel.len() + tail, 0.0);
        channel
    });
    let frames = padded[0].len();
    let mut drives = [vec![f32::NAN; frames], vec![f32::NAN; frames]];
    let mut start = 0;
    while start < frames {
        let end = (start + sizes.next().unwrap()).min(frames);
        assert_eq!(filters.position(), start, "blocks follow each other");
        let [left, right] = &mut drives;
        filters.process(
            [&padded[0][start..end], &padded[1][start..end]],
            [&mut left[start..end], &mut right[start..end]],
        );
        start = end;
    }
    drives
}

/// The first sample of either speaker further than the tolerance from the
/// expected one, named by its speaker and drive frame.
fn first_mismatch(actual: &[Vec<f32>; 2], expected: &[Vec<f32>; 2]) -> Option<String> {
    for (speaker, name) in CHANNELS.iter().enumerate() {
        assert_eq!(actual[speaker].len(), expected[speaker].len());
        for (frame, (&a, &e)) in actual[speaker].iter().zip(&expected[speaker]).enumerate() {
            let difference = (a - e).abs();
            if difference > TOLERANCE || difference.is_nan() {
                return Some(format!(
                    "{name} speaker, drive frame {frame}: Rust {a:e}, Python {e:e}, \
                     difference {difference:e} over the tolerance {TOLERANCE:e}"
                ));
            }
        }
    }
    None
}

#[test]
fn the_reference_files_are_what_the_metadata_says() {
    assert_eq!(metadata("sample_format"), "\"float32 little-endian\"");
    assert_eq!(metadata("tolerance").parse::<f32>().unwrap(), TOLERANCE);
    assert_eq!(number("sample_rate"), RATE as usize);
    let frames = number("frames");
    let [left, right] = deinterleave(INPUT);
    assert_eq!((left.len(), right.len()), (frames, frames));
    let [left, right] = deinterleave(EXPECTED);
    assert_eq!(
        (left.len(), right.len()),
        (number("emitted"), number("emitted"))
    );
    assert_eq!(number("emitted"), frames + number("tail"));
    assert!(
        metadata("float32_taps_difference").parse::<f32>().unwrap() < TOLERANCE,
        "rounding the taps to float32 stays within the tolerance"
    );
}

#[test]
fn the_loaded_timing_and_identity_agree_with_the_export() {
    let export = export();
    let files = Files::committed();
    let manifest = files.manifest();

    assert_eq!(export.sample_rate(), RATE);
    assert_eq!(FORMAT_VERSION, 1);
    let id = metadata("configuration_id").trim_matches('"');
    assert!(id.starts_with("sha256:"));
    assert_eq!(export.configuration_id(), id);
    assert!(manifest.contains(&format!("\"configuration_id\": \"{id}\"")));
    for (path, name) in export.paths().iter().zip(PATHS) {
        assert_eq!(path.name(), name);
        assert_eq!(path.sha256(), sha256_hex(&files.0[&format!("{name}.f64")]));
        assert!(manifest.contains(&format!("\"sha256\": \"{}\"", path.sha256())));
        let exported = files.taps(name);
        assert_eq!(path.taps().len(), exported.len());
        assert_eq!(path.taps().len(), number("left_to_left"));
        for (&single, &double) in path.taps().iter().zip(&exported) {
            assert_eq!(single, double as f32, "each tap rounded once");
        }
    }

    assert_eq!(export.lookahead(), number("lookahead"));
    assert_eq!(export.lookback(), number("lookback"));
    assert_eq!(export.alignment(), pair("alignment"));
    assert_eq!(export.delays(), pair("delays"));
    assert_eq!(export.latency(), number("latency"));
    assert_eq!(
        export.latency(),
        267,
        "5 ms of lookahead and 27 samples of alignment"
    );

    let filters = export.filters();
    assert_eq!(filters.lookahead(), export.lookahead());
    assert_eq!(filters.lookback(), export.lookback());
    assert_eq!(filters.alignment(), export.alignment());
    assert_eq!(filters.delays(), export.delays());
    assert_eq!(filters.latency(), export.latency());
    assert_eq!(filters.position(), 0, "at rest");
}

#[test]
fn every_sample_matches_python_in_blocks() {
    let export = export();
    let expected = deinterleave(EXPECTED);
    for size in [64, 192, 480, 1, usize::MAX] {
        let actual = stream(&mut export.filters(), &mut std::iter::repeat(size));
        if let Some(mismatch) = first_mismatch(&actual, &expected) {
            panic!("in blocks of {size}: {mismatch}");
        }
    }
    let partition = [1, 64, 333, 7, 480, 2, 128, 5];
    let actual = stream(
        &mut export.filters(),
        &mut partition.iter().copied().cycle(),
    );
    if let Some(mismatch) = first_mismatch(&actual, &expected) {
        panic!("in a changing partition: {mismatch}");
    }
}

#[test]
fn the_startup_is_silent_and_the_drives_carry_signal() {
    let actual = stream(&mut export().filters(), &mut std::iter::repeat(64));
    for (speaker, &alignment) in export().alignment().iter().enumerate() {
        assert!(actual[speaker][..alignment].iter().all(|&s| s == 0.0));
        let peak = actual[speaker].iter().fold(0.0f32, |p, s| p.max(s.abs()));
        assert!(peak > 0.05, "{} speaker peaks at {peak}", CHANNELS[speaker]);
    }
}

#[test]
fn a_reset_gives_the_same_samples_again() {
    let mut filters = export().filters();
    let first = stream(&mut filters, &mut std::iter::repeat(64));
    filters.reset();
    let again = stream(&mut filters, &mut std::iter::repeat(480));
    assert_eq!(first, again);
}

fn assert_refused(files: &Files, refusal: Refusal, what: &str) {
    match files.read() {
        Ok(_) => panic!("{what}: loaded, should be refused for {refusal:?}"),
        Err(refused) => assert_eq!(refused.refusal(), refusal, "{what}: {refused}"),
    }
}

#[test]
fn unsupported_format_versions_are_refused() {
    for (version, what) in [
        ("2", "version 2"),
        ("0", "version 0"),
        ("\"1\"", "a version as text"),
        ("1.0", "a version as a float"),
        ("null", "no version"),
    ] {
        let files = Files::committed().edit("\"version\": 1,", &format!("\"version\": {version},"));
        assert_refused(&files, Refusal::Version, what);
    }
}

#[test]
fn what_is_not_this_format_is_refused() {
    let committed = Files::committed();
    for (files, what) in [
        (committed.clone().without(MANIFEST), "no export.json"),
        (
            committed
                .clone()
                .edit("\"format\": \"speaker", "\"format\": \"other"),
            "another format",
        ),
        (
            committed.clone().edit("\"float64\"", "\"float32\""),
            "float32 coefficients",
        ),
        (
            committed
                .clone()
                .edit("\"little-endian\"", "\"big-endian\""),
            "big-endian coefficients",
        ),
        (
            committed
                .clone()
                .edit("\"left\",\n    \"right\"", "\"right\",\n    \"left\""),
            "channels swapped",
        ),
        (
            committed
                .clone()
                .edit("\"kind\": \"linear\"", "\"kind\": \"stereo\""),
            "an unknown kind",
        ),
        (
            committed
                .clone()
                .edit("\"residual\": null", "\"residual\": []"),
            "a residual that is not an object",
        ),
        (
            committed
                .clone()
                .edit("\"residual\": null\n}", "\"residual\": null,\n}"),
            "malformed JSON",
        ),
    ] {
        assert_refused(&files, Refusal::Format, what);
    }
    let mut not_text = committed;
    not_text.0.insert(MANIFEST.to_string(), vec![0xff, 0xfe]);
    assert_refused(&not_text, Refusal::Format, "export.json not UTF-8");
}

#[test]
fn incompatible_rates_are_refused() {
    let committed = Files::committed();
    for rate in [44_100, 96_000, 47_999] {
        let refused = committed.read_at(rate).unwrap_err();
        assert_eq!(refused.refusal(), Refusal::SampleRate, "{rate} Hz");
        assert!(refused.problem().contains("48000 Hz"), "{refused}");
    }
    for (rate, what) in [
        ("0", "no rate"),
        ("48000.0", "a rate as a float"),
        ("-48000", "a negative rate"),
        ("\"48000\"", "a rate as text"),
    ] {
        let files = committed.clone().edit(
            "\"sample_rate\": 48000,",
            &format!("\"sample_rate\": {rate},"),
        );
        assert_refused(&files, Refusal::SampleRate, what);
    }
}

#[test]
fn an_export_naming_a_residual_is_refused() {
    let files = Files::committed()
        .edit("\"kind\": \"linear\"", "\"kind\": \"corrector\"")
        .edit(
            "\"residual\": null",
            "\"residual\": {\"kind\": \"polynomial\"}",
        );
    assert_refused(&files, Refusal::Residual, "a corrector");
    let refused = files.read().unwrap_err();
    assert!(refused.problem().contains("polynomial"), "{refused}");
    let files = Files::committed().edit("\"residual\": null", "\"residual\": {\"kind\": \"tcn\"}");
    assert_refused(&files, Refusal::Format, "a linear export naming a residual");
}

#[test]
fn a_configuration_not_matching_its_identity_is_refused() {
    let committed = Files::committed();
    assert_refused(
        &committed.clone().edit("\"seed\": 0", "\"seed\": 1"),
        Refusal::Configuration,
        "a configuration changed",
    );
    assert_refused(
        &committed.clone().edit(
            "\"configuration_id\": \"sha256:8",
            "\"configuration_id\": \"sha256:9",
        ),
        Refusal::Configuration,
        "an identity changed",
    );
    assert_refused(
        &committed.edit("\"input_seed\": 2,", "\"input_seed\": 2.0,"),
        Refusal::Configuration,
        "a whole number written as a float",
    );
}

/// The committed manifest with its configuration and identity replaced.
fn with_configuration(configuration: &str, id: &str) -> Files {
    let committed = Files::committed();
    let text = committed.manifest();
    let start = text.find("  \"configuration\": ").unwrap();
    let end = text.find("  \"residual\": ").unwrap();
    let mut files = committed;
    files.set_manifest(&format!(
        "{}  \"configuration\": {configuration},\n  \"configuration_id\": \"{id}\",\n{}",
        &text[..start],
        &text[end..]
    ));
    files
}

#[test]
fn the_identity_is_pythons_for_any_configuration() {
    // Each identity is Python's runtime_export.configuration_id of the
    // configuration json.loads reads from the text.
    for (configuration, id) in [
        (
            "{}",
            "sha256:44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a",
        ),
        (
            r#"{"z":{"y":[true,false,null]},"a":"café 🎵 \"q\" \\ \n\t\u0001\u007f","m":[0.1,1e-7,3.14159,6.02e23,-2.5e-300,100.0,1.5e300]}"#,
            "sha256:212de41497ee64bb6f77cd933fe1cb74a82566fb409cc5b98801612368572217",
        ),
        (
            r#"{"a":1,"a":2,"B":0}"#,
            "sha256:abc8b9d02feff37b5f7033ae0e678a7bc332309be35021f8f330cf14469d1c0d",
        ),
        (
            r#"{"b": 1, "a": [1.0, 2.5, -0.0, 1e-05, 0.0001, 1e16, 1e15, 123456789012345678901234567890, -0, 5e-324, 1.7976931348623157e308, 0.30000000000000004]}"#,
            "sha256:33b834010c039ac753cb12f65e3ba054703a47f8d275f6af23455617939b40fc",
        ),
        (
            "{\"caf\u{e9}\": \"\u{1f3b5}\"}",
            "sha256:db4da3eb5f90803ce08090decd9b8d5ca21f55136c6cd97f8fd038c4b63037d1",
        ),
    ] {
        let export = with_configuration(configuration, id)
            .read()
            .unwrap_or_else(|refused| panic!("{configuration}: {refused}"));
        assert_eq!(export.configuration_id(), id);
    }
    for configuration in [r#"{"a": 1e400}"#, r#"{"a": NaN}"#, "[1]"] {
        assert_refused(
            &with_configuration(configuration, "sha256:0"),
            if configuration == "[1]" {
                Refusal::Configuration
            } else {
                Refusal::Format
            },
            configuration,
        );
    }
}

#[test]
fn missing_or_malformed_paths_are_refused() {
    let committed = Files::committed();
    let lr = committed.taps("left_to_right");
    for (files, what) in [
        (
            committed.clone().without("right_to_left.f64"),
            "a tap file missing",
        ),
        (
            committed
                .clone()
                .edit("\"name\": \"left_to_right\"", "\"name\": \"right_to_left\""),
            "a path named twice",
        ),
        (
            committed.clone().edit(
                "\"file\": \"left_to_right.f64\"",
                "\"file\": \"../left_to_right.f64\"",
            ),
            "a file outside the export",
        ),
        (
            committed.clone().edit(
                "\"input\": \"left\",\n      \"speaker\": \"right\"",
                "\"input\": \"right\",\n      \"speaker\": \"right\"",
            ),
            "a path from the wrong input",
        ),
        (
            committed.clone().edit("\"taps\": 481", "\"taps\": 480"),
            "a wrong tap count",
        ),
        (
            committed.clone().edit("\"taps\": 481", "\"taps\": 481.0"),
            "a tap count as a float",
        ),
        (
            committed.clone().edit("\"sha256\": \"6", "\"sha256\": \"7"),
            "a wrong checksum",
        ),
        (
            committed
                .clone()
                .edit("\"paths\": [", "\"paths\": \"four\",\n  \"listed\": ["),
            "paths not a list",
        ),
        (
            committed
                .clone()
                .with_taps("left_to_right", taps_as_bytes(&lr[..480])),
            "a file shorter than its taps",
        ),
        (
            committed.clone().with_taps("left_to_right", {
                let mut b = taps_as_bytes(&lr);
                b.push(0);
                b
            }),
            "a file with a stray byte",
        ),
    ] {
        assert_refused(&files, Refusal::Path, what);
    }

    // Tap bytes changed without the checksum.
    let mut changed = committed.clone();
    changed.0.get_mut("left_to_right.f64").unwrap()[100] ^= 1;
    assert_refused(&changed, Refusal::Path, "a changed tap file");

    // Paths in another order.
    let text = committed.manifest();
    let entry = |name: &str| {
        let start = text
            .find(&format!("    {{\n      \"name\": \"{name}\""))
            .unwrap();
        let end = start + text[start..].find("    }").unwrap() + 5;
        text[start..end].to_string()
    };
    let swapped = text
        .replacen(&entry("left_to_right"), "@@", 1)
        .replacen(&entry("right_to_left"), &entry("left_to_right"), 1)
        .replacen("@@", &entry("right_to_left"), 1);
    let mut reordered = committed;
    reordered.set_manifest(&swapped);
    assert_refused(&reordered, Refusal::Path, "two paths swapped");
}

#[test]
fn the_loader_asks_only_for_the_files_the_format_names() {
    let committed = Files::committed().edit(
        "\"file\": \"left_to_right.f64\"",
        "\"file\": \"../secret.f64\"",
    );
    let mut asked = Vec::new();
    let refused = LinearExport::read(RATE, |name| {
        asked.push(name.to_string());
        committed.0.get(name).cloned()
    })
    .unwrap_err();
    assert_eq!(refused.refusal(), Refusal::Path);
    assert_eq!(asked, [MANIFEST, "left_to_left.f64", "right_to_right.f64"]);
}

#[test]
fn nonfinite_coefficients_are_refused() {
    let committed = Files::committed();
    for (value, what) in [
        (f64::NAN, "NaN"),
        (f64::INFINITY, "infinity"),
        (f64::NEG_INFINITY, "minus infinity"),
        (1e300, "a tap finite as float64 but not as float32"),
    ] {
        let mut taps = committed.taps("right_to_left");
        taps[123] = value;
        let files = committed
            .clone()
            .with_taps("right_to_left", taps_as_bytes(&taps));
        assert_refused(&files, Refusal::Coefficients, what);
        let refused = files.read().unwrap_err();
        assert!(
            refused.problem().contains("right_to_left tap 123"),
            "{refused}"
        );
    }
}

#[test]
fn invalid_timing_is_refused() {
    let committed = Files::committed();
    for (from, to, what) in [
        (
            "\"lookahead\": 240,",
            "\"lookahead\": 481,",
            "a lookahead past the taps",
        ),
        (
            "\"lookahead\": 240,",
            "\"lookahead\": 1000,",
            "a lookahead far past the taps",
        ),
        (
            "\"lookahead\": 240,",
            "\"lookahead\": -1,",
            "a negative lookahead",
        ),
        (
            "\"lookahead\": 240,",
            "\"lookahead\": 240.5,",
            "a fractional lookahead",
        ),
        (
            "\"lookahead\": 240,",
            "\"lookahead\": null,",
            "no lookahead",
        ),
        (
            "\"lookback\": 240,",
            "\"lookback\": 239,",
            "a lookback not the taps'",
        ),
        (
            "\"lookback\": 240,",
            "\"lookback\": \"240\",",
            "a lookback as text",
        ),
        ("\"right\": 27", "\"right\": -27", "a negative alignment"),
        (
            "\"right\": 27",
            "\"right\": 241",
            "an alignment past the lookahead",
        ),
        (
            "\"left\": 0",
            "\"left\": 241",
            "a left alignment past the lookahead",
        ),
        (
            "\"right\": 27",
            "\"right\": 1000000000000000",
            "an alignment far past the lookahead",
        ),
        (
            "\"right\": 27",
            "\"right\": 18446744073709551615",
            "an alignment at the largest whole number",
        ),
        (
            "\"right\": 27",
            "\"centre\": 27",
            "an alignment without the right",
        ),
        (
            "\"right\": 27",
            "\"right\": 27,\n      \"centre\": 0",
            "a third alignment",
        ),
        (
            "\"right\": 27",
            "\"right\": 2.7e1",
            "an alignment as a float",
        ),
        (
            "\"timing\": {",
            "\"timing\": [1],\n  \"timed\": {",
            "timing not an object",
        ),
    ] {
        assert_refused(&committed.clone().edit(from, to), Refusal::Timing, what);
    }
    let text = committed.manifest();
    let start = text.find("  \"timing\": ").unwrap();
    let end = text.find("  \"configuration\": ").unwrap();
    let mut no_timing = committed;
    no_timing.set_manifest(&format!("{}{}", &text[..start], &text[end..]));
    assert_refused(&no_timing, Refusal::Timing, "no timing");
}

#[test]
fn the_alignment_reads_in_either_key_order() {
    let files = Files::committed().edit(
        "\"left\": 0,\n      \"right\": 27",
        "\"right\": 27,\n      \"left\": 0",
    );
    assert_eq!(files.read().unwrap().alignment(), [0, 27]);
}

#[test]
fn sha256_gives_the_standard_digests() {
    for (bytes, digest) in [
        (
            &b""[..],
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        ),
        (
            &b"abc"[..],
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        ),
        (
            &b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"[..],
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
        ),
    ] {
        assert_eq!(sha256_hex(bytes), digest);
    }
    assert_eq!(
        sha256_hex(&vec![b'a'; 1_000_000]),
        "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
    );
}
