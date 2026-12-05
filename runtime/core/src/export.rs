//! Reading the Python system's runtime export, version 1, the linear form
//! (runtime/export-format.md, ADR 0002): the four fitted paths, their
//! lookahead and lookback (D-07) and each speaker's time alignment (D-05),
//! with the configuration's identity. Every check of the format is made
//! before a filter is built, so a refused export plays nothing.
//!
//! The loader supplies no signal for playback itself: it builds filters. What
//! they give goes, as every signal does, through the pre-check of
//! level-limits.md before it plays, in the layer that plays it.

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::fmt;

use crate::json::{self, Value};
use crate::linear::LinearFilters;
use crate::sha256::sha256_hex;
use crate::stereo::LinearPaths;

/// The manifest's file name in an export's folder.
pub const MANIFEST: &str = "export.json";
const FORMAT: &str = "speaker-correction runtime export";
/// The one format version this reader reads.
pub const FORMAT_VERSION: u64 = 1;
/// The four paths, in the order the export lists them.
pub const PATHS: [&str; 4] = [
    "left_to_left",
    "right_to_right",
    "left_to_right",
    "right_to_left",
];
const CHANNELS: [&str; 2] = ["left", "right"];

/// Why an export was refused: which of the format's checks it failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Refusal {
    /// No readable manifest, or not this format, its channels or its
    /// coefficient type.
    Format,
    /// A format version other than 1.
    Version,
    /// No whole sample rate, or one other than the rate the runtime runs at.
    /// The runtime does not resample.
    SampleRate,
    /// It names a residual, which a reader of the linear form cannot run:
    /// refused rather than played without it.
    Residual,
    /// The configuration identity is not the configuration's.
    Configuration,
    /// A path missing, out of order, misnamed, or its file missing, not
    /// matching its SHA-256 or not its stated number of float64 taps.
    Path,
    /// A tap not finite, as float64 or once rounded to float32.
    Coefficients,
    /// The lookahead, lookback or alignment not as the format defines them.
    Timing,
}

/// An export the reader refuses, with what failed and how.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExportRefused {
    refusal: Refusal,
    problem: String,
}

impl ExportRefused {
    fn new(refusal: Refusal, problem: impl Into<String>) -> Self {
        Self {
            refusal,
            problem: problem.into(),
        }
    }

    /// Which check failed.
    #[must_use]
    pub fn refusal(&self) -> Refusal {
        self.refusal
    }

    /// What was found, in words.
    #[must_use]
    pub fn problem(&self) -> &str {
        &self.problem
    }
}

impl fmt::Display for ExportRefused {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "export refused ({:?}): {}", self.refusal, self.problem)
    }
}

/// One path of an export, as read: its name, its tap file's SHA-256 (its
/// identity) and its taps, each rounded once to a 32-bit float.
#[derive(Debug, Clone, PartialEq)]
pub struct ExportedPath {
    name: &'static str,
    sha256: String,
    taps: Vec<f32>,
}

impl ExportedPath {
    /// The path's name, such as `left_to_right`.
    #[must_use]
    pub fn name(&self) -> &'static str {
        self.name
    }

    /// The SHA-256 of its tap file, lower-case hexadecimal, as the manifest
    /// gives it and as the file was found to have.
    #[must_use]
    pub fn sha256(&self) -> &str {
        &self.sha256
    }

    /// Its taps, `w0` first, each rounded once from the exported float64.
    #[must_use]
    pub fn taps(&self) -> &[f32] {
        &self.taps
    }
}

/// A runtime export of the linear form, read and checked: everything the
/// runtime needs to build the filters (`filters`), and what the caller shows
/// or logs of it, its identity and its timing.
///
/// `delays()` and `latency()` are those of the filters built from it, the
/// lookahead plus each speaker's alignment: speaker s's drive frame n answers
/// to the target's moment n − `delays()[s]`.
#[derive(Debug, Clone, PartialEq)]
pub struct LinearExport {
    sample_rate: u32,
    configuration_id: String,
    paths: [ExportedPath; 4],
    lookahead: usize,
    lookback: usize,
    alignment: [usize; 2],
}

fn refuse(refusal: Refusal, problem: impl Into<String>) -> ExportRefused {
    ExportRefused::new(refusal, problem)
}

fn whole(value: Option<&Value>, least: u64) -> Option<u64> {
    value.and_then(Value::as_whole).filter(|&v| v >= least)
}

fn samples(value: u64) -> Option<usize> {
    usize::try_from(value).ok()
}

impl LinearExport {
    /// Read the export whose files `file` gives by name (`export.json`, then
    /// each path's file the manifest names; `None` for a missing file), for a
    /// runtime running at `sample_rate` Hz. Every check of
    /// runtime/export-format.md is made, the rate and the finite taps
    /// included, before anything is built.
    ///
    /// # Errors
    ///
    /// `ExportRefused` with the check that failed.
    pub fn read<F>(sample_rate: u32, mut file: F) -> Result<Self, ExportRefused>
    where
        F: FnMut(&str) -> Option<Vec<u8>>,
    {
        use Refusal::{
            Coefficients, Configuration, Format, Path, Residual, SampleRate, Timing, Version,
        };

        let manifest = file(MANIFEST).ok_or_else(|| refuse(Format, "no export.json"))?;
        let manifest = core::str::from_utf8(&manifest)
            .map_err(|_| refuse(Format, "export.json is not UTF-8"))?;
        let manifest = json::parse(manifest)
            .map_err(|problem| refuse(Format, format!("export.json is not JSON: {problem}")))?;
        if manifest.get("format").and_then(Value::as_str) != Some(FORMAT) {
            return Err(refuse(Format, format!("not a {FORMAT}")));
        }
        let version = manifest.get("version");
        if version.and_then(Value::as_whole) != Some(FORMAT_VERSION) {
            return Err(refuse(
                Version,
                format!(
                    "format version {}; this reader reads version {FORMAT_VERSION} only",
                    version.map_or_else(|| "missing".to_string(), Value::canonical)
                ),
            ));
        }
        let coefficients = Value::Object(Vec::from([
            ("type".to_string(), Value::String("float64".to_string())),
            (
                "byte_order".to_string(),
                Value::String("little-endian".to_string()),
            ),
        ]));
        if manifest.get("coefficients").map(Value::canonical) != Some(coefficients.canonical()) {
            return Err(refuse(
                Format,
                "coefficients must be float64, little-endian",
            ));
        }
        let channels = Value::Array(CHANNELS.map(|c| Value::String(c.to_string())).to_vec());
        if manifest.get("channels") != Some(&channels) {
            return Err(refuse(Format, "channels must be [\"left\", \"right\"]"));
        }

        let rate = whole(manifest.get("sample_rate"), 1).ok_or_else(|| {
            refuse(
                SampleRate,
                "the sample rate must be a whole number of Hz above 0",
            )
        })?;
        if rate != u64::from(sample_rate) {
            return Err(refuse(
                SampleRate,
                format!(
                    "the filters were fitted at {rate} Hz and the runtime runs at {sample_rate} Hz; it does not resample"
                ),
            ));
        }

        let kind = manifest.get("kind").and_then(Value::as_str);
        let residual = manifest.get("residual");
        match (kind, residual) {
            (Some("linear"), Some(Value::Null)) => {}
            (Some("corrector"), Some(Value::Object(_))) => {
                let named = residual
                    .and_then(|r| r.get("kind"))
                    .map_or_else(|| "unnamed".to_string(), Value::canonical);
                return Err(refuse(
                    Residual,
                    format!(
                        "it names a residual ({named}) that a reader of the linear form cannot run; refused rather than played without it"
                    ),
                ));
            }
            _ => {
                return Err(refuse(
                    Format,
                    "kind must be \"linear\" with a null residual, or \"corrector\" with one",
                ));
            }
        }

        let configuration = manifest
            .get("configuration")
            .filter(|c| matches!(c, Value::Object(_)))
            .ok_or_else(|| refuse(Configuration, "the configuration must be an object"))?;
        let identity = format!(
            "sha256:{}",
            sha256_hex(configuration.canonical().as_bytes())
        );
        let given = manifest.get("configuration_id").and_then(Value::as_str);
        if given != Some(identity.as_str()) {
            return Err(refuse(
                Configuration,
                format!(
                    "the configuration_id {} is not the configuration's ({identity})",
                    given.unwrap_or("(missing)")
                ),
            ));
        }

        let Some(Value::Array(listed)) = manifest.get("paths") else {
            return Err(refuse(Path, "the paths must be a list"));
        };
        let names: Vec<Option<&str>> = listed
            .iter()
            .map(|p| p.get("name").and_then(Value::as_str))
            .collect();
        if names != PATHS.map(Some) {
            return Err(refuse(
                Path,
                format!("the paths must be the four in the order {PATHS:?}, not {names:?}"),
            ));
        }
        let mut paths = Vec::with_capacity(PATHS.len());
        for (entry, name) in listed.iter().zip(PATHS) {
            let (input, speaker) = name.split_once("_to_").unwrap_or_default();
            let expected_file = format!("{name}.f64");
            if entry.get("input").and_then(Value::as_str) != Some(input)
                || entry.get("speaker").and_then(Value::as_str) != Some(speaker)
                || entry.get("file").and_then(Value::as_str) != Some(expected_file.as_str())
            {
                return Err(refuse(
                    Path,
                    format!(
                        "the {name} path must read input {input}, speaker {speaker}, file {expected_file}"
                    ),
                ));
            }
            let raw = file(&expected_file).ok_or_else(|| {
                refuse(
                    Path,
                    format!("the {name} taps ({expected_file}) are missing"),
                )
            })?;
            let sha256 = sha256_hex(&raw);
            if entry.get("sha256").and_then(Value::as_str) != Some(sha256.as_str()) {
                return Err(refuse(
                    Path,
                    format!("{expected_file} does not match its sha256"),
                ));
            }
            let count = whole(entry.get("taps"), 1).and_then(samples);
            let (taps, rest) = raw.as_chunks::<8>();
            if count != Some(taps.len()) || !rest.is_empty() {
                return Err(refuse(
                    Path,
                    format!(
                        "{expected_file} holds {} bytes, not the {} float64 taps its entry gives",
                        raw.len(),
                        entry
                            .get("taps")
                            .map_or_else(|| "missing".to_string(), Value::canonical)
                    ),
                ));
            }
            let mut rounded = Vec::with_capacity(taps.len());
            for (k, bytes) in taps.iter().enumerate() {
                let tap = f64::from_le_bytes(*bytes);
                // Round once, to nearest, as NumPy's astype(float32).
                #[allow(clippy::cast_possible_truncation)]
                let single = tap as f32;
                if !single.is_finite() {
                    return Err(refuse(
                        Coefficients,
                        format!("{name} tap {k} is {tap:e}, which is not finite as a 32-bit float"),
                    ));
                }
                rounded.push(single);
            }
            paths.push(ExportedPath {
                name,
                sha256,
                taps: rounded,
            });
        }
        let paths: [ExportedPath; 4] = paths
            .try_into()
            .unwrap_or_else(|_| unreachable!("four paths were read"));

        let Some(timing @ Value::Object(_)) = manifest.get("timing") else {
            return Err(refuse(Timing, "the timing must be an object"));
        };
        let longest = paths.iter().map(|p| p.taps.len()).max().unwrap_or(0);
        let lookahead = whole(timing.get("lookahead"), 0)
            .and_then(samples)
            .filter(|&l| l < longest)
            .ok_or_else(|| {
                refuse(
                    Timing,
                    format!(
                        "the lookahead must be a whole number of samples under the longest path's {longest} taps, not {}",
                        timing.get("lookahead").map_or_else(|| "missing".to_string(), Value::canonical)
                    ),
                )
            })?;
        let lookback = longest - 1 - lookahead;
        if whole(timing.get("lookback"), 0).and_then(samples) != Some(lookback) {
            return Err(refuse(
                Timing,
                format!(
                    "the lookback {} is not the taps' {lookback}",
                    timing
                        .get("lookback")
                        .map_or_else(|| "missing".to_string(), Value::canonical)
                ),
            ));
        }
        let alignment = match timing.get("alignment") {
            Some(Value::Object(members)) if members.len() == 2 => {
                let speaker = |c: &str| {
                    whole(members.iter().find(|(n, _)| n == c).map(|(_, v)| v), 0)
                        .and_then(samples)
                        .filter(|&a| a <= lookahead)
                };
                match (speaker("left"), speaker("right")) {
                    (Some(left), Some(right)) => Some([left, right]),
                    _ => None,
                }
            }
            _ => None,
        }
        .ok_or_else(|| {
            refuse(
                Timing,
                format!(
                    "the alignment must give left and right in whole samples from 0 up to the lookahead {lookahead}, not {}",
                    timing
                        .get("alignment")
                        .map_or_else(|| "missing".to_string(), Value::canonical)
                ),
            )
        })?;

        Ok(Self {
            sample_rate,
            configuration_id: identity,
            paths,
            lookahead,
            lookback,
            alignment,
        })
    }

    /// The rate the filters were fitted at, the runtime's, in Hz.
    #[must_use]
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// The configuration's identity, `sha256:` and the SHA-256 of its
    /// canonical JSON, as the manifest gives it and as the configuration was
    /// found to have: two exports with the same identity came from the same
    /// configuration.
    #[must_use]
    pub fn configuration_id(&self) -> &str {
        &self.configuration_id
    }

    /// The four paths in the export's order, `PATHS`, each with its tap
    /// file's identity.
    #[must_use]
    pub fn paths(&self) -> &[ExportedPath; 4] {
        &self.paths
    }

    /// How many samples ahead of the target's moment the filters reach.
    #[must_use]
    pub fn lookahead(&self) -> usize {
        self.lookahead
    }

    /// How many samples after the target's moment the longest path reaches.
    #[must_use]
    pub fn lookback(&self) -> usize {
        self.lookback
    }

    /// The left then the right speaker's time alignment, in samples.
    #[must_use]
    pub fn alignment(&self) -> [usize; 2] {
        self.alignment
    }

    /// Each speaker's delay, the lookahead plus its alignment, in samples.
    #[must_use]
    pub fn delays(&self) -> [usize; 2] {
        self.alignment.map(|a| self.lookahead + a)
    }

    /// The larger delay: what the filters add to the latency, in samples,
    /// before the audio buffer and the DAC (runtime.md, Latency).
    #[must_use]
    pub fn latency(&self) -> usize {
        let [left, right] = self.delays();
        left.max(right)
    }

    /// The linear filters this export holds, at rest. Allocates.
    #[must_use]
    pub fn filters(&self) -> LinearFilters {
        let [left_to_left, right_to_right, left_to_right, right_to_left] =
            self.paths.clone().map(|p| p.taps);
        LinearFilters::new(
            LinearPaths {
                left_to_left,
                right_to_right,
                left_to_right,
                right_to_left,
            },
            self.lookahead,
            self.alignment,
        )
    }
}
