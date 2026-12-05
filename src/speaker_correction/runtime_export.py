"""The Python-to-Rust runtime export (ADR 0002): fitted values handed to the
listening-time corrector in the versioned format of runtime/export-format.md.

Training and fitting stay in Python; the Rust corrector runs what they fit.
An export is one folder: `export.json` (the manifest: format and version,
sample rate, channel and path order, coefficient type, timing, the
configuration and its identity, and the residual, reserved) and one file of
float64 taps per linear path. Version 1 carries the linear form: the four
paths (D-14), their lookahead and lookback (D-07) and each speaker's time
alignment (D-05).

- `export_linear` writes any fitted `LinearFilters`.
- `export_linear_baseline` hands over the frozen linear-only baseline
  (P-32), its chosen setting recorded in the configuration.
- `export_corrector` hands over the chosen corrector (Route A's joint
  system): its trained linear paths, and its residual named in the reserved
  residual section. Version 1 defines no format for the residual's weights,
  so a reader that runs the linear form only refuses such an export rather
  than drop the residual.
- `read_runtime_export` reads an export back, checking every file against
  the manifest, and rebuilds the `LinearFilters`, identical to the ones
  written.
- `fit_generated` is the generated fit `speaker-correction export-runtime`
  exports: two generated rooms, a generated stereo input, the speakers
  aligned first.

Nothing here plays.
"""

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy

from speaker_correction.alignment import align_speakers
from speaker_correction.simulation import (
    PATHS,
    SAMPLE_RATE,
    LinearFilters,
    fit_linear,
    generate_room,
    generate_stereo_input,
)

FORMAT = "speaker-correction runtime export"
FORMAT_VERSION = 1
MANIFEST = "export.json"
CHANNELS = ("left", "right")
"""The order of the input channels and of the speakers: left, then right."""

COEFFICIENTS = {"type": "float64", "byte_order": "little-endian"}
SUFFIX = ".f64"
LINEAR = "linear"
CORRECTOR = "corrector"
KINDS = (LINEAR, CORRECTOR)
"""What an export holds: the linear form alone, or a corrector whose residual
follows it."""


class ExportRefused(ValueError):
    """An export that is not one this reader can run exactly as written."""


@dataclass(frozen=True)
class RuntimeExport:
    """An export read back: the rebuilt `filters`, what the export holds
    (`kind`), the `configuration` it came from and its identity, and the
    residual section (None for the linear form)."""

    filters: LinearFilters
    kind: str
    configuration: dict
    configuration_id: str
    residual: dict | None


def _canonical(configuration: Mapping) -> str:
    if not isinstance(configuration, Mapping):
        raise ValueError(f"the configuration must map names to JSON values, not {configuration!r}")
    try:
        return json.dumps(configuration, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as problem:
        raise ValueError(f"the configuration must be plain JSON values: {problem}") from None


def configuration_id(configuration: Mapping) -> str:
    """The configuration's identity: "sha256:" and the SHA-256 of its
    canonical JSON (keys sorted, no spaces, UTF-8)."""
    return "sha256:" + hashlib.sha256(_canonical(configuration).encode()).hexdigest()


def _manifest(
    filters: LinearFilters, configuration: Mapping, kind: str, residual: dict | None, files: dict
) -> dict:
    rate = filters.sample_rate
    return {
        "format": FORMAT,
        "version": FORMAT_VERSION,
        "about": "Fitted values for the listening-time corrector (ADR 0002); "
        "see runtime/export-format.md.",
        "kind": kind,
        "sample_rate": rate,
        "channels": list(CHANNELS),
        "coefficients": dict(COEFFICIENTS),
        "paths": [
            {
                "name": name,
                "input": name.split("_to_")[0],
                "speaker": name.split("_to_")[1],
                "file": f"{name}{SUFFIX}",
                "taps": int(getattr(filters, name).size),
                "sha256": hashlib.sha256(files[f"{name}{SUFFIX}"]).hexdigest(),
            }
            for name in PATHS
        ],
        "timing": {
            "lookahead": filters.lookahead,
            "lookback": filters.lookback,
            "lookahead_ms": filters.lookahead_ms,
            "lookback_ms": filters.lookback_ms,
            "alignment": dict(zip(CHANNELS, filters.alignment, strict=True)),
        },
        "configuration": json.loads(_canonical(configuration)),
        "configuration_id": configuration_id(configuration),
        "residual": residual,
    }


def _export(
    filters: LinearFilters,
    folder: Path,
    configuration: Mapping,
    kind: str,
    residual: dict | None,
) -> list[Path]:
    if not isinstance(filters, LinearFilters):
        raise ValueError(
            f"the runtime takes the four linear paths ({', '.join(PATHS)}) as LinearFilters, "
            f"not {type(filters).__name__}"
        )
    if filters.sample_rate is None:
        raise ValueError("the filters must carry the sample rate they were fitted at")
    _canonical(configuration)
    files = {f"{name}{SUFFIX}": getattr(filters, name).astype("<f8").tobytes() for name in PATHS}
    manifest = _manifest(filters, configuration, kind, residual, files)
    files[MANIFEST] = (json.dumps(manifest, indent=2, allow_nan=False) + "\n").encode()
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    written = []
    for name, content in files.items():
        (folder / name).write_bytes(content)
        written.append(folder / name)
    return written


def export_linear(filters: LinearFilters, folder: Path, *, configuration: Mapping) -> list[Path]:
    """Write `filters` into `folder` as a version 1 export of the linear form,
    with the `configuration` that produced them and its identity. Gives the
    files written."""
    return _export(filters, folder, configuration, LINEAR, None)


def _with(configuration: Mapping | None, added: dict) -> dict:
    given = dict(configuration or {})
    twice = sorted(set(given) & set(added))
    if twice:
        raise ValueError(f"the configuration names {twice}, which the export records itself")
    return {**given, **added}


def export_linear_baseline(
    baseline, folder: Path, *, configuration: Mapping | None = None
) -> list[Path]:
    """Hand the frozen linear-only baseline (P-32) to the runtime: a
    `linear_baseline.TunedLinearBaseline` or `LinearBaseline` holding the
    four paths, its chosen setting added to `configuration`."""
    from speaker_correction.linear_baseline import LinearBaseline, TunedLinearBaseline

    if isinstance(baseline, TunedLinearBaseline):
        filters = baseline.filters
        setting = baseline.setting
        chosen = {
            "lookback_ms": setting.lookback_ms,
            "lookahead_ms": setting.lookahead_ms,
            "linear_smoothing": setting.linear_smoothing,
        }
    elif isinstance(baseline, LinearBaseline):
        filters = baseline.corrector
        chosen = {
            "lookback_ms": baseline.lookback_ms,
            "lookahead_ms": baseline.lookahead_ms,
            "linear_smoothing": baseline.linear_smoothing,
        }
    else:
        raise ValueError(
            f"give the baseline as TunedLinearBaseline or LinearBaseline, not "
            f"{type(baseline).__name__}"
        )
    added = {"corrector": "linear-only baseline", **chosen}
    return _export(filters, folder, _with(configuration, added), LINEAR, None)


def export_corrector(
    corrector, folder: Path, *, configuration: Mapping | None = None
) -> list[Path]:
    """Hand the chosen corrector (`joint_training.Corrector`) to the runtime:
    its trained linear paths, and its residual named in the residual section
    (kind, architecture, context, speaker gains, power time constant, and the
    SHA-256 of its weights). Version 1 has no format for the weights
    themselves (`"weights": null`)."""
    import torch

    from speaker_correction.joint_training import RESIDUALS, Corrector

    if not isinstance(corrector, Corrector):
        raise ValueError(f"give a joint_training.Corrector, not {type(corrector).__name__}")
    residual = corrector.residual
    kinds = [kind for kind, made in RESIDUALS.items() if type(residual) is made]
    if not kinds:
        raise ValueError(f"the residual {type(residual).__name__} is not a known candidate")
    weights = hashlib.sha256()
    with torch.no_grad():
        for name, tensor in residual.state_dict().items():
            weights.update(name.encode())
            weights.update(tensor.detach().cpu().numpy().astype("<f8").tobytes())
    section = {
        "kind": kinds[0],
        "architecture": residual.architecture,
        "context": residual.context,
        "parameters": {
            "speaker_gains": list(corrector.speaker_gains),
            "power_time_constant_s": corrector.power_time_constant_s,
        },
        "weights": None,
        "weights_sha256": "sha256:" + weights.hexdigest(),
    }
    return _export(
        corrector.linear_filters(),
        folder,
        _with(configuration, {"corrector": "joint"}),
        CORRECTOR,
        section,
    )


def _refuse(folder: Path, problem: str) -> ExportRefused:
    return ExportRefused(f"{folder}: {problem}")


def _whole(value: Any, least: int) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= least


def read_runtime_export(folder: Path, *, residual_allowed: bool = False) -> RuntimeExport:
    """Read the export in `folder` and rebuild its `LinearFilters`, as the
    runtime reads it: every check of runtime/export-format.md, or
    `ExportRefused`. An export naming a residual is refused unless
    `residual_allowed`: a reader of the linear form never drops one."""
    folder = Path(folder)
    try:
        manifest = json.loads((folder / MANIFEST).read_text())
    except (OSError, ValueError) as problem:
        raise _refuse(folder, f"no readable {MANIFEST}: {problem}") from None
    if not isinstance(manifest, dict) or manifest.get("format") != FORMAT:
        raise _refuse(folder, f"not a {FORMAT}")
    if manifest.get("version") != FORMAT_VERSION:
        raise _refuse(
            folder,
            f"format version {manifest.get('version')}; this reader reads version "
            f"{FORMAT_VERSION} only",
        )
    if manifest.get("coefficients") != COEFFICIENTS:
        raise _refuse(
            folder, f"coefficients must be {COEFFICIENTS}, not {manifest.get('coefficients')}"
        )
    if manifest.get("channels") != list(CHANNELS):
        raise _refuse(folder, f"channels must be {list(CHANNELS)}, not {manifest.get('channels')}")
    rate = manifest.get("sample_rate")
    if not _whole(rate, 1):
        raise _refuse(folder, f"the sample rate must be a whole number of Hz, not {rate!r}")
    kind = manifest.get("kind")
    if kind not in KINDS:
        raise _refuse(folder, f"kind must be one of {KINDS}, not {kind!r}")
    residual = manifest.get("residual")
    if residual is not None and not isinstance(residual, dict):
        raise _refuse(folder, f"the residual must be an object or null, not {residual!r}")
    if (kind == LINEAR) != (residual is None):
        raise _refuse(
            folder, f"a {kind} export {'names no' if residual is None else 'names a'} residual"
        )
    if residual is not None and not residual_allowed:
        raise _refuse(
            folder,
            f"it names a residual ({residual.get('kind')!r}) that a reader of the linear "
            "form cannot run; refused rather than played without it",
        )

    configuration = manifest.get("configuration")
    try:
        identity = configuration_id(configuration)
    except ValueError as problem:
        raise _refuse(folder, str(problem)) from None
    if manifest.get("configuration_id") != identity:
        raise _refuse(
            folder,
            f"the configuration_id {manifest.get('configuration_id')!r} is not the "
            f"configuration's ({identity})",
        )

    paths = manifest.get("paths")
    if not (isinstance(paths, list) and all(isinstance(path, dict) for path in paths)):
        raise _refuse(folder, f"the paths must be a list of objects, not {paths!r}")
    names = [path.get("name") for path in paths]
    if names != list(PATHS):
        raise _refuse(folder, f"the paths must be in the order {list(PATHS)}, not {names}")
    taps = {}
    for path in paths:
        name = path["name"]
        expected = {
            "input": name.split("_to_")[0],
            "speaker": name.split("_to_")[1],
            "file": f"{name}{SUFFIX}",
        }
        if any(path.get(key) != value for key, value in expected.items()):
            raise _refuse(folder, f"the {name} path must read {expected}")
        try:
            raw = (folder / path["file"]).read_bytes()
        except OSError as problem:
            raise _refuse(folder, f"the {name} taps are missing: {problem}") from None
        if hashlib.sha256(raw).hexdigest() != path.get("sha256"):
            raise _refuse(folder, f"{path['file']} does not match its sha256")
        if not _whole(path.get("taps"), 1) or len(raw) != 8 * path["taps"]:
            raise _refuse(folder, f"{path['file']} is not {path.get('taps')} float64 taps")
        taps[name] = numpy.frombuffer(raw, dtype="<f8").astype(numpy.float64)

    timing = manifest.get("timing")
    if not isinstance(timing, dict):
        raise _refuse(folder, f"the timing must be an object, not {timing!r}")
    lookahead = timing.get("lookahead")
    longest = max(t.size for t in taps.values())
    if not (_whole(lookahead, 0) and lookahead < longest):
        raise _refuse(
            folder,
            f"the lookahead must be a whole number of samples under the longest path's "
            f"{longest} taps, not {lookahead!r}",
        )
    alignment = timing.get("alignment")
    if not (
        isinstance(alignment, dict)
        and set(alignment) == set(CHANNELS)
        and all(_whole(alignment[c], 0) for c in CHANNELS)
    ):
        raise _refuse(
            folder, f"the alignment must give left and right in samples, not {alignment!r}"
        )
    try:
        filters = LinearFilters(
            **taps,
            lookahead=lookahead,
            sample_rate=rate,
            alignment=tuple(alignment[c] for c in CHANNELS),
        )
    except ValueError as problem:
        raise _refuse(folder, str(problem)) from None
    if timing.get("lookback") != filters.lookback:
        raise _refuse(
            folder, f"the lookback {timing.get('lookback')!r} is not the taps' {filters.lookback}"
        )
    return RuntimeExport(
        filters=filters,
        kind=kind,
        configuration=configuration,
        configuration_id=identity,
        residual=residual,
    )


# The generated fit that `speaker-correction export-runtime` exports.

GENERATED_SECONDS = 1.0
GENERATED_LOOKAHEAD_MS = 5.0
GENERATED_LOOKBACK_MS = 5.0
GENERATED_ROOM_LENGTH_S = 0.02
"""The generated fit's defaults: short enough to fit in seconds on a CPU, long
enough that both cross paths and the lookahead hold taps."""


@dataclass(frozen=True)
class GeneratedFit:
    filters: LinearFilters
    configuration: dict


def fit_generated(
    *,
    seed: int = 0,
    seconds: float = GENERATED_SECONDS,
    lookahead_ms: float = GENERATED_LOOKAHEAD_MS,
    lookback_ms: float = GENERATED_LOOKBACK_MS,
    room_length_s: float = GENERATED_ROOM_LENGTH_S,
    sample_rate: int = SAMPLE_RATE,
    linear_regularization: float = 1e-6,
) -> GeneratedFit:
    """The four linear paths fitted (`fit_linear`) to two generated rooms (the
    left speaker's from `seed`, the right's from `seed + 1`) on a generated
    stereo input (`seed + 2`), the speakers time-aligned first from the rooms'
    travel delays (D-05), and the configuration that reproduces it."""
    for name, value in (
        ("seconds", seconds),
        ("lookahead_ms", lookahead_ms),
        ("lookback_ms", lookback_ms),
        ("room_length_s", room_length_s),
    ):
        if not (math.isfinite(value) and value >= 0) or (name != "lookahead_ms" and value == 0):
            raise ValueError(f"{name} must be finite and above 0, not {value}")
    rooms = tuple(
        generate_room(seed + speaker, sample_rate=sample_rate, length_s=room_length_s)
        for speaker in range(2)
    )
    alignment = align_speakers([[room.travel_delay for room in rooms]], 0)
    signal = generate_stereo_input(seed + 2, frames=round(seconds * sample_rate))
    filters = fit_linear(
        rooms,
        signal,
        lookback_ms=lookback_ms,
        lookahead_ms=lookahead_ms,
        sample_rate_hz=sample_rate,
        linear_regularization=linear_regularization,
        alignment=alignment,
    )
    configuration = {
        "fit": "generated",
        "generator": "speaker_correction.runtime_export.fit_generated",
        "seed": seed,
        "room_seeds": {"left": seed, "right": seed + 1},
        "input_seed": seed + 2,
        "seconds": seconds,
        "sample_rate": sample_rate,
        "lookahead_ms": lookahead_ms,
        "lookback_ms": lookback_ms,
        "room_length_s": room_length_s,
        "linear_regularization": linear_regularization,
    }
    return GeneratedFit(filters=filters, configuration=configuration)
