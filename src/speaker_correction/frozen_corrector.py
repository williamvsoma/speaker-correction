"""The freeze bundle: the chosen corrector and its linear comparator as the
final choices freeze them (D-31), and `load_frozen_corrector`, the one
reference inference path the Stage 6 parity work (ADR 0002) and the Stage 7
renderer (P-24) read.

A bundle is one folder (03-architecture/freeze-bundle.md gives the schema):

- `configuration.json`: the record. `format` and `version`; `files`, each
  component's file name and SHA-256; the `sample_rate`, the
  `effective_lookahead` (samples and milliseconds), `lookback` and
  `alignment`; the `model` settings (`kind`, `context_samples`, `options`,
  `architecture`); `weights` (`shared` or `split`, D-30, P-29); the
  `speaker_gains` (P-30); `recent_power` (its time constant and `reset`);
  `joint_module` (D-14); `caps` (the cross-feed cap, D-18, D-25, and the
  boost cap's effort penalty, P-01); `linear_comparator`, naming which linear
  filters Stage 7 compares against; and `baseline_sha256`, the frozen
  baseline the corrector started from (P-05), if it started from one.
- `linear-baseline.npz`: the linear-only baseline (P-32), in the frozen
  baseline's npz form (`baseline_bundle.filters_npz`).
- `corrector.pt`: the corrector's tensors (its own four linear paths, the
  logarithms of its speaker gains and the residual's weights), saved with
  `torch.save` and read back with `weights_only=True`, so no pickled code.
- `matched-linear.npz` (optional): linear filters fitted at the corrector's
  own sample rate and effective lookahead, in the same npz form.

`write_freeze_bundle` writes one from a trained `Corrector`;
`load_frozen_corrector` reads it back, checks every hash and how the parts
hold together, and refuses (`FreezeRefused`) a missing file, a hash that
differs or a component it cannot load: a split network or a joint module
(neither is built yet), an unknown model, weights that do not fit the model.
It returns a `FrozenCorrector`: the corrector for
`joint_training.apply_corrector` and the linear comparator for
`simulation.apply_linear`.

What this path supplies for playback goes through `FrozenCorrector.render`,
which runs the playback pre-check (`processed_output.check_processed_output`,
level-limits.md) on the floating-point output before anything can have it.
Nothing here plays or records.
"""

import hashlib
import io
import json
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy
import torch

from speaker_correction.baseline_bundle import (
    BaselineBundle,
    BundleRefused,
    filters_from_npz,
    filters_npz,
)
from speaker_correction.cross_feed_cap import MODES, CrossFeedCap, cross_feed_cap
from speaker_correction.cross_feed_constraint import (
    CROSS_FEED_TOLERANCE,
    check_cross_feed_tolerance,
    cross_feed_excess,
)
from speaker_correction.joint_training import (
    RESIDUALS,
    Corrector,
    Objective,
    apply_corrector,
    build_residual,
)
from speaker_correction.precheck import SustainedLimits
from speaker_correction.processed_output import ProcessedOutputCheck, check_processed_output
from speaker_correction.simulation import PATHS, LinearFilters, apply_linear
from speaker_correction.sustained import SustainedState

FORMAT = "speaker-correction freeze bundle"
FORMAT_VERSION = 1
CONFIGURATION_FILE = "configuration.json"
LINEAR_BASELINE_FILE = "linear-baseline.npz"
CORRECTOR_FILE = "corrector.pt"
MATCHED_LINEAR_FILE = "matched-linear.npz"

LINEAR_BASELINE = "linear-baseline"
MATCHED_LINEAR = "matched-linear"
COMPARATORS = (LINEAR_BASELINE, MATCHED_LINEAR)
"""What `linear_comparator` may name: the linear-only baseline, or the linear
filters matched to the corrector's timing."""

FILES = {
    "linear_baseline": LINEAR_BASELINE_FILE,
    "corrector": CORRECTOR_FILE,
    "matched_linear": MATCHED_LINEAR_FILE,
}
"""Each component under `files`, and the file it is kept in."""

SHARED = "shared"
SPLIT = "split"
WEIGHTS = (SHARED, SPLIT)
"""One network for both speakers (D-30), or a copy each (P-29). Only `shared`
is built, so a `split` bundle is refused."""

RECENT_POWER_RESET = "each-input-from-silence"
"""The power history's reset: each speaker's running average, and the
residual's state, start from silence at the start of every input the
corrector is given (`joint_training.running_power`). The runtime also resets
both to rest when the output check fires (runtime.md); that is its own."""

CROSS_FEED_FIELDS = (
    "mode",
    "bass_cap_db",
    "bass_edge_hz",
    "distance_m",
    "cube_m",
    "speaker_angle_deg",
    "speed_of_sound_m_s",
    "tolerance",
)
"""What `caps.cross_feed` gives, when there is a cap: the
`cross_feed_cap.cross_feed_cap` preset and geometry it is built from, and the
enforcement tolerance."""

_SHA256_LENGTH = 64


class FreezeRefused(ValueError):
    """A freeze bundle whose files do not hold together, or that holds a
    component this reader cannot load exactly as written."""


def _refuse(where: str, problem: str) -> FreezeRefused:
    return FreezeRefused(f"{where}: {problem}")


@dataclass(frozen=True)
class FrozenCorrector:
    """A freeze bundle read back: the `corrector` (for `apply_corrector`), the
    `linear_comparator` Stage 7 compares it against (for `apply_linear`;
    the linear baseline or the matched linear filters, as the configuration
    names), both linear filters the bundle holds, the whole `configuration`
    and the `folder` it was read from."""

    corrector: Corrector
    linear_comparator: LinearFilters
    linear_baseline: LinearFilters
    matched_linear: LinearFilters | None
    configuration: dict
    folder: Path

    def render(
        self,
        x: numpy.ndarray,
        version: Literal["corrector", "linear"] = "corrector",
        *,
        limits: SustainedLimits | None = None,
        state: Sequence[SustainedState] | None = None,
    ) -> ProcessedOutputCheck:
        """The drives for the input `x` (2, frames) through the corrector or
        the linear comparator, checked by the playback pre-check before
        anything can play them (P-01, P-27; level-limits.md): a
        `ProcessedOutputCheck` of the samples as (frames, speakers), whose
        `for_playback` gives them only if they pass. `limits` and `state` go
        to the pre-check as they are. Nothing here plays."""
        if version == "corrector":
            drives = apply_corrector(x, self.corrector)
        elif version == "linear":
            drives = apply_linear(numpy.asarray(x, dtype=numpy.float64), self.linear_comparator)
        else:
            raise ValueError(f'render the "corrector" or the "linear" comparator, not {version!r}')
        return check_processed_output(
            numpy.ascontiguousarray(drives.T), self.corrector.sample_rate, limits, state
        )


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == _SHA256_LENGTH
        and all(c in "0123456789abcdef" for c in value)
    )


def _plain_json(value: Any) -> bool:
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, Mapping):
        return all(isinstance(k, str) and _plain_json(v) for k, v in value.items())
    if isinstance(value, list | tuple):
        return all(_plain_json(v) for v in value)
    return value is None or isinstance(value, str | int | bool)


def _cap_fields(cap: CrossFeedCap | None, tolerance: float) -> dict | None:
    if cap is None:
        return None
    return {
        "mode": cap.mode,
        "bass_cap_db": cap.bass_cap_db,
        "bass_edge_hz": cap.bass_edge_hz,
        "distance_m": cap.limits.distance_m,
        "cube_m": cap.limits.cube_m,
        "speaker_angle_deg": cap.limits.speaker_angle_deg,
        "speed_of_sound_m_s": cap.limits.speed_of_sound_m_s,
        "tolerance": tolerance,
    }


def _cap_from(fields: Mapping) -> tuple[CrossFeedCap, float]:
    return (
        cross_feed_cap(
            fields["mode"],
            bass_cap_db=fields["bass_cap_db"],
            bass_edge_hz=fields["bass_edge_hz"],
            distance_m=fields["distance_m"],
            cube_m=fields["cube_m"],
            speaker_angle_deg=fields["speaker_angle_deg"],
            speed_of_sound_m_s=fields["speed_of_sound_m_s"],
        ),
        check_cross_feed_tolerance(fields["tolerance"]),
    )


def _check_within_cap(
    named: Mapping[str, LinearFilters], cap: CrossFeedCap, tolerance: float, where: str
) -> None:
    for name, filters in named.items():
        excess = cross_feed_excess(filters, cap, tolerance=tolerance)
        if excess > 0:
            raise _refuse(
                where,
                f"the {name}'s cross paths exceed the {cap.mode} cross-feed cap by {excess:.3g}",
            )


def _checkpoint_settings(corrector: Corrector) -> dict:
    """What `corrector.pt` keeps beside the tensors: everything besides them
    that sets the corrector's output, so the file alone says how it runs and
    a configuration edited after the freeze is caught."""
    return {
        "sample_rate": int(corrector.sample_rate),
        "lookahead": int(corrector.lookahead),
        "alignment": [int(d) for d in corrector.alignment],
        "power_time_constant_s": float(corrector.power_time_constant_s),
        "architecture": corrector.residual.architecture,
    }


def _corrector_bytes(corrector: Corrector) -> bytes:
    buffer = io.BytesIO()
    torch.save(
        {
            "tensors": {
                key: value.detach().cpu().clone() for key, value in corrector.state_dict().items()
            },
            "settings": _checkpoint_settings(corrector),
        },
        buffer,
    )
    return buffer.getvalue()


def write_freeze_bundle(
    corrector: Corrector,
    linear_baseline: "LinearFilters | BaselineBundle",
    folder: str | os.PathLike,
    *,
    matched_linear: LinearFilters | None = None,
    linear_comparator: str = LINEAR_BASELINE,
    cross_feed: CrossFeedCap | None,
    cross_feed_tolerance: float = CROSS_FEED_TOLERANCE,
    effort_lambda: float,
    effort_filter: str | Sequence[float] = "none",
) -> Path:
    """Write the freeze bundle of the trained `corrector` into `folder` (made
    if absent) and return the folder.

    `linear_baseline` is the linear-only baseline (P-32): its filters, or the
    frozen baseline bundle `baseline_bundle.read_baseline_bundle` read, whose
    npz is copied byte for byte. A corrector started from a frozen baseline
    (its `baseline_sha256`) must be given that one. `matched_linear` is the
    optional linear filters at the corrector's sample rate and effective
    lookahead; `linear_comparator` names which of the two Stage 7 compares
    against. `cross_feed` (with its tolerance) is the cross-feed cap training
    held the filters within, or None for none; every linear filter in the
    bundle must be within it. `effort_lambda` and `effort_filter` are the
    boost cap's effort penalty (P-01). The corrector's residual must come
    from `joint_training.build_residual`, which records how it was built.
    Everything is checked before anything is written."""
    if not isinstance(corrector, Corrector):
        raise ValueError(f"the bundle freezes a Corrector, not {type(corrector).__name__}")
    settings = corrector.residual.settings
    if not isinstance(settings, dict) or not _plain_json(settings):
        raise ValueError(
            "the residual must come from build_residual, with plain JSON settings, so the "
            "bundle can build it again"
        )
    filters = corrector.linear_filters()
    if isinstance(linear_baseline, BaselineBundle):
        linear_baseline.check()
        if linear_baseline.folder is None:
            raise ValueError("give the frozen baseline as read from its folder")
        baseline_raw = (
            linear_baseline.folder / linear_baseline.record["filters"]["file"]
        ).read_bytes()
        if _sha256(baseline_raw) != linear_baseline.filters_sha256:
            raise ValueError("the frozen baseline's npz has changed since it was read")
        baseline_filters = linear_baseline.filters
    elif isinstance(linear_baseline, LinearFilters):
        baseline_filters = linear_baseline
        baseline_raw = filters_npz(linear_baseline)
    else:
        raise ValueError(
            "the linear baseline must be LinearFilters or a BaselineBundle, not "
            f"{type(linear_baseline).__name__}"
        )
    if corrector.baseline_sha256 is not None and corrector.baseline_sha256 != _sha256(baseline_raw):
        raise ValueError(
            f"the corrector started from the frozen baseline {corrector.baseline_sha256}; "
            f"give that baseline, not {_sha256(baseline_raw)}"
        )
    if linear_comparator not in COMPARATORS:
        raise ValueError(
            f"the linear comparator is one of {COMPARATORS}, not {linear_comparator!r}"
        )
    if linear_comparator == MATCHED_LINEAR and matched_linear is None:
        raise ValueError("the comparator is the matched linear filters: give them")
    matched_raw = None
    if matched_linear is not None:
        if not isinstance(matched_linear, LinearFilters):
            raise ValueError(
                "the matched linear filters must be LinearFilters, not "
                f"{type(matched_linear).__name__}"
            )
        problem = _unmatched(matched_linear, filters, "the matched linear filters")
        if problem:
            raise ValueError(problem)
        matched_raw = filters_npz(matched_linear)
    if baseline_filters.sample_rate != filters.sample_rate:
        raise ValueError(
            f"the linear baseline is at {baseline_filters.sample_rate} Hz, the corrector at "
            f"{filters.sample_rate} Hz"
        )
    Objective(effort_lambda=effort_lambda, effort_filter=effort_filter)
    if not isinstance(effort_filter, str):
        effort_filter = [float(t) for t in effort_filter]
    if cross_feed is not None:
        if not isinstance(cross_feed, CrossFeedCap):
            raise ValueError(f"the cross-feed cap must be a CrossFeedCap, not {cross_feed!r}")
        tolerance = check_cross_feed_tolerance(cross_feed_tolerance)
        within = {"corrector": filters, "linear baseline": baseline_filters}
        if matched_linear is not None:
            within["matched linear filters"] = matched_linear
        try:
            _check_within_cap(within, cross_feed, tolerance, "the bundle")
        except FreezeRefused as problem:
            raise ValueError(str(problem)) from None

    corrector_raw = _corrector_bytes(corrector)
    files = {
        "linear_baseline": {"file": LINEAR_BASELINE_FILE, "sha256": _sha256(baseline_raw)},
        "corrector": {"file": CORRECTOR_FILE, "sha256": _sha256(corrector_raw)},
        "matched_linear": None
        if matched_raw is None
        else {"file": MATCHED_LINEAR_FILE, "sha256": _sha256(matched_raw)},
    }
    configuration = {
        "format": FORMAT,
        "version": FORMAT_VERSION,
        "files": files,
        "sample_rate": filters.sample_rate,
        "effective_lookahead": {
            "samples": filters.lookahead,
            "ms": filters.lookahead_ms,
        },
        "lookback": filters.lookback,
        "alignment": list(filters.alignment),
        "model": {
            "kind": settings["kind"],
            "context_samples": settings["context_samples"],
            "options": settings["options"],
            "architecture": corrector.residual.architecture,
        },
        "weights": SHARED,
        "speaker_gains": list(corrector.speaker_gains),
        "recent_power": {
            "time_constant_s": corrector.power_time_constant_s,
            "reset": RECENT_POWER_RESET,
        },
        "joint_module": None,
        "caps": {
            "cross_feed": _cap_fields(cross_feed, cross_feed_tolerance),
            "boost": {"effort_lambda": float(effort_lambda), "effort_filter": effort_filter},
        },
        "linear_comparator": linear_comparator,
        "baseline_sha256": corrector.baseline_sha256,
    }
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / LINEAR_BASELINE_FILE).write_bytes(baseline_raw)
    (folder / CORRECTOR_FILE).write_bytes(corrector_raw)
    if matched_raw is not None:
        (folder / MATCHED_LINEAR_FILE).write_bytes(matched_raw)
    (folder / CONFIGURATION_FILE).write_text(json.dumps(configuration, indent=2) + "\n")
    return folder


def _unmatched(matched: LinearFilters, filters: LinearFilters, name: str) -> str | None:
    """What keeps `matched` from being matched to the corrector's `filters`:
    its sample rate and lookahead must be theirs."""
    if (matched.sample_rate, matched.lookahead) != (filters.sample_rate, filters.lookahead):
        return (
            f"{name} are at {matched.sample_rate} Hz with a lookahead of {matched.lookahead} "
            f"samples; the corrector's are {filters.sample_rate} Hz and {filters.lookahead}"
        )
    return None


def load_frozen_corrector(path: str | os.PathLike) -> FrozenCorrector:
    """Read the freeze bundle in the folder `path` and give back its
    corrector and linear comparator (`FrozenCorrector`).

    Every component's SHA-256 is checked against `configuration.json`, and
    the bundle is refused (`FreezeRefused`) for a missing file, a hash that
    differs, a configuration it does not know (format, version, a missing or
    malformed field), or a component it cannot load: an npz that is not the
    linear filters' plain arrays, a `corrector.pt` that is not plain float64
    tensors fitting the configured model, a split network or a joint module
    (not built), timing, gains or a frozen baseline that disagree with the
    configuration, and linear filters beyond the recorded cross-feed cap.
    Nothing is run on the corrector until it has passed every check."""
    folder = Path(path)
    where = str(folder)
    configuration_path = folder / CONFIGURATION_FILE
    if not configuration_path.is_file():
        raise _refuse(where, f"there is no {CONFIGURATION_FILE}")
    try:
        configuration = json.loads(configuration_path.read_text())
    except (ValueError, UnicodeDecodeError) as error:
        raise _refuse(where, f"{CONFIGURATION_FILE} is not JSON: {error}") from None
    if not isinstance(configuration, dict):
        raise _refuse(where, f"{CONFIGURATION_FILE} must hold one table")
    _check_configuration(configuration, where)

    raws = {}
    for key, entry in configuration["files"].items():
        if entry is None:
            continue
        file = folder / entry["file"]
        if not file.is_file():
            raise _refuse(where, f"there is no {entry['file']} (the {key.replace('_', ' ')})")
        raw = file.read_bytes()
        if _sha256(raw) != entry["sha256"]:
            raise _refuse(
                where,
                f"{entry['file']} does not match its sha256 in {CONFIGURATION_FILE}: it is "
                f"{_sha256(raw)}, the configuration says {entry['sha256']}",
            )
        raws[key] = raw

    try:
        baseline = filters_from_npz(raws["linear_baseline"], where, LINEAR_BASELINE_FILE)
        matched = (
            filters_from_npz(raws["matched_linear"], where, MATCHED_LINEAR_FILE)
            if "matched_linear" in raws
            else None
        )
    except BundleRefused as problem:
        raise FreezeRefused(str(problem)) from None
    corrector = _corrector_from(raws["corrector"], configuration, where)
    filters = corrector.linear_filters()
    if baseline.sample_rate != configuration["sample_rate"]:
        raise _refuse(
            where,
            f"{LINEAR_BASELINE_FILE} is at {baseline.sample_rate} Hz, the configuration says "
            f"{configuration['sample_rate']} Hz",
        )
    problem = None if matched is None else _unmatched(matched, filters, MATCHED_LINEAR_FILE)
    if problem:
        raise _refuse(where, problem)
    baseline_sha256 = configuration["baseline_sha256"]
    if (
        baseline_sha256 is not None
        and baseline_sha256 != configuration["files"]["linear_baseline"]["sha256"]
    ):
        raise _refuse(
            where,
            f"the corrector started from the frozen baseline {baseline_sha256}, but "
            f"{LINEAR_BASELINE_FILE} is another",
        )
    corrector.baseline_sha256 = baseline_sha256
    cap = configuration["caps"]["cross_feed"]
    if cap is not None:
        try:
            cap, tolerance = _cap_from(cap)
        except (TypeError, ValueError, ArithmeticError) as problem:
            raise _refuse(
                where, f"the cross-feed cap is not one this reader can build: {problem}"
            ) from None
        within = {"corrector": filters, "linear baseline": baseline}
        if matched is not None:
            within["matched linear filters"] = matched
        _check_within_cap(within, cap, tolerance, where)
    comparator = matched if configuration["linear_comparator"] == MATCHED_LINEAR else baseline
    return FrozenCorrector(
        corrector=corrector,
        linear_comparator=comparator,  # type: ignore[arg-type]
        linear_baseline=baseline,
        matched_linear=matched,
        configuration=configuration,
        folder=folder,
    )


def _whole(value: Any, least: int) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= least


def _number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def _check_configuration(configuration: dict, where: str) -> None:
    if configuration.get("format") != FORMAT:
        raise _refuse(where, f"the format is {configuration.get('format')!r}, not {FORMAT!r}")
    if configuration.get("version") != FORMAT_VERSION:
        raise _refuse(
            where,
            f"the version is {configuration.get('version')!r}; this reader takes {FORMAT_VERSION}",
        )
    files = configuration.get("files")
    if not isinstance(files, dict) or sorted(files) != sorted(FILES):
        raise _refuse(where, f"the configuration's files must name the components {sorted(FILES)}")
    for key, name in FILES.items():
        entry = files[key]
        if entry is None and key == "matched_linear":
            continue
        if not (
            isinstance(entry, dict)
            and entry.get("file") == name
            and _is_sha256(entry.get("sha256"))
        ):
            raise _refuse(
                where, f"the configuration's {key} must be {name!r} with its sha256, not {entry!r}"
            )
    if not _whole(configuration.get("sample_rate"), 1):
        raise _refuse(
            where,
            "the sample rate must be a whole number of Hz, not "
            f"{configuration.get('sample_rate')!r}",
        )
    lookahead = configuration.get("effective_lookahead")
    if not (
        isinstance(lookahead, dict)
        and sorted(lookahead) == ["ms", "samples"]
        and _whole(lookahead["samples"], 0)
        and _number(lookahead["ms"])
        and lookahead["ms"] == lookahead["samples"] * 1000 / configuration["sample_rate"]
    ):
        raise _refuse(
            where,
            f"the effective lookahead must give its samples and their milliseconds at the "
            f"sample rate, not {lookahead!r}",
        )
    if not _whole(configuration.get("lookback"), 0):
        raise _refuse(
            where,
            "the lookback must be a whole number of samples, not "
            f"{configuration.get('lookback')!r}",
        )
    alignment = configuration.get("alignment")
    if not (
        isinstance(alignment, list) and len(alignment) == 2 and all(_whole(d, 0) for d in alignment)
    ):
        raise _refuse(where, f"the alignment must be two delays in samples, not {alignment!r}")
    model = configuration.get("model")
    if not (
        isinstance(model, dict)
        and sorted(model) == ["architecture", "context_samples", "kind", "options"]
        and isinstance(model["kind"], str)
        and isinstance(model["architecture"], str)
        and isinstance(model["options"], dict)
        and (model["context_samples"] is None or _whole(model["context_samples"], 0))
    ):
        raise _refuse(
            where,
            "the model must give its kind, context_samples, options and architecture, "
            f"not {model!r}",
        )
    if model["kind"] not in RESIDUALS:
        raise _refuse(
            where,
            f"the model {model['kind']!r} is not one this reader can build ({sorted(RESIDUALS)})",
        )
    weights = configuration.get("weights")
    if weights not in WEIGHTS:
        raise _refuse(where, f"the weights must be one of {WEIGHTS}, not {weights!r}")
    if weights == SPLIT:
        raise _refuse(
            where,
            "the network is split (a copy per speaker, P-29): this reader loads shared "
            "weights only",
        )
    gains = configuration.get("speaker_gains")
    if not (
        isinstance(gains, list) and len(gains) == 2 and all(_number(g) and g > 0 for g in gains)
    ):
        raise _refuse(where, f"the speaker gains must be two numbers above 0, not {gains!r}")
    power = configuration.get("recent_power")
    if not (
        isinstance(power, dict)
        and sorted(power) == ["reset", "time_constant_s"]
        and _number(power["time_constant_s"])
        and power["time_constant_s"] > 0
    ):
        raise _refuse(
            where, f"the recent power must give its time constant and reset, not {power!r}"
        )
    if power["reset"] != RECENT_POWER_RESET:
        raise _refuse(
            where,
            f"the recent power's reset is {power['reset']!r}; this reader runs "
            f"{RECENT_POWER_RESET!r} only",
        )
    if "joint_module" not in configuration:
        raise _refuse(where, "the configuration must say whether there is a joint module")
    if configuration["joint_module"] is not None:
        raise _refuse(where, "the bundle holds a joint module (D-14): this reader cannot load one")
    caps = configuration.get("caps")
    if not (isinstance(caps, dict) and sorted(caps) == ["boost", "cross_feed"]):
        raise _refuse(where, "the caps must give the cross-feed cap and the boost cap")
    cross = caps["cross_feed"]
    keys = sorted(CROSS_FEED_FIELDS)
    if cross is not None and not (isinstance(cross, dict) and sorted(cross) == keys):
        raise _refuse(where, f"the cross-feed cap must be null or give {keys}, not {cross!r}")
    if cross is not None:
        if not (isinstance(cross["mode"], str) and cross["mode"] in MODES):
            raise _refuse(
                where, f"the cross-feed cap's mode must be one of {MODES}, not {cross['mode']!r}"
            )
        if not (cross["bass_cap_db"] is None or _number(cross["bass_cap_db"])):
            raise _refuse(
                where,
                "the cross-feed cap's bass_cap_db must be null or a finite number, not "
                f"{cross['bass_cap_db']!r}",
            )
        for field in CROSS_FEED_FIELDS:
            if field not in ("mode", "bass_cap_db") and not _number(cross[field]):
                raise _refuse(
                    where,
                    f"the cross-feed cap's {field} must be a finite number, not {cross[field]!r}",
                )
    boost = caps["boost"]
    try:
        if not (isinstance(boost, dict) and sorted(boost) == ["effort_filter", "effort_lambda"]):
            raise ValueError("give effort_lambda and effort_filter")
        if not _number(boost["effort_lambda"]):
            lam = boost["effort_lambda"]
            raise ValueError(f"effort_lambda must be a finite number, not {lam!r}")
        Objective(effort_lambda=boost["effort_lambda"], effort_filter=boost["effort_filter"])
    except (TypeError, ValueError) as problem:
        raise _refuse(where, f"the boost cap is not one this reader takes: {problem}") from None
    comparator = configuration.get("linear_comparator")
    if comparator not in COMPARATORS:
        raise _refuse(
            where, f"the linear comparator must be one of {COMPARATORS}, not {comparator!r}"
        )
    if comparator == MATCHED_LINEAR and files["matched_linear"] is None:
        raise _refuse(
            where, "the linear comparator is the matched linear filters, but there are none"
        )
    if "baseline_sha256" not in configuration or not (
        configuration["baseline_sha256"] is None or _is_sha256(configuration["baseline_sha256"])
    ):
        raise _refuse(where, "baseline_sha256 must be a SHA-256 or null")


def _corrector_from(raw: bytes, configuration: dict, where: str) -> Corrector:
    try:
        checkpoint = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    except Exception as error:  # noqa: BLE001 - torch raises many kinds for a bad file
        raise _refuse(
            where,
            f"{CORRECTOR_FILE} is not a file of plain tensors: {type(error).__name__}: {error}",
        ) from None
    if not (isinstance(checkpoint, dict) and sorted(checkpoint) == ["settings", "tensors"]):
        raise _refuse(where, f"{CORRECTOR_FILE} must hold the corrector's tensors and settings")
    state, held = checkpoint["tensors"], checkpoint["settings"]
    if not (
        isinstance(state, dict)
        and all(isinstance(k, str) and isinstance(v, torch.Tensor) for k, v in state.items())
    ):
        raise _refuse(where, f"{CORRECTOR_FILE} must hold one table of named tensors")
    wrong = sorted(k for k, v in state.items() if v.dtype != torch.float64)
    if wrong:
        raise _refuse(where, f"{CORRECTOR_FILE}'s tensors must be float64: {wrong} are not")
    model = configuration["model"]
    try:
        residual = build_residual(
            model["kind"], context_samples=model["context_samples"], model_options=model["options"]
        )
    except (TypeError, ValueError, RuntimeError, MemoryError) as problem:
        # torch raises RuntimeError (and Python MemoryError) for a model too
        # large to allocate, such as channels = 10**12.
        raise _refuse(where, f"the model cannot be built from its settings: {problem}") from None
    if residual.architecture != model["architecture"]:
        raise _refuse(
            where,
            f"the model's settings build {residual.architecture!r}, the configuration says "
            f"{model['architecture']!r}",
        )
    paths = {}
    for name in PATHS:
        taps = state.get(f"linear.{name}")
        if taps is None or taps.ndim != 1:
            raise _refuse(where, f"{CORRECTOR_FILE} must hold the {name} path as one row of taps")
        paths[name] = taps.numpy()
    try:
        filters = LinearFilters(
            **paths,
            lookahead=configuration["effective_lookahead"]["samples"],
            sample_rate=configuration["sample_rate"],
            alignment=tuple(configuration["alignment"]),
        )
        corrector = Corrector(
            filters,
            residual,
            tuple(configuration["speaker_gains"]),
            configuration["recent_power"]["time_constant_s"],
        )
        corrector.load_state_dict(state, strict=True)
    except (ValueError, RuntimeError) as problem:
        raise _refuse(
            where, f"{CORRECTOR_FILE} does not fit the configured corrector: {problem}"
        ) from None
    if held != _checkpoint_settings(corrector):
        raise _refuse(
            where,
            f"{CORRECTOR_FILE} was saved with {held}, the configuration says "
            f"{_checkpoint_settings(corrector)}",
        )
    if filters.lookback != configuration["lookback"]:
        raise _refuse(
            where,
            f"the corrector's lookback is {filters.lookback}, the configuration says "
            f"{configuration['lookback']}",
        )
    if list(corrector.speaker_gains) != configuration["speaker_gains"]:
        raise _refuse(
            where,
            f"the corrector's speaker gains are {list(corrector.speaker_gains)}, the "
            f"configuration says {configuration['speaker_gains']}",
        )
    return corrector
