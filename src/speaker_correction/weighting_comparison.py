"""The error-weighting comparison (Q-10, P-02, D-12): one small TCN corrector
trained with each error weighting, every result scored on every measure.

training.md, "How sensitive the result is": where the corrector can remove the
error completely, the weighting makes no difference. It matters only where the
corrector must trade one error against another: finite lookahead, mic positions
that disagree, and the effort penalty. So the comparison runs in such a setting
(the configuration's short lookahead and lookback, its effort penalty, several
training positions spread over the volume) and scores every fit at validation
positions it never trained at.

What every fit shares, so that only the objective differs:

- the generated listening volume, its speakers' distortion and bass roll-off,
  and the takes generated through it (`simulated_takes`), split by position
  (`portions.split_takes`): training positions T0 to T8, validation positions
  held out;
- the forward model, fitted once to the training takes (`fit_forward_model`);
- the training input: every training take's source played one after another,
  each followed by silence as long as the filter plus the room response, at
  every training position through the forward model (as Route A's baseline,
  `linear_baseline.fit_linear_baseline`, plays it);
- the target (`shared_target.TargetSettings`: first arrivals, one calibration
  gain, the bass roll-off) at one lookahead, the filters' lookback, the
  regularisation, the effort penalty and the training budget (steps and
  learning rates), and the residual (`build_residual("tcn", ...)` from one
  seed).

Each fit is the Route A procedure (P-05) under its own objective: the
regularised least-squares start (`simulation.fit_linear` on the forward model's
linear part) and the joint training (`joint_training.train_corrector`) both
minimise its weighted error plus the same effort penalty. The weightings are
built once, before any training, from published hearing data (D-12):

- `none`: the sample MSE, the baseline;
- `iso226`: the ISO 226:2003 equal-loudness filter at a synthetic listening
  level in phons, the configuration's (`weighting.iso226_weighting`); until the
  rig's level is calibrated, simulation supplies it;
- `erb`: relative error per ERB band, each active band counting equally
  (`loss.erb_weighting`), with the configured band floor.

Scoring. The training objectives are in different units, so no fit is judged
by its own training loss. Each fit, and the uncorrected input (`bypass`, a
reference), is scored on the same validation takes: each take's source through
the corrector, then through the simulator's volume and distortion at the take's
validation position (the forward model predicts only where it was fitted), and
against that take's own target. Every take gets every measure: the unweighted
waveform error, the ISO 226 weighted error, the relative ERB band error, and
the relative error in each ERB band. Differences between fits are matched: the
same take, position and level, in dB (fit over the one it is compared with).

Nothing here plays or records.
"""

import math
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy

from speaker_correction.forward_model import DriverOptions, fit_forward_model
from speaker_correction.joint_training import (
    Objective,
    apply_corrector,
    build_residual,
    initialize_corrector,
    train_corrector,
)
from speaker_correction.loss import FLOOR_DB, band_errors, erb_weighting, waveform_error
from speaker_correction.portions import split_takes
from speaker_correction.shared_target import (
    TargetSettings,
    synthetic_bass_rolloff,
    with_bass_rolloff,
)
from speaker_correction.simulated_takes import PositionGroups, generate_simulated_takes
from speaker_correction.simulation import (
    Room,
    SpeakerDistortion,
    apply_linear,
    fit_linear,
    generate_listening_volume,
    no_stereo_correction,
    simulate_room,
)
from speaker_correction.weighting import iso226_weighting

NAME = "error-weighting"
"""The experiment's name: its folder under `experiments/`."""

WEIGHTINGS = ("none", "iso226", "erb")
"""The objectives compared (Q-10): no weighting, ISO 226 and auditory bands."""

MEASURES = ("waveform", "iso226", "erb")
"""The scoring measures every fit gets: the unweighted waveform error and the
two weighted scores. The relative error in each ERB band is reported beside
them (`band_error_db`)."""

BYPASS = "bypass"
"""The reference scored beside the fits: the input sent straight to each
speaker, delayed by the lookahead."""


def compare_weightings(
    config: Mapping[str, Any],
    *,
    device: str = "cpu",
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Run the comparison the configuration describes (`config.toml` of
    `experiments/error-weighting/`, read as a mapping) and give its result:
    the `result.json` object, with `name`, `metrics` and what the run was."""
    rate = int(config["sample_rate"])
    seed = int(config["seed"])
    fits = tuple(config.get("weightings", WEIGHTINGS))
    unknown = [w for w in fits if w not in WEIGHTINGS]
    if unknown or not fits or len(set(fits)) != len(fits):
        raise ValueError(
            f"the weightings compared are some of {list(WEIGHTINGS)}, each once, not {list(fits)}"
        )
    corrector_settings = config["corrector"]
    training_settings = config["training"]
    lookahead_ms = float(corrector_settings["lookahead_ms"])
    lookback_ms = float(corrector_settings["lookback_ms"])
    effort_lambda = float(corrector_settings["effort_lambda"])

    # The weightings, fixed before anything is trained (D-12).
    phon = float(config["listening_level_phon"])
    floor_db = float(config.get("band_floor_db", FLOOR_DB))
    weightings: dict[str, Any] = {
        "none": "none",
        "iso226": iso226_weighting(rate, phon),
        "erb": erb_weighting(rate, floor_db),
    }
    bands = weightings["erb"]

    # The shared volume, speakers, takes and split.
    positions = config["positions"]
    training_positions = {p: tuple(xyz) for p, xyz in positions["training"].items()}
    validation_positions = {p: tuple(xyz) for p, xyz in positions["validation"].items()}
    long = tuple(positions["long"])
    groups = PositionGroups(
        long=long,
        short=tuple(p for p in training_positions if p not in long),
        held_out={p: "validation" for p in validation_positions},
    )
    volume_settings = config["volume"]
    rooms = generate_listening_volume(
        int(volume_settings["seed"]),
        positions={**training_positions, **validation_positions},
        speakers=2,
        sample_rate=rate,
        length_s=float(volume_settings["length_s"]),
        reflections=int(volume_settings["reflections"]),
    )
    speakers = config["speakers"]
    rolloff = synthetic_bass_rolloff(float(speakers["bass_rolloff_hz"]), rate)
    volume = with_bass_rolloff(rooms, rolloff)
    distortion = (
        SpeakerDistortion(tuple(speakers["distortion_left"])),
        SpeakerDistortion(tuple(speakers["distortion_right"])),
    )
    take_settings = config["takes"]
    takes = generate_simulated_takes(
        volume,
        distortion,
        sample_rate=rate,
        seed=seed,
        levels={name: float(rms) for name, rms in take_settings["levels"].items()},
        positions=groups,
        long_samples=int(take_settings["long_samples"]),
        short_samples=int(take_settings["short_samples"]),
    )
    split = split_takes(takes, portions=groups.reservations())
    log(
        f"{len(split.training)} training and {len(split.validation)} validation takes "
        f"at {rate} Hz; training positions {list(training_positions)}, validation "
        f"positions {list(validation_positions)}"
    )

    # The shared forward model, training input and target.
    model_settings = config["forward_model"]
    forward_model = fit_forward_model(
        split,
        room_taps=int(model_settings["room_taps"]),
        driver_options=DriverOptions(order=int(model_settings["driver_order"])),
        iterations=int(model_settings.get("iterations", 100)),
    )
    log(f"forward model drivers: {[d.coefficients for d in forward_model.drivers]}")
    fitted = forward_model.positions
    targets = TargetSettings(volume=volume, bass_rolloff=rolloff)
    taps = round(lookahead_ms * rate / 1000) + round(lookback_ms * rate / 1000) + 1
    gap = taps + int(model_settings["room_taps"])
    x = numpy.concatenate(
        [part for take in split.training for part in (take.x, numpy.zeros((2, gap)))], axis=1
    )
    wanted = targets.build(x, lookahead_ms=lookahead_ms, positions=fitted)
    model_volume = {
        position: tuple(
            Room(
                impulse_response=forward_model.room_responses[position][speaker],
                travel_delay=wanted.arrivals[position][speaker],
                sample_rate=rate,
            )
            for speaker in range(2)
        )
        for position in fitted
    }
    residual = build_residual(
        "tcn",
        context_samples=int(corrector_settings["context_samples"]),
        model_options={"channels": int(corrector_settings["channels"])},
        seed=int(corrector_settings["residual_seed"]),
    )

    # One fit per weighting: the least-squares start, then joint training.
    correctors = {}
    training = {}
    for fit in fits:
        weighting = weightings[fit]
        began = time.perf_counter()
        start = fit_linear(
            model_volume,
            x,
            lookback_ms=lookback_ms,
            lookahead_ms=lookahead_ms,
            sample_rate_hz=rate,
            linear_regularization=float(corrector_settings["linear_regularization"]),
            weighting=weighting,
            effort_lambda=effort_lambda,
            positions=fitted,
            target=wanted,
        )
        fitted_at = time.perf_counter()
        run = train_corrector(
            initialize_corrector(start, residual=residual),
            forward_model,
            x,
            wanted,
            steps=int(training_settings["steps"]),
            seed=seed,
            objective=Objective(weighting=weighting, effort_lambda=effort_lambda),
            linear_learning_rate=float(training_settings["linear_learning_rate"]),
            residual_learning_rate=float(training_settings["residual_learning_rate"]),
            gain_learning_rate=float(training_settings["gain_learning_rate"]),
            device=device,
        )
        trained_at = time.perf_counter()
        correctors[fit] = run.corrector
        profile = run.profile
        training[fit] = {
            "loss_start": run.losses[0],
            "loss_end": run.losses[-1],
            "speaker_gains": list(run.corrector.speaker_gains),
            "architecture": profile.architecture,
            "effective_context": profile.effective_context,
            "parameters": profile.parameters,
            "seconds_per_training_step": profile.seconds_per_training_step,
            "device": profile.device,
            "seconds_least_squares_start": fitted_at - began,
            "seconds_training": trained_at - fitted_at,
        }
        log(
            f"{fit}: training loss {run.losses[0]:.4g} -> {run.losses[-1]:.4g} in "
            f"{len(run.losses) - 1} steps (start {fitted_at - began:.1f} s, training "
            f"{trained_at - fitted_at:.1f} s)"
        )

    # Every fit, and the bypass, on the same validation takes and measures.
    bypass = no_stereo_correction(wanted.lookahead)
    drives: dict[str, Callable[[numpy.ndarray], numpy.ndarray]] = {
        fit: (lambda source, corrector=correctors[fit]: apply_corrector(source, corrector))
        for fit in fits
    }
    drives[BYPASS] = lambda source: apply_linear(source, bypass)
    scored = (*fits, BYPASS)
    measures = {"waveform": "none", "iso226": weightings["iso226"], "erb": bands}
    per_take: list[dict[str, Any]] = []
    for take in split.validation:
        source = numpy.asarray(take.x, dtype=numpy.float64)
        own = targets.build(source, lookahead_ms=lookahead_ms, positions=[take.position])
        target = own.at(take.position)
        errors: dict[str, dict[str, float]] = {}
        by_band: dict[str, numpy.ndarray] = {}
        for name in scored:
            mic = simulate_room(drives[name](source), volume, distortion, [take.position])[
                take.position
            ]
            errors[name] = {
                measure: float(waveform_error(mic, target, weighting))
                for measure, weighting in measures.items()
            }
            by_band[name] = band_errors(mic, target, bands)
        per_take.append(
            {
                "take_id": take.take_id,
                "position": take.position,
                "level": take.level,
                "kind": take.kind,
                "errors": errors,
                "band_errors": by_band,
            }
        )
    metrics = _metrics(per_take, fits, scored, bands.centres_hz)
    log(f"comparison matrix (dB): {metrics['matrix_db']}")
    return {
        "name": NAME,
        "metrics": metrics,
        "setting": {
            "sample_rate": rate,
            "weightings": list(fits),
            "listening_level_phon": phon,
            "iso226_taps": int(weightings["iso226"].size),
            "erb_bands": int(bands.centres_hz.size),
            "band_floor_db": floor_db,
            "lookahead_samples": wanted.lookahead,
            "filter_taps": taps,
            "effort_lambda": effort_lambda,
            "training_positions": list(fitted),
            "validation_positions": list(validation_positions),
            "training_takes": len(split.training),
            "validation_takes": len(split.validation),
            "training_frames": int(x.shape[1]),
            "forward_model_drivers": [list(d.coefficients) for d in forward_model.drivers],
            "device": str(device),
        },
        "training": training,
        "takes": [
            {
                **{k: take[k] for k in ("take_id", "position", "level", "kind")},
                "errors": take["errors"],
            }
            for take in per_take
        ],
    }


def _db(ratio: float) -> float:
    return 10.0 * math.log10(ratio)


def _metrics(
    per_take: Sequence[dict[str, Any]],
    fits: Sequence[str],
    scored: Sequence[str],
    centres_hz: numpy.ndarray,
) -> dict[str, Any]:
    """The comparison matrix, each fit's error by validation position and by
    band, and the matched differences between fits, from every take's scores."""
    if not per_take:
        raise ValueError("no validation take was scored: the comparison needs at least one")
    positions = sorted({take["position"] for take in per_take})
    matrix = {
        name: {m: float(numpy.mean([t["errors"][name][m] for t in per_take])) for m in MEASURES}
        for name in scored
    }
    by_position = {
        name: {
            position: {
                m: float(
                    numpy.mean(
                        [t["errors"][name][m] for t in per_take if t["position"] == position]
                    )
                )
                for m in MEASURES
            }
            for position in positions
        }
        for name in scored
    }
    pairs = [(a, b) for i, b in enumerate(fits) for a in fits[i + 1 :]]
    differences = {}
    for a, b in pairs:
        differences[f"{a} - {b}"] = {
            position: {
                m: _summary(
                    [
                        _db(t["errors"][a][m] / t["errors"][b][m])
                        for t in per_take
                        if t["position"] == position
                    ]
                )
                for m in MEASURES
            }
            for position in positions
        }
    band_error_db: dict[str, Any] = {"centres_hz": [float(c) for c in centres_hz]}
    for name in scored:
        stacked = numpy.stack([t["band_errors"][name] for t in per_take])
        with numpy.errstate(invalid="ignore"):
            counted = numpy.isfinite(stacked).any(axis=0)
        means = numpy.full(stacked.shape[1], numpy.nan)
        means[counted] = numpy.nanmean(stacked[:, counted], axis=0)
        band_error_db[name] = [_db(float(v)) if math.isfinite(v) and v > 0 else None for v in means]
    takes = {name: [t["take_id"] for t in per_take] for name in scored}
    return {
        "fits": list(fits),
        "references": [BYPASS],
        "measures": list(MEASURES),
        "matrix": matrix,
        "matrix_db": {name: {m: _db(v) for m, v in row.items()} for name, row in matrix.items()},
        "by_position_db": {
            name: {p: {m: _db(v) for m, v in row.items()} for p, row in rows.items()}
            for name, rows in by_position.items()
        },
        "differences_db": differences,
        "band_error_db": band_error_db,
        "scored_takes": takes,
        "same_takes": all(ids == takes[scored[0]] for ids in takes.values()),
    }


def _summary(values: Sequence[float]) -> dict[str, float | int]:
    """Matched differences at one position: their mean, smallest and largest
    in dB, and how many takes they pair."""
    return {
        "mean": float(numpy.mean(values)),
        "min": float(numpy.min(values)),
        "max": float(numpy.max(values)),
        "takes": len(values),
    }
