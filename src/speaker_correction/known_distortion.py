"""The known-distortion run (P-09, P-03, P-05, P-32, D-04): Route A's positive
control on simulated speakers with planted distortion.

The whole pipeline, in the order a real run takes it, on one generated
listening volume whose speakers carry a known polynomial distortion and a
shared bass roll-off:

1. Takes are generated to the recording plan (`simulated_takes`) and split by
   position (`portions.split_takes`): the configuration's training positions,
   its validation positions and its locked test positions.
2. Alignment comes first (D-05): each training position's first arrivals are
   read from its solo sweeps (`alignment.estimate_arrival_times`), set beside
   the arrivals planted in the simulator, and the speakers are aligned at the
   reference position (`alignment.align_speakers`). The training target uses
   the recovered arrivals; scoring on the simulator uses the planted ones.
3. The forward model is fitted to the training takes (`fit_forward_model`).
4. The joint corrector starts at the regularised least-squares fit to the
   model's linear part, with the alignment, and a small TCN with zero
   correction (`initialize_corrector`, P-05). Its drive is checked against
   the least-squares filters' drive, sample for sample, before training. The
   objective (the weighted waveform error against the common target, P-33,
   plus the effort penalty on the speaker drive, P-01) is computed on that
   aligned start and checked against the first loss training measures. Both
   parts then train together through the frozen model (`train_corrector`,
   D-04), and the loss terms are recorded before and after.
5. The linear-only baseline is fitted on its own and tuned on validation
   (`linear_baseline.tune_linear_baseline`, P-32): same forward model, same
   lookahead (the delay limit), same effort penalty, regularisation and
   alignment.
6. On fresh excerpts, generated after training, at the modelled positions,
   each method's error predicted by the forward model is set beside its error
   on the simulator's truth, and the joint corrector's improvement over its
   start and over bypass compared both ways (Q-11 in simulation).
7. Bypass, linear and joint are scored on the validation takes on the
   simulator's truth; the choices are then frozen and the locked test opened
   once (`portions.open_locked_test`, D-31), every method scored on the same
   takes (P-39). Each take's total waveform error is kept with its excerpt,
   level and position, so the methods are paired.

The distortion is reported in two numbers per method and take
(`simulated_scoring`): the planted nonlinear contribution, what the speakers'
known distortion adds at the mic for that method's drive; and the distortion
remaining, the mic signal less the distortion-free simulated response to the
method's own linear drive. A neural residual that pre-distorts the drive
leaves the first as large as before but can bring the second down: the
speakers still distort, and the sound at the mic no longer shows it.

Everything runs on the job runner's `device`; the least-squares fits and the
scoring are NumPy on the CPU. Nothing here plays or records.
"""

import math
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy
import scipy.fft
import torch

from speaker_correction.alignment import align_speakers, estimate_arrival_times
from speaker_correction.forward_model import (
    DriverOptions,
    ForwardModel,
    fit_forward_model,
    predict_mics,
)
from speaker_correction.joint_training import (
    Corrector,
    Objective,
    apply_corrector,
    build_residual,
    initialize_corrector,
    train_corrector,
)
from speaker_correction.linear_baseline import search_grid, tune_linear_baseline
from speaker_correction.loss import FLOOR_DB, effort_penalty, erb_weighting, waveform_error
from speaker_correction.portions import FrozenChoices, open_locked_test, split_takes
from speaker_correction.shared_target import (
    Target,
    TargetSettings,
    synthetic_bass_rolloff,
    with_bass_rolloff,
)
from speaker_correction.simulated_scoring import SimulatedScores, score_simulated_corrector
from speaker_correction.simulated_takes import (
    LOWEST_HZ,
    SWEEP,
    PositionGroups,
    generate_simulated_takes,
    music_like,
)
from speaker_correction.simulation import (
    LinearFilters,
    Room,
    SpeakerDistortion,
    apply_linear,
    fit_linear,
    generate_listening_volume,
    no_stereo_correction,
    simulate_room,
)

NAME = "known-distortion"
"""The experiment's name: its folder under `experiments/`."""

METHODS = ("bypass", "linear", "joint")
"""The methods scored on validation and on the locked batch: the input sent
straight to each speaker, the linear-only baseline and the joint corrector."""

FRESH_METHODS = ("bypass", "start", "linear", "joint")
"""The drives compared on the fresh excerpts: the three methods and the joint
corrector's own start, the aligned least-squares fit."""

PAIRS = (("joint", "linear"), ("joint", "bypass"), ("linear", "bypass"))
"""The paired differences reported on the locked batch."""

START_TOLERANCE = 1e-9
"""How far, relative to the drive's largest sample, the torch path of the
corrector's starting drive may be from `apply_linear`'s (FFT rounding)."""

OBJECTIVE_TOLERANCE = 1e-9
"""How far, relative to it, the NumPy objective on the start may be from the
first loss training measures before the run stops."""


def run_known_distortion(
    config: Mapping[str, Any],
    *,
    device: str = "cpu",
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Run the known-distortion experiment the configuration describes
    (`config.toml` of `experiments/known-distortion/`, read as a mapping) and
    give its result: the `result.json` object, with `name`, `metrics`, the
    `workload` and the `order` its stages ran in."""
    order: list[str] = []
    rate = int(config["sample_rate"])
    seed = int(config["seed"])
    corrector_settings = config["corrector"]
    training_settings = config["training"]
    lookahead_ms = float(corrector_settings["lookahead_ms"])
    lookback_ms = float(corrector_settings["lookback_ms"])
    effort_lambda = float(corrector_settings["effort_lambda"])
    regularization = float(corrector_settings["linear_regularization"])
    weighting_name = str(config.get("weighting", "none"))
    weighting = _weighting(weighting_name, rate, config)
    objective = Objective(weighting=weighting, effort_lambda=effort_lambda)

    # 1. The volume, its planted speakers, the takes and their split.
    positions = config["positions"]
    training_positions = {p: tuple(xyz) for p, xyz in positions["training"].items()}
    validation_positions = {p: tuple(xyz) for p, xyz in positions["validation"].items()}
    locked_positions = {p: tuple(xyz) for p, xyz in positions["locked_test"].items()}
    long = tuple(positions["long"])
    groups = PositionGroups(
        long=long,
        short=tuple(p for p in training_positions if p not in long),
        held_out={
            **{p: "validation" for p in validation_positions},
            **{p: "locked_test" for p in locked_positions},
        },
    )
    volume_settings = config["volume"]
    room_taps = int(config["forward_model"]["room_taps"])
    room_frames = round(float(volume_settings["length_s"]) * rate)
    if room_taps < room_frames:
        raise ValueError(
            f"the forward model's {room_taps} room taps do not reach the simulated "
            f"response's {room_frames} samples: a model that cannot hold the direct "
            "sound and reflections predicts nothing a corrector can train on"
        )
    rooms = generate_listening_volume(
        int(volume_settings["seed"]),
        positions={**training_positions, **validation_positions, **locked_positions},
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
    levels = {name: float(rms) for name, rms in take_settings["levels"].items()}
    takes = generate_simulated_takes(
        volume,
        distortion,
        sample_rate=rate,
        seed=seed,
        levels=levels,
        positions=groups,
        long_samples=int(take_settings["long_samples"]),
        short_samples=int(take_settings["short_samples"]),
    )
    split = split_takes(takes, portions=groups.reservations())
    log(
        f"{len(split.training)} training, {len(split.validation)} validation and "
        f"{split.locked_test_count} locked takes at {rate} Hz"
    )
    order.append("takes")

    # 2. Alignment, before anything is fitted.
    reference = str(positions.get("reference", long[0]))
    if reference not in training_positions:
        raise ValueError(f"the reference position {reference!r} is not a training position")
    recovered = recovered_arrivals(split.training)
    planted = {p: tuple(room.travel_delay for room in volume[p]) for p in recovered}
    alignment = align_speakers(recovered, reference)
    arrivals = {
        "reference_position": reference,
        "alignment": list(alignment),
        "by_position": {
            p: {
                "planted": list(planted[p]),
                "recovered": list(recovered[p]),
                "difference": [r - q for r, q in zip(recovered[p], planted[p], strict=True)],
            }
            for p in recovered
        },
    }
    arrivals["largest_difference"] = max(
        abs(d) for found in arrivals["by_position"].values() for d in found["difference"]
    )
    log(f"arrivals recovered {recovered}, planted {planted}; alignment {alignment}")
    order.append("alignment")
    fit_target = TargetSettings(volume=volume, bass_rolloff=rolloff, arrival_times=recovered)
    truth_target = TargetSettings(volume=volume, bass_rolloff=rolloff)

    # 3. The forward model.
    model_settings = config["forward_model"]
    forward_model = fit_forward_model(
        split,
        room_taps=room_taps,
        driver_options=DriverOptions(order=int(model_settings["driver_order"])),
        iterations=int(model_settings.get("iterations", 100)),
    )
    fitted = forward_model.positions
    log(f"forward model drivers: {[d.coefficients for d in forward_model.drivers]}")
    order.append("forward_model")

    # 4. The aligned least-squares start, the objective on it, joint training.
    taps = round(lookahead_ms * rate / 1000) + round(lookback_ms * rate / 1000) + 1
    gap = taps + room_taps
    x = numpy.concatenate(
        [part for take in split.training for part in (take.x, numpy.zeros((2, gap)))], axis=1
    )
    wanted = fit_target.build(x, lookahead_ms=lookahead_ms, positions=fitted)
    began = time.perf_counter()
    start = fit_linear(
        _model_volume(forward_model, wanted),
        x,
        lookback_ms=lookback_ms,
        lookahead_ms=lookahead_ms,
        sample_rate_hz=rate,
        linear_regularization=regularization,
        weighting=weighting,
        effort_lambda=effort_lambda,
        positions=fitted,
        alignment=alignment,
        target=wanted,
    )
    seconds_start = time.perf_counter() - began
    residual = build_residual(
        "tcn",
        context_samples=int(corrector_settings["context_samples"]),
        model_options={"channels": int(corrector_settings["channels"])},
        seed=int(corrector_settings["residual_seed"]),
    )
    initial = initialize_corrector(start, residual=residual)
    start_check = _check_start(
        initial, start, next(iter(levels.values())) * _fresh_excerpts(config, rate)[0][1]
    )
    start_terms = loss_terms(initial, forward_model, x, wanted, objective)
    order.append("start")

    steps = int(training_settings["steps"])
    began = time.perf_counter()
    run = train_corrector(
        initial,
        forward_model,
        x,
        wanted,
        steps=steps,
        seed=seed,
        objective=objective,
        linear_learning_rate=float(training_settings["linear_learning_rate"]),
        residual_learning_rate=float(training_settings["residual_learning_rate"]),
        gain_learning_rate=float(training_settings["gain_learning_rate"]),
        profile_repeats=training_settings.get("profile_repeats"),
        device=device,
    )
    seconds_training = time.perf_counter() - began
    joint = run.corrector
    difference = abs(run.losses[0] - start_terms["total"])
    if difference > OBJECTIVE_TOLERANCE * abs(start_terms["total"]):
        raise RuntimeError(
            f"the objective on the aligned start is {start_terms['total']!r}, but "
            f"training measured {run.losses[0]!r} first"
        )
    final_terms = loss_terms(joint, forward_model, x, wanted, objective)
    log(
        f"joint training: loss {run.losses[0]:.4g} -> {run.losses[-1]:.4g} in {steps} steps "
        f"(start {seconds_start:.1f} s, training {seconds_training:.1f} s); waveform "
        f"{start_terms['waveform_error']:.4g} -> {final_terms['waveform_error']:.4g}, effort "
        f"{start_terms['effort_penalty']:.4g} -> {final_terms['effort_penalty']:.4g}"
    )
    order.append("joint_training")

    # 5. The linear-only baseline, tuned on validation under the same limits.
    baseline_settings = config["linear_baseline"]
    began = time.perf_counter()
    tuned = tune_linear_baseline(
        forward_model,
        split,
        split,
        fit_target,
        search=search_grid(
            lookbacks_ms=baseline_settings["lookbacks_ms"],
            lookaheads_ms=[lookahead_ms],
            smoothings=baseline_settings["smoothings"],
        ),
        max_lookahead_ms=lookahead_ms,
        weighting=weighting,
        effort_lambda=effort_lambda,
        linear_regularization=regularization,
        alignment=alignment,
        steps=int(baseline_settings["steps"]),
        learning_rate=float(baseline_settings["learning_rate"]),
    )
    seconds_baseline = time.perf_counter() - began
    linear = tuned.filters
    log(f"linear baseline: {tuned.setting} chosen in {seconds_baseline:.1f} s")
    order.append("linear_baseline")

    bypass = no_stereo_correction(wanted.lookahead)
    methods = {"bypass": bypass, "linear": linear, "joint": joint}

    # 6. Predicted against true improvement on fresh excerpts, modelled positions.
    fresh = _fresh_comparison(
        config,
        rate,
        {**methods, "start": start},
        forward_model,
        volume,
        distortion,
        fit_target,
        lookahead_ms,
        weighting,
        levels,
    )
    log(
        "fresh excerpts, joint over start (dB): predicted "
        f"{fresh['mean']['joint_over_start_db']['predicted']:.3g}, truth "
        f"{fresh['mean']['joint_over_start_db']['truth']:.3g}"
    )
    order.append("fresh")

    # 7. Validation on the simulator, then the choices frozen and the one
    # locked batch opened.
    validation_scores = score_simulated_corrector(
        split.validation, volume, methods, truth_target, weighting=weighting
    )
    validation = {
        "rows": paired_rows(validation_scores),
        "mean_total_error": {m: validation_scores.mean_total_error(m) for m in METHODS},
    }
    log(f"validation mean total error: {validation['mean_total_error']}")
    order.append("validation")
    frozen = FrozenChoices(
        methods=METHODS,
        record=(
            f"experiments/{NAME}/config.toml; linear baseline lookback "
            f"{tuned.setting.lookback_ms} ms, smoothing {tuned.setting.linear_smoothing}, "
            f"lookahead {lookahead_ms} ms; joint as configured, {steps} steps"
        ),
    )
    batch = open_locked_test(split, frozen_choices=frozen)
    locked_scores = score_simulated_corrector(
        batch.takes, volume, methods, truth_target, weighting=weighting
    )
    locked_rows = paired_rows(locked_scores)
    locked = {
        "rows": locked_rows,
        "mean_total_error": {m: locked_scores.mean_total_error(m) for m in METHODS},
        "mean_total_error_db": {m: _db(locked_scores.mean_total_error(m)) for m in METHODS},
        "paired_total_error_db": {
            f"{a} - {b}": _summary(
                [_db(r["total_error"][a] / r["total_error"][b]) for r in locked_rows]
            )
            for a, b in PAIRS
        },
        "distortion": distortion_by_method(locked_scores),
        "distortion_paired_db": {
            "joint - linear remaining": _summary(
                [
                    _db(r["remaining_energy"]["joint"] / r["remaining_energy"]["linear"])
                    for r in locked_rows
                ]
            )
        },
    }
    log(
        f"locked batch ({len(locked_rows)} takes): joint - linear "
        f"{locked['paired_total_error_db']['joint - linear']['mean']:.3g} dB total error; "
        f"distortion {locked['distortion']}"
    )
    order.append("locked_test")

    profile = run.profile
    workload = {
        "sample_rate": rate,
        "filter_taps": taps,
        "lookahead_samples": wanted.lookahead,
        "lookback_samples": taps - 1 - wanted.lookahead,
        "room_taps": room_taps,
        "context_samples": int(corrector_settings["context_samples"]),
        "effective_context": profile.effective_context,
        "architecture": profile.architecture,
        "parameters": profile.parameters,
        "training_positions": list(fitted),
        "validation_positions": list(validation_positions),
        "locked_test_positions": list(locked_positions),
        "batch_shape": [2, int(x.shape[1])],
        "batch": "the whole joined training input, one batch per update, every position",
        "training_steps": steps,
        "linear_baseline_settings": len(tuned.validation_scores),
        "linear_baseline_steps": int(baseline_settings["steps"]),
        "seconds_least_squares_start": seconds_start,
        "seconds_training": seconds_training,
        "seconds_per_training_step": profile.seconds_per_training_step,
        "seconds_linear_baseline": seconds_baseline,
        "device": str(device),
    }
    metrics = {
        "arrivals": arrivals,
        "objective": {
            "weighting": weighting_name,
            "effort_lambda": effort_lambda,
            "start": start_terms,
            "training_first_loss": run.losses[0],
        },
        "start": {**start_check, "alignment": list(start.alignment)},
        "training": {
            "initial": start_terms,
            "final": final_terms,
            "losses": list(run.losses),
            "speaker_gains": list(joint.speaker_gains),
            "architecture": profile.architecture,
        },
        "fresh": fresh,
        "linear_baseline": {
            "setting": _setting(tuned.setting),
            "validation_scores": [
                {**_setting(s), "score": v} for s, v in tuned.validation_scores.items()
            ],
            "effort_lambda": effort_lambda,
            "linear_regularization": regularization,
        },
        "validation": validation,
        "frozen_choices": {"methods": list(frozen.methods), "record": frozen.record},
        "locked_test": locked,
        "forward_model_drivers": [list(d.coefficients) for d in forward_model.drivers],
        "planted_distortion": [list(d.coefficients) for d in distortion],
    }
    return {"name": NAME, "metrics": metrics, "workload": workload, "order": order}


# The parts, each usable on its own.


def recovered_arrivals(takes: Sequence[Any]) -> dict[str, tuple[int, int]]:
    """Each position's first arrivals (left, right) from its solo sweeps
    (`estimate_arrival_times`): at each position among `takes`, the sweep
    through the left speaker alone and the one through the right, at the
    quietest level both were played at (the least distortion), each pair
    whitened first (`whitened`)."""
    sweeps: dict[str, dict[tuple[str, str], Any]] = {}
    for take in takes:
        if take.kind == SWEEP:
            sweeps.setdefault(take.position, {})[(take.level, take.passage)] = take
    found = {}
    for position, by_level in sweeps.items():
        both = [lv for lv, _ in by_level if (lv, "left") in by_level and (lv, "right") in by_level]
        if not both:
            continue
        level = min(both, key=lambda lv: float(numpy.std(by_level[(lv, "left")].x[0])))
        pairs = [
            whitened(
                by_level[(level, side)].x[speaker],
                by_level[(level, side)].y,
                by_level[(level, side)].sample_rate,
            )
            for speaker, side in enumerate(("left", "right"))
        ]
        found[position] = estimate_arrival_times([p for p, _ in pairs], [o for _, o in pairs])
    if not found:
        raise ValueError("no position has a solo sweep through each speaker")
    return found


def whitened(
    played: numpy.ndarray, observed: numpy.ndarray, sample_rate: int
) -> tuple[numpy.ndarray, numpy.ndarray]:
    """A solo take's played and recorded signals, both through one zero-phase
    filter that whitens the played signal over the sweep's band.

    `estimate_arrival_times` reads the room's response from the
    cross-correlation, which is that response only when the played signal's
    autocorrelation is a single peak. An exponential sweep's is not: its
    energy is in the bass, so the correlation spreads over tens of
    milliseconds and its first lag within 20 dB of the peak comes early (by 74
    samples at 48 kHz in this volume). Through the filter, which divides by the
    played signal's magnitude from 20 Hz to the sweep's top (0.45 of the
    sample rate, at most 20 kHz) with a cos² roll-off over the whole band so
    its own sidelobes stay low, the room is unchanged (it is linear) and the
    played signal's autocorrelation is one narrow peak. Both are given at
    twice the length, zero-padded, so nothing wraps around onto the response."""
    played = numpy.asarray(played, dtype=numpy.float64)
    observed = numpy.asarray(observed, dtype=numpy.float64)
    size = scipy.fft.next_fast_len(2 * played.size, real=True)
    spectrum = scipy.fft.rfft(played, size)
    hz = scipy.fft.rfftfreq(size, 1 / sample_rate)
    top = min(20_000.0, 0.45 * sample_rate)
    magnitude = numpy.abs(spectrum)
    band = (hz > LOWEST_HZ) & (hz < top) & (magnitude > 0)
    gain = numpy.zeros_like(magnitude)
    gain[band] = 1.0 / magnitude[band]
    gain *= numpy.cos(numpy.pi / 2 * numpy.clip(hz / top, 0.0, 1.0)) ** 2
    gain *= numpy.sin(numpy.pi / 2 * numpy.clip(hz / LOWEST_HZ - 1.0, 0.0, 1.0)) ** 2
    return (
        scipy.fft.irfft(spectrum * gain, size),
        scipy.fft.irfft(scipy.fft.rfft(observed, size) * gain, size),
    )


def loss_terms(
    corrector: Corrector,
    forward_model: ForwardModel,
    x: numpy.ndarray,
    target: Target,
    objective: Objective,
) -> dict[str, float]:
    """The objective's terms for the corrector on the input `x` through the
    forward model, at the target's positions: the weighted waveform error of
    the predicted mic signals against the common target, the effort penalty
    on the speaker drives, and their sum, the objective itself."""

    drives = apply_corrector(x, corrector)
    positions = tuple(target.samples)
    mics = predict_mics(forward_model, drives, positions)
    targets = {p: target.at(p) for p in positions}
    total = float(objective(mics, targets, drives))
    waveform = float(waveform_error(mics, targets, objective.weighting))
    effort = (
        float(effort_penalty(drives, objective.effort_lambda, objective.effort_filter))
        if objective.effort_lambda > 0
        else 0.0
    )
    return {"waveform_error": waveform, "effort_penalty": effort, "total": total}


def paired_rows(scores: SimulatedScores) -> list[dict[str, Any]]:
    """One row per take, keyed by its excerpt, level and position, holding
    every method's total error, planted nonlinear energy and remaining
    distortion energy."""
    rows: dict[str, dict[str, Any]] = {}
    for row in scores.rows:
        entry = rows.setdefault(
            row.take_id,
            {
                "take_id": row.take_id,
                "excerpt": row.excerpt,
                "level": row.level,
                "position": row.position,
                "total_error": {},
                "nonlinear_energy": {},
                "remaining_energy": {},
            },
        )
        entry["total_error"][row.method] = row.total_error
        entry["nonlinear_energy"][row.method] = row.nonlinear_energy
        entry["remaining_energy"][row.method] = row.remaining_energy
    return list(rows.values())


def distortion_by_method(scores: SimulatedScores) -> dict[str, dict[str, float]]:
    """Each method's two distortion numbers, the mean over takes, kept apart:
    `planted_nonlinear_energy`, the energy at the mic of what the speakers'
    known distortion adds for that method's drive; and `remaining_energy`,
    the energy of the mic signal less the distortion-free simulated response
    to the method's own linear drive. For linear filters the two are the
    same; a neural residual that cancels the distortion lowers only the
    second."""
    methods = list(dict.fromkeys(row.method for row in scores.rows))
    report = {}
    for method in methods:
        planted = scores.mean_nonlinear_energy(method)
        remaining = scores.mean_remaining_energy(method)
        report[method] = {
            "planted_nonlinear_energy": planted,
            "remaining_energy": remaining,
            "planted_nonlinear_db": _db(planted),
            "remaining_db": _db(remaining),
        }
    return report


# Helpers.


def _weighting(name: str, rate: int, config: Mapping[str, Any]) -> Any:
    if name == "none":
        return "none"
    if name == "erb":
        return erb_weighting(rate, float(config.get("band_floor_db", FLOOR_DB)))
    raise ValueError(f"the weighting is 'none' or 'erb', not {name!r}")


def _model_volume(forward_model: ForwardModel, target: Target) -> dict[str, tuple[Room, Room]]:
    """The forward model's linear part as rooms by fitted position."""
    return {
        position: tuple(
            Room(
                impulse_response=forward_model.room_responses[position][speaker],
                travel_delay=target.arrivals[position][speaker],
                sample_rate=forward_model.sample_rate,
            )
            for speaker in range(2)
        )
        for position in forward_model.positions
    }


def _check_start(
    corrector: Corrector, start: LinearFilters, probe: numpy.ndarray
) -> dict[str, float]:
    """The starting corrector's drive against the aligned least-squares
    filters' own, on a probe the fit never saw: by `apply_corrector` (exactly
    equal) and through the torch path training uses (within rounding)."""
    linear = apply_linear(probe, start)
    exact = float(numpy.max(numpy.abs(apply_corrector(probe, corrector) - linear)))
    with torch.no_grad():
        through = corrector(torch.from_numpy(probe)).numpy()
    rounding = float(numpy.max(numpy.abs(through - linear)))
    scale = max(float(numpy.max(numpy.abs(linear))), numpy.finfo(float).tiny)
    if exact != 0.0 or rounding > START_TOLERANCE * scale:
        raise RuntimeError(
            f"the joint corrector does not start at the aligned least-squares drive: "
            f"{exact:.3g} apart, {rounding:.3g} through torch"
        )
    return {
        "max_difference_from_least_squares": exact,
        "max_difference_from_least_squares_torch": rounding,
    }


def _fresh_excerpts(config: Mapping[str, Any], rate: int) -> list[tuple[str, numpy.ndarray]]:
    """Fresh ordinary stereo excerpts at unit RMS per channel, drawn from their
    own seed after the takes: no take plays them."""
    settings = config["fresh"]
    rng = numpy.random.default_rng(int(settings["seed"]))
    frames = int(settings["samples"])
    excerpts = []
    for index in range(int(settings["excerpts"])):
        mid, side = music_like(rng, frames, rate), music_like(rng, frames, rate)
        left, right = mid + 0.5 * side, mid - 0.5 * side
        unit = numpy.stack(
            [left / numpy.sqrt(numpy.mean(left**2)), right / numpy.sqrt(numpy.mean(right**2))]
        )
        excerpts.append((f"fresh-{index + 1}", unit))
    return excerpts


def _fresh_comparison(
    config: Mapping[str, Any],
    rate: int,
    methods: Mapping[str, Any],
    forward_model: ForwardModel,
    volume: Any,
    distortion: tuple[SpeakerDistortion, SpeakerDistortion],
    target: TargetSettings,
    lookahead_ms: float,
    weighting: Any,
    levels: Mapping[str, float],
) -> dict[str, Any]:
    """Each method's error on fresh excerpts at each modelled position and
    level, predicted by the forward model and on the simulator's truth,
    against the same target; and the joint corrector's improvement over its
    start and over bypass, both ways, in dB."""

    rows = []
    for excerpt, unit in _fresh_excerpts(config, rate):
        for level, rms in levels.items():
            x = rms * unit
            drives = {
                name: apply_corrector(x, m) if isinstance(m, Corrector) else apply_linear(x, m)
                for name, m in methods.items()
            }
            wanted = target.build(x, lookahead_ms=lookahead_ms, positions=forward_model.positions)
            for position in forward_model.positions:
                aim = wanted.at(position)
                predicted, truth = {}, {}
                for name in FRESH_METHODS:
                    u = drives[name]
                    predicted[name] = float(
                        waveform_error(
                            predict_mics(forward_model, u, [position])[position], aim, weighting
                        )
                    )
                    truth[name] = float(
                        waveform_error(
                            simulate_room(u, volume[position], distortion), aim, weighting
                        )
                    )
                rows.append(
                    {
                        "excerpt": excerpt,
                        "level": level,
                        "position": position,
                        "predicted": predicted,
                        "truth": truth,
                        "joint_over_start_db": {
                            "predicted": _db(predicted["joint"] / predicted["start"]),
                            "truth": _db(truth["joint"] / truth["start"]),
                        },
                        "joint_over_bypass_db": {
                            "predicted": _db(predicted["joint"] / predicted["bypass"]),
                            "truth": _db(truth["joint"] / truth["bypass"]),
                        },
                    }
                )
    mean = {
        name: {
            where: float(numpy.mean([r[name][where] for r in rows]))
            for where in ("predicted", "truth")
        }
        for name in ("joint_over_start_db", "joint_over_bypass_db")
    }
    return {"rows": rows, "mean": mean}


def _setting(setting: Any) -> dict[str, float]:
    return {
        "lookback_ms": setting.lookback_ms,
        "lookahead_ms": setting.lookahead_ms,
        "linear_smoothing": setting.linear_smoothing,
    }


def _db(ratio: float) -> float:
    return 10.0 * math.log10(ratio) if ratio > 0 else -math.inf


def _summary(values: Sequence[float]) -> dict[str, float | int]:
    """Paired differences in dB: their mean, smallest and largest, how many
    takes they pair and in how many the first method's error is lower."""
    return {
        "mean": float(numpy.mean(values)),
        "min": float(numpy.min(values)),
        "max": float(numpy.max(values)),
        "takes": len(values),
        "lower": int(sum(v < 0 for v in values)),
    }
