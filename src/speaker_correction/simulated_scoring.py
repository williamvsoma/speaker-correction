"""Scoring correctors on the true simulator, with total error and distortion
kept apart (P-09, P-37, D-15; risks.md, 1).

`score_simulated_corrector` plays each held-out generated take's source
through every method (bypass, the linear-only baseline, a trained corrector),
then through the simulated speakers and rooms that made the take, not through
the fitted forward model. For each method and take it keeps two numbers:

- `total_error`: the `waveform_error` of the simulated mic signal against the
  common stereo target (P-33), one target per take, built once from the take's
  source at the methods' one lookahead, so matched methods are scored on the
  same samples;
- `nonlinear_energy`: the mean square of the known nonlinear contribution at
  the mic for that method's drives (`simulation.simulated_distortion`, summed
  over the speakers), unweighted.

A corrector's neural part does not stop the speakers distorting: it
pre-distorts the drive so that the two cancel at the mic. So each row also
holds `remaining_energy`, the energy at the mic of the speakers' nonlinear
contribution plus the method's neural correction (the corrector's drive less
its own linear filters' drive), both through the rooms. A neural gain on
distortion shows as a `remaining_energy` below the linear baseline's, and the
project's question is answered only where `total_error` does not rise with it
(D-15). On the purely linear control (`generate_simulated_takes(...,
purely_linear=True)`) the takes carry linear speakers, so `nonlinear_energy`
is exactly 0 and any neural gain in `total_error` over the linear baseline
shows a fault in the method (P-37).

The truth each take is scored with is the distortion it was generated with
(`SimulatedTake.speaker_distortion`); the take's own mic samples are checked
against the given volume, so a take is never scored in rooms it was not made in.

Nothing here plays or records.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy

from speaker_correction.loss import Weighting, waveform_error
from speaker_correction.shared_target import TargetSettings
from speaker_correction.simulated_takes import SimulatedTake
from speaker_correction.simulation import (
    LinearFilters,
    Volume,
    _positions,
    _two_rooms,
    apply_linear,
    simulate_room,
    simulated_distortion,
)

TRUTH_TOLERANCE = 1e-9
"""How far, relative to its largest sample, a take's mic samples may be from
the simulator's for the given volume before the volume is refused as not the
one the take was made in."""


@dataclass(frozen=True)
class SimulatedScore:
    """One method on one take: which take (`take_id`, `excerpt`, drive `level`
    and `position`, as the take manifest names them), its `total_error`
    against the common target and the `nonlinear_energy` of the known
    nonlinear contribution at the mic. `remaining_energy` is the energy of
    that contribution plus the method's neural correction, both through the
    rooms: what the neural part leaves of the distortion when it cancels it by
    pre-distorting the drive. It equals `nonlinear_energy` for linear filters;
    on the purely linear control it is the neural correction's own energy at
    the mic."""

    method: str
    take_id: str
    excerpt: str
    level: str
    position: str
    total_error: float
    nonlinear_energy: float
    remaining_energy: float


@dataclass(frozen=True)
class SimulatedScores:
    """Every method's `SimulatedScore` on every take (`rows`, take by take in
    the order given, each take's methods in the order given), and the one
    `lookahead` in samples the methods and the target share."""

    rows: tuple[SimulatedScore, ...]
    lookahead: int

    def of(self, method: str) -> tuple[SimulatedScore, ...]:
        """The rows of one method, in the takes' order."""
        rows = tuple(row for row in self.rows if row.method == method)
        if not rows:
            raise ValueError(f"no method {method!r} was scored")
        return rows

    def mean_total_error(self, method: str) -> float:
        """The method's total error, the mean over takes."""
        return float(numpy.mean([row.total_error for row in self.of(method)]))

    def mean_nonlinear_energy(self, method: str) -> float:
        """The method's nonlinear contribution energy, the mean over takes."""
        return float(numpy.mean([row.nonlinear_energy for row in self.of(method)]))

    def mean_remaining_energy(self, method: str) -> float:
        """The method's remaining distortion energy, the mean over takes."""
        return float(numpy.mean([row.remaining_energy for row in self.of(method)]))


def _drives(method: Any, x: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray]:
    """The two drives a method sends for the source `x`, and the neural
    correction in them (zero for linear filters)."""
    if isinstance(method, LinearFilters):
        drives = apply_linear(x, method)
        return drives, numpy.zeros_like(drives)
    # Imported here: the package does not import torch for NumPy callers.
    from speaker_correction.joint_training import Corrector, apply_corrector

    if isinstance(method, Corrector):
        drives = apply_corrector(x, method)
        return drives, drives - apply_linear(x, method.linear_filters())
    raise ValueError(
        f"a method is LinearFilters or a Corrector from initialize_corrector, not "
        f"{type(method).__name__}"
    )


def _check_truth(take: Any, rooms: tuple) -> tuple:
    if not isinstance(take, SimulatedTake):
        raise ValueError(
            f"take {getattr(take, 'take_id', take)!r} is not a generated SimulatedTake: "
            "only a simulated take has a known truth to score on"
        )
    truth = take.speaker_distortion
    if truth is None:
        raise ValueError(
            f"take {take.take_id!r} does not carry the speaker distortion it was "
            "generated with, so its nonlinear contribution is not known"
        )
    made = numpy.asarray(simulate_room(take.x, rooms, truth))
    scale = max(float(numpy.max(numpy.abs(take.y))), numpy.finfo(float).tiny)
    if float(numpy.max(numpy.abs(made - take.y))) > TRUTH_TOLERANCE * scale:
        raise ValueError(
            f"take {take.take_id!r} at {take.position} was not made in the rooms given "
            "there: this is not the volume it was generated in"
        )
    return truth


def score_simulated_corrector(
    takes: Sequence[Any],
    volume: Volume,
    methods: Mapping[str, Any],
    target: TargetSettings,
    *,
    weighting: Weighting = "none",
) -> SimulatedScores:
    """Score every method on every generated take on the true simulator.

    `takes` are `SimulatedTake`s from `generate_simulated_takes`, the portion
    the caller scores (validation while developing, D-31); `volume` the
    listening volume they were generated in, which holds every position, the
    held-out ones too. `methods` maps each method's name to its
    `LinearFilters` (bypass, the linear-only baseline) or its trained
    `Corrector`. All must share one lookahead and the takes' sample rate, so
    they are matched: each take has one target, built by `target` (a
    `shared_target.TargetSettings`) from its own source at its own position.

    Each method's drives go through the take's own simulated speakers, with
    the distortion the take was made with, and its position's rooms. The
    total error is `waveform_error(mic, target, weighting)`; the nonlinear
    energy is the mean square of the speakers' known nonlinear contribution
    at the mic (`simulated_distortion`), exactly 0 on the purely linear
    control.
    """
    if not methods:
        raise ValueError("give at least one method to score")
    takes = list(takes)
    if not takes:
        raise ValueError("give at least one take to score")
    lookaheads = {name: method.lookahead for name, method in methods.items()}
    if len(set(lookaheads.values())) != 1:
        raise ValueError(
            f"matched methods share one lookahead, so one target: the methods' are {lookaheads}"
        )
    lookahead = next(iter(lookaheads.values()))
    rates = {take.sample_rate for take in takes}
    if len(rates) != 1:
        raise ValueError(f"the takes' sample rates differ: {sorted(rates)} Hz")
    rate = rates.pop()
    for name, method in methods.items():
        if method.sample_rate is not None and method.sample_rate != rate:
            raise ValueError(
                f"method {name!r} is at {method.sample_rate} Hz and the takes at {rate} Hz"
            )
    chosen = _positions(volume, sorted({take.position for take in takes}))
    if chosen is None:
        raise ValueError("give the rooms by position: a mapping from position ID to its rooms")
    lookahead_ms = lookahead * 1000 / rate

    rows = []
    for take in takes:
        rooms = _two_rooms(chosen[take.position])
        truth = _check_truth(take, rooms)
        x = numpy.asarray(take.x, dtype=numpy.float64)
        wanted = target.build(x, lookahead_ms=lookahead_ms, positions=[take.position])
        if wanted.lookahead != lookahead or wanted.sample_rate != rate:
            raise ValueError(
                f"the target is at {wanted.sample_rate} Hz with a lookahead of "
                f"{wanted.lookahead} samples, the methods at {rate} Hz and {lookahead}"
            )
        for name, method in methods.items():
            drives, neural = _drives(method, x)
            mic = simulate_room(drives, rooms, truth)
            nonlinear = numpy.zeros(x.shape[1])
            for drive, room, distortion in zip(drives, rooms, truth, strict=True):
                if distortion is not None:
                    nonlinear += simulated_distortion(drive, room, distortion)
            remaining = nonlinear + simulate_room(neural, rooms)
            rows.append(
                SimulatedScore(
                    method=name,
                    take_id=take.take_id,
                    excerpt=take.excerpt,
                    level=take.level,
                    position=take.position,
                    total_error=waveform_error(mic, wanted.at(take.position), weighting),
                    nonlinear_energy=float(numpy.mean(nonlinear**2)),
                    remaining_energy=float(numpy.mean(remaining**2)),
                )
            )
    return SimulatedScores(rows=tuple(rows), lookahead=lookahead)
