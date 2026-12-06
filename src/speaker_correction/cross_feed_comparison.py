"""The cross-feed sensitivity check in simulation (D-26, Q-05, P-23): strict,
loose and uncapped linear fits compared by mic error and by frequency.

cross-feed-cap.md, Sensitivity and decision: train with the strict cap, the
loose cap and no cap, with data, model and training settings matched; compare
mic error on validation data and the cross-path level by frequency in both
directions; in the uncapped run, see whether the optimiser puts cross-feed
above the upper limit (D-25). Beside these, one fit is repeated with a cap in
the bass as well (Q-05), and the error between 80 and about 250 Hz is compared
with and without the cap: the band that could reopen P-23.

What every fit shares, so that only the cap differs:

- the generated listening volume, its speakers' distortion and bass roll-off,
  and the takes generated through it (`simulated_takes`), split by position
  (`portions.split_takes`): training positions `[positions.training]`,
  validation positions `[positions.validation]`, held out;
- the forward model, fitted once to the training takes;
- the target (`shared_target.TargetSettings`), the lookahead, lookback,
  regularisation, effort penalty and training budget (steps, learning rate);
- the fit itself: Route A's linear-only baseline (`linear_baseline.
  fit_linear_baseline`) through the frozen forward model, from the
  least-squares start, with the cap's projection after every update. The
  uncapped fit is given no cap at all, so its cross paths are free at every
  frequency.

The cap presets come from the documented synthetic geometry (cross-feed-cap.md,
Why stop near 514 Hz?): `[geometry]`'s distance, cube and speaker angle give the
taper start and the upper limit (`cross_feed_cap.cross_feed_limits`), not the
generated volume.

Scoring. Every fit, and the uncorrected input (`bypass`, a reference), is
scored on the same validation takes on the simulator's truth: each take's source
through the filters, then through the simulated speakers and rooms at the
take's validation position, against the take's own target. Each take gets the
same two measures for every fit: `total`, the `waveform_error` (mean square of
the residual), and `band`, the mean square of the residual within `band_hz`
(80 to 250 Hz by default), both in the same units. Differences between fits
are paired on the take, in dB (one fit's error over the other's), and every
paired value is kept beside its mean, spread and extremes, so the size of a
difference can be set against its variation across takes.

Probing. Each fit's digital outputs are read with a left-only and a right-only
input (a unit impulse on one channel, long enough for the whole response): the
opposite output over the direct output by frequency, in both directions. A
capped fit is checked against its cap with the enforcement tolerance, at the
outputs (`|opposite| <= C |direct| + tolerance` on the probe's grid) and on the
filters (`cross_feed_constraint.cross_feed_excess` on the check grid). The
uncapped fit's response above the upper limit is reported for inspection.

Nothing here plays or records.
"""

import math
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy
import scipy.fft

from speaker_correction.cross_feed_cap import MODES, CrossFeedCap, cross_feed_cap
from speaker_correction.cross_feed_constraint import cross_feed_excess
from speaker_correction.forward_model import DriverOptions, fit_forward_model
from speaker_correction.linear_baseline import fit_linear_baseline
from speaker_correction.loss import waveform_error
from speaker_correction.portions import split_takes
from speaker_correction.shared_target import (
    TargetSettings,
    synthetic_bass_rolloff,
    with_bass_rolloff,
)
from speaker_correction.simulated_takes import PositionGroups, generate_simulated_takes
from speaker_correction.simulation import (
    PATHS,
    LinearFilters,
    SpeakerDistortion,
    apply_linear,
    generate_listening_volume,
    no_stereo_correction,
    simulate_room,
)

NAME = "cross-feed"
"""The experiment's name: its folder under `experiments/`."""

UNCAPPED = "none"
"""The fit with no cap: the cross paths free at every frequency."""

BYPASS = "bypass"
"""The reference scored beside the fits: each input to its own speaker,
delayed by the lookahead, nothing across."""

BASS_CAPPED = "+bass-cap"
"""The suffix of the Q-05 diagnostic's fit: a matched fit with a cap below the
bass edge too."""

MEASURES = ("total", "band")
"""Every take's two scores: the whole residual and the residual within the band."""

DIRECTIONS = {"left": (0, 1), "right": (1, 0)}
"""Each solo input: the index of its direct and its opposite output."""

BAND_HZ = (80.0, 250.0)
"""The band whose error could reopen P-23: from the bass edge to about 250 Hz."""

PROBE_GRID = 16
"""The probe's frequency grid, in points per sample of the probe's response."""

OCTAVE_FRACTION = 24
"""The by-frequency curves in `result.json` and the plot keep the largest value
in each 1/24-octave cell of the probe's grid."""

LOWEST_HZ = 20.0
"""The curves start here."""


def _db20(value: float) -> float | None:
    if not math.isfinite(value) and value > 0:
        return None
    return 20.0 * math.log10(value) if value > 0 else None


def _db10(value: float) -> float | None:
    return 10.0 * math.log10(value) if value > 0 and math.isfinite(value) else None


def band_mean_square(signal: numpy.ndarray, sample_rate: int, band_hz: Sequence[float]) -> float:
    """The mean square of `signal` within `band_hz` (low edge included, high
    edge not): the rest of its spectrum zeroed over the whole signal, so the
    bands of a signal add up to its whole mean square."""
    low, high = (float(f) for f in band_hz)
    if not 0 <= low < high:
        raise ValueError(f"a band runs from a low edge to a higher one, not {band_hz}")
    signal = numpy.asarray(signal, dtype=numpy.float64)
    frames = signal.shape[-1]
    frequencies = scipy.fft.rfftfreq(frames, 1 / sample_rate)
    inside = (frequencies >= low) & (frequencies < high)
    if not inside.any():
        raise ValueError(f"no frequency of a {frames}-sample signal lies in {band_hz} Hz")
    spectrum = scipy.fft.rfft(signal) * inside
    return float(numpy.mean(scipy.fft.irfft(spectrum, frames) ** 2))


def probe_outputs(filters: LinearFilters, grid: int = PROBE_GRID) -> dict[str, Any]:
    """The digital outputs for a left-only and a right-only input: a unit
    impulse on one channel, long enough for the whole of each path and its
    alignment, through `apply_linear`. Gives the frequencies and, for each
    direction (the input that plays), the direct and opposite output's gain."""
    if filters.sample_rate is None:
        raise ValueError("the probe reads frequencies in Hz: the filters need a sample rate")
    taps = max(getattr(filters, name).size for name in PATHS)
    frames = taps + max(filters.alignment) + 1
    size = scipy.fft.next_fast_len(grid * frames, real=True)
    frequencies = scipy.fft.rfftfreq(size, 1 / filters.sample_rate)
    by_direction = {}
    for direction, (direct, opposite) in DIRECTIONS.items():
        probe = numpy.zeros((2, frames))
        probe[direct, 0] = 1.0
        outputs = numpy.abs(scipy.fft.rfft(apply_linear(probe, filters), size))
        by_direction[direction] = {"direct": outputs[direct], "opposite": outputs[opposite]}
    return {"frequencies_hz": frequencies, **by_direction}


def output_excess(probe: Mapping[str, Any], cap: CrossFeedCap, tolerance: float) -> float:
    """The largest amount, as a linear gain, by which an opposite output of the
    probe exceeds `C(f) |direct| + tolerance`: at most 0 within the cap
    (−inf when every frequency is exempt)."""
    ratio = cap.ratio(probe["frequencies_hz"])
    limited = numpy.isfinite(ratio)
    worst = -numpy.inf
    for direction in DIRECTIONS:
        direct = probe[direction]["direct"]
        opposite = probe[direction]["opposite"]
        if limited.any():
            bound = ratio[limited] * direct[limited] + tolerance
            worst = max(worst, float(numpy.max(opposite[limited] - bound)))
    return float(worst)


def _regions(cap: CrossFeedCap, nyquist: float) -> dict[str, tuple[float, float]]:
    limits = cap.limits
    return {
        "below_bass_edge": (0.0, cap.bass_edge_hz),
        "capped_band": (cap.bass_edge_hz, limits.taper_start_hz),
        "taper": (limits.taper_start_hz, limits.upper_limit_hz),
        "above_upper_limit": (limits.upper_limit_hz, nyquist + 1.0),
    }


def _region_summary(probe: Mapping[str, Any], regions) -> dict[str, Any]:
    """For each direction and frequency region: the opposite output's power
    over the direct output's (dB), the largest opposite over direct ratio at
    one frequency (dB) and the opposite output's largest gain (dB re the input)."""
    frequencies = probe["frequencies_hz"]
    summary: dict[str, Any] = {}
    for direction in DIRECTIONS:
        direct = probe[direction]["direct"]
        opposite = probe[direction]["opposite"]
        rows = {}
        for region, (low, high) in regions.items():
            inside = (frequencies >= low) & (frequencies < high)
            if not inside.any():
                rows[region] = None
                continue
            d = direct[inside]
            o = opposite[inside]
            with numpy.errstate(divide="ignore", invalid="ignore"):
                ratio = numpy.where(d > 0, o / numpy.where(d > 0, d, 1.0), numpy.inf)
            ratio = numpy.where((d == 0) & (o == 0), 0.0, ratio)
            rows[region] = {
                "power_ratio_db": _db10(float(numpy.sum(o**2)) / float(numpy.sum(d**2)))
                if numpy.sum(d**2) > 0
                else None,
                "largest_ratio_db": _db20(float(numpy.max(ratio))),
                "largest_opposite_db": _db20(float(numpy.max(o))),
            }
        summary[direction] = rows
    return summary


def _cells(frequencies: numpy.ndarray, nyquist: float) -> list[numpy.ndarray]:
    """The probe grid's bins in each 1/`OCTAVE_FRACTION`-octave cell from
    `LOWEST_HZ` to Nyquist; empty cells left out."""
    count = math.ceil(OCTAVE_FRACTION * math.log2(nyquist / LOWEST_HZ))
    edges = LOWEST_HZ * 2.0 ** (numpy.arange(count + 1) / OCTAVE_FRACTION)
    edges[-1] = nyquist + 1.0
    cells = []
    for low, high in zip(edges[:-1], edges[1:], strict=True):
        inside = numpy.flatnonzero((frequencies >= low) & (frequencies < high))
        if inside.size:
            cells.append(inside)
    return cells


def _curve(values: numpy.ndarray, cells: list[numpy.ndarray]) -> list[float | None]:
    """The largest of `values` (linear) in each cell, in dB."""
    return [_db20(float(numpy.max(values[cell]))) for cell in cells]


def _ratio(opposite: numpy.ndarray, direct: numpy.ndarray) -> numpy.ndarray:
    with numpy.errstate(divide="ignore", invalid="ignore"):
        ratio = numpy.where(direct > 0, opposite / numpy.where(direct > 0, direct, 1.0), numpy.inf)
    return numpy.where((direct == 0) & (opposite == 0), 0.0, ratio)


def _summary(values: Sequence[float]) -> dict[str, Any]:
    """Paired differences in dB: each value, their mean, standard deviation
    (across takes, 0 for one take), smallest and largest, and how many."""
    values = [float(v) for v in values]
    return {
        "mean": float(numpy.mean(values)),
        "std": float(numpy.std(values, ddof=1)) if len(values) > 1 else 0.0,
        "min": float(numpy.min(values)),
        "max": float(numpy.max(values)),
        "takes": len(values),
        "paired": values,
    }


def _distortion(coefficients: Sequence[float]) -> SpeakerDistortion | None:
    return SpeakerDistortion(tuple(coefficients)) if coefficients else None


def compare_cross_feed(
    config: Mapping[str, Any],
    *,
    device: str = "cpu",
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Run the comparison the configuration describes (`config.toml` of
    `experiments/cross-feed/`, read as a mapping) and give its result: the
    `result.json` object, with `name`, `metrics`, what the run was, and
    `curves` for the plot (`cross_feed_plot`). The fits are NumPy and
    PyTorch on the CPU; `device` is recorded."""
    rate = int(config["sample_rate"])
    seed = int(config["seed"])
    fits = tuple(config.get("fits", MODES))
    if (
        len(set(fits)) != len(fits)
        or any(fit not in MODES for fit in fits)
        or UNCAPPED not in fits
        or len(fits) < 2
    ):
        raise ValueError(
            f"the fits compared are the uncapped one and at least one capped one of "
            f"{list(MODES)}, each once, not {list(fits)}"
        )
    geometry = config.get("geometry", {})
    shape = {
        "distance_m": float(geometry.get("distance_m", 1.2)),
        "cube_m": float(geometry.get("cube_m", 0.3)),
        "speaker_angle_deg": float(geometry.get("speaker_angle_deg", 30.0)),
        "bass_edge_hz": float(geometry.get("bass_edge_hz", 80.0)),
    }
    caps: dict[str, CrossFeedCap] = {fit: cross_feed_cap(fit, **shape) for fit in fits}
    arms = list(fits)
    bass = config.get("bass_cap")
    if bass is not None:
        base = str(bass["fit"])
        if base not in fits or base == UNCAPPED:
            raise ValueError(f"the bass-cap diagnostic repeats a capped fit of {list(fits)}")
        name = base + BASS_CAPPED
        caps[name] = cross_feed_cap(base, bass_cap_db=float(bass["cap_db"]), **shape)
        arms.append(name)
    limits = caps[UNCAPPED].limits
    nyquist = rate / 2
    if limits.upper_limit_hz >= nyquist:
        raise ValueError(
            f"the upper limit ({limits.upper_limit_hz:.0f} Hz) must lie below Nyquist "
            f"({nyquist:.0f} Hz), so the uncapped fit's response above it can be seen"
        )
    scoring = config.get("scoring", {})
    band_hz = tuple(float(f) for f in scoring.get("band_hz", BAND_HZ))
    corrector = config["corrector"]
    lookahead_ms = float(corrector["lookahead_ms"])
    lookback_ms = float(corrector["lookback_ms"])
    effort_lambda = float(corrector["effort_lambda"])
    regularization = float(corrector["linear_regularization"])
    tolerance = 10.0 ** (float(corrector["cross_feed_tolerance_db"]) / 20.0)
    training_settings = config["training"]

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
        _distortion(speakers.get("distortion_left", ())),
        _distortion(speakers.get("distortion_right", ())),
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
        f"{len(split.training)} training and {len(split.validation)} validation takes at "
        f"{rate} Hz; training positions {list(training_positions)}, validation positions "
        f"{list(validation_positions)}"
    )
    log(
        f"geometry {shape['distance_m']} m, {shape['cube_m']} m cube, "
        f"±{shape['speaker_angle_deg']}°: taper from {limits.taper_start_hz:.1f} Hz, "
        f"no cross path from {limits.upper_limit_hz:.1f} Hz"
    )

    # The shared forward model and target.
    model_settings = config["forward_model"]
    forward_model = fit_forward_model(
        split,
        room_taps=int(model_settings["room_taps"]),
        driver_options=DriverOptions(order=int(model_settings["driver_order"])),
        iterations=int(model_settings.get("iterations", 100)),
    )
    targets = TargetSettings(volume=volume, bass_rolloff=rolloff)

    # One fit per arm, everything matched but the cap.
    filters: dict[str, LinearFilters] = {}
    fitting: dict[str, Any] = {}
    for arm in arms:
        began = time.perf_counter()
        filters[arm] = fit_linear_baseline(
            forward_model,
            split,
            targets,
            lookback_ms=lookback_ms,
            lookahead_ms=lookahead_ms,
            linear_regularization=regularization,
            effort_lambda=effort_lambda,
            cross_feed_cap=None if arm == UNCAPPED else caps[arm],
            cross_feed_tolerance=tolerance,
            steps=int(training_settings["steps"]),
            learning_rate=float(training_settings["learning_rate"]),
        )
        seconds = time.perf_counter() - began
        fitting[arm] = {"seconds": seconds, "cap": _cap_setting(caps[arm], arm)}
        log(f"{arm}: fitted in {seconds:.1f} s")

    lookahead = filters[arms[0]].lookahead
    bypass = no_stereo_correction(lookahead)

    # Every fit, and the bypass, on the same validation takes and measures.
    scored = (*arms, BYPASS)
    methods = {**filters, BYPASS: bypass}
    per_take: list[dict[str, Any]] = []
    for take in split.validation:
        source = numpy.asarray(take.x, dtype=numpy.float64)
        own = targets.build(source, lookahead_ms=lookahead_ms, positions=[take.position])
        if own.lookahead != lookahead:
            raise ValueError("the target's lookahead is not the fits'")
        target = own.at(take.position)
        errors = {}
        for name in scored:
            mic = simulate_room(
                apply_linear(source, methods[name]), volume, distortion, [take.position]
            )[take.position]
            residual = mic - target
            errors[name] = {
                "total": float(waveform_error(mic, target)),
                "band": band_mean_square(residual, rate, band_hz),
            }
        per_take.append(
            {
                "take_id": take.take_id,
                "position": take.position,
                "level": take.level,
                "kind": take.kind,
                "passage": take.passage,
                "errors": errors,
            }
        )
    if not per_take:
        raise ValueError("no validation take was scored: the comparison needs at least one")

    # Each fit's digital outputs, probed one input at a time.
    probes = {arm: probe_outputs(filters[arm]) for arm in arms}
    frequencies = probes[arms[0]]["frequencies_hz"]
    regions = _regions(caps[UNCAPPED], nyquist)
    cells = _cells(frequencies, nyquist)
    centres = [float(numpy.exp(numpy.mean(numpy.log(frequencies[c])))) for c in cells]
    cross_feed: dict[str, Any] = {}
    curves: dict[str, Any] = {
        "frequency_hz": centres,
        "caps_db": {},
        "opposite_to_direct_db": {},
        "opposite_db": {},
        "limits_hz": {
            "bass_edge": shape["bass_edge_hz"],
            "taper_start": limits.taper_start_hz,
            "upper_limit": limits.upper_limit_hz,
        },
    }
    for arm in arms:
        probe = probes[arm]
        capped = arm != UNCAPPED
        row: dict[str, Any] = {"regions": _region_summary(probe, regions)}
        if capped:
            at_outputs = output_excess(probe, caps[arm], tolerance)
            on_filters = cross_feed_excess(filters[arm], caps[arm], tolerance=tolerance)
            row["excess_at_outputs"] = at_outputs
            row["excess_on_filters"] = on_filters
            row["within_cap"] = bool(at_outputs <= 0 and on_filters <= 0)
        curves["opposite_to_direct_db"][arm] = {
            d: _curve(_ratio(probe[d]["opposite"], probe[d]["direct"]), cells) for d in DIRECTIONS
        }
        curves["opposite_db"][arm] = {d: _curve(probe[d]["opposite"], cells) for d in DIRECTIONS}
        cross_feed[arm] = row
    for arm in arms:
        if arm != UNCAPPED:
            ratio = caps[arm].ratio(numpy.asarray(centres))
            curves["caps_db"][arm] = [
                None if not math.isfinite(r) else _db20(float(r)) for r in ratio
            ]
    above = cross_feed[UNCAPPED]["regions"]
    log(
        "uncapped opposite over direct above the upper limit: "
        + ", ".join(
            f"{d} input {above[d]['above_upper_limit']['power_ratio_db']:.1f} dB "
            f"(largest {above[d]['above_upper_limit']['largest_ratio_db']:.1f} dB)"
            for d in DIRECTIONS
        )
    )
    for arm in arms:
        if arm != UNCAPPED:
            row = cross_feed[arm]
            log(
                f"{arm}: within its cap {row['within_cap']} (excess at outputs "
                f"{row['excess_at_outputs']:.3g}, on filters {row['excess_on_filters']:.3g})"
            )

    metrics = _metrics(per_take, arms, scored, fits, bass is not None)
    for arm in scored:
        log(
            f"{arm}: validation error {metrics['mean_db'][arm]['total']:.2f} dB, "
            f"{band_hz[0]:.0f}-{band_hz[1]:.0f} Hz {metrics['mean_db'][arm]['band']:.2f} dB"
        )
    metrics["cross_feed"] = cross_feed
    metrics["p23"] = _p23(metrics["differences_db"], fits, band_hz)
    log(metrics["p23"]["reading"])
    return {
        "name": NAME,
        "metrics": metrics,
        "setting": {
            "sample_rate": rate,
            "fits": list(fits),
            "arms": arms,
            "geometry": shape,
            "limits_hz": curves["limits_hz"],
            "band_hz": list(band_hz),
            "cross_feed_tolerance": tolerance,
            "lookahead_samples": lookahead,
            "filter_taps": int(filters[arms[0]].left_to_left.size),
            "effort_lambda": effort_lambda,
            "linear_regularization": regularization,
            "steps": int(training_settings["steps"]),
            "learning_rate": float(training_settings["learning_rate"]),
            "training_positions": list(forward_model.positions),
            "validation_positions": list(validation_positions),
            "training_takes": len(split.training),
            "validation_takes": len(split.validation),
            "forward_model_drivers": [list(d.coefficients) for d in forward_model.drivers],
            "device": str(device),
        },
        "fitting": fitting,
        "takes": per_take,
        "curves": curves,
    }


def _cap_setting(cap: CrossFeedCap, arm: str) -> dict[str, Any]:
    return {
        "mode": cap.mode,
        "cap_db": cap.cap_db,
        "bass_cap_db": cap.bass_cap_db,
        "bass_edge_hz": cap.bass_edge_hz,
        "given_to_fit": arm != UNCAPPED,
    }


def _metrics(
    per_take: Sequence[dict[str, Any]],
    arms: Sequence[str],
    scored: Sequence[str],
    fits: Sequence[str],
    bass: bool,
) -> dict[str, Any]:
    """Each fit's mean error, its error by validation position, and the paired
    differences between fits, overall and by position."""
    positions = sorted({take["position"] for take in per_take})

    def mean(name: str, measure: str, where: str | None = None) -> float:
        return float(
            numpy.mean(
                [
                    t["errors"][name][measure]
                    for t in per_take
                    if where is None or t["position"] == where
                ]
            )
        )

    pairs = [(fit, UNCAPPED) for fit in fits if fit != UNCAPPED]
    if "strict" in fits and "loose" in fits:
        pairs.append(("strict", "loose"))
    if bass:
        pairs += [(arm, arm.removesuffix(BASS_CAPPED)) for arm in arms if arm.endswith(BASS_CAPPED)]

    def paired(a: str, b: str, measure: str, where: str | None = None) -> dict[str, Any]:
        return _summary(
            [
                10.0 * math.log10(t["errors"][a][measure] / t["errors"][b][measure])
                for t in per_take
                if where is None or t["position"] == where
            ]
        )

    differences = {
        f"{a} - {b}": {
            "all": {m: paired(a, b, m) for m in MEASURES},
            "by_position": {p: {m: paired(a, b, m, p) for m in MEASURES} for p in positions},
        }
        for a, b in pairs
    }
    return {
        "arms": list(arms),
        "references": [BYPASS],
        "measures": list(MEASURES),
        "mean": {n: {m: mean(n, m) for m in MEASURES} for n in scored},
        "mean_db": {n: {m: 10.0 * math.log10(mean(n, m)) for m in MEASURES} for n in scored},
        "by_position_db": {
            n: {p: {m: 10.0 * math.log10(mean(n, m, p)) for m in MEASURES} for p in positions}
            for n in scored
        },
        "differences_db": differences,
    }


def _p23(differences: Mapping[str, Any], fits: Sequence[str], band_hz) -> dict[str, Any]:
    """The band comparison that could reopen P-23: each capped fit's error in
    the band over the uncapped fit's, paired on the take. Read as a gain from
    lifting the cap when the uncapped fit is lower on every take and the mean
    difference is more than twice its spread across takes."""
    rows = {}
    sentences = []
    for fit in fits:
        if fit == UNCAPPED:
            continue
        band = differences[f"{fit} - {UNCAPPED}"]["all"]["band"]
        lower_everywhere = band["min"] > 0
        clear = lower_everywhere and band["mean"] > 2 * band["std"]
        rows[fit] = {
            "capped_over_uncapped_db": band["mean"],
            "std_db": band["std"],
            "uncapped_lower_on_every_take": lower_everywhere,
            "clear_gain_from_lifting_cap": clear,
        }
        sentences.append(
            f"{fit} over uncapped in {band_hz[0]:.0f}-{band_hz[1]:.0f} Hz: "
            f"{band['mean']:+.2f} dB (std {band['std']:.2f} dB over {band['takes']} takes)"
            + ("; the uncapped fit is clearly better there" if clear else "")
        )
    return {"band_hz": list(band_hz), "by_fit": rows, "reading": "; ".join(sentences)}


SERIES_COLOURS = ("#257de0", "#f47230", "#00b894", "#6a4ce2")
"""The fits' line colours, in the order of the arms (the reference palette's
categorical slots 1, 2, 3 and 7)."""

CAP_DASHES = ("6 4", "2 3", "8 3 2 3")
"""The cap curves are grey and told apart by their dashes."""


def cross_feed_plot(result: Mapping[str, Any]) -> str:
    """An SVG of the opposite over direct output by frequency, one panel per
    solo input, every fit's curve and every cap curve, with the bass edge,
    taper start and upper limit marked. The uncapped curve runs above the
    upper limit, where no capped fit builds a cross path."""
    curves = result["curves"]
    arms = list(result["setting"]["arms"])
    frequencies = curves["frequency_hz"]
    width, panel, top, left, right = 820, 280, 70, 60, 20
    low, high = math.log10(frequencies[0]), math.log10(frequencies[-1])
    floor, ceiling = -100.0, 20.0

    def x(f: float) -> float:
        return left + (math.log10(f) - low) / (high - low) * (width - left - right)

    def y(db: float, offset: float) -> float:
        db = min(max(db, floor), ceiling)
        return offset + (ceiling - db) / (ceiling - floor) * panel

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
        f'height="{top + 2 * (panel + 50)}" font-family="sans-serif" font-size="12">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="10" y="20" font-size="14" fill="#191919">Opposite over direct output '
        "by frequency, each input alone (dB)</text>",
    ]
    legend_x = 10
    for i, arm in enumerate(arms):
        colour = SERIES_COLOURS[i % len(SERIES_COLOURS)]
        parts.append(
            f'<line x1="{legend_x}" y1="40" x2="{legend_x + 20}" y2="40" stroke="{colour}" '
            'stroke-width="2"/>'
            f'<text x="{legend_x + 24}" y="44" fill="#191919">{arm}</text>'
        )
        legend_x += 34 + 8 * len(arm)
    for i, arm in enumerate(curves["caps_db"]):
        dash = CAP_DASHES[i % len(CAP_DASHES)]
        parts.append(
            f'<line x1="{legend_x}" y1="40" x2="{legend_x + 20}" y2="40" stroke="#666666" '
            f'stroke-width="1.5" stroke-dasharray="{dash}"/>'
            f'<text x="{legend_x + 24}" y="44" fill="#666666">cap: {arm}</text>'
        )
        legend_x += 64 + 8 * len(arm)
    for row, (direction, other) in enumerate((("left", "right"), ("right", "left"))):
        offset = top + row * (panel + 50)
        parts.append(
            f'<text x="{left}" y="{offset - 6}" fill="#191919">{direction} input alone: '
            f"{other} output over {direction} output</text>"
        )
        for db in range(int(floor), int(ceiling) + 1, 20):
            parts.append(
                f'<line x1="{left}" x2="{width - right}" y1="{y(db, offset):.1f}" '
                f'y2="{y(db, offset):.1f}" stroke="#e5e5e5"/>'
                f'<text x="{left - 6}" y="{y(db, offset) + 4:.1f}" text-anchor="end" '
                f'fill="#666666">{db}</text>'
            )
        for f in (20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000):
            if frequencies[0] <= f <= frequencies[-1]:
                label = f"{f // 1000}k" if f >= 1000 else str(f)
                parts.append(
                    f'<text x="{x(f):.1f}" y="{offset + panel + 16}" text-anchor="middle" '
                    f'fill="#666666">{label}</text>'
                )
        for name, f in curves["limits_hz"].items():
            parts.append(
                f'<line x1="{x(f):.1f}" x2="{x(f):.1f}" y1="{offset}" y2="{offset + panel}" '
                f'stroke="#999999" stroke-dasharray="1 3"><title>{name} {f:.0f} Hz</title></line>'
            )
        for i, (arm, values) in enumerate(curves["caps_db"].items()):
            for segment in _segments(frequencies, values):
                points = " ".join(f"{x(f):.1f},{y(v, offset):.1f}" for f, v in segment)
                parts.append(
                    f'<polyline points="{points}" fill="none" stroke="#666666" '
                    f'stroke-width="1.5" stroke-dasharray="{CAP_DASHES[i % len(CAP_DASHES)]}">'
                    f"<title>cap: {arm}</title></polyline>"
                )
        for i, arm in enumerate(arms):
            values = curves["opposite_to_direct_db"][arm][direction]
            colour = SERIES_COLOURS[i % len(SERIES_COLOURS)]
            for segment in _segments(frequencies, values):
                points = " ".join(f"{x(f):.1f},{y(v, offset):.1f}" for f, v in segment)
                parts.append(
                    f'<polyline points="{points}" fill="none" stroke="{colour}" '
                    f'stroke-width="2"><title>{arm}</title></polyline>'
                )
    parts.append(
        f'<text x="{width / 2}" y="{top + 2 * (panel + 50) - 12}" text-anchor="middle" '
        'fill="#666666">frequency (Hz); dotted lines: bass edge, taper start, upper limit; '
        "values clipped to -100 dB</text></svg>"
    )
    return "\n".join(parts) + "\n"


def _segments(frequencies, values) -> list[list[tuple[float, float]]]:
    """Runs of points with a value (None breaks a line)."""
    runs: list[list[tuple[float, float]]] = [[]]
    for f, v in zip(frequencies, values, strict=True):
        if v is None:
            if runs[-1]:
                runs.append([])
        else:
            runs[-1].append((f, v))
    return [run for run in runs if len(run) > 1]
