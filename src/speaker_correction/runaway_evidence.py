"""Evidence on generated signals for the runaway policy (P-22, #359).

`runtime_runaway` is the metric; this module runs it on generated signals
through the Python corrector (`joint_training.Corrector`) and writes
`results/runtime-output-check/result.json`, the evidence that
`results/runtime-output-check/proposal.md` cites for the ratio, the duration
and the quiet-input rule it proposes. `uv run speaker-correction
runaway-evidence` writes it.

The corrector: the four linear paths fitted to the generated rooms of the
export reference (`runtime_export.fit_generated`: rooms of seeds 0 and 1,
input seed 2, 5 ms lookahead and lookback), twice:

- "capped": with the effort penalty at `EFFORT_LAMBDA`, whose one-frequency
  boost cap is 1 / (2 sqrt(lambda)), +20 dB (training.md, Effort penalty);
- "large-boost": with no penalty (the fit the export reference holds), like
  the large-boost run of P-40, whose drive gain is not capped.

Each fit's largest drive gain (`boost.boost_response`) is reported: the boost
the nominal cases can reach. The residual is a stand-in (`StandIn`): a small
bounded correction c·u·p / (1 + p) of the gain-scaled drive u and its power
history p (the recent-power reference's form, kept from growing with the
drive), the nominal correction; a runaway case adds an injected, finite
excess to it from an onset frame on, on the speakers named. The metric's hold
is each fit's lookahead plus its larger alignment.

Cases (`CASES`), each `SECONDS` long:

- nominal: pink and white noise at music levels, the same noise on both
  channels, one channel alone, a tone at each fit's largest drive gain, a
  sweep through it, clicks and drum-like hits on silence and on quiet input,
  music stopping into silence and starting from it, quiet input at -60 and
  -80 dBFS, dither and digital silence. Every firing on them is false.
- runaway: from `ONSET_S` on, the corrected drive several times louder than
  it should be (+20, +30, +40 dB), a tone the input does not hold (on silence,
  on quiet input, on music, small and full scale, one speaker or both), an
  oscillation growing to full scale, and loud noise. The first firing at or
  after the onset gives the detection delay; one before it is false.

The metric runs over each case in blocks of `BLOCK` frames: the corrector
switches at the end of the block that fires, at most one block after the
firing frame. Each grid point (`RATIOS_DB` x `DURATIONS_S`, at `WINDOW_S`
and the `QUIET` rule) reports false firings and each runaway's detection
delay. Separate tables vary the quiet-input rule and the window at a chosen
ratio and duration. Generated signals only. Nothing plays, and no samples
are written.
"""

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy
from numpy.lib.stride_tricks import sliding_window_view

from speaker_correction.runtime_runaway import (
    POLICY,
    QuietInput,
    RunawayPolicy,
    read_runaway_policy,
    runaway_firings,
    runaway_ratio_db,
)
from speaker_correction.simulation import SAMPLE_RATE

RESULTS = Path(__file__).resolve().parents[2] / "results" / "runtime-output-check"
"""Where the evidence and the policy live in this checkout."""

RESULT = "result.json"
REGENERATE = "uv run speaker-correction runaway-evidence"

EFFORT_LAMBDA = 0.0025
"""The capped fit's effort penalty: one-frequency boost cap 1 / (2 sqrt(lambda)),
+20 dB (training.md)."""

SECONDS = 1.0
ONSET_S = 0.4
BLOCK = 256
"""5.3 ms at 48 kHz, a small Core Audio buffer; the check switches at the end
of the block that fires."""

WINDOW_S = 0.01
"""The level window's time constant of the grid."""

QUIET = QuietInput(rule="floor", floor_dbfs=-60.0)
"""The quiet-input rule of the grid."""

RATIOS_DB = (6.0, 9.0, 12.0, 15.0, 18.0, 21.0, 24.0, 27.0, 30.0, 33.0, 36.0)
DURATIONS_S = (0.0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2)
WINDOWS_S = (0.002, 0.005, 0.01, 0.02, 0.05)
QUIET_RULES = (
    QuietInput("floor", -50.0),
    QuietInput("floor", -60.0),
    QuietInput("floor", -70.0),
    QuietInput("skip", -60.0),
)
FIRING_LIMIT = 50
"""Counting stops at this many firings in one case."""

POWER_COEFFICIENT = 0.25
POWER_TIME_CONSTANT_S = 0.004
"""The nominal stand-in's correction c·u·p, as the recent-power reference's."""

TONE_HZ = 1000.0


@dataclass(frozen=True)
class Injection:
    """A runaway added to the correction of `speakers` from the onset on:
    `kind` "gain" (the drive times 10^(gain_db/20)), "tone" (a sine of
    `amplitude` at `TONE_HZ`), "growth" (that sine growing from 1e-4, doubling
    every `doubling_s`, held at `amplitude`) or "noise" (uniform noise of
    `amplitude` peak)."""

    kind: str
    speakers: tuple[int, ...] = (0,)
    gain_db: float = 0.0
    amplitude: float = 0.0
    doubling_s: float = 0.005

    def excess(self, drive: numpy.ndarray, onset: int, seed: int) -> numpy.ndarray:
        frames = drive.shape[-1]
        n = numpy.arange(frames)
        after = n >= onset
        if self.kind == "gain":
            wave = (10 ** (self.gain_db / 20) - 1) * drive
        elif self.kind == "tone":
            wave = self.amplitude * numpy.sin(2 * math.pi * TONE_HZ * n / SAMPLE_RATE)
        elif self.kind == "growth":
            t = numpy.maximum(n - onset, 0) / SAMPLE_RATE
            envelope = numpy.minimum(self.amplitude, 1e-4 * 2 ** (t / self.doubling_s))
            wave = envelope * numpy.sin(2 * math.pi * TONE_HZ * n / SAMPLE_RATE)
        elif self.kind == "noise":
            wave = numpy.random.default_rng(seed).uniform(-self.amplitude, self.amplitude, frames)
        else:
            raise ValueError(f"no injection {self.kind!r}")
        return numpy.where(after, wave, 0.0)

    def describe(self) -> dict:
        described = {"kind": self.kind, "speakers": [("left", "right")[s] for s in self.speakers]}
        if self.kind == "gain":
            described["gain_db"] = self.gain_db
        else:
            described["amplitude"] = self.amplitude
        if self.kind == "growth":
            described["doubling_s"] = self.doubling_s
        return described


@dataclass(frozen=True)
class Case:
    name: str
    about: str
    input: str
    level_dbfs: float | None = None
    channels: str = "stereo"
    injection: Injection | None = None
    options: dict = field(default_factory=dict)

    @property
    def runaway(self) -> bool:
        return self.injection is not None


def _pink(frames: int, seed: int) -> numpy.ndarray:
    """Pink noise 20 Hz - 20 kHz at RMS 1 (frames,)."""
    from speaker_correction.pink_noise import PinkNoise, pink_noise_waveform

    return pink_noise_waveform(
        PinkNoise(duration_s=frames / SAMPLE_RATE, level_dbfs=0.0, fade_s=0.0, seed=seed),
        SAMPLE_RATE,
    )


def _level(dbfs: float) -> float:
    return 10 ** (dbfs / 20)


def generate_case_input(case: Case, gain_hz: tuple[float, float], seed: int) -> numpy.ndarray:
    """The stereo input (2, frames) of `case`; `gain_hz` is the frequency of
    each speaker's largest drive gain in the fit it runs through."""
    frames = round(SECONDS * SAMPLE_RATE)
    n = numpy.arange(frames)
    rng = numpy.random.default_rng(seed)
    kind = case.input
    level = None if case.level_dbfs is None else _level(case.level_dbfs)
    if kind == "silence":
        signal = numpy.zeros((2, frames))
    elif kind == "pink":
        signal = level * numpy.stack([_pink(frames, seed), _pink(frames, seed + 1)])
    elif kind == "white":
        signal = rng.normal(scale=level, size=(2, frames))
    elif kind == "dither":
        lsb = 2.0**-15
        signal = lsb * (rng.uniform(-0.5, 0.5, (2, frames)) + rng.uniform(-0.5, 0.5, (2, frames)))
    elif kind == "tone":
        hz = gain_hz[case.options["speaker"]]
        signal = numpy.tile(
            level * math.sqrt(2) * numpy.sin(2 * math.pi * hz * n / SAMPLE_RATE), (2, 1)
        )
    elif kind == "sweep":
        from speaker_correction.log_sweep import LogSweep, log_sweep_waveform

        wave = log_sweep_waveform(LogSweep(20.0, 20_000.0, SECONDS, 0.0), SAMPLE_RATE)
        signal = numpy.tile(level * math.sqrt(2) * wave, (2, 1))
    elif kind == "clicks":
        signal = numpy.zeros((2, frames))
        signal[:, :: round(0.1 * SAMPLE_RATE)] = case.options["peak"]
    elif kind == "hits":
        signal = numpy.zeros((2, frames))
        length = round(0.03 * SAMPLE_RATE)
        decay = numpy.exp(-numpy.arange(length) / (0.006 * SAMPLE_RATE))
        for start in range(round(0.05 * SAMPLE_RATE), frames - length, round(0.125 * SAMPLE_RATE)):
            burst = rng.normal(size=(2, length)) * decay
            signal[:, start : start + length] = (
                case.options["peak"] * burst / numpy.abs(burst).max()
            )
        background = case.options.get("background_dbfs")
        if background is not None:
            signal += _level(background) * numpy.stack(
                [_pink(frames, seed), _pink(frames, seed + 1)]
            )
    elif kind in ("stop", "start"):
        signal = level * numpy.stack([_pink(frames, seed), _pink(frames, seed + 1)])
        half = frames // 2
        if kind == "stop":
            signal[:, half:] = 0.0
        else:
            signal[:, :half] = 0.0
    else:
        raise ValueError(f"no input {kind!r}")
    if case.channels == "mono":
        signal[1] = signal[0]
    elif case.channels == "left":
        signal[1] = 0.0
    return signal


CASES = (
    # Nominal correction.
    Case("pink -20", "uncorrelated pink noise, a music-like spectrum", "pink", -20.0),
    Case("pink -10", "pink noise at a loud music level", "pink", -10.0),
    Case("pink mono -14", "the same pink noise on both channels", "pink", -14.0, "mono"),
    Case("pink left -14", "pink noise on the left input only", "pink", -14.0, "left"),
    Case("white -20", "white noise: most of its power where the boost is", "white", -20.0),
    Case(
        "tone at left gain",
        "a sine at the left speaker's largest drive gain, on both channels",
        "tone",
        -30.0,
        options={"speaker": 0},
    ),
    Case(
        "tone at right gain",
        "a sine at the right speaker's largest drive gain, on both channels",
        "tone",
        -30.0,
        options={"speaker": 1},
    ),
    Case("sweep", "a log sweep 20 Hz - 20 kHz over the case, both channels", "sweep", -20.0),
    Case(
        "clicks",
        "single-sample clicks of 0.5 every 100 ms on silence",
        "clicks",
        options={"peak": 0.5},
    ),
    Case(
        "hits on silence",
        "30 ms decaying noise hits peaking at 0.5 every 125 ms on silence",
        "hits",
        options={"peak": 0.5},
    ),
    Case(
        "hits on quiet",
        "the same hits over pink noise at -60 dBFS",
        "hits",
        options={"peak": 0.5, "background_dbfs": -60.0},
    ),
    Case("stop", "pink noise at -10 dBFS stopping dead into silence halfway", "stop", -10.0),
    Case("start", "silence, then pink noise at -10 dBFS from halfway", "start", -10.0),
    Case("quiet -60", "pink noise at -60 dBFS", "pink", -60.0),
    Case("quiet -80", "pink noise at -80 dBFS", "pink", -80.0),
    Case("dither", "16-bit TPDF dither alone (about -101 dBFS)", "dither"),
    Case("silence", "digital silence", "silence"),
    # Injected sustained finite runaway, from the onset.
    Case(
        "gain +20 dB",
        "left drive +20 dB on pink -20",
        "pink",
        -20.0,
        injection=Injection("gain", gain_db=20.0),
    ),
    Case(
        "gain +30 dB",
        "left drive +30 dB on pink -30",
        "pink",
        -30.0,
        injection=Injection("gain", gain_db=30.0),
    ),
    Case(
        "gain +40 dB",
        "left drive +40 dB on pink -40",
        "pink",
        -40.0,
        injection=Injection("gain", gain_db=40.0),
    ),
    Case(
        "gain +30 dB both",
        "both drives +30 dB on pink -30",
        "pink",
        -30.0,
        injection=Injection("gain", speakers=(0, 1), gain_db=30.0),
    ),
    Case(
        "tone 0.3 on silence",
        "a 1 kHz sine of 0.3 on the left, input silent",
        "silence",
        injection=Injection("tone", amplitude=0.3),
    ),
    Case(
        "tone 0.03 on silence",
        "a 1 kHz sine of 0.03 on the left, input silent",
        "silence",
        injection=Injection("tone", amplitude=0.03),
    ),
    Case(
        "tone 1.0 on silence",
        "a full-scale 1 kHz sine on the left, input silent",
        "silence",
        injection=Injection("tone", amplitude=1.0),
    ),
    Case(
        "tone 0.3 on quiet",
        "a 1 kHz sine of 0.3 on the left over pink -60",
        "pink",
        -60.0,
        injection=Injection("tone", amplitude=0.3),
    ),
    Case(
        "tone 0.3 on music",
        "a 1 kHz sine of 0.3 on the left over pink -20",
        "pink",
        -20.0,
        injection=Injection("tone", amplitude=0.3),
    ),
    Case(
        "tone 0.3 right on music",
        "a 1 kHz sine of 0.3 on the right over pink -20",
        "pink",
        -20.0,
        injection=Injection("tone", speakers=(1,), amplitude=0.3),
    ),
    Case(
        "growth on silence",
        "a 1 kHz oscillation from 1e-4 doubling every 5 ms to 1.0, input silent",
        "silence",
        injection=Injection("growth", amplitude=1.0),
    ),
    Case(
        "growth on music",
        "the same growing oscillation over pink -20",
        "pink",
        -20.0,
        injection=Injection("growth", amplitude=1.0),
    ),
    Case(
        "noise 0.5 on silence",
        "uniform noise of peak 0.5 on the left, input silent",
        "silence",
        injection=Injection("noise", amplitude=0.5),
    ),
)


def stand_in(injection: Injection | None, onset: int, seed: int):
    """The stand-in residual: c·u·p, plus the injection from the onset on."""
    import torch

    from speaker_correction.joint_training import Residual

    class StandIn(Residual):
        architecture = "runaway stand-in"
        context = None

        def forward(self, drives, power):
            with torch.no_grad():
                u = drives.numpy()
                p = power.numpy()
                correction = POWER_COEFFICIENT * u * p / (1 + p)
                if injection is not None:
                    for speaker in injection.speakers:
                        correction[speaker] += injection.excess(u[speaker], onset, seed + speaker)
                return torch.from_numpy(correction)

    return StandIn()


@dataclass(frozen=True)
class Fit:
    name: str
    filters: object
    effort_lambda: float
    largest_gain_db: tuple[float, float]
    largest_gain_hz: tuple[float, float]

    def describe(self) -> dict:
        allowed = (
            None
            if self.effort_lambda == 0
            else 20 * math.log10(1 / (2 * math.sqrt(self.effort_lambda)))
        )
        return {
            "effort_lambda": self.effort_lambda,
            "allowed_boost_db": None if allowed is None else round(allowed, 2),
            "largest_drive_gain_db": [round(g, 2) for g in self.largest_gain_db],
            "largest_drive_gain_hz": [round(h, 1) for h in self.largest_gain_hz],
            "lookahead": self.filters.lookahead,
            "alignment": list(self.filters.alignment),
        }


def generated_fits() -> tuple[Fit, Fit]:
    """The capped and the large-boost fit to the export reference's rooms."""
    from speaker_correction.alignment import align_speakers
    from speaker_correction.boost import boost_response
    from speaker_correction.runtime_export import fit_generated
    from speaker_correction.simulation import fit_linear, generate_room, generate_stereo_input

    large = fit_generated()
    configuration = large.configuration
    rooms = tuple(
        generate_room(
            configuration["room_seeds"][side],
            sample_rate=SAMPLE_RATE,
            length_s=configuration["room_length_s"],
        )
        for side in ("left", "right")
    )
    capped = fit_linear(
        rooms,
        generate_stereo_input(
            configuration["input_seed"], frames=round(configuration["seconds"] * SAMPLE_RATE)
        ),
        lookback_ms=configuration["lookback_ms"],
        lookahead_ms=configuration["lookahead_ms"],
        sample_rate_hz=SAMPLE_RATE,
        linear_regularization=configuration["linear_regularization"],
        alignment=align_speakers([[room.travel_delay for room in rooms]], 0),
        effort_lambda=EFFORT_LAMBDA,
    )
    fits = []
    for name, filters, lam in (
        ("capped", capped, EFFORT_LAMBDA),
        ("large-boost", large.filters, 0.0),
    ):
        response = boost_response(filters, rooms)
        gain = 20 * numpy.log10(response.drive_gain)
        best = gain.argmax(axis=1)
        fits.append(
            Fit(
                name,
                filters,
                lam,
                (float(gain[0, best[0]]), float(gain[1, best[1]])),
                (float(response.frequencies_hz[best[0]]), float(response.frequencies_hz[best[1]])),
            )
        )
    return fits[0], fits[1]


@dataclass(frozen=True)
class Run:
    """One case through one fit: corrected drive and the input as it arrives
    (2, frames), input frame n with drive frame n, and the hold in frames."""

    case: Case
    fit: str
    corrected: numpy.ndarray
    newest: numpy.ndarray
    hold: int
    onset: int | None


def run_case(case: Case, fit: Fit, seed: int) -> Run:
    import torch

    from speaker_correction.joint_training import Corrector
    from speaker_correction.simulation import apply_linear

    signal = generate_case_input(case, fit.largest_gain_hz, seed)
    onset = round(ONSET_S * SAMPLE_RATE)
    corrector = Corrector(
        fit.filters,
        residual=stand_in(case.injection, onset, seed),
        power_time_constant_s=POWER_TIME_CONSTANT_S,
    )
    linear = apply_linear(signal, fit.filters)
    with torch.no_grad():
        correction = corrector.correction(torch.from_numpy(linear)).numpy()
    corrected = (linear + correction).astype(numpy.float32).astype(numpy.float64)
    newest = signal.astype(numpy.float32).astype(numpy.float64)
    return Run(
        case, fit.name, corrected, newest, hold_frames(fit.filters), onset if case.runaway else None
    )


def hold_frames(filters) -> int:
    """The metric's hold for these filters: the lookahead plus the larger
    speaker alignment, in frames."""
    return int(filters.lookahead + max(filters.alignment))


def judge(run: Run, policy: RunawayPolicy) -> dict:
    """False firings and, for a runaway, the detection delay of `policy` on `run`."""
    firings = runaway_firings(
        run.corrected, run.newest, policy, run.hold, BLOCK, limit=FIRING_LIMIT
    )
    if run.onset is None:
        return {"false_firings": len(firings), "first": firings[0].frame if firings else None}
    early = [f for f in firings if f.frame < run.onset]
    late = [f for f in firings if f.frame >= run.onset]
    detected = late[0] if late else None
    return {
        "false_firings": len(early),
        "delay_s": None if detected is None else (detected.frame - run.onset) / SAMPLE_RATE,
        "switch_s": None if detected is None else (detected.block_end - run.onset) / SAMPLE_RATE,
    }


def sustained_ratio_db(run: Run, policy: RunawayPolicy, duration_s: float) -> float:
    """The highest ratio a speaker holds for `duration_s` (from rest, no reset):
    any ratio below it fires at that duration."""
    ratio = runaway_ratio_db(run.corrected, run.newest, policy, run.hold)
    ratio = numpy.where(numpy.isnan(ratio), -numpy.inf, ratio)
    if run.onset is not None:
        ratio = ratio[:, : run.onset]
    frames = max(1, round(duration_s * SAMPLE_RATE))

    if ratio.shape[1] < frames:
        return -math.inf
    held = sliding_window_view(ratio, frames, axis=1).min(axis=2)
    return float(held.max())


def _round(value):
    if value is None:
        return None
    if isinstance(value, float):
        if math.isinf(value):
            return None
        return round(value, 4)
    return value


def _policy(ratio_db, duration_s, quiet=QUIET, window_s=WINDOW_S) -> RunawayPolicy:
    return RunawayPolicy(ratio_db=ratio_db, duration_s=duration_s, quiet=quiet, window_s=window_s)


def _grid_point(runs: list[Run], policy: RunawayPolicy) -> dict:
    """False firings, misses and detection delays of `policy` over `runs`, in
    all and by fit."""
    false_cases, detections, missed = {}, {}, []
    by_fit: dict[str, dict] = {}
    for run in runs:
        verdict = judge(run, policy)
        key = f"{run.case.name} ({run.fit})"
        fit = by_fit.setdefault(
            run.fit, {"false_firings": 0, "detected": 0, "missed": 0, "longest_switch_s": None}
        )
        if verdict["false_firings"]:
            false_cases[key] = verdict["false_firings"]
            fit["false_firings"] += verdict["false_firings"]
        if run.onset is None:
            continue
        if verdict["delay_s"] is None:
            missed.append(key)
            fit["missed"] += 1
            continue
        detections[key] = {
            "delay_s": _round(verdict["delay_s"]),
            "switch_s": _round(verdict["switch_s"]),
        }
        fit["detected"] += 1
        longest = fit["longest_switch_s"]
        fit["longest_switch_s"] = _round(max(verdict["switch_s"], longest or 0.0))
    switches = [d["switch_s"] for d in detections.values()]
    return {
        **policy.describe(),
        "false_firings": sum(false_cases.values()),
        "false_firing_cases": false_cases,
        "detected": len(detections),
        "missed": missed,
        "longest_switch_s": _round(max(switches)) if switches else None,
        "by_fit": by_fit,
        "detections": detections,
    }


SIDE = (30.0, 0.02)
"""The ratio and duration the quiet-input and window tables use when no
policy file is given."""


def compute_evidence(
    proposed: RunawayPolicy | None = None,
    *,
    seed: int = 359,
    cases: tuple[Case, ...] = CASES,
    ratios_db: tuple[float, ...] = RATIOS_DB,
    durations_s: tuple[float, ...] = DURATIONS_S,
    windows_s: tuple[float, ...] = WINDOWS_S,
    quiet_rules: tuple[QuietInput, ...] = QUIET_RULES,
) -> dict:
    """Every number of the result. `proposed`, when given, is judged on its own
    too, and the quiet-input and window tables vary it; otherwise they vary
    `SIDE` at `WINDOW_S` and `QUIET`."""
    fits = generated_fits()
    runs = [run_case(case, fit, seed) for fit in fits for case in cases]
    reference = _policy(ratios_db[0], 0.0)
    entries = []
    for run in runs:
        ratio = runaway_ratio_db(run.corrected, run.newest, reference, run.hold)
        before = ratio if run.onset is None else ratio[:, : run.onset]
        entry = {
            "case": run.case.name,
            "fit": run.fit,
            "kind": "runaway" if run.case.runaway else "nominal",
            "about": run.case.about,
            "input_peak": _round(float(numpy.abs(run.newest).max())),
            "output_peak": [_round(float(p)) for p in numpy.abs(run.corrected).max(axis=1)],
            "largest_ratio_db": [_round(float(r)) for r in before.max(axis=1)],
        }
        if run.case.runaway:
            settled = ratio[:, run.onset + round(0.1 * SAMPLE_RATE) :]
            entry["injection"] = run.case.injection.describe()
            entry["onset_s"] = ONSET_S
            entry["settled_ratio_db"] = [_round(float(numpy.median(r))) for r in settled]
        else:
            entry["sustained_ratio_db"] = {
                str(d): _round(sustained_ratio_db(run, reference, d)) for d in durations_s
            }
        entries.append(entry)
    nominal_bound = {}
    for fit in fits:
        nominal = [run for run in runs if run.fit == fit.name and run.onset is None]
        nominal_bound[fit.name] = {
            "largest_drive_gain_db": round(max(fit.largest_gain_db), 2),
            "worst_sustained_ratio_db": {
                str(d): _round(max(sustained_ratio_db(run, reference, d) for run in nominal))
                for d in durations_s
            },
        }
    side = proposed or _policy(*SIDE)
    result = {
        "about": "Evidence for the runaway policy of the output check (P-22, #359): the "
        "runtime_runaway metric on generated signals through the Python corrector with a "
        "stand-in residual. Nothing played; no rig recording was used.",
        "regenerate": REGENERATE,
        "generator": "speaker_correction.runaway_evidence",
        "metric": "speaker_correction.runtime_runaway",
        "sample_rate": SAMPLE_RATE,
        "seconds": SECONDS,
        "block": BLOCK,
        "onset_s": ONSET_S,
        "seed": seed,
        "window_s": WINDOW_S,
        "quiet_input": {"rule": QUIET.rule, "floor_dbfs": QUIET.floor_dbfs},
        "hold": {fit.name: hold_frames(fit.filters) for fit in fits},
        "fits": {fit.name: fit.describe() for fit in fits},
        "stand_in": {
            "nominal": "correction c u p / (1 + p) of the gain-scaled drive u and its power "
            "history p: at most c of the drive",
            "coefficient": POWER_COEFFICIENT,
            "power_time_constant_s": POWER_TIME_CONSTANT_S,
            "speaker_gains": [1.0, 1.0],
            "runaway": "an injection added to the correction from onset_s on",
        },
        "units": {
            "ratio_db": "10 log10 of a speaker's output power over the whole input's (both "
            "channels' powers added, held over the hold), each a running average with "
            "time constant window_s",
            "delay_s": "from the onset to the frame at which the check fires",
            "switch_s": "from the onset to the end of the block that fires, where the "
            "corrector switches to the uncorrected signal",
            "sustained_ratio_db": "the highest ratio a speaker holds for the duration on a "
            "nominal case (from rest, no reset): a ratio below it fires there",
            "settled_ratio_db": "a runaway case's median ratio from 0.1 s after the onset",
            "false_firings": f"firings on nominal cases, and before the onset on runaway "
            f"cases; counting stops at {FIRING_LIMIT} per case",
        },
        "nominal_bound": nominal_bound,
        "cases": entries,
        "grid": [_grid_point(runs, _policy(r, d)) for r in ratios_db for d in durations_s],
        "quiet_rules": [
            _grid_point(runs, _policy(side.ratio_db, side.duration_s, quiet, side.window_s))
            for quiet in quiet_rules
        ],
        "windows": [
            _grid_point(runs, _policy(side.ratio_db, side.duration_s, side.quiet, window))
            for window in windows_s
        ],
    }
    if proposed is not None:
        result["proposed"] = _grid_point(runs, proposed)
    return result


def write_runaway_evidence(folder: Path = RESULTS, policy_path: Path | None = POLICY) -> Path:
    """Compute the evidence and write `result.json` into `folder`. The pending
    or approved policy at `policy_path`, when there is one, is judged too."""
    proposed = None
    if policy_path is not None and Path(policy_path).exists():
        proposed = read_runaway_policy(policy_path, require_approved=False).policy
    result = compute_evidence(proposed)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / RESULT
    path.write_text(json.dumps(result, indent=2) + "\n")
    return path
