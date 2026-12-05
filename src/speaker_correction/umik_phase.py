"""The UMIK-1's estimated phase and the filter that removes its response (P-16).

The 90° calibration file gives the mic's level only (`umik_calibration`). P-16
assumes the capsule and its electronics are minimum phase, so that the level
curve fixes the phase curve (GLOSSARY.md, Minimum phase). `estimate_umik_phase`
computes that phase from the curve and returns the estimated mic response with
its inverse, for 48 kHz recordings (D-23). Passing a UMIK-1 recording through
the inverse removes the estimated mic response before training (A-05).

How it is computed. The level curve is laid on the FFT grid at the sample rate,
read between the file's points on a log-frequency axis as `correction_db` does.
The minimum-phase response with that level comes from the real cepstrum: the
cepstrum of the log level is folded onto positive quefrencies and exponentiated
back. The inverse is its reciprocal, which is minimum phase too: it needs no
lookahead.

What is left out:
- The sensitivity factor (absolute SPL) is not part of the response; the curve
  alone sets it, so the estimate is the same with or without a sensitivity.
- No fixed delay is estimated or added. A minimum-phase response starts at
  sample 0; the acoustic delay from speaker to mic and the capture delay belong
  to the alignment from the sweeps (P-34), not to the mic.

What has to be assumed. The file covers about 10 Hz to 20 kHz. The level below
and above it is not measured, but the phase near either end depends on it: a
mic rolls off like a high-pass at the bottom, and much of its phase in the bass
comes from the roll-off below the file. By default (`continuation="high-pass"`)
the level below the file goes on as the first- or second-order high-pass that
best fits the file's bottom octave, and above the file at the slope of its top
octave. `continuation="slope"` takes the slope of the outermost octave at both
ends (dB per octave, least squares) and `"hold"` holds the edge values. Either
way the level beyond the file moves at most `max_extension_db` from its value
at the edge, which bounds how much the inverse boosts there. Each estimate
states its assumptions in words (`assumptions`). The estimate is
supported from ten times the lowest frequency of the file to half its highest
(`supported_hz`): the part of the phase that the unmeasured level sets falls
off away from the ends, and inside that band it is small. The mic may depart
from minimum phase; checking that would take a reference mic of known phase.
"""

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.signal import oaconvolve

from speaker_correction.umik_calibration import UmikCalibration

UMIK_SAMPLE_RATE = 48000
"""The UMIK-1 records at 48 kHz only, and the rig runs at it (D-23)."""

DEFAULT_FFT_SIZE = 2**17
"""The FFT size of the estimate: 0.37 Hz between bins at 48 kHz, about 2.7 s of
response, fine enough below the file's 10 Hz and long enough for the inverse."""

MAX_EXTENSION_DB = 20.0
"""By default the level beyond the file moves at most this far from its value
at the edge, so the inverse boosts at most this much more than at the edge."""

SUPPORTED_LOW_FACTOR = 10.0
"""The supported band starts this many times above the file's lowest frequency."""

SUPPORTED_HIGH_FACTOR = 0.5
"""The supported band ends at this fraction of the file's highest frequency."""

MIN_BINS_BELOW = 4
"""The FFT grid must put at least this many bins below the file's lowest
frequency, so the level the estimate assumes there is resolved."""

HIGH_PASS_ORDERS = (1, 2)
"""The orders of high-pass the bottom octave is fitted with: a capsule's vent
and a coupling capacitor each give one."""

HIGH_PASS_CORNERS = (0.01, 4.0)
"""The range the fitted corner is searched in, as fractions of the file's
lowest frequency. At the bottom of it the high-pass falls by under 0.001 dB
over the octave: a flat bottom octave is continued flat."""

Continuation = Literal["high-pass", "slope", "hold"]
CONTINUATIONS = ("high-pass", "slope", "hold")


@dataclass(frozen=True, eq=False)
class UmikPhaseEstimate:
    """The UMIK-1's estimated minimum-phase response and its inverse.

    `frequencies_hz` are the bins of a real FFT of `fft_size` points at
    `sample_rate`, 0 Hz to Nyquist. `response` is the estimated mic response at
    each bin (complex, level from the calibration curve, minimum phase), and
    `inverse` its reciprocal. `impulse_response` and `inverse_impulse_response`
    are the same as filters of `fft_size` taps, starting at sample 0. All arrays
    are read-only.

    `measured_hz` is the range the file covers. `supported_hz` is the band the
    estimate is supported in, inside it. `assumptions` says in words what the
    level is taken to be below and above the file. `high_pass_order` and
    `high_pass_corner_hz` are the high-pass fitted below the file ("high-pass"
    only; None when none fits better than a flat line, and the level is held),
    and the two slopes the dB per octave the level was continued at (0 when
    held; the low one None with a high-pass).
    """

    calibration: UmikCalibration
    sample_rate: int
    fft_size: int
    frequencies_hz: np.ndarray
    response: np.ndarray
    inverse: np.ndarray
    impulse_response: np.ndarray
    inverse_impulse_response: np.ndarray
    measured_hz: tuple[float, float]
    supported_hz: tuple[float, float]
    continuation: Continuation
    max_extension_db: float
    high_pass_order: int | None
    high_pass_corner_hz: float | None
    low_slope_db_per_octave: float | None
    high_slope_db_per_octave: float
    assumptions: tuple[str, str]

    @property
    def phase_deg(self) -> np.ndarray:
        """The estimated mic phase in degrees at each bin, unwrapped from 0 Hz.
        Positive is a lead: a high-pass leads in the bass."""
        return np.degrees(np.unwrap(np.angle(self.response)))

    @property
    def inverse_phase_deg(self) -> np.ndarray:
        """The inverse's phase in degrees: the mic phase with its sign reversed."""
        return np.degrees(np.unwrap(np.angle(self.inverse)))

    def apply_inverse(self, samples: np.ndarray) -> np.ndarray:
        """A UMIK-1 recording with the estimated mic response removed.

        `samples` at `sample_rate`, time along the first axis (one or more
        channels). The inverse filter is causal and adds no delay; the result
        keeps the recording's length, cut where the filter's tail runs on.
        """
        x = np.asarray(samples, dtype=float)
        if x.ndim == 0 or x.shape[0] == 0:
            raise ValueError("the recording must hold at least one sample")
        h = self.inverse_impulse_response.reshape((-1,) + (1,) * (x.ndim - 1))
        return oaconvolve(x, h, axes=0)[: x.shape[0]]


def estimate_umik_phase(
    calibration: UmikCalibration,
    *,
    sample_rate: int = UMIK_SAMPLE_RATE,
    fft_size: int = DEFAULT_FFT_SIZE,
    continuation: Continuation = "high-pass",
    max_extension_db: float = MAX_EXTENSION_DB,
) -> UmikPhaseEstimate:
    """The minimum-phase estimate of the UMIK-1's response from its calibration
    curve, with its inverse, at `sample_rate` (48 kHz, D-23).

    `continuation` says what the level is taken to be beyond the file:
    "high-pass" goes on below it as the high-pass fitted to the bottom octave
    and above it at the top octave's slope, "slope" at the outermost octave's
    slope at both ends, "hold" keeps the edge values. Either way it moves at
    most `max_extension_db` from the edge. Raises
    ValueError when the file reaches past Nyquist at `sample_rate`, when
    `fft_size` is not a power of two fine enough to resolve the level below the
    file, or for an unknown continuation or a bad extension limit.
    """
    if not (isinstance(sample_rate, int) and sample_rate > 0):
        raise ValueError(
            f"the sample rate must be a positive whole number of Hz, not {sample_rate!r}"
        )
    low, high = calibration.coverage_hz
    nyquist = sample_rate / 2
    if high > nyquist:
        raise ValueError(
            f"the calibration file reaches {high:.1f} Hz, past the Nyquist frequency "
            f"{nyquist:.1f} Hz at {sample_rate} Hz; the UMIK-1 records at {UMIK_SAMPLE_RATE} Hz"
        )
    if not (isinstance(fft_size, int) and fft_size >= 2 and fft_size & (fft_size - 1) == 0):
        raise ValueError(f"fft_size must be a power of two, not {fft_size!r}")
    spacing = sample_rate / fft_size
    if spacing * MIN_BINS_BELOW > low:
        raise ValueError(
            f"fft_size {fft_size} gives a bin spacing of {spacing:.2f} Hz at {sample_rate} Hz; "
            f"at least {MIN_BINS_BELOW} bins must lie below the file's {low:.1f} Hz"
        )
    if continuation not in CONTINUATIONS:
        raise ValueError(f"continuation must be one of {CONTINUATIONS}, not {continuation!r}")
    if not (np.isfinite(max_extension_db) and max_extension_db >= 0):
        raise ValueError(
            f"max_extension_db must be a finite number of dB, 0 or more, not {max_extension_db!r}"
        )

    file_hz = np.asarray(calibration.frequencies_hz, dtype=float)
    file_db = np.asarray(calibration.response_db, dtype=float)
    order: int | None = None
    corner: float | None = None
    low_slope: float | None = 0.0
    high_slope = 0.0
    if continuation == "high-pass":
        fitted = _fit_high_pass(file_hz, file_db)
        if fitted is not None:
            (order, corner), low_slope = fitted, None
    if continuation == "slope":
        low_slope = _octave_slope(file_hz, file_db, at_low_end=True)
    if continuation != "hold":
        high_slope = _octave_slope(file_hz, file_db, at_low_end=False)

    frequencies = np.arange(fft_size // 2 + 1) * spacing
    level_db = np.empty_like(frequencies)
    inside = (frequencies >= low) & (frequencies <= high)
    level_db[inside] = -calibration.correction_db(frequencies[inside])
    below = frequencies < low
    above = frequencies > high
    # 0 Hz sits infinitely far down; it takes the furthest level allowed.
    under = np.maximum(frequencies[below], np.finfo(float).tiny)
    if order is not None and corner is not None:
        change = _high_pass_db(under, order, corner) - _high_pass_db(low, order, corner)
    else:
        change = (low_slope or 0.0) * np.log2(under / low)
    level_db[below] = file_db[0] + np.clip(change, -max_extension_db, max_extension_db)
    level_db[above] = file_db[-1] + np.clip(
        high_slope * np.log2(frequencies[above] / high), -max_extension_db, max_extension_db
    )

    response = _minimum_phase(level_db, fft_size)
    inverse = 1.0 / response
    limit = float(max_extension_db)
    supported = (SUPPORTED_LOW_FACTOR * low, SUPPORTED_HIGH_FACTOR * high)
    return UmikPhaseEstimate(
        calibration=calibration,
        sample_rate=sample_rate,
        fft_size=fft_size,
        frequencies_hz=_read_only(frequencies),
        response=_read_only(response),
        inverse=_read_only(inverse),
        impulse_response=_read_only(np.fft.irfft(response, fft_size)),
        inverse_impulse_response=_read_only(np.fft.irfft(inverse, fft_size)),
        measured_hz=(low, high),
        supported_hz=supported,
        continuation=continuation,
        max_extension_db=limit,
        high_pass_order=order,
        high_pass_corner_hz=corner,
        low_slope_db_per_octave=low_slope,
        high_slope_db_per_octave=high_slope,
        assumptions=(
            _assumption("below", low, file_db[0], continuation, low_slope, limit, order, corner),
            _assumption("above", high, file_db[-1], continuation, high_slope, limit, end=nyquist),
        ),
    )


def _octave_slope(file_hz: np.ndarray, file_db: np.ndarray, *, at_low_end: bool) -> float:
    """The least-squares slope, in dB per octave, of the file's outermost octave
    at one end (at least its two outermost points). Positive when the level
    rises with frequency."""
    if at_low_end:
        chosen = file_hz <= 2 * file_hz[0]
        chosen[:2] = True
    else:
        chosen = file_hz >= file_hz[-1] / 2
        chosen[-2:] = True
    octaves = np.log2(file_hz[chosen])
    return float(np.polyfit(octaves, file_db[chosen], 1)[0])


def _high_pass_db(frequencies_hz: np.ndarray | float, order: int, corner_hz: float) -> np.ndarray:
    """The level in dB of a Butterworth high-pass of `order` at `corner_hz`."""
    # -10 log10(1 + (fc / f)^(2n)), in logarithms so that 0 Hz does not overflow.
    log_ratio = np.log(corner_hz) - np.log(np.asarray(frequencies_hz, dtype=float))
    return -10.0 / np.log(10.0) * np.logaddexp(0.0, 2 * order * log_ratio)


def _fit_high_pass(file_hz: np.ndarray, file_db: np.ndarray) -> tuple[int, float] | None:
    """The order and corner of the high-pass whose shape fits the file's bottom
    octave (at least its two lowest points) best in least squares, its level
    taken relative to the file's lowest point. None when no high-pass fits it
    better than a flat line: a bottom octave that is flat, or rises toward the
    bottom."""
    chosen = file_hz <= 2 * file_hz[0]
    chosen[:2] = True
    hz, change = file_hz[chosen], file_db[chosen] - file_db[0]
    low = file_hz[0]

    def misfit(log_corner: float, order: int) -> float:
        corner = float(np.exp(log_corner))
        shape = _high_pass_db(hz, order, corner) - _high_pass_db(low, order, corner)
        return float(np.sum((shape - change) ** 2))

    grid = np.log(np.geomspace(HIGH_PASS_CORNERS[0] * low, HIGH_PASS_CORNERS[1] * low, 200))
    best: tuple[float, int, float] | None = None
    flat = float(np.sum(change**2))
    for order in HIGH_PASS_ORDERS:
        errors = [misfit(g, order) for g in grid]
        i = int(np.argmin(errors))
        bounds = (grid[max(i - 1, 0)], grid[min(i + 1, grid.size - 1)])
        found = minimize_scalar(misfit, bounds=bounds, args=(order,), method="bounded")
        log_corner, error = (found.x, found.fun) if found.fun < errors[i] else (grid[i], errors[i])
        if best is None or error < best[0]:
            best = (error, order, float(np.exp(log_corner)))
    if best is None or best[0] >= flat:
        return None
    return best[1], best[2]


def _minimum_phase(level_db: np.ndarray, fft_size: int) -> np.ndarray:
    """The minimum-phase response with `level_db` at the bins of a real FFT,
    from the folded real cepstrum."""
    log_level = level_db * (np.log(10.0) / 20.0)
    cepstrum = np.fft.irfft(log_level, fft_size)
    fold = np.zeros(fft_size)
    fold[0] = 1.0
    fold[1 : fft_size // 2] = 2.0
    fold[fft_size // 2] = 1.0
    return np.exp(np.fft.rfft(cepstrum * fold))


def _assumption(
    side: str,
    edge_hz: float,
    edge_db: float,
    continuation: Continuation,
    slope: float | None,
    limit: float,
    order: int | None = None,
    corner: float | None = None,
    *,
    end: float | None = None,
) -> str:
    span = f"{side} {edge_hz:.1f} Hz" + (f", up to {end:.1f} Hz," if end is not None else "")
    if continuation == "hold":
        how = f"is held at the file's {edge_db:+.2f} dB"
    elif continuation == "high-pass" and side == "below" and order is None:
        how = (
            f"is held at the file's {edge_db:+.2f} dB, as no high-pass fits the bottom "
            "octave better than a flat line"
        )
    elif slope is None:
        how = (
            f"goes on from the file's {edge_db:+.2f} dB as an order-{order} high-pass with "
            f"its corner at {corner:.2f} Hz, fitted to the bottom octave, moving at most "
            f"{limit:g} dB"
        )
    else:
        how = (
            f"goes on from the file's {edge_db:+.2f} dB at {slope:+.2f} dB per octave, "
            f"moving at most {limit:g} dB"
        )
    return f"{span} the level is not measured: it {how} (assumed)"


def _read_only(array: np.ndarray) -> np.ndarray:
    array = np.array(array)
    array.flags.writeable = False
    return array
