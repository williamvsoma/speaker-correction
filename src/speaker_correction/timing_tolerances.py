"""Timing tolerances by frequency band, set before measuring (P-34, D-23).

The alignment puts the measurement mic's samples on the playback clock's time
grid from fixed sweep markers; independent markers then show how far off it
still is. How far off it may be is policy, chosen before the recording: band
edges, and the phase error each band may carry. A timing error of t seconds
shifts the phase at frequency f by 360 f t degrees, most at the band's upper
edge, so a band's tolerance is its allowance over 360 times its upper edge. At
10 kHz, 7.5 degrees is a tenth of a sample at 48 kHz; the same allowance gives a
lower band a wider tolerance.

Nothing here reads a take: the policy goes in, the limits come out, and an
observed residual is compared with them (`TimingTolerances.within`) without
changing them. `TimingTolerances.toml` writes the rows for the
`alignment.timing_bands` entry in `rig/measured.toml`.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass

SAMPLE_RATE = 48000
"""The rate the tolerances are given in samples at (D-23)."""

LARGEST_ALLOWANCE_DEG = 180.0
"""A phase error of half a cycle or more cannot be told from one the other way."""


@dataclass(frozen=True)
class TimingBand:
    """One band's policy (edges in Hz, phase allowance in degrees) and the timing
    tolerance it gives, in seconds and in samples at the tolerances' rate."""

    name: str
    low_hz: float
    high_hz: float
    phase_allowance_deg: float
    tolerance_s: float
    tolerance_samples: float

    def row(self) -> dict[str, float]:
        return {
            "low_hz": self.low_hz,
            "high_hz": self.high_hz,
            "phase_allowance_deg": self.phase_allowance_deg,
            "tolerance_samples": self.tolerance_samples,
            "tolerance_s": self.tolerance_s,
        }


@dataclass(frozen=True)
class TimingTolerances:
    """The timing tolerance of each band, in the order the policy named them."""

    sample_rate: int
    bands: tuple[TimingBand, ...]

    def band(self, name: str) -> TimingBand:
        for band in self.bands:
            if band.name == name:
                return band
        raise KeyError(f"no timing band named {name!r}")

    def within(self, residual_samples: float) -> dict[str, bool]:
        """For each band, whether a marker's remaining timing error, in samples at
        the tolerances' rate and early or late, is within its tolerance."""
        residual = float(residual_samples)
        if not math.isfinite(residual):
            raise ValueError(
                f"a marker's residual must be a finite number of samples, not {residual}"
            )
        return {band.name: abs(residual) <= band.tolerance_samples for band in self.bands}

    def rows(self) -> dict[str, dict[str, float]]:
        """Rows keyed by band: edges in Hz, allowance in degrees, tolerance in
        samples and in seconds, for `alignment.timing_bands`."""
        return {band.name: band.row() for band in self.bands}

    def toml(self) -> str:
        """The `[alignment]` entries for `rig/measured.toml`: the rate the samples
        are at and one `alignment.timing_bands` table per band."""
        lines = ["[alignment]", f"timing_bands_sample_rate = {self.sample_rate}"]
        for name, row in self.rows().items():
            lines += ["", f"[alignment.timing_bands.{_toml_key(name)}]"]
            lines += [f"{key} = {value!r}" for key, value in row.items()]
        return "\n".join(lines) + "\n"


def timing_tolerances(
    bands: Mapping[str, tuple[float, float]],
    phase_allowance_deg: float | Mapping[str, float],
    sample_rate: int = SAMPLE_RATE,
) -> TimingTolerances:
    """Each band's timing tolerance from the policy set before measuring.

    `bands` maps a band's name to its (lower, upper) edge in Hz.
    `phase_allowance_deg` is the phase error permitted, in degrees: one for every
    band, or a mapping naming each band's. A band's tolerance is
    allowance / (360 * upper edge) seconds, and that times `sample_rate` in
    samples. Missing, nonpositive or unsupported values are a ValueError: an
    edge must be finite, above 0 Hz and at most Nyquist, the lower below the
    upper; an allowance finite, above 0 and below 180 degrees."""
    rate = _sample_rate(sample_rate)
    if not isinstance(bands, Mapping) or not bands:
        raise ValueError("a timing policy needs at least one band, named with its edges in Hz")
    allowances = _allowances(phase_allowance_deg, bands)
    result = []
    for name, edges in bands.items():
        low, high = _edges(name, edges, rate)
        allowance = allowances[name]
        tolerance_s = allowance / (360.0 * high)
        result.append(TimingBand(name, low, high, allowance, tolerance_s, tolerance_s * rate))
    return TimingTolerances(rate, tuple(result))


def _sample_rate(sample_rate) -> int:
    if (
        isinstance(sample_rate, bool)
        or not isinstance(sample_rate, int | float)
        or not math.isfinite(sample_rate)
        or sample_rate <= 0
        or sample_rate != int(sample_rate)
    ):
        raise ValueError(
            f"the sample rate must be a whole number of hertz above 0, not {sample_rate}"
        )
    return int(sample_rate)


def _edges(name, edges, rate: int) -> tuple[float, float]:
    if not isinstance(name, str) or not name:
        raise ValueError(f"a band's name must be some text, not {name!r}")
    if not isinstance(edges, tuple | list) or len(edges) != 2:
        raise ValueError(f"band {name!r} needs two edges in Hz, lower and upper, not {edges!r}")
    low, high = (_number(edge, f"band {name!r}'s edges") for edge in edges)
    if not low > 0:
        raise ValueError(f"band {name!r}'s lower edge must be above 0 Hz, not {low}")
    if not low < high:
        raise ValueError(
            f"band {name!r}'s lower edge ({low} Hz) must be below its upper ({high} Hz)"
        )
    if high > rate / 2:
        raise ValueError(
            f"band {name!r}'s upper edge ({high} Hz) is above Nyquist at {rate} Hz ({rate / 2} Hz)"
        )
    return low, high


def _allowances(phase_allowance_deg, bands: Mapping) -> dict[str, float]:
    if isinstance(phase_allowance_deg, Mapping):
        for name in bands:
            if name not in phase_allowance_deg:
                raise ValueError(f"no phase allowance for band {name!r}")
        for name in phase_allowance_deg:
            if name not in bands:
                raise ValueError(f"a phase allowance is given for what is not a band: {name!r}")
        return {name: _allowance(phase_allowance_deg[name], name) for name in bands}
    return {name: _allowance(phase_allowance_deg, name) for name in bands}


def _allowance(value, name) -> float:
    allowance = _number(value, f"band {name!r}'s phase allowance")
    if not allowance > 0:
        raise ValueError(
            f"band {name!r}'s phase allowance must be above 0 degrees, not {allowance}"
        )
    if not allowance < LARGEST_ALLOWANCE_DEG:
        raise ValueError(
            f"band {name!r}'s phase allowance must be below {LARGEST_ALLOWANCE_DEG:g} degrees, "
            f"not {allowance}"
        )
    return allowance


def _number(value, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{what} must be numbers, not {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{what} must be finite, not {number}")
    return number


def _toml_key(name: str) -> str:
    if name.replace("_", "").replace("-", "").isalnum() and name.isascii():
        return name
    return '"' + name.replace("\\", "\\\\").replace('"', '\\"') + '"'
