"""Cross-feed cap presets from a synthetic listening geometry (D-18, D-25, D-26, Q-05).

The cap limits the opposite speaker's output against the direct one, one
frequency at a time, with only one input playing: `|Hcross(f)| <= C(f) |Hdirect(f)|`
(cross-feed-cap.md, Enforce during training). `cross_feed_cap` builds `C(f)` for
the three runs of the sensitivity check (D-26):

- `strict`: −33 dB from the bass edge to the taper start (P-19).
- `loose`: −20 dB over the same band, close to the BBC's measurement.
- `none`: no cap; the cross paths are available at every frequency, above the
  upper limit too, so the run shows where the optimiser puts cross-feed.

In the capped presets the cap tapers to zero gain between the taper start and
the upper limit with amplitude multiplier `cos²[(π/2)(f − start)/(upper − start)]`,
and no cross path is built from the upper limit up (D-25). Below the bass edge,
80 Hz, cross-feed is exempt (D-18) unless `bass_cap_db` names a cap there, for
the separate comparison with and without a bass cap (Q-05).

The upper limit and taper start come from the listening geometry
(cross-feed-cap.md, Why stop near 514 Hz?), not from a measured distance or
cube size: the speakers sit at `(±R sin θ, R cos θ, 0)` and the cube of side
`2h` is centred on the listener at the origin. The largest change of the direct
path-length difference from the centre, Δ, is at ear height on the cube's
vertical edges, and the upper limit keeps the cross speaker within a quarter
cycle there: `f < c / (4Δ)`. The taper starts halfway, at an eighth of a cycle.
For a 30 cm cube at 1.2 m and ±30° this is 514 Hz and 257 Hz.

Every ratio is a linear amplitude ratio, `|opposite| / |direct|`; the `_db` view
is `20 log10` of it. An exempt band is infinity; no cross path is 0.
"""

import math
from dataclasses import dataclass
from typing import Literal

import numpy

Mode = Literal["strict", "loose", "none"]

MODES: tuple[Mode, ...] = ("strict", "loose", "none")
"""The three runs of the sensitivity check (D-26)."""

STRICT_CAP_DB = -33.0
"""The strict cap from the bass edge to the taper start (P-19)."""

LOOSE_CAP_DB = -20.0
"""The loose cap over the same band (P-19)."""

BASS_EDGE_HZ = 80.0
"""Where the bass exemption ends and the cap begins (D-18; P-23 is parked)."""

DISTANCE_M = 1.2
"""The example listening distance of cross-feed-cap.md (D-25)."""

CUBE_M = 0.3
"""The example listening volume: a cube of this side centred on the listener."""

SPEAKER_ANGLE_DEG = 30.0
"""Each speaker's angle from straight ahead."""

SPEED_OF_SOUND_M_S = 343.0


@dataclass(frozen=True)
class CrossFeedLimits:
    """The frequencies a listening geometry sets (D-25)."""

    distance_m: float
    cube_m: float
    speaker_angle_deg: float
    speed_of_sound_m_s: float
    path_difference_m: float
    """Δ: the largest change of the direct path-length difference from the centre."""
    upper_limit_hz: float
    """No cross path is built from here up: a quarter cycle across Δ."""
    taper_start_hz: float
    """The taper starts here, halfway to the upper limit (45°)."""


def _positive(name: str, value: float) -> float:
    value = float(value)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be positive and finite, got {value}")
    return value


def cross_feed_limits(
    *,
    distance_m: float = DISTANCE_M,
    cube_m: float = CUBE_M,
    speaker_angle_deg: float = SPEAKER_ANGLE_DEG,
    speed_of_sound_m_s: float = SPEED_OF_SOUND_M_S,
) -> CrossFeedLimits:
    """The upper limit and taper start for a synthetic listening geometry."""
    distance = _positive("distance_m", distance_m)
    cube = _positive("cube_m", cube_m)
    speed = _positive("speed_of_sound_m_s", speed_of_sound_m_s)
    angle = float(speaker_angle_deg)
    if not math.isfinite(angle) or not 0.0 < angle < 90.0:
        raise ValueError(f"speaker angle must be between 0 and 90 degrees, got {angle}")
    half = cube / 2
    if half >= distance * math.cos(math.radians(angle)):
        raise ValueError(f"a {cube} m cube does not fit in front of speakers at {distance} m")
    sx = distance * math.sin(math.radians(angle))
    sy = distance * math.cos(math.radians(angle))
    # The difference is zero at the centre by symmetry; raising the ear only
    # shrinks it, so its largest magnitude is on a corner of the z = 0 square.
    delta = max(
        abs(math.hypot(x - sx, y - sy) - math.hypot(x + sx, y - sy))
        for x in (-half, half)
        for y in (-half, half)
    )
    upper = speed / (4 * delta)
    return CrossFeedLimits(
        distance_m=distance,
        cube_m=cube,
        speaker_angle_deg=angle,
        speed_of_sound_m_s=speed,
        path_difference_m=delta,
        upper_limit_hz=upper,
        taper_start_hz=upper / 2,
    )


@dataclass(frozen=True)
class CrossFeedCap:
    """`C(f)`: the largest cross over direct amplitude ratio at each frequency."""

    mode: Mode
    cap_db: float | None
    """The cap from the bass edge to the taper start; None for `none`."""
    bass_cap_db: float | None
    """The cap below the bass edge; None leaves the bass exempt (D-18)."""
    bass_edge_hz: float
    limits: CrossFeedLimits
    """The geometry's limits, kept with `none` too for reporting (D-26)."""

    def ratio(self, frequencies_hz: numpy.ndarray) -> numpy.ndarray:
        """The cap as a linear amplitude ratio: infinity where exempt, 0 where
        no cross path is built."""
        f = numpy.asarray(frequencies_hz, dtype=float)
        if not numpy.all(numpy.isfinite(f)) or numpy.any(f < 0):
            raise ValueError("frequencies must be finite and not negative")
        if self.cap_db is None:
            ratio = numpy.full(f.shape, numpy.inf)
        else:
            start = self.limits.taper_start_hz
            upper = self.limits.upper_limit_hz
            level = 10.0 ** (self.cap_db / 20.0)
            phase = numpy.clip((f - start) / (upper - start), 0.0, 1.0)
            ratio = level * numpy.cos(numpy.pi / 2 * phase) ** 2
            ratio = numpy.where(f >= upper, 0.0, ratio)
        bass = numpy.inf if self.bass_cap_db is None else 10.0 ** (self.bass_cap_db / 20.0)
        return numpy.where(f < self.bass_edge_hz, bass, ratio)

    def ratio_db(self, frequencies_hz: numpy.ndarray) -> numpy.ndarray:
        """`20 log10` of `ratio`: +inf where exempt, −inf where no cross path."""
        with numpy.errstate(divide="ignore"):
            return 20.0 * numpy.log10(self.ratio(frequencies_hz))

    def cross_path_built(self, frequencies_hz: numpy.ndarray) -> numpy.ndarray:
        """Whether a cross path exists at each frequency (D-25)."""
        return self.ratio(frequencies_hz) > 0.0


def cross_feed_cap(
    mode: Mode = "strict",
    *,
    bass_cap_db: float | None = None,
    bass_edge_hz: float = BASS_EDGE_HZ,
    distance_m: float = DISTANCE_M,
    cube_m: float = CUBE_M,
    speaker_angle_deg: float = SPEAKER_ANGLE_DEG,
    speed_of_sound_m_s: float = SPEED_OF_SOUND_M_S,
) -> CrossFeedCap:
    """A cap preset of the sensitivity check (D-26) for a synthetic geometry.

    `mode` is `strict`, `loose` or `none`. `bass_cap_db`, if given, caps the band
    below `bass_edge_hz` for the comparison with and without a bass cap (Q-05).
    """
    levels = {"strict": STRICT_CAP_DB, "loose": LOOSE_CAP_DB, "none": None}
    if mode not in levels:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    if bass_cap_db is not None:
        bass_cap_db = float(bass_cap_db)
        if not math.isfinite(bass_cap_db):
            raise ValueError(f"bass_cap_db must be finite, got {bass_cap_db}")
    edge = _positive("bass_edge_hz", bass_edge_hz)
    limits = cross_feed_limits(
        distance_m=distance_m,
        cube_m=cube_m,
        speaker_angle_deg=speaker_angle_deg,
        speed_of_sound_m_s=speed_of_sound_m_s,
    )
    cap_db = levels[mode]
    if cap_db is not None and limits.taper_start_hz <= edge:
        raise ValueError(
            f"the taper would start at {limits.taper_start_hz:.0f} Hz, "
            f"not above the {edge:.0f} Hz bass edge; a {limits.cube_m} m cube is too wide"
        )
    return CrossFeedCap(
        mode=mode,
        cap_db=cap_db,
        bass_cap_db=bass_cap_db,
        bass_edge_hz=edge,
        limits=limits,
    )
