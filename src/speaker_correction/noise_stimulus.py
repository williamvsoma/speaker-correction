"""Pink noise at a fixed RMS level as a take's stimulus for the SPL estimate (Q-06,
D-27, P-18, P-27, P-28).

The at-home full-scale estimate plays the same pink noise through one speaker and
then both, reads the sound level at the seat with the UMIK-1 for each take, and
works out the full-scale level from the difference in digital level
(measurement.md, Estimating the full-scale level). The recipe takes noise at
-22 dBFS RMS or lower (`SPL_ESTIMATE_MAX_DBFS`); a louder request is a ValueError.

A take names its noise by the settings of `pink_noise.PinkNoise`: the band, the
duration, the fixed RMS level, the fade and the seed. `pink_noise_stimulus` makes it
with the #29 generator (`pink_noise.generate_pink_noise`) on the speakers named,
with silence before it (`lead_s`) and after it (`tail_s`), and gives the take:

- `reference`: one line of text that names every setting, so the same drive can be
  made again from it (`noise_from_reference`), sample for sample. It is what the
  take manifest keeps as the take's stimulus.
- `drive`: the exact speaker channels to play, (frames, speakers) floats already on
  the interface's 24-bit grid, so what is checked, played and saved is the same
  samples. The same noise plays on each speaker named, so one speaker's channel is
  the same whether it plays alone or with the other.
- `noise_frames`: where in the drive the noise plays, `(start, end)`.
- `window_frames`: the steady measurement window, `(start, end)`: the noise less
  its fade at each end and less `settle_s` after the fade in, so the room's sound
  and a slow sound-level reading have settled. The SPL is read over this window.
- `window_rms_dbfs`: the digital RMS level of each speaker playing, over the
  window, on the drive's samples; `window_power_dbfs` is the route's total, the
  power of all its speakers' channels added (both speakers read 3.01 dB above one).

The requested level is the noise's RMS as the generator sets it, fades included; the
window's RMS is what the drive holds there, within a few hundredths of a dB of it on
a noise of several seconds.

The noise passes the pre-check twice before it can play, whichever speakers it is
routed to: alone, as it is generated, and then as the whole drive, padded and on the
grid, from the playback history and against the limits the caller gives. A noise
refused at either raises `SignalRefused` and no drive exists to play.
`record_noise_take` plays the drive through `measurement.record_take`, whose session
checks it once more from its own history before any frame goes to the device, and
the take keeps the reference, the noise and window frames on the playback clock and
the window's levels in the drive's level table. Nothing here opens a device.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from speaker_correction.audio_device import SAMPLE_RATE
from speaker_correction.fixed_level import SignalRefused, rms_level_dbfs
from speaker_correction.measurement import (
    SPEAKERS,
    CaptureSetup,
    TakeFailed,
    quantize_drive,
    record_take,
)
from speaker_correction.pink_noise import PinkNoise, generate_pink_noise
from speaker_correction.playback import PlaybackSession
from speaker_correction.precheck import SustainedLimits, Verdict, precheck
from speaker_correction.sustained import SustainedState
from speaker_correction.takes import DATA_FOLDER, DRIVE_FULL_SCALE, MANIFEST_PATH, Scalar

REFERENCE_KIND = "pink-noise"
"""The first word of every pink-noise stimulus's reference."""

SPL_ESTIMATE_MAX_DBFS = -22.0
"""Q-06, measurement.md: the full-scale estimate plays pink noise at -22 dBFS RMS
or lower."""

DEFAULT_SETTLE_S = 1.0
"""Left out of the window after the fade in: the room's sound builds up within its
decay time, and a slow sound-level reading settles in about a second."""

NOISE = "noise"
"""The noise's frames in a take's playback table: `noise_start_frame` and
`noise_end_frame`, on the playback clock."""

WINDOW = "window"
"""The steady measurement window's frames in a take's playback table:
`window_start_frame` and `window_end_frame`, on the playback clock."""

_FLOATS = (
    "duration_s",
    "level_dbfs",
    "start_hz",
    "stop_hz",
    "fade_s",
    "lead_s",
    "tail_s",
    "settle_s",
)


@dataclass(frozen=True, eq=False)
class NoiseStimulus:
    """Pink noise ready to play as a take's drive, checked by the pre-check.

    `drive` is (frames, speakers) floats on the 24-bit grid, read-only: `lead_s` of
    silence, the noise on the `speakers` named (the others silent), `tail_s` of
    silence. `noise_frames` is where the noise is in it, `window_frames` the steady
    measurement window. `verdict` is the pre-check's verdict on the whole drive from
    the history it was made for."""

    noise: PinkNoise
    sample_rate: int
    speakers: tuple[str, ...]
    lead_s: float
    tail_s: float
    settle_s: float
    drive: np.ndarray
    noise_frames: tuple[int, int]
    window_frames: tuple[int, int]
    verdict: Verdict

    @property
    def route(self) -> str:
        """The speakers the noise plays on, as the reference names them: `left`,
        `right` or `left+right`."""
        return "+".join(self.speakers)

    @property
    def reference(self) -> str:
        """Every setting, as one line of text: `noise_from_reference` reads it back."""
        noise = self.noise
        fields = [
            REFERENCE_KIND,
            f"duration_s={noise.duration_s!r}",
            f"level_dbfs={noise.level_dbfs!r}",
            f"start_hz={noise.start_hz!r}",
            f"stop_hz={noise.stop_hz!r}",
            f"fade_s={noise.fade_s!r}",
            f"seed={noise.seed}",
            f"speakers={self.route}",
            f"lead_s={self.lead_s!r}",
            f"tail_s={self.tail_s!r}",
            f"settle_s={self.settle_s!r}",
            f"sample_rate={self.sample_rate}",
        ]
        return " ".join(fields)

    @property
    def window_rms_dbfs(self) -> dict[str, float]:
        """Each playing speaker's digital RMS level over the window, in dBFS (a tone
        whose peaks touch full scale reads -3 dBFS), on the drive's samples."""
        first, last = self.window_frames
        return {
            name: rms_level_dbfs(self.drive[first:last, SPEAKERS.index(name)])
            for name in self.speakers
        }

    @property
    def window_power_dbfs(self) -> float:
        """The route's digital level over the window: the power of every playing
        speaker's channel added, in dBFS. The full-scale estimate works from the
        difference between routes."""
        total = sum(10 ** (level / 10) for level in self.window_rms_dbfs.values())
        return 10 * math.log10(total)

    def level_entries(self) -> dict[str, Scalar]:
        """What the take's drive level table keeps for the SPL estimate: the
        requested level, the route, each playing speaker's window RMS
        (`window_<speaker>_rms_dbfs`) and the route's window power."""
        entries: dict[str, Scalar] = {
            "requested_rms_dbfs": float(self.noise.level_dbfs),
            "route": self.route,
        }
        for name, level in self.window_rms_dbfs.items():
            entries[f"window_{name}_rms_dbfs"] = level
        entries["window_power_dbfs"] = self.window_power_dbfs
        return entries


def pink_noise_stimulus(
    noise: PinkNoise,
    sample_rate: int = SAMPLE_RATE,
    *,
    limits: SustainedLimits,
    history: Sequence[SustainedState],
    speakers: Sequence[str] | None = None,
    lead_s: float = 0.0,
    tail_s: float = 0.0,
    settle_s: float = DEFAULT_SETTLE_S,
) -> NoiseStimulus:
    """The pink noise `noise` as a take's drive for the SPL estimate at
    `sample_rate` (48 kHz by default), one channel per speaker of `history`, checked
    from `history` against `limits`.

    `speakers` names who plays it (`left`, `right`; all of the history's speakers
    when omitted). `lead_s` and `tail_s` are the silence before and after it, and
    `settle_s` the time left out of the window after the fade in, each rounded to
    whole frames. Raises `SignalRefused` when the pre-check refuses the noise or the
    drive, and ValueError for a level above `SPL_ESTIMATE_MAX_DBFS` or settings that
    cannot make the noise or leave no window.
    """
    if not noise.level_dbfs <= SPL_ESTIMATE_MAX_DBFS:
        raise ValueError(
            f"the SPL estimate plays pink noise at {SPL_ESTIMATE_MAX_DBFS} dBFS RMS or "
            f"lower, not {noise.level_dbfs} dBFS"
        )
    history = tuple(history)
    names = SPEAKERS[: len(history)]
    chosen = names if speakers is None else tuple(speakers)
    if not chosen or len(set(chosen)) != len(chosen) or any(s not in names for s in chosen):
        raise ValueError(
            f"pink noise plays on one or more of the speakers {names}, each once, not {chosen}"
        )
    for name, seconds in (("lead_s", lead_s), ("tail_s", tail_s), ("settle_s", settle_s)):
        if not (math.isfinite(seconds) and seconds >= 0):
            raise ValueError(f"{name} is a finite number of seconds, 0 or more, not {seconds}")
    if sample_rate != int(sample_rate):
        raise ValueError(f"the sample rate is a whole number of hertz, not {sample_rate}")
    sample_rate = int(sample_rate)

    checked = generate_pink_noise(
        noise,
        sample_rate,
        limits=limits,
        history=history,
        speakers=[names.index(s) for s in chosen],
    )
    noise_samples = checked.samples.reshape(len(checked.samples), -1)
    lead = round(lead_s * sample_rate)
    tail = round(tail_s * sample_rate)
    fade = round(noise.fade_s * sample_rate)
    settle = round(settle_s * sample_rate)
    frames = len(noise_samples)
    window = (lead + fade + settle, lead + frames - fade)
    if window[1] - window[0] < 1:
        raise ValueError(
            f"{noise.duration_s} s of noise less its fades ({noise.fade_s} s each) and "
            f"{settle_s} s to settle leaves no steady window"
        )
    padded = np.zeros((lead + frames + tail, len(history)))
    padded[lead : lead + frames] = noise_samples
    try:
        drive = quantize_drive(padded) / DRIVE_FULL_SCALE
    except ValueError as error:
        raise ValueError(f"the noise does not fit the 24-bit grid: {error}") from error
    drive.flags.writeable = False
    verdict = precheck(drive, sample_rate, limits, history)
    if not verdict.plays:
        raise SignalRefused(drive, noise.level_dbfs, verdict)
    return NoiseStimulus(
        noise=noise,
        sample_rate=sample_rate,
        speakers=chosen,
        lead_s=float(lead_s),
        tail_s=float(tail_s),
        settle_s=float(settle_s),
        drive=drive,
        noise_frames=(lead, lead + frames),
        window_frames=window,
        verdict=verdict,
    )


def noise_from_reference(reference: str) -> tuple[PinkNoise, dict[str, Any]]:
    """The noise and the other settings a `NoiseStimulus.reference` names, as
    `pink_noise_stimulus(noise, limits=..., history=..., **options)` takes them. A
    text that is not such a reference is a ValueError."""
    kind, *fields = reference.split(" ")
    if kind != REFERENCE_KIND:
        raise ValueError(
            f"a pink-noise reference starts with {REFERENCE_KIND!r}, not {reference!r}"
        )
    values: dict[str, str] = {}
    for field in fields:
        name, sep, value = field.partition("=")
        if not sep or name in values:
            raise ValueError(f"{reference!r}: {field!r} is not one name=value setting")
        values[name] = value
    expected = {*_FLOATS, "seed", "speakers", "sample_rate"}
    if set(values) != expected:
        missing = ", ".join(sorted(expected - set(values)))
        extra = ", ".join(sorted(set(values) - expected))
        raise ValueError(
            f"{reference!r}: missing {missing or 'nothing'}, unknown {extra or 'none'}"
        )
    try:
        numbers = {name: float(values[name]) for name in _FLOATS}
        seed = int(values["seed"])
        sample_rate = int(values["sample_rate"])
    except ValueError as error:
        raise ValueError(f"{reference!r}: {error}") from error
    noise = PinkNoise(
        duration_s=numbers["duration_s"],
        level_dbfs=numbers["level_dbfs"],
        start_hz=numbers["start_hz"],
        stop_hz=numbers["stop_hz"],
        fade_s=numbers["fade_s"],
        seed=seed,
    )
    return noise, {
        "sample_rate": sample_rate,
        "speakers": tuple(values["speakers"].split("+")),
        "lead_s": numbers["lead_s"],
        "tail_s": numbers["tail_s"],
        "settle_s": numbers["settle_s"],
    }


def record_noise_take(
    stimulus: NoiseStimulus,
    *,
    take_id: str,
    session: PlaybackSession,
    setup: CaptureSetup,
    position: str,
    level: str,
    day: str,
    portion: str,
    block_frames: int = 4800,
    manifest: Path = MANIFEST_PATH,
    data_folder: Path = DATA_FOLDER,
) -> str:
    """Record one take of `stimulus` (`measurement.record_take`): its drive plays
    through the session's pre-check while `setup` captures, the manifest keeps its
    reference as the take's stimulus, the drive's playback table gains the noise's
    and the window's frames on the playback clock (`noise_start_frame`,
    `noise_end_frame`, `window_start_frame`, `window_end_frame`), and its level table
    gains `NoiseStimulus.level_entries`.

    A stimulus made at another rate than the device plays is refused as
    `TakeFailed('drive', ...)` before anything opens; a drive the session's
    pre-check refuses raises `TakeFailed('refused', ...)` and sends the device no
    frame."""
    rate = session.device.sample_rate
    if stimulus.sample_rate != rate:
        raise TakeFailed(
            "drive",
            f"take {take_id!r}: the noise was made at {stimulus.sample_rate} Hz and the "
            f"device plays at {rate} Hz",
        )
    return record_take(
        stimulus.drive,
        take_id=take_id,
        session=session,
        setup=setup,
        position=position,
        level=level,
        day=day,
        stimulus=stimulus.reference,
        portion=portion,
        block_frames=block_frames,
        stimulus_frames={NOISE: stimulus.noise_frames, WINDOW: stimulus.window_frames},
        drive_level=stimulus.level_entries(),
        manifest=manifest,
        data_folder=data_folder,
    )
