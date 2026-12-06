"""Music-shaped noise at a fixed level as one step of the level check's tweeter
part (D-22, D-24, P-22, P-27, P-28).

The level check raises the level in small steps until the first sign of limiting
or the ceiling (measurement.md, Level check and hearing safety). Above the 2.6 kHz
crossover it plays music-shaped noise in place of held tones: a held tone puts all
its power in the tweeter band, far beyond anything music does there (level-limits.md,
Tones and bursts). `tweeter_level_check_steps` is that recipe: a series of steps,
each the same music-shaped noise from the crossover to 15.7 kHz
(`MusicShapedNoise.tweeter_portion`, the #28 generator) at a fixed level, from
`start_dbfs` up by `step_db` to `stop_dbfs`. Every step uses the same seed, so one
step's drive is the last one's scaled by the step: 1 dB more input, and nothing
else changes, which is what "in step" is read against.

`level_check_noise` makes one step's drive on the speakers named, with silence
before it (`lead_s`) and after it (`tail_s`), and gives the take:

- `reference`: one line of text that names every setting, so the same drive can be
  made again from it (`noise_from_reference`), sample for sample. It is what the
  take manifest keeps as the take's stimulus. The series and step are not part of
  it: the same noise at the same level is the same stimulus in any series.
- `drive`: the exact speaker channels to play at the step's fixed level, (frames,
  speakers) floats already on the interface's 24-bit grid, so what is checked,
  played and saved is the same samples.
- `analysis_windows`: `noise`, where the noise plays in the drive, and `window`, its
  steady part: the noise less its fade at each end and less `settle_s` after the
  fade in, so the room's sound has built up. The level at the mic is read over it.
- `window_rms_dbfs` and `window_power_dbfs`: each playing speaker's digital RMS over
  the window, and the route's total.
- `level_check_entries`: the step's series and step number, for the take's
  `level_check` table in the manifest.

The step passes the pre-check twice before it can play: alone, as the generator
makes it, and then as the whole drive, padded and on the grid, from the playback
history and against the limits the caller gives. A step refused at either raises
`SignalRefused` and no drive exists to play. `record_level_check_take` plays the
drive through `measurement.record_take`, whose session checks it once more from its
own history before any frame goes to the device. Nothing here opens a device.
"""

import math
import re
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
from speaker_correction.music_shaped_noise import (
    DEFAULT_FADE_S,
    MusicShapedNoise,
    generate_music_shaped_noise,
)
from speaker_correction.playback import PlaybackSession
from speaker_correction.precheck import SustainedLimits, Verdict, precheck
from speaker_correction.sustained import SustainedState
from speaker_correction.takes import DATA_FOLDER, DRIVE_FULL_SCALE, MANIFEST_PATH, Scalar

REFERENCE_KIND = "music-shaped-noise"
"""The first word of every music-shaped-noise stimulus's reference."""

DEFAULT_STEP_S = 1.0
"""How long each step of the tweeter recipe plays. From a cold history a 1 s step
passes up to about -22 dBFS before the tweeter's fast limit refuses it (#28)."""

DEFAULT_SETTLE_S = 0.2
"""Left out of the window after the fade in: the room's sound builds up within a
fraction of its decay time, and it leaves most of a 1 s step to read."""

NOISE = "noise"
"""The noise's frames in a take's playback table: `noise_start_frame` and
`noise_end_frame`, on the playback clock."""

WINDOW = "window"
"""The steady window's frames in a take's playback table: `window_start_frame` and
`window_end_frame`, on the playback clock."""

_SERIES = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
"""A series is named as the manifest names takes."""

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


@dataclass(frozen=True)
class LevelCheckStep:
    """One step of a level-check series: the series' name, the step's number in it
    (from 1, in the order played) and the music-shaped noise it plays, whose level is
    the step's fixed level."""

    series: str
    step: int
    noise: MusicShapedNoise


def tweeter_level_check_steps(
    series: str,
    *,
    start_dbfs: float,
    stop_dbfs: float,
    step_db: float,
    duration_s: float = DEFAULT_STEP_S,
    fade_s: float = DEFAULT_FADE_S,
    seed: int = 0,
) -> tuple[LevelCheckStep, ...]:
    """The level check's tweeter recipe (D-22, P-28): music-shaped noise from the
    crossover up (`MusicShapedNoise.tweeter_portion`), `duration_s` long, at
    `start_dbfs` RMS and then `step_db` louder each step, up to `stop_dbfs` or the
    last step below it. Every step has the same seed and fade, so only the level
    changes. Steps are numbered from 1.

    The caller chooses the levels; none is checked here. Each step is checked when
    its drive is made (`level_check_noise`), from the history it will play after.
    A series name that is not a plain name, a step that is not a positive finite
    number of dB, a duration that is not a positive finite time, or levels that are
    not finite with the start at or below the stop are ValueErrors; the noise's
    other settings are checked when a step's drive is made."""
    _check_series(series)
    if not (math.isfinite(step_db) and step_db > 0):
        raise ValueError(f"the level rises by a positive number of dB each step, not {step_db}")
    if not (math.isfinite(duration_s) and duration_s > 0):
        raise ValueError(f"each step lasts a positive finite time, not {duration_s} s")
    if not (math.isfinite(start_dbfs) and math.isfinite(stop_dbfs) and start_dbfs <= stop_dbfs):
        raise ValueError(
            f"the series starts at a finite level at or below its finite stop, not "
            f"{start_dbfs} dBFS to {stop_dbfs} dBFS"
        )
    count = math.floor((stop_dbfs - start_dbfs) / step_db + 1e-9) + 1
    steps = tuple(
        LevelCheckStep(
            series,
            k + 1,
            MusicShapedNoise.tweeter_portion(
                duration_s, round(start_dbfs + k * step_db, 9), fade_s=fade_s, seed=seed
            ),
        )
        for k in range(count)
    )
    return steps


@dataclass(frozen=True, eq=False)
class LevelCheckNoise:
    """One level-check step's music-shaped noise, ready to play as a take's drive,
    checked by the pre-check.

    `drive` is (frames, speakers) floats on the 24-bit grid, read-only: `lead_s` of
    silence, the noise on the `speakers` named (the others silent), `tail_s` of
    silence. `noise_frames` is where the noise is in it, `window_frames` the steady
    window. `verdict` is the pre-check's verdict on the whole drive from the history
    it was made for."""

    step: LevelCheckStep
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
    def noise(self) -> MusicShapedNoise:
        return self.step.noise

    @property
    def route(self) -> str:
        """The speakers the noise plays on, as the reference names them: `left`,
        `right` or `left+right`."""
        return "+".join(self.speakers)

    @property
    def analysis_windows(self) -> dict[str, tuple[int, int]]:
        """The parts of the drive the take keeps on the playback clock, `(start, end)`
        frames into the drive: the noise, and its steady window."""
        return {NOISE: self.noise_frames, WINDOW: self.window_frames}

    @property
    def reference(self) -> str:
        """Every setting of the drive, as one line of text: `noise_from_reference`
        reads it back."""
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
        """Each playing speaker's digital RMS level over the window, in dBFS, on the
        drive's samples."""
        first, last = self.window_frames
        return {
            name: rms_level_dbfs(self.drive[first:last, SPEAKERS.index(name)])
            for name in self.speakers
        }

    @property
    def window_power_dbfs(self) -> float:
        """The route's digital level over the window: the power of every playing
        speaker's channel added, in dBFS."""
        total = sum(10 ** (level / 10) for level in self.window_rms_dbfs.values())
        return 10 * math.log10(total)

    def level_entries(self) -> dict[str, Scalar]:
        """What the take's drive level table keeps: the step's requested level, the
        route, each playing speaker's window RMS (`window_<speaker>_rms_dbfs`) and the
        route's window power."""
        entries: dict[str, Scalar] = {
            "requested_rms_dbfs": float(self.noise.level_dbfs),
            "route": self.route,
        }
        for name, level in self.window_rms_dbfs.items():
            entries[f"window_{name}_rms_dbfs"] = level
        entries["window_power_dbfs"] = self.window_power_dbfs
        return entries

    def level_check_entries(self) -> dict[str, Scalar]:
        """The take's `level_check` table: the series and the step's number in it."""
        return {"series": self.step.series, "step": self.step.step}


def level_check_noise(
    step: LevelCheckStep,
    sample_rate: int = SAMPLE_RATE,
    *,
    limits: SustainedLimits,
    history: Sequence[SustainedState],
    speakers: Sequence[str] | None = None,
    lead_s: float = 0.0,
    tail_s: float = 0.0,
    settle_s: float = DEFAULT_SETTLE_S,
) -> LevelCheckNoise:
    """The step's music-shaped noise as a take's drive at `sample_rate` (48 kHz by
    default), one channel per speaker of `history`, at the step's fixed level and
    checked from `history` against `limits`.

    `speakers` names who plays it (`left`, `right`; all of the history's speakers
    when omitted). `lead_s` and `tail_s` are the silence before and after it, and
    `settle_s` the time left out of the window after the fade in, each rounded to
    whole frames. Raises `SignalRefused` when the pre-check refuses the noise or the
    drive, and ValueError for a series or step that is not a plain name and a whole
    number from 1, or settings that cannot make the noise or leave no window.
    """
    _check_series(step.series)
    if isinstance(step.step, bool) or not isinstance(step.step, int) or step.step < 1:
        raise ValueError(f"a step is numbered by a whole number from 1, not {step.step!r}")
    history = tuple(history)
    names = SPEAKERS[: len(history)]
    chosen = names if speakers is None else tuple(speakers)
    if not chosen or len(set(chosen)) != len(chosen) or any(s not in names for s in chosen):
        raise ValueError(
            f"the noise plays on one or more of the speakers {names}, each once, not {chosen}"
        )
    for name, seconds in (("lead_s", lead_s), ("tail_s", tail_s), ("settle_s", settle_s)):
        if not (math.isfinite(seconds) and seconds >= 0):
            raise ValueError(f"{name} is a finite number of seconds, 0 or more, not {seconds}")
    if sample_rate != int(sample_rate):
        raise ValueError(f"the sample rate is a whole number of hertz, not {sample_rate}")
    sample_rate = int(sample_rate)
    noise = step.noise

    checked = generate_music_shaped_noise(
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
    return LevelCheckNoise(
        step=step,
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


def noise_from_reference(reference: str) -> tuple[MusicShapedNoise, dict[str, Any]]:
    """The noise and the other settings a `LevelCheckNoise.reference` names, as
    `level_check_noise(LevelCheckStep(series, step, noise), limits=..., history=...,
    **options)` takes them. A text that is not such a reference is a ValueError."""
    kind, *fields = reference.split(" ")
    if kind != REFERENCE_KIND:
        raise ValueError(
            f"a music-shaped-noise reference starts with {REFERENCE_KIND!r}, not {reference!r}"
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
    noise = MusicShapedNoise(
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


def record_level_check_take(
    stimulus: LevelCheckNoise,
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
    """Record one level-check step (`measurement.record_take`): its drive plays
    through the session's pre-check while `setup` captures, the manifest keeps its
    reference as the take's stimulus and its series and step as the take's
    `level_check` table, the drive's playback table gains the analysis windows on the
    playback clock (`noise_start_frame`, `noise_end_frame`, `window_start_frame`,
    `window_end_frame`), and its level table gains `LevelCheckNoise.level_entries`.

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
        stimulus_frames=stimulus.analysis_windows,
        drive_level=stimulus.level_entries(),
        level_check=stimulus.level_check_entries(),
        manifest=manifest,
        data_folder=data_folder,
    )


def _check_series(series: Any) -> None:
    if not isinstance(series, str) or not _SERIES.fullmatch(series):
        raise ValueError(
            f"a level-check series is a plain name (letters, digits, '.', '_', '-', not "
            f"starting with '.', '_' or '-'), not {series!r}"
        )
