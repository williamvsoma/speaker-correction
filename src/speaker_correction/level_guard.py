"""The level guard: the stop rule's level checks on the UMIK-1 while a take plays (D-29, P-35).

The guard reads only the UMIK-1 (D-19), as `rig/stop-rule.md` proposes, and checks
each block of its native samples as it arrives:

- **The ceiling.** Every sample's level, `20 log10(|x| * k_pa_per_fs / 20 uPa)` in
  dB SPL peak, with `x` the sample as a fraction of full scale. A level above the
  ceiling stops the take; one exactly at it passes. There is no window.
- **The expected range.** The playback gain (GLOSSARY.md) over a 1 s rectangular
  window, evaluated at the end of every block: the mic's unweighted RMS level in
  dB SPL minus the drive's RMS level in dBFS (the speakers' squared samples added)
  over the window of the same length ending one device latency earlier. Only
  windows whose drive window lies wholly inside the drive are scored, so the first
  second and the windows reaching past the end are not. A window whose drive is
  silent has no playback gain and is not scored. The window is computed from the
  last second of samples, so a window spanning several blocks, or blocks that do
  not divide it, give the value a sample-by-sample computation gives.
- **The wake** (`wake`, rig/stop-rule.md § Expected silence, the wake and the edges).
  A take with a wake step plays it in front of its own drive, the take's span. The
  take's range scores only windows wholly inside that span. Windows wholly inside
  the wake step are held to the `wake` entry's high bound only, when the guard has
  one (`LevelGuard.wake`): a speaker still waking is expected to be quiet. Windows
  across the edge between them are not scored. The ceiling applies throughout.

A level outside a bound raises `LevelFault`, naming the check, the reading, the
violated bound, the input and the frame. `measurement.play_and_capture` checks each
UMIK-1 block before it reads the next one, and its stop path stops playback before
the fault reaches the caller.

The calibration is one constant, `calibration.k_pa_per_fs` (P-12): the pressure in
pascals that the UMIK-1's full scale stands for at the fixed gain. It is accepted only
beside a verified 90° calibration file for the mic (`umik_calibration`) that carries a
sensitivity factor (`Sensitivity`, from `verified_sensitivity`). The file's curve is
not applied, as the policy proposes.

A guard is armed in one of two modes:

- `arm_unattended`: the committed keys only. It refuses while `rig/stop-rule.md` is
  missing or still marked `status: pending`, while `playback.ceiling_db_spl_peak` or
  the matching `stop.expected_ranges` entry is missing or malformed, or while
  `calibration.k_pa_per_fs` is not committed. Before the drive plays it also refuses
  a take whose loudest second could reach the ceiling: `L + gain_high_db + crest_db`
  above it.
- `arm_pilot`: supervised commissioning, before the keys exist. It arms only from a
  temporary quiet bound in dB SPL peak that William approved (`PilotBound`, passed as
  an argument) and a verified sensitivity. The bound is the ceiling, or the committed
  ceiling where that is lower; a matching expected range is applied if one is
  committed. The bound and its approval go into the take's manifest entry
  (`LevelGuard.manifest_entries`).

A guard keeps the stimulus kind, speakers and position it was armed for, and
`LevelGuard.admit` refuses a take at another position or a drive whose channels
carrying signal are not those speakers; `measurement.record_take` asks it before
anything opens.

Either mode refuses a ceiling less than 3 dB below the mic's own full scale, where a
level over it could clip instead of being read.

Not here (later issues): the drive-against-plan check and expected silence segments.
Missing and clipped capture are `capture_faults`, the stop's hold `stop_latch`.
"""

import math
import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

import numpy as np

from speaker_correction.audio_device import CaptureBlock
from speaker_correction.rig import MEASURED_PATH, MissingMeasurement, read_measured
from speaker_correction.umik_calibration import MissingSensitivity, UmikCalibration

REFERENCE_PA = 20e-6
"""The reference pressure of dB SPL: 20 uPa."""

WINDOW_S = 1.0
"""The range measure's window (rig/stop-rule.md): rectangular, 1 s."""

CEILING_MARGIN_DB = 3.0
"""The ceiling sits at least this far below the mic's own full scale, so a level over
it is read, not clipped (rig/stop-rule.md)."""

REACTION_BUDGET_S = 0.25
"""The most time from a detectable fault to silence at the speakers (rig/stop-rule.md)."""

POLICY_PATH = Path(__file__).resolve().parents[2] / "rig" / "stop-rule.md"
CEILING_KEY = "playback.ceiling_db_spl_peak"
RANGES_KEY = "stop.expected_ranges"
SENSITIVITY_KEY = "calibration.k_pa_per_fs"

STIMULUS_KINDS = ("sweep", "noise", "multitone", "music")
SPEAKER_CHOICES = ("left", "right", "both")
_ENTRY_FIELDS = {
    **{kind: {"gain_low_db", "gain_high_db", "crest_db"} for kind in STIMULUS_KINDS},
    "wake": {"gain_high_db", "crest_db"},
    "silence": {"level_high_db_spl"},
}
_PENDING = re.compile(r"^\s*status\s*:\s*pending\s*$", re.IGNORECASE | re.MULTILINE)

Check = Literal["above the ceiling", "above the expected range", "below the expected range"]


class GuardRefused(RuntimeError):
    """The guard will not arm, or will not admit this drive: nothing may play."""


class LevelFault(RuntimeError):
    """The UMIK-1 read a level outside a bound while the take played.

    `check` names the bound's check, `reading_db` the level read and `bound_db` the
    bound it broke, both in `unit`. `role` is the input, `frame` the first frame (from
    the start of capture) at which the fault was detectable: the first sample over
    the ceiling, or the last sample of the window out of range."""

    def __init__(
        self,
        check: Check,
        *,
        reading_db: float,
        bound_db: float,
        unit: str,
        role: str,
        frame: int,
        sample_rate: int,
    ):
        self.check = check
        self.reading_db = reading_db
        self.bound_db = bound_db
        self.unit = unit
        self.role = role
        self.frame = frame
        self.sample_rate = sample_rate
        super().__init__(
            f"{check}: the {role} input read {reading_db:.2f} {unit} against the bound "
            f"{bound_db:.2f} {unit}, at {self.time_s:.3f} s into the capture (frame {frame})"
        )

    @property
    def time_s(self) -> float:
        return self.frame / self.sample_rate


@dataclass(frozen=True)
class Sensitivity:
    """The UMIK-1's calibration constant, accepted beside its verified file.

    `k_pa_per_fs` is the pressure in pascals that full scale stands for. `source`
    says where it came from: `rig/measured.toml` or an argument. `serial` and
    `calibration_sha256` identify the verified calibration file, and
    `sensitivity_db` is the file's sensitivity factor."""

    k_pa_per_fs: float
    source: str
    serial: str
    calibration_sha256: str
    sensitivity_db: float

    @property
    def committed(self) -> bool:
        return self.source == SENSITIVITY_KEY

    @property
    def full_scale_db_spl_peak(self) -> float:
        """The mic's own full scale in dB SPL peak."""
        return 20 * math.log10(self.k_pa_per_fs / REFERENCE_PA)


def verified_sensitivity(
    calibration: UmikCalibration,
    *,
    k_pa_per_fs: float | None = None,
    measured: Path = MEASURED_PATH,
) -> Sensitivity:
    """The calibration constant for the mic of `calibration`, a file verified by
    `umik_calibration.read_umik_90_calibration`.

    The constant is `calibration.k_pa_per_fs` from `measured` when committed, else the
    `k_pa_per_fs` given. Raises `GuardRefused` when the file gives no sensitivity
    factor, when neither constant is there, when the two disagree, or when the
    constant is not a positive finite number."""
    if not isinstance(calibration, UmikCalibration):
        raise GuardRefused("the guard needs a verified UMIK-1 calibration (umik_calibration)")
    try:
        sensitivity_db = calibration.require_sensitivity()
    except MissingSensitivity as error:
        raise GuardRefused(
            f"the guard will not arm without a verified sensitivity: {error}"
        ) from error
    try:
        committed = read_measured(SENSITIVITY_KEY, measured)
    except MissingMeasurement:
        committed = None
    if committed is not None:
        value, source = committed, SENSITIVITY_KEY
        if k_pa_per_fs is not None and k_pa_per_fs != committed:
            raise GuardRefused(
                f"k_pa_per_fs {k_pa_per_fs!r} disagrees with the committed "
                f"{SENSITIVITY_KEY} = {committed!r} in {measured}"
            )
    elif k_pa_per_fs is not None:
        value, source = k_pa_per_fs, "argument"
    else:
        raise GuardRefused(
            f"the guard will not arm without a calibration constant: {measured} has no "
            f"{SENSITIVITY_KEY} and none was given"
        )
    if not _positive(value):
        raise GuardRefused(f"the calibration constant must be a positive number, not {value!r}")
    return Sensitivity(
        k_pa_per_fs=float(value),
        source=source,
        serial=calibration.serial,
        calibration_sha256=calibration.sha256,
        sensitivity_db=sensitivity_db,
    )


@dataclass(frozen=True)
class ExpectedRange:
    """One `stop.expected_ranges` entry for a stimulus kind (rig/stop-rule.md)."""

    stimulus: str
    speakers: str
    positions: tuple[str, ...]
    gain_low_db: float
    gain_high_db: float
    crest_db: float
    takes: tuple[str, ...]


@dataclass(frozen=True)
class WakeRange:
    """The `stop.expected_ranges` entry for the wake on both speakers: a high bound
    only (rig/stop-rule.md)."""

    positions: tuple[str, ...]
    gain_high_db: float
    crest_db: float
    takes: tuple[str, ...]


def wake_range(position: str, *, measured: Path = MEASURED_PATH) -> WakeRange:
    """The `wake` entry for both speakers whose `positions` hold `position`. Raises
    `GuardRefused` as `expected_range` does."""
    entry = _matching_entry("wake", "both", position, measured)
    return WakeRange(
        positions=tuple(entry["positions"]),
        gain_high_db=float(entry["gain_high_db"]),
        crest_db=float(entry["crest_db"]),
        takes=tuple(entry["takes"]),
    )


def expected_range(
    stimulus: str, speakers: str, position: str, *, measured: Path = MEASURED_PATH
) -> ExpectedRange:
    """The `stop.expected_ranges` entry whose `stimulus` and `speakers` match and whose
    `positions` hold `position`.

    Raises `GuardRefused` when the key is missing, when no entry or more than one
    matches, or when an entry lacks a field its kind needs or has one it does not
    take. Only a stimulus kind (`STIMULUS_KINDS`) is asked for here; the wake's entry
    is `wake_range`."""
    if stimulus not in STIMULUS_KINDS:
        raise GuardRefused(
            f"the guard takes a take of {', '.join(STIMULUS_KINDS)}, not {stimulus!r}"
        )
    entry = _matching_entry(stimulus, speakers, position, measured)
    return ExpectedRange(
        stimulus=stimulus,
        speakers=speakers,
        positions=tuple(entry["positions"]),
        gain_low_db=float(entry["gain_low_db"]),
        gain_high_db=float(entry["gain_high_db"]),
        crest_db=float(entry["crest_db"]),
        takes=tuple(entry["takes"]),
    )


def _matching_entry(stimulus: str, speakers: str, position: str, measured: Path) -> dict:
    if speakers not in SPEAKER_CHOICES:
        raise GuardRefused(f"speakers is one of {', '.join(SPEAKER_CHOICES)}, not {speakers!r}")
    try:
        entries = read_measured(RANGES_KEY, measured)
    except MissingMeasurement as error:
        raise GuardRefused(str(error)) from error
    if not isinstance(entries, list):
        raise GuardRefused(f"{RANGES_KEY} in {measured} is not a list of entries")
    for number, entry in enumerate(entries):
        _check_entry(entry, number, measured)
    matches = [
        entry
        for entry in entries
        if entry["stimulus"] == stimulus
        and entry.get("speakers") == speakers
        and position in entry["positions"]
    ]
    if not matches:
        raise GuardRefused(
            f"{measured} has no {RANGES_KEY} entry for {stimulus} on {speakers} at {position}"
        )
    if len(matches) > 1:
        raise GuardRefused(
            f"{measured} has {len(matches)} {RANGES_KEY} entries for {stimulus} on "
            f"{speakers} at {position}, not one"
        )
    [entry] = matches
    return entry


def _check_entry(entry: Any, number: int, measured: Path) -> None:
    where = f"{RANGES_KEY} entry {number + 1} in {measured}"
    if not isinstance(entry, dict) or entry.get("stimulus") not in _ENTRY_FIELDS:
        raise GuardRefused(f"{where} has no stimulus of {', '.join(_ENTRY_FIELDS)}")
    kind = entry["stimulus"]
    needed = {"stimulus", "positions", "takes"} | _ENTRY_FIELDS[kind]
    if kind != "silence":
        needed.add("speakers")
    missing = needed - entry.keys()
    extra = entry.keys() - needed
    if missing or extra:
        parts = []
        if missing:
            parts.append(f"lacks {', '.join(sorted(missing))}")
        if extra:
            parts.append(f"has {', '.join(sorted(extra))}, which a {kind} entry does not take")
        raise GuardRefused(f"{where} ({kind}) {' and '.join(parts)}")
    if kind != "silence" and entry["speakers"] not in SPEAKER_CHOICES:
        raise GuardRefused(f"{where}: speakers {entry['speakers']!r} is not left, right or both")
    for name in ("positions", "takes"):
        value = entry[name]
        if not isinstance(value, list) or not value or not all(isinstance(v, str) for v in value):
            raise GuardRefused(f"{where}: {name} must be a list of names")
    for name in _ENTRY_FIELDS[kind]:
        if not _finite(entry[name]):
            raise GuardRefused(f"{where}: {name} must be a number, not {entry[name]!r}")
    if "gain_low_db" in entry and not entry["gain_low_db"] < entry["gain_high_db"]:
        raise GuardRefused(f"{where}: gain_low_db must be below gain_high_db")


def policy_approved(policy: Path = POLICY_PATH) -> bool:
    """Whether the stop-rule policy file exists and is no longer marked
    `status: pending`."""
    policy = Path(policy)
    return policy.is_file() and not _PENDING.search(policy.read_text(encoding="utf-8"))


@dataclass(frozen=True)
class PilotBound:
    """A temporary quiet bound for supervised commissioning, in dB SPL peak, and who
    approved it (William)."""

    db_spl_peak: float
    approved_by: str


@dataclass(frozen=True, eq=False)
class LevelGuard:
    """An armed guard: the ceiling and expected range it holds a take to.

    `latency_frames` is the device's play-to-capture latency at the take's rate, as
    the adapter reports it. `stimulus`, `speakers` and `position` are the take it was
    armed for: always for an unattended guard, and for a pilot guard given them; a
    pilot guard without them is `None` in all three. `admit` holds a take to them.
    `wake` is the wake step's high bound, when armed for one. Build one with
    `arm_unattended` or `arm_pilot`."""

    mode: Literal["unattended", "pilot"]
    ceiling_db_spl_peak: float
    expected: ExpectedRange | None
    sensitivity: Sensitivity
    latency_frames: int
    pilot: PilotBound | None = None
    stimulus: str | None = None
    speakers: str | None = None
    position: str | None = None
    wake: WakeRange | None = None

    def admit(self, drive: np.ndarray, position: str) -> None:
        """Refuse, with `GuardRefused`, a take at another `position` than the guard was
        armed for, or a `drive` ((frames, channels), channel 0 the left speaker and 1
        the right) whose channels carrying signal are not the armed speakers: `left`
        is channel 0 with signal and channel 1 all zeros, `right` the reverse, `both`
        both with signal. A guard armed for no take admits any."""
        if self.position is not None and position != self.position:
            raise GuardRefused(f"the guard was armed for position {self.position}, not {position}")
        if self.speakers is None:
            return
        drive = np.asarray(drive)
        if drive.ndim != 2:
            raise GuardRefused(f"the guard takes a (frames, channels) drive, not {drive.shape}")
        sounding = [
            channel < drive.shape[1] and bool(np.any(drive[:, channel] != 0)) for channel in (0, 1)
        ]
        armed = {"left": [True, False], "right": [False, True], "both": [True, True]}
        if sounding != armed[self.speakers]:
            carries = {
                (True, False): "only the left speaker",
                (False, True): "only the right speaker",
                (True, True): "both speakers",
                (False, False): "no speaker",
            }[tuple(sounding)]
            raise GuardRefused(
                f"the guard was armed for {self.speakers} but the drive carries signal "
                f"on {carries}"
            )

    def manifest_entries(self) -> dict[str, str | int | float | bool]:
        """What the take's manifest entry records of the guard (its capture table)."""
        entries: dict[str, str | int | float | bool] = {
            "level_guard": self.mode,
            "level_guard_ceiling_db_spl_peak": self.ceiling_db_spl_peak,
            "level_guard_k_pa_per_fs": self.sensitivity.k_pa_per_fs,
            "level_guard_k_pa_per_fs_source": self.sensitivity.source,
            "level_guard_umik_serial": self.sensitivity.serial,
            "level_guard_calibration_sha256": self.sensitivity.calibration_sha256,
            "level_guard_latency_frames": self.latency_frames,
        }
        if self.pilot is not None:
            entries["level_guard_quiet_bound_db_spl_peak"] = self.pilot.db_spl_peak
            entries["level_guard_quiet_bound_approved_by"] = self.pilot.approved_by
        if self.stimulus is not None:
            entries["level_guard_stimulus"] = self.stimulus
        if self.speakers is not None:
            entries["level_guard_speakers"] = self.speakers
        if self.position is not None:
            entries["level_guard_position"] = self.position
        if self.expected is not None:
            entries["level_guard_gain_low_db"] = self.expected.gain_low_db
            entries["level_guard_gain_high_db"] = self.expected.gain_high_db
            entries["level_guard_range_takes"] = ", ".join(self.expected.takes)
        if self.wake is not None:
            entries["level_guard_wake_gain_high_db"] = self.wake.gain_high_db
            entries["level_guard_wake_range_takes"] = ", ".join(self.wake.takes)
        return entries

    def watch(
        self,
        drive: np.ndarray,
        sample_rate: int,
        *,
        role: str,
        span: tuple[int, int] | None = None,
    ) -> "GuardWatch":
        """A watch over one take of `drive`, (frames, channels) floats as played, on the
        input under `role`. `span` is the take's own drive within it, `(start, end)`
        frames, when a wake step plays before it (the whole drive when omitted).
        Raises `GuardRefused` before anything plays when the take's loudest second
        could reach the ceiling (`L + gain_high_db + crest_db`), or the wake step's
        with the wake's bound and crest."""
        drive = np.asarray(drive, dtype=np.float64)
        if drive.ndim != 2:
            raise GuardRefused(f"the guard takes a (frames, channels) drive, not {drive.shape}")
        span = (0, len(drive)) if span is None else (int(span[0]), int(span[1]))
        if not 0 <= span[0] < span[1] <= len(drive):
            raise GuardRefused(f"the take's span {span} is not within the drive's {len(drive)}")
        window = round(WINDOW_S * sample_rate)
        power = np.concatenate([[0.0], np.cumsum(np.sum(drive**2, axis=1))])
        bounds: list[tuple[str, ExpectedRange | WakeRange | None, tuple[int, int]]] = [
            ("expected range", self.expected, span)
        ]
        if span[0] > 0:
            bounds.append(("wake range", self.wake, (0, span[0])))
        for name, bound, (start, end) in bounds:
            if bound is None:
                continue
            loudest = _loudest_window_dbfs(power[start : end + 1] - power[start], window)
            reach = loudest + bound.gain_high_db + bound.crest_db
            if reach > self.ceiling_db_spl_peak:
                part = "drive's" if name == "expected range" else "wake step's"
                raise GuardRefused(
                    f"the {part} loudest second, {loudest:.2f} dBFS, with the {name}'s "
                    f"high end {bound.gain_high_db:.2f} dB and crest {bound.crest_db:.2f} dB "
                    f"could reach {reach:.2f} dB SPL peak, above the ceiling "
                    f"{self.ceiling_db_spl_peak:.2f}: pick a lower level"
                )
        return GuardWatch(self, power, window, sample_rate, role, span)


@dataclass(eq=False)
class GuardWatch:
    """The guard over one take: `check` each block of the guarded input in order."""

    guard: LevelGuard
    drive_power: np.ndarray
    window: int
    sample_rate: int
    role: str
    span: tuple[int, int]
    frames: int = 0
    loudest_db_spl_peak: float = -math.inf
    _tail: np.ndarray = field(default_factory=lambda: np.zeros(0))

    def check(self, block: CaptureBlock) -> None:
        """Check one block, the next on the guarded input. Raises `LevelFault` for a
        sample above the ceiling, or a window out of the expected range at the block's
        end."""
        x = _fraction(block.samples)
        start = self.frames
        self.frames += x.size
        k = self.guard.sensitivity.k_pa_per_fs
        if x.size:
            magnitude = np.abs(x)
            top = float(magnitude.max())
            level = _db_spl_peak(top, k)
            self.loudest_db_spl_peak = max(self.loudest_db_spl_peak, level)
            if level > self.guard.ceiling_db_spl_peak:
                over = _db_spl_peak_array(magnitude, k) > self.guard.ceiling_db_spl_peak
                raise LevelFault(
                    "above the ceiling",
                    reading_db=level,
                    bound_db=self.guard.ceiling_db_spl_peak,
                    unit="dB SPL peak",
                    role=self.role,
                    frame=start + int(np.argmax(over)),
                    sample_rate=self.sample_rate,
                )
            self._tail = np.concatenate([self._tail, x**2])[-self.window :]
        if self.frames < self.window:
            return
        end = self.frames - self.guard.latency_frames
        start = end - self.window
        take_start, take_end = self.span
        expected = self.guard.expected
        wake = self.guard.wake
        low: float | None
        if expected is not None and take_start <= start and end <= take_end:
            high, low = expected.gain_high_db, expected.gain_low_db
        elif wake is not None and 0 <= start and end <= take_start:
            high, low = wake.gain_high_db, None  # still waking: no low bound
        else:
            return
        drive_power = (self.drive_power[end] - self.drive_power[start]) / self.window
        if drive_power <= 0:
            return
        mic_power = float(np.mean(self._tail)) * k**2
        gain = _db(mic_power / REFERENCE_PA**2) - _db(drive_power)
        faults: list[tuple[Check, float, bool]] = [("above the expected range", high, gain > high)]
        if low is not None:
            faults.append(("below the expected range", low, gain < low))
        for check, bound, out in faults:
            if out:
                raise LevelFault(
                    check,
                    reading_db=gain,
                    bound_db=bound,
                    unit="dB SPL at 0 dBFS RMS (playback gain over 1 s)",
                    role=self.role,
                    frame=self.frames - 1,
                    sample_rate=self.sample_rate,
                )


def arm_unattended(
    *,
    stimulus: str,
    speakers: str,
    position: str,
    calibration: UmikCalibration,
    latency_frames: int,
    wake: bool = False,
    measured: Path = MEASURED_PATH,
    policy: Path = POLICY_PATH,
) -> LevelGuard:
    """A guard for an unattended take, from the committed keys only. With `wake`, for
    a take with a wake step, it is armed with the `wake` entry for both speakers at
    `position` too (`wake_range`).

    Raises `GuardRefused` while `policy` is missing or marked `status: pending`, or
    `playback.ceiling_db_spl_peak`, the matching `stop.expected_ranges` entry (with
    `wake`, the wake's too) or `calibration.k_pa_per_fs` is missing or malformed in
    `measured`."""
    if not policy_approved(policy):
        raise GuardRefused(
            f"{policy} is missing or still marked status: pending: no unattended take "
            "plays until William approves the stop rule"
        )
    try:
        ceiling = read_measured(CEILING_KEY, measured)
    except MissingMeasurement as error:
        raise GuardRefused(f"no unattended take without the ceiling: {error}") from error
    expected = expected_range(stimulus, speakers, position, measured=measured)
    woken = wake_range(position, measured=measured) if wake else None
    sensitivity = verified_sensitivity(calibration, measured=measured)
    if not sensitivity.committed:
        raise GuardRefused(f"an unattended take needs {SENSITIVITY_KEY} committed in {measured}")
    take = (stimulus, speakers, position)
    guard = _guard("unattended", ceiling, expected, sensitivity, latency_frames, None, take)
    return replace(guard, wake=woken)


def arm_pilot(
    bound: PilotBound | None,
    *,
    calibration: UmikCalibration | None,
    latency_frames: int,
    k_pa_per_fs: float | None = None,
    stimulus: str | None = None,
    speakers: str | None = None,
    position: str | None = None,
    measured: Path = MEASURED_PATH,
) -> LevelGuard:
    """A guard for a supervised pilot take, from William's temporary quiet bound.

    Raises `GuardRefused` without an approved bound (a number and who approved it) or
    without a verified sensitivity (`verified_sensitivity`). The ceiling is the bound,
    or `playback.ceiling_db_spl_peak` where committed and lower. Given the stimulus,
    speakers and position, a matching committed expected range is applied too, and the
    guard is armed for that take (`LevelGuard.admit`)."""
    if bound is None or not isinstance(bound, PilotBound):
        raise GuardRefused("a pilot take needs a temporary quiet bound William approved")
    if not (isinstance(bound.approved_by, str) and bound.approved_by.strip()):
        raise GuardRefused("the pilot's quiet bound has no approval: name who approved it")
    if not _finite(bound.db_spl_peak):
        raise GuardRefused(f"the pilot's quiet bound must be a number, not {bound.db_spl_peak!r}")
    if calibration is None:
        raise GuardRefused("a pilot take needs the verified UMIK-1 calibration")
    sensitivity = verified_sensitivity(calibration, k_pa_per_fs=k_pa_per_fs, measured=measured)
    ceiling = float(bound.db_spl_peak)
    try:
        committed = read_measured(CEILING_KEY, measured)
    except MissingMeasurement:
        committed = None
    if _finite(committed):
        ceiling = min(ceiling, float(committed))
    expected = None
    take = (None, None, None)
    if stimulus is not None and speakers is not None and position is not None:
        if stimulus not in STIMULUS_KINDS:
            raise GuardRefused(
                f"the guard takes a take of {', '.join(STIMULUS_KINDS)}, not {stimulus!r}"
            )
        if speakers not in SPEAKER_CHOICES:
            raise GuardRefused(
                f"speakers is one of {', '.join(SPEAKER_CHOICES)}, not {speakers!r}"
            )
        take = (stimulus, speakers, position)
        try:
            read_measured(RANGES_KEY, measured)
        except MissingMeasurement:
            pass
        else:
            expected = expected_range(stimulus, speakers, position, measured=measured)
    return _guard("pilot", ceiling, expected, sensitivity, latency_frames, bound, take)


def _guard(mode, ceiling, expected, sensitivity, latency_frames, pilot, take) -> LevelGuard:
    if not _finite(ceiling):
        raise GuardRefused(f"the ceiling must be a number of dB SPL peak, not {ceiling!r}")
    top = sensitivity.full_scale_db_spl_peak - CEILING_MARGIN_DB
    if ceiling > top:
        raise GuardRefused(
            f"the ceiling {ceiling:.2f} dB SPL peak is less than {CEILING_MARGIN_DB:g} dB "
            f"below the mic's full scale, {sensitivity.full_scale_db_spl_peak:.2f}: a level "
            "over it could clip instead of being read"
        )
    if isinstance(latency_frames, bool) or not isinstance(latency_frames, int):
        raise GuardRefused(f"latency_frames must be a whole number, not {latency_frames!r}")
    if latency_frames < 0:
        raise GuardRefused(f"latency_frames cannot be negative, not {latency_frames}")
    return LevelGuard(
        mode=mode,
        ceiling_db_spl_peak=float(ceiling),
        expected=expected,
        sensitivity=sensitivity,
        latency_frames=latency_frames,
        pilot=pilot,
        stimulus=take[0],
        speakers=take[1],
        position=take[2],
    )


def _fraction(samples: np.ndarray) -> np.ndarray:
    """Native samples as a fraction of full scale: 24-bit integer codes over 2**23,
    floating-point samples as they are."""
    samples = np.asarray(samples)
    if np.issubdtype(samples.dtype, np.integer):
        return samples.astype(np.float64).ravel() / 2**23
    return samples.astype(np.float64).ravel()


def _db_spl_peak(fraction: float, k: float) -> float:
    return 20 * math.log10(fraction * k / REFERENCE_PA) if fraction > 0 else -math.inf


def _db_spl_peak_array(fraction: np.ndarray, k: float) -> np.ndarray:
    with np.errstate(divide="ignore"):
        return 20 * np.log10(fraction * k / REFERENCE_PA)


def _db(power: float) -> float:
    return 10 * math.log10(power) if power > 0 else -math.inf


def _loudest_window_dbfs(cumulative: np.ndarray, window: int) -> float:
    frames = len(cumulative) - 1
    if frames <= window:
        return _db(float(cumulative[-1]) / max(frames, 1))
    sums = cumulative[window:] - cumulative[:-window]
    return _db(float(sums.max()) / window)


def _finite(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def _positive(value: Any) -> bool:
    return _finite(value) and value > 0
