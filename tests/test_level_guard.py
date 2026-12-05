"""The level guard stops playback on an unexpected UMIK-1 level and reports the cause
(D-29, P-35, rig/stop-rule.md).

Every capture here is generated: a drive of white noise on the left speaker, and
what a calibrated UMIK-1 would give for it (the drive's sound delayed by the device
latency, at a known pressure per unit, over a 35 dB SPL noise floor, as 24-bit
codes). Nothing plays or records: the device is the in-memory fake.
"""

import math
import time

import numpy as np
import pytest

from speaker_correction.audio_device import (
    AUDIOBOX,
    MEASUREMENT,
    TIMING,
    UMIK_1,
    CaptureBlock,
    Captured,
    CaptureStatus,
    FakeAudioDevice,
    InputIdentity,
    Opened,
    Played,
    ScriptedInput,
    Stopped,
)
from speaker_correction.level_guard import (
    REACTION_BUDGET_S,
    GuardRefused,
    LevelFault,
    PilotBound,
    arm_pilot,
    arm_unattended,
    expected_range,
    policy_approved,
)
from speaker_correction.measurement import TakeFailed, record_take, two_mic_setup, xlr_setup
from speaker_correction.playback import PlaybackSession
from speaker_correction.precheck import STARTING_SUSTAINED_LIMITS
from speaker_correction.stop_latch import STOP_FILE, StopLatch
from speaker_correction.takes import MicInput, manifest_entry, write_take
from speaker_correction.umik_calibration import read_umik_90_calibration

FS = 48000
REFERENCE_PA = 20e-6
K_PA_PER_FS = REFERENCE_PA * 10 ** (115 / 20)
"""A mic whose full scale is 115 dB SPL peak, as in rig/stop-rule.md's cases."""
PA_PER_UNIT = 0.25
"""Pascals at the mic per unit of drive: a playback gain of 81.94 dB."""
GAIN_DB = 20 * math.log10(PA_PER_UNIT / REFERENCE_PA)
LATENCY = 1440
"""The device's play-to-capture latency, 30 ms."""
FLOOR_DB_SPL = 35.0
SECONDS = 4.0
FAULT_AT = 2 * FS
"""Faults start 2 s into the drive."""
CEILING = 80.0
LOW, HIGH, CREST = 79.0, 85.0, 15.0
"""The expected range around GAIN_DB, 3 dB each side, and the crest at the mic."""
CAPTURE_LATENCY_S = 0.06
PLAYBACK_LATENCY_S = 0.06
"""The budget's allowances for the paths mic to guard and stop to speakers."""

SERIAL = "7012345"
UMIK = InputIdentity(role="umik", device=UMIK_1, channel=0, mic="", clock=UMIK_1)
BOX = InputIdentity(role="box", device=AUDIOBOX, channel=0, mic="", clock=AUDIOBOX)


def drive(level_dbfs=-30.0, seed=1, seconds=SECONDS):
    """White noise at `level_dbfs` RMS on the left speaker; the right is silent."""
    frames = round(seconds * FS)
    noise = np.random.default_rng(seed).normal(size=frames)
    left = 10 ** (level_dbfs / 20) * noise / np.sqrt(np.mean(noise**2))
    return np.stack([left, np.zeros(frames)], axis=1)


def pressure(signal, gain=None, extra=None, seed=7):
    """Pascals at the UMIK-1 for `signal` played: the left speaker's sound times
    `gain` (one factor per drive frame), delayed by the latency, plus `extra`
    pascals and the noise floor."""
    sound = PA_PER_UNIT * signal[:, 0] * (1.0 if gain is None else gain)
    if extra is not None:
        sound = sound + extra
    sound = np.concatenate([np.zeros(LATENCY), sound])[: len(signal)]
    floor = REFERENCE_PA * 10 ** (FLOOR_DB_SPL / 20)
    return sound + floor * np.random.default_rng(seed).normal(size=len(signal))


def codes(pa):
    """The UMIK-1's native 24-bit codes for `pa` pascals."""
    top = 2**23 - 1
    return np.clip(np.rint(pa / K_PA_PER_FS * 2**23), -top - 1, top).astype(np.int32)


def step(signal, db):
    """A gain of `db` from FAULT_AT on: a knob moved during the take."""
    gain = np.ones(len(signal))
    gain[FAULT_AT:] = 10 ** (db / 20)
    return gain


def tone_burst(signal, peak_db_spl, at=FAULT_AT, seconds=0.01):
    """A 1 kHz tone of `seconds` from `at`, peaking at `peak_db_spl`."""
    extra = np.zeros(len(signal))
    n = round(seconds * FS)
    t = np.arange(n) / FS
    extra[at : at + n] = REFERENCE_PA * 10 ** (peak_db_spl / 20) * np.sin(2 * np.pi * 1000 * t)
    return extra


class ClockedDevice(FakeAudioDevice):
    """The fake on a fake clock: a block of the UMIK-1 arrives the capture path's
    latency after its last sample reached the mic, and the time the computer then
    spends before calling stop is added as it really passes."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.now = 0.0
        self._returned = None
        self.stopped_at = None

    def read_block(self, role, frames, timeout=None):
        block = super().read_block(role, frames, timeout=timeout)
        if role == MEASUREMENT:
            end = block.start_frame + len(block.samples)
            self.now = max(self.now, end / FS + CAPTURE_LATENCY_S)
            self._returned = time.perf_counter()
        return block

    def stop(self):
        if self.playing and self.stopped_at is None:
            spent = time.perf_counter() - self._returned if self._returned else 0.0
            self.stopped_at = self.now + spent
        super().stop()


def box_noise(frames, seed=11):
    """The AudioBox input's own noise, a few codes: present, never frozen."""
    return np.rint(4 * np.random.default_rng(seed).normal(size=frames)).astype(np.int32)


def device(mic_codes, cls=FakeAudioDevice):
    frames = len(mic_codes)
    return cls(
        [
            ScriptedInput(UMIK, mic_codes),
            ScriptedInput(BOX, box_noise(frames)),
        ],
        output_channels=2,
    )


def calibration_text(sens="-1.378"):
    sens_part = f"Sens Factor ={sens}dB, " if sens is not None else ""
    lines = [f'"{sens_part}AGain =18dB, SERNO: {SERIAL}"']
    lines += [f"{f:.3f}\t{db:.4f}" for f, db in [(10.0, -2.0), (1000.0, 0.0), (20000.0, 1.0)]]
    return "\n".join(lines) + "\n"


RANGE_ENTRY = f"""
[[stop.expected_ranges]]
stimulus = "noise"
speakers = "left"
positions = ["T0", "T1"]
gain_low_db = {LOW}
gain_high_db = {HIGH}
crest_db = {CREST}
takes = ["commission-capture", "commission-repeat"]
"""

APPROVED_POLICY = "# The stop rule: approved policy\n\nThe ceiling is checked on every sample.\n"
PENDING_POLICY = "status: pending\n\n# The stop rule: proposed policy\n"


class Rig:
    """A stand-in repository: rig/takes.toml with an earlier UMIK-1 take for the
    calibration, rig/measured.toml, rig/stop-rule.md and a data folder."""

    def __init__(self, root):
        self.root = root
        (root / "rig" / "umik-1").mkdir(parents=True)
        self.manifest = root / "rig" / "takes.toml"
        self.measured = root / "rig" / "measured.toml"
        self.policy = root / "rig" / "stop-rule.md"
        self.data = root / "data"
        self.manifest.write_text("# test manifest\n", encoding="utf-8")
        self.policy.write_text(APPROVED_POLICY, encoding="utf-8")
        self.write_measured()
        write_take(
            "cal0001",
            position="T0",
            level="quiet",
            day="2026-12-05",
            stimulus="sweep",
            portion="training",
            capture={"umik_angle_deg": 90},
            inputs=[
                MicInput(
                    role=MEASUREMENT,
                    mic=f"UMIK-1 serial {SERIAL}",
                    samples=np.zeros((480, 1), dtype=np.int32),
                    sample_rate=FS,
                )
            ],
            manifest=self.manifest,
            data_folder=self.data,
        )

    def write_measured(self, *, ceiling=True, ranges=True, k=True, extra=""):
        text = '[calibration]\numik_file = "rig/umik-1/7012345_90deg.txt"\n'
        if k:
            text += f"k_pa_per_fs = {K_PA_PER_FS!r}\n"
        if ceiling:
            text += f"\n[playback]\nceiling_db_spl_peak = {CEILING}\n"
        if ranges:
            text += RANGE_ENTRY
        self.measured.write_text(text + extra, encoding="utf-8")

    def calibration(self, sens="-1.378"):
        path = self.root / "rig" / "umik-1" / f"{SERIAL}_90deg.txt"
        path.write_text(calibration_text(sens), encoding="utf-8")
        return read_umik_90_calibration("cal0001", manifest=self.manifest, measured=self.measured)

    def unattended(self, **overrides):
        fields = dict(
            stimulus="noise",
            speakers="left",
            position="T0",
            calibration=self.calibration(),
            latency_frames=LATENCY,
            measured=self.measured,
            policy=self.policy,
        )
        fields.update(overrides)
        return arm_unattended(**fields)

    def record(
        self, fake, signal, guard, take_id="t0001", block_frames=2400, setup=None, position="T0"
    ):
        return record_take(
            signal,
            take_id=take_id,
            session=PlaybackSession(fake, limits=STARTING_SUSTAINED_LIMITS, clock=lambda: 0.0),
            setup=setup or two_mic_setup(),
            position=position,
            level="quiet",
            day="2026-12-05",
            stimulus="noise-left-seed1",
            portion="training",
            block_frames=block_frames,
            guard=guard,
            manifest=self.manifest,
            data_folder=self.data,
        )


@pytest.fixture
def rig(tmp_path):
    return Rig(tmp_path)


def stopped_right_after_the_fault(fake):
    """`Stopped` follows the UMIK-1 block that showed the fault: no block of either
    input is captured after it."""
    log = [entry for entry in fake.log if isinstance(entry, Captured | Stopped)]
    first_stop = next(i for i, entry in enumerate(log) if isinstance(entry, Stopped))
    assert log[first_stop - 1] == Captured(MEASUREMENT, log[first_stop - 1].frames, log[0].status)
    assert not any(isinstance(entry, Captured) for entry in log[first_stop:])
    return sum(e.frames for e in log[:first_stop] if e.role == MEASUREMENT)


def gains_at_block_ends(signal, pa, block):
    """The playback gain over 1 s at the end of each block, computed sample by
    sample from the whole capture and drive, for windows the guard scores."""
    n = FS
    mic = np.concatenate([[0.0], np.cumsum(pa**2)])
    drv = np.concatenate([[0.0], np.cumsum(np.sum(signal**2, axis=1))])
    ends = np.arange(block, len(pa) + 1, block)
    shifted = ends - LATENCY
    keep = (ends >= n) & (shifted - n >= 0) & (shifted <= len(signal))
    ends, shifted = ends[keep], shifted[keep]
    level = 10 * np.log10((mic[ends] - mic[ends - n]) / n / REFERENCE_PA**2)
    return ends, level - 10 * np.log10((drv[shifted] - drv[shifted - n]) / n)


# In range


def test_an_in_range_take_plays_to_the_end_and_records_the_guard(rig):
    signal = drive()
    pa = pressure(signal)
    ends, gains = gains_at_block_ends(signal, pa, 2400)
    assert LOW < gains.min() and gains.max() < HIGH  # the generated take is in range
    fake = device(codes(pa))

    take = rig.record(fake, signal, rig.unattended())

    assert take == "t0001"
    assert sum(e.frames for e in fake.log if isinstance(e, Captured) and e.role == TIMING) == len(
        signal
    )
    capture = manifest_entry("t0001", manifest=rig.manifest)["capture"]
    assert capture["level_guard"] == "unattended"
    assert capture["level_guard_ceiling_db_spl_peak"] == CEILING
    assert capture["level_guard_k_pa_per_fs"] == K_PA_PER_FS
    assert capture["level_guard_k_pa_per_fs_source"] == "calibration.k_pa_per_fs"
    assert capture["level_guard_umik_serial"] == SERIAL
    assert (capture["level_guard_gain_low_db"], capture["level_guard_gain_high_db"]) == (LOW, HIGH)
    assert capture["level_guard_stimulus"] == "noise"
    assert capture["level_guard_speakers"] == "left"
    assert capture["level_guard_position"] == "T0"
    assert capture["level_guard_range_takes"] == "commission-capture, commission-repeat"


# Above the ceiling


def test_a_burst_above_the_ceiling_stops_playback_and_reports_the_reading(rig):
    signal = drive()
    pa = pressure(signal, extra=tone_burst(signal, 85.0))
    fake = device(codes(pa))

    with pytest.raises(TakeFailed) as failed:
        rig.record(fake, signal, rig.unattended())

    fault = failed.value.fault
    assert failed.value.stage == "stopped"
    assert fault.check == "above the ceiling"
    assert fault.bound_db == CEILING
    assert fault.role == MEASUREMENT
    with np.errstate(divide="ignore"):
        levels = 20 * np.log10(np.abs(codes(pa)) / 2**23 * K_PA_PER_FS / REFERENCE_PA)
    first_over = int(np.argmax(levels > CEILING))
    assert fault.frame == first_over
    # The reading is the block's loudest sample: the burst on top of the noise.
    block = slice(first_over // 2400 * 2400, (first_over // 2400 + 1) * 2400)
    assert fault.reading_db == pytest.approx(levels[block].max())
    assert 85.0 <= fault.reading_db < 86.0
    assert FAULT_AT + LATENCY <= fault.frame < FAULT_AT + LATENCY + 480
    assert "above the ceiling" in str(failed.value) and "80.00 dB SPL peak" in str(failed.value)
    captured = stopped_right_after_the_fault(fake)
    assert captured - 2400 <= fault.frame < captured
    assert not fake.playing
    assert not manifest_entry_exists(rig, "t0001")


def manifest_entry_exists(rig, take_id):
    return f'id = "{take_id}"' in rig.manifest.read_text(encoding="utf-8")


@pytest.mark.parametrize(("peak", "stops"), [(79.98, False), (80.02, True)])
def test_only_a_level_above_the_ceiling_stops(rig, peak, stops):
    guard = rig.unattended()
    watch = guard.watch(drive(), FS, role=MEASUREMENT)
    samples = np.zeros(2400)
    samples[100] = REFERENCE_PA * 10 ** (peak / 20) / K_PA_PER_FS
    block = CaptureBlock(identity=UMIK, start_frame=0, samples=samples, status=CaptureStatus())
    if stops:
        with pytest.raises(LevelFault) as fault:
            watch.check(block)
        assert fault.value.frame == 100
        assert fault.value.reading_db == pytest.approx(peak)
    else:
        watch.check(block)


# Both sides of the expected range


@pytest.mark.parametrize(
    ("db", "check", "bound"),
    [(6.0, "above the expected range", HIGH), (-12.0, "below the expected range", LOW)],
)
def test_a_level_outside_the_expected_range_stops_and_names_the_bound(rig, db, check, bound):
    signal = drive()
    pa = pressure(signal, gain=step(signal, db))
    fake = device(codes(pa))

    with pytest.raises(TakeFailed) as failed:
        rig.record(fake, signal, rig.unattended())

    fault = failed.value.fault
    assert fault.check == check
    assert fault.bound_db == bound
    assert (fault.reading_db > HIGH) if db > 0 else (fault.reading_db < LOW)
    # Detected within about a second of the knob moving at the mic.
    assert FAULT_AT + LATENCY < fault.frame < FAULT_AT + LATENCY + FS
    captured = stopped_right_after_the_fault(fake)
    assert fault.frame == captured - 1
    assert check in str(failed.value) and f"{bound:.2f}" in str(failed.value)


@pytest.mark.parametrize("db", [2.0, -2.0])
def test_a_small_change_inside_the_range_does_not_stop(rig, db):
    signal = drive()
    fake = device(codes(pressure(signal, gain=step(signal, db))))

    assert rig.record(fake, signal, rig.unattended()) == "t0001"


# Reaction time, on a fake clock


def reaction_s(fake, fault):
    """From the moment the fault reached the mic to silence at the speakers."""
    return fake.stopped_at + PLAYBACK_LATENCY_S - fault.frame / FS


@pytest.mark.parametrize("block", [2400, 4800, 1000])
def test_a_ceiling_fault_reaches_silence_within_the_budget(rig, block):
    signal = drive()
    pa = pressure(signal, extra=tone_burst(signal, 85.0, at=FAULT_AT + 333))
    fake = device(codes(pa), cls=ClockedDevice)

    with pytest.raises(TakeFailed) as failed:
        rig.record(fake, signal, rig.unattended(), block_frames=block)

    fault = failed.value.fault
    assert fault.check == "above the ceiling"
    stopped_right_after_the_fault(fake)
    assert reaction_s(fake, fault) <= REACTION_BUDGET_S


def test_a_range_fault_whose_window_spans_many_blocks_stops_at_the_first_block_out(rig):
    # 1000-frame blocks: the 1 s window spans 48 of them and they do not divide it.
    signal = drive()
    pa = codes(pressure(signal, gain=step(signal, 6.0)))
    ends, gains = gains_at_block_ends(signal, pa / 2**23 * K_PA_PER_FS, 1000)
    first_out = int(ends[np.argmax(gains > HIGH)])
    fake = device(pa, cls=ClockedDevice)

    with pytest.raises(TakeFailed) as failed:
        rig.record(fake, signal, rig.unattended(), block_frames=1000)

    fault = failed.value.fault
    assert fault.check == "above the expected range"
    assert fault.frame == first_out - 1
    assert fault.reading_db == pytest.approx(gains[np.argmax(gains > HIGH)], abs=1e-6)
    assert stopped_right_after_the_fault(fake) == first_out
    assert reaction_s(fake, fault) <= REACTION_BUDGET_S


# Supervised pilot mode


QUIET_BOUND = PilotBound(60.0, "William")


def pilot(rig, bound=QUIET_BOUND, **overrides):
    fields = dict(
        calibration=rig.calibration(),
        latency_frames=LATENCY,
        k_pa_per_fs=K_PA_PER_FS,
        measured=rig.measured,
    )
    fields.update(overrides)
    return arm_pilot(bound, **fields)


def test_a_pilot_take_stops_above_the_approved_quiet_bound(rig):
    rig.write_measured(ceiling=False, ranges=False, k=False)
    signal = drive()
    pa = pressure(signal)  # peaks near 65 dB SPL
    fake = device(codes(pa))

    with pytest.raises(TakeFailed) as failed:
        rig.record(fake, signal, pilot(rig, PilotBound(60.0, "William")))

    fault = failed.value.fault
    assert fault.check == "above the ceiling"
    assert fault.bound_db == 60.0
    assert fault.reading_db > 60.0
    stopped_right_after_the_fault(fake)


def test_a_pilot_take_under_the_bound_records_the_bound_and_its_approval(rig):
    rig.write_measured(ceiling=False, ranges=False, k=False)
    signal = drive()
    fake = device(codes(pressure(signal)))

    rig.record(fake, signal, pilot(rig, PilotBound(75.0, "William")))

    capture = manifest_entry("t0001", manifest=rig.manifest)["capture"]
    assert capture["level_guard"] == "pilot"
    assert capture["level_guard_ceiling_db_spl_peak"] == 75.0
    assert capture["level_guard_quiet_bound_db_spl_peak"] == 75.0
    assert capture["level_guard_quiet_bound_approved_by"] == "William"
    assert capture["level_guard_k_pa_per_fs"] == K_PA_PER_FS
    assert capture["level_guard_k_pa_per_fs_source"] == "argument"
    assert "level_guard_gain_low_db" not in capture


@pytest.mark.parametrize(
    "bound", [None, PilotBound(60.0, ""), PilotBound(60.0, "  "), PilotBound(math.nan, "William")]
)
def test_a_pilot_guard_refuses_to_arm_without_an_approved_bound(rig, bound):
    rig.write_measured(ceiling=False, ranges=False, k=False)
    with pytest.raises(GuardRefused):
        pilot(rig, bound)


def test_a_pilot_guard_refuses_to_arm_without_a_verified_sensitivity(rig):
    rig.write_measured(ceiling=False, ranges=False, k=False)
    with pytest.raises(GuardRefused, match="sensitivity"):
        pilot(rig, calibration=rig.calibration(sens=None))
    with pytest.raises(GuardRefused, match="calibration constant"):
        pilot(rig, k_pa_per_fs=None)
    with pytest.raises(GuardRefused, match="calibration"):
        pilot(rig, calibration=None)


def test_a_pilot_bound_takes_the_lower_committed_ceiling_and_its_range(rig):
    guard = pilot(
        rig, PilotBound(90.0, "William"), stimulus="noise", speakers="left", position="T0"
    )
    assert guard.ceiling_db_spl_peak == CEILING
    assert guard.expected.gain_low_db == LOW
    assert pilot(rig, PilotBound(70.0, "William")).ceiling_db_spl_peak == 70.0


def test_a_bound_near_the_mics_full_scale_is_refused(rig):
    rig.write_measured(ceiling=False, ranges=False, k=False)
    with pytest.raises(GuardRefused, match="full scale"):
        pilot(rig, PilotBound(112.5, "William"))
    assert pilot(rig, PilotBound(112.0, "William")).ceiling_db_spl_peak == 112.0


# Unattended admission


def test_an_unattended_take_is_refused_while_the_policy_is_pending(rig):
    rig.policy.write_text(PENDING_POLICY, encoding="utf-8")
    assert not policy_approved(rig.policy)
    with pytest.raises(GuardRefused, match="pending"):
        rig.unattended()
    rig.policy.unlink()
    with pytest.raises(GuardRefused, match="pending"):
        rig.unattended()


def test_the_real_policy_file_is_still_pending():
    # rig/stop-rule.md awaits William's approval (#187): no unattended take yet.
    assert not policy_approved()


@pytest.mark.parametrize(
    ("missing", "match"),
    [
        ({"ceiling": False}, "ceiling_db_spl_peak"),
        ({"ranges": False}, "expected_ranges"),
        ({"k": False}, "k_pa_per_fs"),
    ],
)
def test_an_unattended_take_is_refused_while_a_key_is_missing(rig, missing, match):
    rig.write_measured(**missing)
    with pytest.raises(GuardRefused, match=match):
        rig.unattended()


def test_an_unattended_take_needs_an_entry_for_its_stimulus_speakers_and_position(rig):
    with pytest.raises(GuardRefused, match="no stop.expected_ranges entry"):
        rig.unattended(position="T5")
    with pytest.raises(GuardRefused, match="no stop.expected_ranges entry"):
        rig.unattended(speakers="both")
    with pytest.raises(GuardRefused, match="takes a take of"):
        rig.unattended(stimulus="wake")


@pytest.mark.parametrize(
    "entry",
    [
        '[[stop.expected_ranges]]\nstimulus = "music"\nspeakers = "both"\npositions = ["T0"]\n'
        'gain_high_db = 90.0\ncrest_db = 10.0\ntakes = ["a"]\n',
        '[[stop.expected_ranges]]\nstimulus = "wake"\nspeakers = "both"\npositions = ["T0"]\n'
        'gain_low_db = 1.0\ngain_high_db = 90.0\ncrest_db = 10.0\ntakes = ["a"]\n',
        '[[stop.expected_ranges]]\nstimulus = "silence"\nspeakers = "both"\npositions = ["T0"]\n'
        'level_high_db_spl = 50.0\ntakes = ["a"]\n',
    ],
)
def test_a_malformed_entry_refuses_the_take(rig, entry):
    rig.write_measured(extra="\n" + entry)
    with pytest.raises(GuardRefused, match="entry 2"):
        rig.unattended()


def test_wake_and_silence_entries_are_accepted_beside_the_stimulus_entry(rig):
    rig.write_measured(
        extra='\n[[stop.expected_ranges]]\nstimulus = "wake"\nspeakers = "left"\n'
        'positions = ["T0"]\ngain_high_db = 90.0\ncrest_db = 10.0\ntakes = ["w"]\n'
        '\n[[stop.expected_ranges]]\nstimulus = "silence"\npositions = ["T0"]\n'
        'level_high_db_spl = 50.0\ntakes = ["s"]\n'
    )
    entry = expected_range("noise", "left", "T1", measured=rig.measured)
    assert (entry.gain_low_db, entry.gain_high_db, entry.crest_db) == (LOW, HIGH, CREST)
    assert entry.takes == ("commission-capture", "commission-repeat")


def wake_entry(speakers, high, takes):
    return (
        f'\n[[stop.expected_ranges]]\nstimulus = "wake"\nspeakers = "{speakers}"\n'
        f'positions = ["T0"]\ngain_high_db = {high}\ncrest_db = 10.0\ntakes = ["{takes}"]\n'
    )


WAKE_ENTRIES = {
    "both": wake_entry("both", 95.0, "wake-trial"),
    "left": wake_entry("left", 92.0, "wake-left"),
    "right": wake_entry("right", 92.5, "wake-right"),
}
WAKE_ENTRY = "".join(WAKE_ENTRIES.values())


def test_a_take_with_a_wake_step_is_armed_with_each_wake_parts_high_bound(rig):
    # rig/stop-rule.md: a wake segment uses the entry whose speakers match it, so the
    # guard keeps the wake on both speakers and each speaker's awake check apart.
    rig.write_measured(extra=WAKE_ENTRY)
    guard = rig.unattended(wake=True)
    bounds = {speakers: (r.gain_high_db, r.crest_db) for speakers, r in guard.wake.items()}
    assert bounds == {"both": (95.0, 10.0), "left": (92.0, 10.0), "right": (92.5, 10.0)}
    entries = guard.manifest_entries()
    assert entries["level_guard_wake_both_gain_high_db"] == 95.0
    assert entries["level_guard_wake_left_gain_high_db"] == 92.0
    assert entries["level_guard_wake_right_gain_high_db"] == 92.5
    assert entries["level_guard_wake_both_range_takes"] == "wake-trial"
    assert entries["level_guard_wake_left_range_takes"] == "wake-left"
    assert entries["level_guard_wake_right_range_takes"] == "wake-right"
    assert rig.unattended().wake is None  # a take without a wake step needs none


def test_an_unattended_take_with_a_wake_step_needs_the_wake_entry(rig):
    with pytest.raises(GuardRefused, match="no stop.expected_ranges entry for wake on both"):
        rig.unattended(wake=True)
    rig.write_measured(extra=WAKE_ENTRY)
    with pytest.raises(GuardRefused, match="for wake on both at T1"):
        rig.unattended(wake=True, position="T1")


@pytest.mark.parametrize("missing", ["left", "right"])
def test_a_missing_wake_entry_for_one_speakers_check_refuses_the_take(rig, missing):
    rig.write_measured(
        extra="".join(entry for speakers, entry in WAKE_ENTRIES.items() if speakers != missing)
    )
    with pytest.raises(GuardRefused, match=f"no stop.expected_ranges entry for wake on {missing}"):
        rig.unattended(wake=True)


def test_a_drive_whose_loudest_second_could_reach_the_ceiling_is_not_admitted(rig):
    signal = drive(level_dbfs=-15.0)  # -15 + 85 + 15 = 85 dB SPL peak > 80
    fake = device(codes(pressure(signal)))

    with pytest.raises(TakeFailed) as failed:
        rig.record(fake, signal, rig.unattended())

    assert failed.value.stage == "guard"
    assert "lower level" in str(failed.value)
    assert fake.played == ()
    assert not any(isinstance(entry, Opened | Played) for entry in fake.log)


def nothing_opened_or_played(fake):
    assert fake.played == ()
    assert not any(isinstance(entry, Opened | Played) for entry in fake.log)


def test_a_guard_armed_for_another_position_refuses_the_take(rig):
    signal = drive()
    fake = device(codes(pressure(signal)))
    guard = rig.unattended()  # armed for noise on the left at T0

    with pytest.raises(TakeFailed) as failed:
        rig.record(fake, signal, guard, position="T5")

    assert failed.value.stage == "guard"
    assert "T5" in str(failed.value) and "T0" in str(failed.value)
    nothing_opened_or_played(fake)
    assert not manifest_entry_exists(rig, "t0001")


@pytest.mark.parametrize("channels", ["right", "both"])
def test_a_guard_armed_for_other_speakers_refuses_the_drive(rig, channels):
    left = drive()
    if channels == "right":
        signal = left[:, ::-1].copy()
    else:
        signal = np.repeat(left[:, :1], 2, axis=1)
    fake = device(codes(pressure(left)))
    guard = rig.unattended()  # armed for the left speaker

    with pytest.raises(TakeFailed) as failed:
        rig.record(fake, signal, guard)

    assert failed.value.stage == "guard"
    assert "left" in str(failed.value)
    nothing_opened_or_played(fake)
    assert not manifest_entry_exists(rig, "t0001")


def test_a_pilot_guard_applying_a_range_is_tied_to_its_take(rig):
    signal = drive()
    guard = pilot(
        rig, PilotBound(90.0, "William"), stimulus="noise", speakers="left", position="T0"
    )
    assert (guard.stimulus, guard.speakers, guard.position) == ("noise", "left", "T0")
    fake = device(codes(pressure(signal)))

    with pytest.raises(TakeFailed) as failed:
        rig.record(fake, signal, guard, position="T1")

    assert failed.value.stage == "guard"
    nothing_opened_or_played(fake)


def test_a_setup_without_the_umik_1_is_not_guarded(rig):
    signal = drive()
    fake = FakeAudioDevice([ScriptedInput(BOX, np.zeros(len(signal)))], output_channels=2)

    with pytest.raises(TakeFailed) as failed:
        rig.record(fake, signal, rig.unattended(), setup=xlr_setup())

    assert failed.value.stage == "guard"
    assert fake.played == ()


# The stop holds until William or the agent clears it (#147)


LEVEL_STOPS = {
    "above the ceiling": lambda signal: pressure(signal, extra=tone_burst(signal, 85.0)),
    "above the expected range": lambda signal: pressure(signal, gain=step(signal, 6.0)),
    "below the expected range": lambda signal: pressure(signal, gain=step(signal, -12.0)),
}


@pytest.mark.parametrize("check", list(LEVEL_STOPS))
def test_each_level_stop_holds_until_it_is_cleared(rig, check):
    signal = drive()
    fake = device(codes(LEVEL_STOPS[check](signal)))
    with pytest.raises(TakeFailed) as failed:
        rig.record(fake, signal, rig.unattended())
    assert (failed.value.stage, failed.value.fault.check) == ("stopped", check)
    assert not fake.playing
    latch = StopLatch(rig.data / STOP_FILE)
    stop = latch.stop()
    assert (stop.take_id, stop.stage, stop.cause, stop.input) == (
        "t0001",
        "stopped",
        check,
        MEASUREMENT,
    )

    # The level back in range, a second take asked for, a new guard armed from the
    # same saved state: each refused, and nothing opens or plays.
    for take_id in ("t0002", "t0003"):
        restored = device(codes(pressure(signal)))
        with pytest.raises(TakeFailed) as refused:
            rig.record(restored, signal, rig.unattended(), take_id=take_id)
        assert refused.value.stage == "latched" and check in str(refused.value)
        assert restored.played == ()
        assert not any(isinstance(entry, Opened | Played) for entry in restored.log)

    latch.clear(by="William", reason="knob back on its tape mark")
    restored = device(codes(pressure(signal)))
    assert restored.played == () and restored.log == []  # the clear played nothing

    assert rig.record(restored, signal, rig.unattended(), take_id="t0004") == "t0004"
    assert len(restored.played) == 1
    capture = manifest_entry("t0004", manifest=rig.manifest)["capture"]
    assert capture["stop_cleared_cause"] == check
    assert capture["stop_cleared_by"] == "William"
    assert capture["stop_cleared_reason"] == "knob back on its tape mark"
    assert not latch.latched
