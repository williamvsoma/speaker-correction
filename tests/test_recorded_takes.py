"""The linear fit loads recorded takes through the take manifest (#231, D-19,
D-23, D-31, P-34, ADR 0004).

Every take here is generated and written with `write_take` to a temporary
manifest and data folder as FLAC: a drive (24-bit, two speakers), and a mic that
hears each speaker through its own short room response. The XLR mic records
through the interface, on the playback clock, starting before playback; the
UMIK-1 records on its own clock. A long take is built by `long_take` on a
schedule scaled down to seconds, with its neighbour-check record written as
`check_long_take_neighbours` writes it. Nothing here plays or records."""

import json
import zlib

import numpy as np
import pytest
from scipy.signal import fftconvolve

from speaker_correction.audio_device import AUDIOBOX, MEASUREMENT, UMIK_1
from speaker_correction.forward_model import DriverOptions, fit_forward_model
from speaker_correction.linear_baseline import fit_linear_baseline
from speaker_correction.log_sweep import LogSweep
from speaker_correction.long_take import MarkerSchedule, long_take
from speaker_correction.playback_clock import ClockFit
from speaker_correction.portions import LockedTestClosed, Portion
from speaker_correction.precheck import STARTING_SUSTAINED_LIMITS, cold_state
from speaker_correction.recorded_takes import (
    MATERIAL_KIND,
    SHARED_CLOCK,
    SWEEP_KIND,
    TWO_MIC,
    NearFieldTake,
    UnusableTake,
    load_recorded_takes,
)
from speaker_correction.rig import MissingMeasurement
from speaker_correction.shared_target import TargetSettings
from speaker_correction.simulation import Room
from speaker_correction.sweep_spacing import UNUSABLE, USABLE
from speaker_correction.sweep_stimulus import sweep_stimulus
from speaker_correction.takes import (
    ChangedRecording,
    Drive,
    MicInput,
    UnknownTake,
    write_take,
)

RATE = 48000
FULL_SCALE = 2**23
FRAMES = 4800
ORIGIN = 700
"""The XLR input's sample where playback began."""
TAIL = 400
"""The mic keeps recording this long after the drive ends."""
PLAYBACK_START = 5000
"""Where on the playback clock each drive's first frame went out."""

ROOMS = {
    "T0": (np.array([0.0, 0.0, 0.6, 0.2, -0.1, 0.05]), np.array([0.0, 0.0, 0.0, 0.5, 0.15, -0.08])),
    "T1": (np.array([0.0, 0.4, 0.25, -0.05]), np.array([0.0, 0.0, 0.7, -0.2, 0.1])),
    "H1": (np.array([0.0, 0.5, 0.1]), np.array([0.0, 0.3, 0.3])),
}
"""Each position's room response per speaker (left, right)."""

ROOM_TAPS = 8


def to_24_bit(samples):
    return np.clip(np.rint(samples * FULL_SCALE), -FULL_SCALE, FULL_SCALE - 1).astype(np.int32)


def noise_drive(seed, frames=FRAMES):
    rng = np.random.default_rng(seed)
    return to_24_bit(0.1 * rng.standard_normal((frames, 2)))


def heard(drive, position, extra=TAIL):
    """What the mic hears of the drive (full scale 1.0), the room's tail included."""
    left, right = ROOMS[position]
    played = drive / FULL_SCALE
    n = len(drive) + extra
    out = np.zeros(n)
    for channel, room in enumerate((left, right)):
        part = fftconvolve(played[:, channel], room)[:n]
        out[: len(part)] += part
    return out


def drive_table(drive, **parts):
    return Drive(
        samples=drive,
        sample_rate=RATE,
        routing={"left": 0, "right": 1},
        playback={
            "clock": AUDIOBOX,
            "start_frame": PLAYBACK_START,
            "end_frame": PLAYBACK_START + len(drive),
            "frames": len(drive),
            "frames_played": len(drive),
            **{key: PLAYBACK_START + value for key, value in parts.items()},
        },
        level={"precheck": "plays"},
    )


def xlr_input(mic_samples, origin=ORIGIN):
    recording = np.concatenate([np.zeros(origin), mic_samples])
    return MicInput(
        role=MEASUREMENT,
        mic="XLR measurement mic",
        samples=to_24_bit(recording),
        sample_rate=RATE,
        timing={"start_frame": 0, "playback_starts_at": origin},
        settings={"device": AUDIOBOX, "channel": 0, "clock": AUDIOBOX, "sample_rate": RATE},
    )


def write(
    folder,
    take_id,
    *,
    position="T0",
    portion="training",
    drive=None,
    inputs=None,
    stimulus=None,
    markers=None,
    parts=None,
    capture=None,
):
    drive = noise_drive(zlib.crc32(take_id.encode())) if drive is None else drive
    samples = drive.samples if isinstance(drive, Drive) else drive
    write_take(
        take_id,
        position=position,
        level="listening",
        day="2026-12-06",
        stimulus=stimulus or f"generated noise for {take_id}",
        portion=portion,
        capture={"setup": "XLR", "sample_rate": RATE, **(capture or {})},
        inputs=inputs or [xlr_input(heard(samples, position if position in ROOMS else "T0"))],
        drive=drive if isinstance(drive, Drive) else drive_table(drive, **(parts or {})),
        markers=markers,
        manifest=folder / "takes.toml",
        data_folder=folder / "data",
    )
    return drive


def load(folder, ids, **options):
    options.setdefault("alignment_mode", SHARED_CLOCK)
    return load_recorded_takes(
        ids,
        manifest=folder / "takes.toml",
        data_folder=folder / "data",
        results_folder=folder / "neighbour-check",
        **options,
    )


def test_recorded_takes_reach_the_linear_fit_on_the_playback_grid(tmp_path):
    drives = {
        take_id: write(tmp_path, take_id, position=position, portion=portion)
        for take_id, position, portion in [
            ("t0-noise", "T0", "training"),
            ("t1-noise", "T1", "training"),
            ("h1-noise", "H1", "validation"),
        ]
    }
    loaded = load(tmp_path, list(drives))
    assert [t.take_id for t in loaded.training] == ["t0-noise", "t1-noise"]
    assert [t.take_id for t in loaded.validation] == ["h1-noise"]
    assert all(t.portion is Portion.TRAINING for t in loaded.training)

    take = loaded.training[0]
    # Grid position 0 is where playback began: the drive's first frame.
    assert take.span == (0, FRAMES + TAIL)
    assert take.x.shape == (2, FRAMES + TAIL) and take.y.shape == (FRAMES + TAIL,)
    np.testing.assert_array_equal(take.x[:, :FRAMES], drives["t0-noise"].T / FULL_SCALE)
    assert not take.x[:, FRAMES:].any()
    np.testing.assert_allclose(take.y, heard(drives["t0-noise"], "T0"), atol=1 / FULL_SCALE)
    assert not take.x.flags.writeable and not take.y.flags.writeable
    assert (take.source, take.kind, take.position, take.level) == (
        "generated noise for t0-noise",
        MATERIAL_KIND,
        "T0",
        "listening",
    )
    refs = take.references
    assert refs.drive_file == "takes/t0-noise/drive.flac" and len(refs.drive_sha256) == 64
    assert refs.input_file == "takes/t0-noise/measurement.flac"
    assert refs.routing == {"left": 0, "right": 1}
    assert refs.playback["start_frame"] == PLAYBACK_START
    assert refs.capture["setup"] == "XLR" and refs.sample_rate == RATE
    assert refs.input_clock == AUDIOBOX and refs.alignment_mode == SHARED_CLOCK
    assert refs.markers is None and refs.record is None

    # The linear fit: a forward model with linear drivers finds each room.
    model = fit_forward_model(
        loaded.training, room_taps=ROOM_TAPS, driver_options=DriverOptions(order=1)
    )
    for position in ("T0", "T1"):
        for speaker in range(2):
            expected = np.zeros(ROOM_TAPS)
            expected[: len(ROOMS[position][speaker])] = ROOMS[position][speaker]
            np.testing.assert_allclose(model.room_responses[position][speaker], expected, atol=1e-5)
    # The linear-only baseline is fitted from the same takes through it.
    volume = {
        p: tuple(Room(model.room_responses[p][s], 2, RATE) for s in range(2))
        for p in model.positions
    }
    filters = fit_linear_baseline(
        model,
        loaded.training,
        TargetSettings(volume),
        lookback_ms=0.5,
        lookahead_ms=0.5,
        steps=0,
    )
    assert np.all(np.isfinite(filters.left_to_left))
    # Validation is kept out of the fit.
    with pytest.raises(ValueError, match="not training data"):
        fit_forward_model(loaded.validation, room_taps=ROOM_TAPS)
    with pytest.raises(ValueError, match="training takes only"):
        fit_linear_baseline(
            model,
            loaded.validation,
            TargetSettings(volume),
            lookback_ms=0.5,
            lookahead_ms=0.5,
            steps=0,
        )


def test_the_alignment_mode_is_read_from_the_measured_values_on_real_takes(tmp_path):
    write(tmp_path, "t0-noise")
    measured = tmp_path / "measured.toml"
    measured.write_text("[calibration]\numik_file = 'x'\n")
    with pytest.raises(MissingMeasurement, match="alignment.mode"):
        load(tmp_path, ["t0-noise"], alignment_mode=None, measured=measured)
    measured.write_text("[alignment]\nmode = 'shared-clock'\n")
    loaded = load(tmp_path, ["t0-noise"], alignment_mode=None, measured=measured)
    assert loaded.training[0].references.alignment_mode == SHARED_CLOCK
    with pytest.raises(ValueError, match="alignment mode"):
        load(tmp_path, ["t0-noise"], alignment_mode="by-ear")


def test_locked_and_near_field_takes_are_refused_before_a_flac_is_opened(tmp_path):
    write(tmp_path, "t0-noise")
    write(tmp_path, "locked", position="H2", portion="locked_test")
    write(tmp_path, "close", position="close-up-left-woofer")
    for take_id in ("t0-noise", "locked", "close"):
        for path in (tmp_path / "data" / "takes" / take_id).iterdir():
            path.unlink()
    with pytest.raises(LockedTestClosed, match="locked test"):
        load(tmp_path, ["t0-noise", "locked"])
    with pytest.raises(NearFieldTake, match="close-up-left-woofer"):
        load(tmp_path, ["t0-noise", "close"])
    with pytest.raises(UnknownTake):
        load(tmp_path, ["t0-noise", "nowhere"])
    with pytest.raises(ValueError, match="more than once"):
        load(tmp_path, ["t0-noise", "t0-noise"])
    with pytest.raises(TypeError):
        load(tmp_path, "t0-noise")


def test_takes_whose_references_do_not_hold_are_refused(tmp_path):
    write(tmp_path, "t0-noise")
    flac = tmp_path / "data" / "takes" / "t0-noise" / "measurement.flac"
    flac.write_bytes(flac.read_bytes()[:-1] + b"\x00")
    with pytest.raises(ChangedRecording, match="SHA-256"):
        load(tmp_path, ["t0-noise"])

    unchecked = noise_drive(3)
    write(
        tmp_path,
        "unchecked",
        drive=Drive(
            samples=unchecked,
            sample_rate=RATE,
            routing={"left": 0, "right": 1},
            playback={"clock": AUDIOBOX, "start_frame": 0, "frames": FRAMES},
            level={},
        ),
    )
    with pytest.raises(UnusableTake, match="pre-check"):
        load(tmp_path, ["unchecked"])

    one_channel = noise_drive(4)
    write(
        tmp_path,
        "one-speaker",
        drive=Drive(
            samples=one_channel,
            sample_rate=RATE,
            routing={"left": 0, "right": 0},
            playback={"clock": AUDIOBOX, "start_frame": 0, "frames": FRAMES},
            level={"precheck": "plays"},
        ),
    )
    with pytest.raises(UnusableTake, match="one channel"):
        load(tmp_path, ["one-speaker"])

    # A sweep take: its reference makes its drive, sample for sample.
    stimulus = sweep_stimulus(
        LogSweep(start_hz=100.0, stop_hz=16_000.0, duration_s=0.1, level_dbfs=-24.0),
        RATE,
        limits=STARTING_SUSTAINED_LIMITS,
        history=cold_state(RATE),
        speakers=("left",),
        lead_s=0.01,
        tail_s=0.02,
    )
    good = to_24_bit(stimulus.drive)
    start, end = stimulus.sweep_frames
    write(
        tmp_path,
        "sweep",
        drive=good,
        stimulus=stimulus.reference,
        parts={"sweep_start_frame": start, "sweep_end_frame": end},
    )
    sweep = load(tmp_path, ["sweep"]).training[0]
    assert (sweep.source, sweep.kind) == (None, SWEEP_KIND)
    assert sweep.excerpt == stimulus.reference
    edited = good.copy()
    edited[start + 100, 0] += 5000
    write(
        tmp_path,
        "edited-sweep",
        drive=edited,
        stimulus=stimulus.reference,
        parts={"sweep_start_frame": start, "sweep_end_frame": end},
    )
    with pytest.raises(UnusableTake, match="stimulus reference"):
        load(tmp_path, ["edited-sweep"])


def umik_input(drive, offset):
    """The UMIK-1, on its own clock, starting `offset` samples before playback."""
    recording = np.concatenate([np.zeros(offset), heard(drive, "T0"), np.zeros(200)])
    return MicInput(
        role=MEASUREMENT,
        mic=UMIK_1,
        samples=to_24_bit(recording),
        sample_rate=RATE,
        timing={"start_frame": 0},
        settings={"device": UMIK_1, "clock": UMIK_1},
    )


def clock_for(take_id, offset, first=100, last=FRAMES):
    """A clock map at the playback clock's rate: the UMIK-1 is `offset` samples
    ahead, and fit markers arrived at grid positions `first` and `last`."""
    return ClockFit(
        take_id=take_id,
        sample_rate=RATE,
        capture_origin=ORIGIN,
        path_delay=0.0,
        fit_markers=("marker00", "marker01"),
        fit_frames=(first, last),
        measurement_positions=(first + offset, last + offset),
        playback_positions=(float(first), float(last)),
        intervals=(),
        analysis_frames=(first, last),
        bracketed=True,
        unused={},
    )


def test_the_two_mic_mode_reads_the_umik_1_through_the_take_clock_map(tmp_path):
    offset = 3000
    drive = noise_drive(9)
    write(
        tmp_path,
        "umik",
        drive=drive,
        inputs=[umik_input(drive, offset)],
        capture={"setup": "UMIK-1 only"},
    )
    with pytest.raises(UnusableTake, match="clock map"):
        load(tmp_path, ["umik"], alignment_mode=TWO_MIC)
    with pytest.raises(UnusableTake, match="own clock"):
        load(tmp_path, ["umik"])
    with pytest.raises(ValueError, match="need no clock map"):
        load(tmp_path, ["umik"], clocks={"umik": clock_for("umik", offset)})
    with pytest.raises(ValueError, match="not loaded"):
        load(tmp_path, ["umik"], alignment_mode=TWO_MIC, clocks={"other": clock_for("x", 0)})

    take = load(
        tmp_path, ["umik"], alignment_mode=TWO_MIC, clocks={"umik": clock_for("umik", offset)}
    ).training[0]
    # Only the fit span is usable: from the first fit marker's arrival.
    assert take.span == (100, FRAMES + 1)
    np.testing.assert_allclose(take.y, heard(drive, "T0")[100 : FRAMES + 1], atol=1.5 / FULL_SCALE)
    np.testing.assert_array_equal(take.x[:, :-1], drive[100:].T / FULL_SCALE)
    assert not take.x[:, -1].any()
    assert take.references.clock is not None and take.references.mic == UMIK_1

    write(tmp_path, "xlr", drive=drive)
    with pytest.raises(UnusableTake, match="playback clock"):
        load(tmp_path, ["xlr"], alignment_mode=TWO_MIC)


MARKER = LogSweep(start_hz=100.0, stop_hz=16_000.0, duration_s=0.5, level_dbfs=-24.0)
SCHEDULE = MarkerSchedule("test-two-second", 2.0)


def write_long_take(folder, take_id="long"):
    rng = np.random.default_rng(11)
    built = long_take(
        rng.standard_normal((round(4 * RATE), 2)) * 10 ** (-30 / 20),
        "generated noise -30 dBFS seed 11",
        MARKER,
        SCHEDULE,
        RATE,
        limits=STARTING_SUSTAINED_LIMITS,
        history=cold_state(RATE),
        lead_s=0.1,
        tail_s=0.4,
    )
    drive = to_24_bit(built.drive)
    parts = {}
    for marker, (first, end) in built.plan.stimulus_frames().items():
        parts[f"{marker}_start_frame"] = first
        parts[f"{marker}_end_frame"] = end
    write(
        folder,
        take_id,
        drive=drive,
        stimulus=built.stimulus,
        markers=built.plan.table(),
        parts=parts,
    )
    return built.plan, drive


def write_record(folder, take_id, plan, dispositions):
    folder.mkdir(exist_ok=True)
    spans = [
        {
            "start": plan.ids[k],
            "end": plan.ids[k + 1],
            "start_frame": plan.frames[k],
            "end_frame": plan.frames[k + 1],
            "disposition": disposition,
            "reason": "fixture",
        }
        for k, disposition in enumerate(dispositions)
    ]
    (folder / f"{take_id}.json").write_text(
        json.dumps({"take_id": take_id, "sample_rate": RATE, "usable_spans": spans})
    )


def test_a_long_take_gives_only_its_accepted_stretches(tmp_path):
    plan, drive = write_long_take(tmp_path)
    assert len(plan.ids) >= 4
    with pytest.raises(UnusableTake, match="no neighbour-check record"):
        load(tmp_path, ["long"])
    records = tmp_path / "neighbour-check"
    spans = len(plan.ids) - 1
    write_record(records, "long", plan, [UNUSABLE] * spans)
    with pytest.raises(UnusableTake, match="no accepted stretch"):
        load(tmp_path, ["long"])

    dispositions = [USABLE] + [UNUSABLE] * (spans - 2) + [USABLE]
    write_record(records, "long", plan, dispositions)
    loaded = load(tmp_path, ["long"])
    first, last = plan.ids[0], plan.ids[-1]
    assert [t.take_id for t in loaded.training] == [
        f"long:{first}-{plan.ids[1]}",
        f"long:{plan.ids[-2]}-{last}",
    ]
    mic = heard(drive, "T0")
    for take, k in zip(loaded.training, (0, spans - 1), strict=True):
        assert take.span == (plan.frames[k], plan.frames[k + 1])
        np.testing.assert_array_equal(
            take.x, drive[plan.frames[k] : plan.frames[k + 1]].T / FULL_SCALE
        )
        np.testing.assert_allclose(
            take.y, mic[plan.frames[k] : plan.frames[k + 1]], atol=1 / FULL_SCALE
        )
        assert take.references.markers == plan
        assert take.references.record == records / "long.json"
        assert take.stretch is not None and take.source == take.references.stimulus
    model = fit_forward_model(
        loaded.training, room_taps=ROOM_TAPS, driver_options=DriverOptions(order=1)
    )
    np.testing.assert_allclose(model.room_responses["T0"][0][:6], ROOMS["T0"][0], atol=1e-3)


def test_a_long_take_whose_marker_reference_does_not_make_its_drive_is_refused(tmp_path):
    plan, drive = write_long_take(tmp_path, "long")
    edited = drive.copy()
    edited[plan.frames[1] + 50, 0] += 4000
    parts = {}
    for marker, (first, end) in plan.stimulus_frames().items():
        parts[f"{marker}_start_frame"] = first
        parts[f"{marker}_end_frame"] = end
    write(
        tmp_path,
        "long-edited",
        drive=edited,
        stimulus="long-take edited",
        markers=plan.table(),
        parts=parts,
    )
    write_record(tmp_path / "neighbour-check", "long-edited", plan, [USABLE] * (len(plan.ids) - 1))
    with pytest.raises(UnusableTake, match="marker01"):
        load(tmp_path, ["long-edited"])
