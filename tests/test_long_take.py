"""A long take plays the same fixed sweep marker at its start and end and every ten
minutes between (five on a P-17 rerun), and keeps the marker's reference, its
played frames, its IDs and the plan's fit and check assignments with the take
(#128, P-10, P-17, P-34, P-27).

Nothing here plays or records: the device is the in-memory fake. A ten-minute
timeline at 48 kHz holds over 28 million frames a channel, too many to check and
record in a test; so the real ten- and five-minute plans are worked out and read
back through the manifest without samples, and the timeline itself is built,
checked and recorded on a schedule scaled down to seconds."""

import numpy as np
import pytest

from speaker_correction.audio_device import (
    AUDIOBOX,
    UMIK_1,
    FakeAudioDevice,
    InputIdentity,
    ScriptedInput,
)
from speaker_correction.fixed_level import SignalRefused
from speaker_correction.log_sweep import LogSweep
from speaker_correction.long_take import (
    FIVE_MINUTES,
    TEN_MINUTES,
    MarkerCheck,
    MarkerSchedule,
    long_take,
    marker_plan_from_table,
    marker_schedule,
    plan_markers,
    record_long_take,
    take_marker_plan,
)
from speaker_correction.measurement import two_mic_setup
from speaker_correction.playback import PlaybackSession
from speaker_correction.precheck import STARTING_SUSTAINED_LIMITS, cold_state, precheck
from speaker_correction.sweep_stimulus import sweep_from_reference, sweep_stimulus
from speaker_correction.takes import MicInput, load_take, manifest_entry, write_take

RATE = 48000
LIMITS = STARTING_SUSTAINED_LIMITS

MARKER = LogSweep(start_hz=100.0, stop_hz=16_000.0, duration_s=0.5, level_dbfs=-24.0)
"""A short timing-marker sweep (P-34)."""

SECONDS = MarkerSchedule("test-four-second", 4.0)
"""The ten-minute schedule scaled down to seconds, for timelines a test can hold."""


def marker_stimulus(speakers=("left", "right"), lead_s=0.1, tail_s=0.4):
    return sweep_stimulus(
        MARKER,
        RATE,
        limits=LIMITS,
        history=cold_state(RATE),
        speakers=speakers,
        lead_s=lead_s,
        tail_s=tail_s,
    )


def material(seconds: float, level_dbfs: float = -30.0, seed: int = 0) -> np.ndarray:
    """Stereo noise at a fixed RMS level, standing in for the music between markers."""
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal((round(seconds * RATE), 2))
    if not len(noise):
        return noise
    return noise / np.sqrt(np.mean(noise**2, axis=0)) * 10 ** (level_dbfs / 20)


def timeline(seconds=10.0, schedule=SECONDS, history=None, level_dbfs=-30.0, **options):
    if history is None:
        history = cold_state(RATE)
    options = {"speakers": ("left", "right"), "lead_s": 0.1, "tail_s": 0.4, **options}
    return long_take(
        material(seconds, level_dbfs),
        "generated noise -30 dBFS seed 0",
        MARKER,
        schedule,
        RATE,
        limits=LIMITS,
        history=history,
        **options,
    )


def test_the_ten_minute_schedule_is_p10_and_the_five_minute_rerun_follows_a_failed_p17_check():
    assert TEN_MINUTES == MarkerSchedule("ten-minute", 600.0)
    assert FIVE_MINUTES == MarkerSchedule("five-minute", 300.0)
    assert marker_schedule() == TEN_MINUTES
    assert marker_schedule(p17_check_failed=False) == TEN_MINUTES
    assert marker_schedule(p17_check_failed=True) == FIVE_MINUTES


def test_a_25_minute_take_has_markers_at_the_start_every_ten_minutes_and_the_end():
    made = marker_stimulus(lead_s=0.25, tail_s=0.75)  # a 1.5 s marker block
    plan = plan_markers(25 * 60 * RATE, made, TEN_MINUTES)

    # Blocks at 0, 600 s and 1200 s; the last 303 s of material, then the end.
    assert plan.ids == ("marker00", "marker01", "marker02", "marker03")
    blocks = [0, 600 * RATE, 1200 * RATE, (1200 + 1.5 + (1500 - 2 * 598.5)) * RATE]
    assert plan.frames == tuple(round(b + 0.25 * RATE) for b in blocks)
    assert plan.drive_frames == 25 * 60 * RATE + 4 * round(1.5 * RATE)
    assert plan.sweep_frames == RATE // 2
    assert plan.interval_frames == 600 * RATE
    assert plan.reference == made.reference
    # Every marker serves the time-stretch fit; each that has two neighbours is
    # also predicted from them alone, 20 minutes apart (P-17).
    assert plan.fit == plan.ids
    assert plan.checks == (
        MarkerCheck("marker01", ("marker00", "marker02")),
        MarkerCheck("marker02", ("marker01", "marker03")),
    )


def test_the_five_minute_rerun_doubles_the_markers_of_the_same_take():
    made = marker_stimulus(lead_s=0.25, tail_s=0.75)
    plan = plan_markers(25 * 60 * RATE, made, FIVE_MINUTES)

    assert len(plan.ids) == 7
    interior = plan.frames[1:-1]
    assert interior == tuple(round((k * 300 + 0.25) * RATE) for k in range(1, 6))
    assert np.all(np.diff(plan.frames[:-1]) == 300 * RATE)
    assert [c.marker for c in plan.checks] == list(plan.ids[1:-1])
    assert plan.checks[0] == MarkerCheck("marker01", ("marker00", "marker02"))


def test_a_take_shorter_than_the_interval_has_a_start_and_an_end_marker_and_no_check():
    plan = plan_markers(60 * RATE, marker_stimulus(), TEN_MINUTES)
    assert plan.ids == ("marker00", "marker01")
    assert plan.checks == ()


@pytest.fixture
def folders(tmp_path):
    data = tmp_path / "data"
    manifest = tmp_path / "rig" / "takes.toml"
    manifest.parent.mkdir()
    manifest.write_text("# The take manifest, for a test.\n", encoding="utf-8")
    return data, manifest


def test_the_ten_and_five_minute_plans_read_back_from_the_manifest_apart(folders):
    data, manifest = folders
    made = marker_stimulus(speakers=("right",), lead_s=0.25, tail_s=0.75)
    plans = {
        "ten": plan_markers(25 * 60 * RATE, made, TEN_MINUTES),
        "five": plan_markers(25 * 60 * RATE, made, FIVE_MINUTES),
    }
    mic = MicInput(role="umik", mic="UMIK-1", samples=np.zeros(8, np.int32), sample_rate=RATE)
    for name, plan in plans.items():
        write_take(
            f"long-{name}",
            position="T0",
            level="listening",
            day="2026-12-05",
            stimulus="long-take",
            portion="training",
            inputs=[mic],
            markers=plan.table(),
            manifest=manifest,
            data_folder=data,
        )

    read = {
        name: marker_plan_from_table(
            load_take(f"long-{name}", manifest=manifest, data_folder=data).markers
        )
        for name in plans
    }
    assert read == plans
    assert read["ten"].schedule == TEN_MINUTES
    assert read["five"].schedule == FIVE_MINUTES
    assert read["ten"].frames != read["five"].frames
    # The manifest holds the marker plan as plain values, on the take itself.
    table = manifest_entry("long-ten", manifest=manifest)["markers"]
    assert table["schedule"] == "ten-minute"
    assert table["interval_s"] == 600.0
    assert table["ids"] == "marker00 marker01 marker02 marker03"
    assert table["marker01_frame"] == 600 * RATE + RATE // 4
    assert table["checks"] == "marker01 marker02"
    assert table["marker02_fit"] == "marker01 marker03"
    # The reference makes the same marker again, on the right alone.
    sweep, options = sweep_from_reference(table["reference"])
    assert sweep == MARKER and options["speakers"] == ("right",)


def test_every_marker_in_the_timeline_is_the_same_exact_sweep_and_the_material_is_between():
    take = timeline(10.0)
    plan = take.plan

    # 10 s of material in 3 s pieces between 1 s marker blocks, every 4 s.
    assert plan.frames == tuple(round((b + 0.1) * RATE) for b in (0, 4, 8, 12, 14))
    assert take.drive.shape == (15 * RATE, 2)
    assert not take.drive.flags.writeable
    marker = take.marker.drive
    lead = round(0.1 * RATE)
    for frame in plan.frames:
        np.testing.assert_array_equal(take.drive[frame - lead : frame - lead + len(marker)], marker)
    # The material, on the 24-bit grid, fills what is between, in order.
    pieces = [take.drive[b * RATE + RATE : b * RATE + 4 * RATE] for b in (0, 4, 8)]
    pieces.append(take.drive[13 * RATE : 14 * RATE])
    expected = np.rint(material(10.0) * 2**23) / 2**23
    np.testing.assert_array_equal(np.concatenate(pieces), expected)


def test_the_whole_timeline_is_what_the_precheck_passes_before_it_plays():
    take = timeline(10.0)
    verdict = precheck(take.drive, RATE, LIMITS, cold_state(RATE))
    assert verdict.plays and take.verdict.plays
    for got, want in zip(take.verdict.projected, verdict.projected, strict=True):
        assert got == want


def test_a_timeline_over_the_limits_is_refused_and_no_drive_is_made():
    # Noise at -20 dBFS: its tweeter share passes the fast average's -24 dBFS limit.
    with pytest.raises(SignalRefused, match="tweeter") as refused:
        timeline(10.0, level_dbfs=-20.0)
    assert refused.value.failures


TWEETER_MARKER = LogSweep(2_000.0, 20_000.0, 2.0, -24.25)
"""Nearly all in the tweeter band, as loud there as music's loudest second."""


def test_markers_and_material_that_pass_alone_are_refused_together():
    # A 2 s tweeter marker every 3 s with 1 s of quiet noise between: the marker
    # alone and the noise alone pass, the timeline holds the tweeter's slow average
    # over its limit. The averages carry on from one sound to the next.
    quiet = material(30.0, -31.0)
    assert precheck(quiet, RATE, LIMITS, cold_state(RATE)).plays
    assert sweep_stimulus(
        TWEETER_MARKER, RATE, limits=LIMITS, history=cold_state(RATE)
    ).verdict.plays

    with pytest.raises(SignalRefused, match="tweeter slow"):
        long_take(
            quiet,
            "noise -31 dBFS",
            TWEETER_MARKER,
            MarkerSchedule("three-second", 3.0),
            RATE,
            limits=LIMITS,
            history=cold_state(RATE),
        )


UMIK = InputIdentity(role="umik", device=UMIK_1, channel=0, mic="", clock=UMIK_1)
BOX_1 = InputIdentity(role="box-1", device=AUDIOBOX, channel=0, mic="", clock=AUDIOBOX)


def rig(frames: int, playback_frame: int = 1234) -> FakeAudioDevice:
    rng = np.random.default_rng(1)
    return FakeAudioDevice(
        [
            ScriptedInput(UMIK, rng.integers(-(2**20), 2**20, frames, dtype=np.int32)),
            ScriptedInput(BOX_1, rng.integers(-(2**20), 2**20, frames, dtype=np.int32)),
        ],
        output_channels=2,
        playback_frame=playback_frame,
    )


def test_a_recorded_long_take_keeps_its_markers_and_where_they_played(folders):
    data, manifest = folders
    take = timeline(10.0, speakers=("left",))
    device = rig(len(take.drive), playback_frame=1234)
    session = PlaybackSession(device, limits=LIMITS, clock=lambda: 0.0)

    take_id = record_long_take(
        take,
        take_id="long0001",
        session=session,
        setup=two_mic_setup(),
        position="T0",
        level="listening",
        day="2026-12-05",
        portion="training",
        manifest=manifest,
        data_folder=data,
    )
    loaded = load_take(take_id, manifest=manifest, data_folder=data)

    [sent] = device.played
    np.testing.assert_array_equal(sent, take.drive)
    np.testing.assert_array_equal(loaded.drive.as_played(), take.drive)
    assert loaded.stimulus == take.stimulus
    assert "generated noise -30 dBFS seed 0" in loaded.stimulus
    plan = take_marker_plan(loaded)
    assert plan == take.plan
    # Each marker's sweep on the playback clock, and the drive holds it there.
    marker, _ = sweep_from_reference(plan.reference)
    assert marker == MARKER
    sweep = take.marker.drive[take.marker.sweep_frames[0] : take.marker.sweep_frames[1]]
    for marker_id, frame in zip(plan.ids, plan.frames, strict=True):
        start = loaded.drive.playback[f"{marker_id}_start_frame"]
        end = loaded.drive.playback[f"{marker_id}_end_frame"]
        assert (start, end) == (1234 + frame, 1234 + frame + plan.sweep_frames)
        np.testing.assert_array_equal(loaded.drive.as_played()[start - 1234 : end - 1234], sweep)
    # Played on the left speaker alone.
    assert not np.any(sweep[:, 1])


def end_block(table):
    """One marker block, from where the drive ends after the end marker."""
    return table["drive_frames"] - (table["marker03_frame"] - table["marker00_frame"])


def move_end_marker(table, after):
    """Put the end marker `after` frames after the one before, the drive still
    ending with its block, so only the end marker's place can be wrong."""
    shift = table["marker02_frame"] + after - table["marker03_frame"]
    table["marker03_frame"] += shift
    table["drive_frames"] += shift


@pytest.mark.parametrize(
    "after", [lambda table: end_block(table) + 1, lambda table: table["interval_frames"]]
)
def test_an_end_marker_after_a_block_and_within_one_interval_is_accepted(after):
    table = plan_markers(25 * 60 * RATE, marker_stimulus(), TEN_MINUTES).table()
    move_end_marker(table, after(table))
    assert marker_plan_from_table(table).frames[-1] == table["marker03_frame"]


@pytest.mark.parametrize(
    "change",
    [
        {"checks": "marker01", "marker01_fit": "marker01 marker02"},
        {"checks": "marker09"},
        {"ids": "marker00 marker01"},
        {"schedule": "ten-minute", "interval_s": 300.0},
        {"marker02_frame": 5},
        # The end marker starts before the previous marker's block is over.
        {"marker03_frame": "marker02_frame + 10"},
        # The drive is not as long as the markers and the material between them.
        {"drive_frames": 5},
        # A check predicted from markers that are not its neighbours.
        {"marker01_fit": "marker00 marker03"},
        # A marker with two neighbours left out of the checks (P-17 checks every one).
        {"checks": "marker01", "marker02_fit": None},
        # A fit that does not use every marker, each once, in order.
        {"fit": "marker00"},
        {"fit": "marker00 marker01 marker02 marker03 marker03"},
        {"fit": "marker01 marker00 marker02 marker03"},
        # The end marker more than one interval after the one before: markers missing.
        lambda table: move_end_marker(table, table["interval_frames"] + 1),
        # The end marker exactly one block after the one before: no material before it.
        lambda table: move_end_marker(table, end_block(table)),
    ],
)
def test_a_marker_table_that_does_not_hold_together_is_refused(change):
    plan = plan_markers(25 * 60 * RATE, marker_stimulus(), TEN_MINUTES)
    table = plan.table()
    assert plan.ids == ("marker00", "marker01", "marker02", "marker03")
    if callable(change):
        change(table)
        change = {}
    for key, value in change.items():
        if value is None:
            del table[key]
        elif value == "marker02_frame + 10":
            table[key] = table["marker02_frame"] + 10
        else:
            table[key] = value
    with pytest.raises(ValueError):
        marker_plan_from_table(table)


@pytest.mark.parametrize(
    "options",
    [
        {"schedule": MarkerSchedule("short", 1.0)},  # no longer than one marker block
        {"seconds": 0.0},
    ],
)
def test_a_schedule_with_no_room_for_material_or_no_material_is_refused(options):
    with pytest.raises(ValueError):
        timeline(**{"seconds": 10.0, **options})


def test_material_not_one_channel_per_speaker_is_refused():
    with pytest.raises(ValueError, match="channel"):
        long_take(
            material(1.0)[:, :1],
            "mono",
            MARKER,
            SECONDS,
            RATE,
            limits=LIMITS,
            history=cold_state(RATE),
        )
