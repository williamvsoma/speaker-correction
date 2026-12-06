"""Solo and both-together takes for the sum test play matched speaker signals
(D-16, D-14): each solo plays exactly the samples its speaker gets in the
both-together version, the other channel silent; the routing, the playback
references and the plan's set and repeat are kept with the take, and every routed
drive passes the pre-check before it plays (P-27, P-28, P-35).

Nothing here plays or records: the device is the in-memory fake."""

import re

import numpy as np
import pytest

from speaker_correction.audio_device import (
    AUDIOBOX,
    UMIK_1,
    FakeAudioDevice,
    InputIdentity,
    ScriptedInput,
)
from speaker_correction.measurement import TakeFailed, quantize_drive, two_mic_setup
from speaker_correction.playback import PlaybackSession
from speaker_correction.precheck import STARTING_SUSTAINED_LIMITS, cold_state, precheck
from speaker_correction.sum_test import (
    ROUTINGS,
    RoutedSignalRefused,
    SumTestError,
    matched_set,
    record_sum_test_take,
    speaker_reference,
    sum_test_sets,
)
from speaker_correction.sum_test_floor import _warm_up_gaps
from speaker_correction.takes import load_take, manifest_entry

RATE = 48000
FRAMES = 4800

UMIK = InputIdentity(role="umik", device=UMIK_1, channel=0, mic="", clock=UMIK_1)
BOX_1 = InputIdentity(role="box-1", device=AUDIOBOX, channel=0, mic="", clock=AUDIOBOX)


def speakers(frames=FRAMES):
    """Distinct generated samples for each speaker, off the 24-bit grid."""
    t = np.arange(frames) / RATE
    left = 0.1 * np.sin(2 * np.pi * 440 * t) + 0.01 * np.random.default_rng(1).standard_normal(
        frames
    )
    right = 0.05 * np.sin(2 * np.pi * 1300 * t + 0.4)
    return left, right


def rig(takes=3):
    rng = np.random.default_rng(7)
    frames = takes * FRAMES
    return FakeAudioDevice(
        [
            ScriptedInput(UMIK, rng.integers(-(2**20), 2**20, frames, dtype=np.int32)),
            ScriptedInput(BOX_1, rng.integers(-(2**20), 2**20, frames, dtype=np.int32)),
        ],
        output_channels=2,
        playback_frame=11,
    )


@pytest.fixture
def folders(tmp_path):
    data = tmp_path / "data"
    manifest = tmp_path / "rig" / "takes.toml"
    manifest.parent.mkdir()
    manifest.write_text("# The take manifest, for a test.\n", encoding="utf-8")
    return data, manifest


def make_set(**overrides):
    left, right = speakers()
    fields = dict(
        set_id="sum-T0-listening",
        repeat=1,
        sample_rate=RATE,
        limits=STARTING_SUSTAINED_LIMITS,
        history=cold_state(RATE),
    )
    fields.update(overrides)
    return matched_set(left, right, **fields)


def record(folders, session, routed, take_id, **changes):
    data, manifest = folders
    fields = dict(
        take_id=take_id,
        session=session,
        setup=two_mic_setup(),
        position="T0",
        level="listening",
        day="2026-12-05",
        stimulus="sweep-20-20k-10s",
        portion="validation",
        block_frames=1200,
        manifest=manifest,
        data_folder=data,
    )
    fields.update(changes)
    return record_sum_test_take(routed, **fields)


def test_each_solo_plays_exactly_its_speakers_samples_from_the_both_together_version():
    routed = make_set()

    assert tuple(routed) == ROUTINGS == ("left", "right", "both")
    both = routed["both"].samples
    left, right = speakers()
    # The final channels are on the 24-bit grid, so what is checked is what plays.
    np.testing.assert_array_equal(both, quantize_drive(np.stack([left, right], 1)) / 2**23)
    assert not np.array_equal(both[:, 0], both[:, 1])
    np.testing.assert_array_equal(routed["left"].samples[:, 0], both[:, 0])
    np.testing.assert_array_equal(routed["right"].samples[:, 1], both[:, 1])
    assert not np.any(routed["left"].samples[:, 1])
    assert not np.any(routed["right"].samples[:, 0])
    for drive in routed.values():
        assert drive.samples.shape == (FRAMES, 2)
        assert not drive.samples.flags.writeable


def test_the_references_name_the_exact_samples_each_speaker_gets():
    routed = make_set()

    both = routed["both"].samples
    left_ref = speaker_reference(both[:, 0])
    right_ref = speaker_reference(both[:, 1])
    assert left_ref != right_ref
    assert routed["left"].references == {"left": left_ref}
    assert routed["right"].references == {"right": right_ref}
    assert routed["both"].references == {"left": left_ref, "right": right_ref}
    # One sample changed by one 24-bit step changes the reference.
    nudged = both[:, 0].copy()
    nudged[100] += 2**-23
    assert speaker_reference(nudged) != left_ref


def test_every_routed_signal_passes_the_pre_check_before_the_set_is_given():
    routed = make_set()

    for drive in routed.values():
        verdict = precheck(drive.samples, RATE, STARTING_SUSTAINED_LIMITS, cold_state(RATE))
        assert verdict.plays
        assert drive.verdict.plays


def test_a_set_whose_speaker_signal_fails_the_pre_check_is_refused_whole():
    left, right = speakers()
    t = np.arange(FRAMES) / RATE
    hot_right = 0.9 * np.sin(2 * np.pi * 12000 * t)  # a loud held tweeter tone

    with pytest.raises(RoutedSignalRefused) as refused:
        matched_set(
            left,
            hot_right,
            set_id="hot",
            repeat=1,
            sample_rate=RATE,
            limits=STARTING_SUSTAINED_LIMITS,
            history=cold_state(RATE),
        )
    assert {failure.speaker for failure in refused.value.failures} == {1}
    assert "tweeter" in str(refused.value)


def sequence_signals():
    """Each version passes the pre-check alone from cold, but the right solo and then
    the both-together version, back to back, heat speaker 1's tweeter past its slow
    average."""
    t = np.arange(15 * RATE) / RATE
    return 0.05 * np.sin(2 * np.pi * 500 * t), 0.08 * np.sin(2 * np.pi * 5000 * t)


def test_a_set_that_would_be_refused_partway_is_refused_before_it_starts():
    left, right = sequence_signals()
    fields = dict(set_id="s", repeat=1, sample_rate=RATE, limits=STARTING_SUSTAINED_LIMITS)
    # Both solos first, then both together: the set passes, each version alone and
    # one after another.
    passed = matched_set(left, right, order=("both", "left", "right"), **fields,
                         history=cold_state(RATE))
    for drive in passed.values():
        assert precheck(drive.samples, RATE, STARTING_SUSTAINED_LIMITS, cold_state(RATE)).plays
    # The right solo then both together, back to back, is refused.
    after_right = precheck(
        passed["right"].samples, RATE, STARTING_SUSTAINED_LIMITS, cold_state(RATE)
    ).projected
    assert not precheck(
        passed["both"].samples, RATE, STARTING_SUSTAINED_LIMITS, after_right
    ).plays

    # In the planned order (left, right, both) the set is refused before any plays.
    with pytest.raises(RoutedSignalRefused) as refused:
        matched_set(left, right, **fields, history=cold_state(RATE))
    assert refused.value.routing == "both"
    assert {failure.speaker for failure in refused.value.failures} == {1}
    assert "tweeter" in str(refused.value)


@pytest.mark.parametrize("order", [("left", "right"), ("left", "left", "both"), ("x", "y", "z")])
def test_an_order_that_is_not_the_three_routings_is_refused(order):
    with pytest.raises(ValueError):
        make_set(order=order)


@pytest.mark.parametrize(
    "change",
    [
        dict(set_id=""),
        dict(set_id="has space"),
        dict(repeat=0),
        dict(repeat=True),
    ],
)
def test_bad_set_identifiers_are_refused(change):
    with pytest.raises(ValueError):
        make_set(**change)


def test_speaker_samples_that_do_not_match_in_length_or_are_silent_are_refused():
    left, right = speakers()
    for pair in [(left, right[:-1]), (left, np.zeros_like(right)), (np.zeros(0), np.zeros(0))]:
        with pytest.raises(ValueError):
            matched_set(
                *pair,
                set_id="s",
                repeat=1,
                sample_rate=RATE,
                limits=STARTING_SUSTAINED_LIMITS,
                history=cold_state(RATE),
            )


def test_interleaved_takes_are_kept_with_their_routing_references_set_and_repeat(folders):
    data, manifest = folders
    device = rig(takes=6)
    session = PlaybackSession(device, limits=STARTING_SUSTAINED_LIMITS, clock=lambda: 0.0)
    first, second = make_set(repeat=1), make_set(repeat=2)

    # Interleaved: both, left, right in the first repeat, right, both, left in the
    # second.
    order = [
        ("t1", first["both"]),
        ("t2", first["left"]),
        ("t3", first["right"]),
        ("t4", second["right"]),
        ("t5", second["both"]),
        ("t6", second["left"]),
    ]
    for take_id, routed in order:
        assert record(folders, session, routed, take_id) == take_id

    # Every routed drive went to the device exactly as routed.
    assert len(device.played) == 6
    for sent, (_, routed) in zip(device.played, order, strict=True):
        np.testing.assert_array_equal(sent, routed.samples)

    entry = manifest_entry("t2", manifest=manifest)
    assert entry["sum_test"] == {
        "set": "sum-T0-listening",
        "repeat": 1,
        "routing": "left",
        "left_sha256": first["left"].references["left"],
    }
    assert manifest_entry("t5", manifest=manifest)["sum_test"]["routing"] == "both"

    take = load_take("t2", manifest=manifest, data_folder=data)
    assert take.sum_test["routing"] == "left"
    assert speaker_reference(take.drive.as_played()[:, 0]) == take.sum_test["left_sha256"]
    assert not np.any(take.drive.as_played()[:, 1])
    assert take.drive.level["right_silent"] is True

    sets = sum_test_sets(manifest=manifest)
    assert [(s.set_id, s.repeat) for s in sets] == [
        ("sum-T0-listening", 1),
        ("sum-T0-listening", 2),
    ]
    assert sets[0].takes == {"both": "t1", "left": "t2", "right": "t3"}
    assert sets[1].takes == {"right": "t4", "both": "t5", "left": "t6"}
    assert all(s.complete for s in sets)

    # The saved drives pair sample for sample: each solo's speaker channel is the
    # both-together take's.
    both = load_take("t5", manifest=manifest, data_folder=data).drive.as_played()
    left = load_take("t6", manifest=manifest, data_folder=data).drive.as_played()
    right = load_take("t4", manifest=manifest, data_folder=data).drive.as_played()
    np.testing.assert_array_equal(left[:, 0], both[:, 0])
    np.testing.assert_array_equal(right[:, 1], both[:, 1])


def test_a_take_keeps_its_warm_up_for_the_floor_to_match(folders):
    _, manifest = folders
    device = rig(takes=4)
    session = PlaybackSession(device, limits=STARTING_SUSTAINED_LIMITS, clock=lambda: 0.0)
    routed = make_set()
    warm_up = "pink -26 dBFS 120 s"

    for routing in ROUTINGS:
        record(folders, session, routed[routing], f"t-{routing}", warm_up=warm_up)

    entries = {r: manifest_entry(f"t-{r}", manifest=manifest) for r in ROUTINGS}
    assert all(entry["capture"]["warm_up"] == warm_up for entry in entries.values())
    assert _warm_up_gaps([], [entries]) == []
    # Without the keyword the capture table holds no warm-up, and the floor says so.
    record(folders, session, routed["left"], "t-none")
    assert "warm_up" not in manifest_entry("t-none", manifest=manifest)["capture"]


def test_a_set_missing_a_take_is_listed_incomplete(folders):
    _, manifest = folders
    device = rig(takes=2)
    session = PlaybackSession(device, limits=STARTING_SUSTAINED_LIMITS, clock=lambda: 0.0)
    routed = make_set()
    record(folders, session, routed["left"], "t1")
    record(folders, session, routed["both"], "t2")

    [found] = sum_test_sets(manifest=manifest)
    assert found.takes == {"left": "t1", "both": "t2"}
    assert not found.complete


def test_takes_that_do_not_match_cannot_be_paired(folders):
    _, manifest = folders
    device = rig(takes=2)
    session = PlaybackSession(device, limits=STARTING_SUSTAINED_LIMITS, clock=lambda: 0.0)
    # The left solo of one set and the both-together take of another made from
    # other samples, given the same set and repeat.
    left, right = speakers()
    other = matched_set(
        left * 0.5,
        right,
        set_id="sum-T0-listening",
        repeat=1,
        sample_rate=RATE,
        limits=STARTING_SUSTAINED_LIMITS,
        history=cold_state(RATE),
    )
    record(folders, session, make_set()["left"], "t1")
    record(folders, session, other["both"], "t2")

    with pytest.raises(SumTestError, match="left"):
        sum_test_sets(manifest=manifest)


def test_the_same_routing_twice_in_a_set_and_repeat_cannot_be_paired(folders):
    _, manifest = folders
    device = rig(takes=2)
    session = PlaybackSession(device, limits=STARTING_SUSTAINED_LIMITS, clock=lambda: 0.0)
    routed = make_set()
    record(folders, session, routed["left"], "t1")
    record(folders, session, routed["left"], "t2")

    with pytest.raises(SumTestError, match="twice"):
        sum_test_sets(manifest=manifest)


@pytest.mark.parametrize(
    "table",
    [
        '{ repeat = 1, routing = "left", left_sha256 = "a" }',
        '{ set = "s", routing = "left", left_sha256 = "a" }',
        '{ set = "s", repeat = "1", routing = "left", left_sha256 = "a" }',
        '{ set = "s", repeat = 1, routing = "centre", left_sha256 = "a" }',
        '{ set = "s", repeat = 1, routing = "left", left_sha256 = "a", right_sha256 = "b" }',
        '{ set = "s", repeat = 1, routing = "left", right_sha256 = "b" }',
        '{ set = "s", repeat = 1, routing = "both", left_sha256 = "a" }',
    ],
)
def test_a_malformed_sum_test_table_cannot_be_paired(folders, table):
    _, manifest = folders
    device = rig(takes=1)
    session = PlaybackSession(device, limits=STARTING_SUSTAINED_LIMITS, clock=lambda: 0.0)
    record(folders, session, make_set()["left"], "t1")
    text = manifest.read_text(encoding="utf-8")
    written = re.findall(r"^sum_test = .*$", text, flags=re.MULTILINE)
    assert len(written) == 1
    manifest.write_text(text.replace(written[0], f"sum_test = {table}"), encoding="utf-8")

    with pytest.raises(SumTestError, match="t1"):
        sum_test_sets(manifest=manifest)


@pytest.mark.parametrize(
    "what, other",
    [("position", "T1"), ("stimulus", "sweep-20-20k-5s"), ("level", "quiet")],
)
def test_takes_of_one_set_and_repeat_at_different_conditions_cannot_be_paired(
    folders, what, other
):
    _, manifest = folders
    device = rig(takes=2)
    session = PlaybackSession(device, limits=STARTING_SUSTAINED_LIMITS, clock=lambda: 0.0)
    routed = make_set()
    record(folders, session, routed["left"], "t1")
    record(folders, session, routed["both"], "t2", **{what: other})

    with pytest.raises(SumTestError, match=what):
        sum_test_sets(manifest=manifest)


def test_a_routed_drive_the_session_refuses_plays_nothing_and_lists_nothing(folders):
    _, manifest = folders
    device = rig(takes=1)
    # A history already hot from a long loud tweeter tone: the routed drive,
    # fine from cold, is refused when it would play.
    t = np.arange(20 * RATE) / RATE
    tone = np.stack([np.zeros_like(t), 0.08 * np.sin(2 * np.pi * 12000 * t)], 1)
    hot = precheck(tone, RATE, STARTING_SUSTAINED_LIMITS, cold_state(RATE)).projected
    session = PlaybackSession(
        device, limits=STARTING_SUSTAINED_LIMITS, history=hot, clock=lambda: 0.0
    )
    left, _ = speakers()
    t = np.arange(FRAMES) / RATE
    right = 0.05 * np.sin(2 * np.pi * 12000 * t)
    routed = matched_set(
        left,
        right,
        set_id="s",
        repeat=1,
        sample_rate=RATE,
        limits=STARTING_SUSTAINED_LIMITS,
        history=cold_state(RATE),
    )

    with pytest.raises(TakeFailed) as failed:
        record(folders, session, routed["right"], "t1")
    assert failed.value.stage == "refused"
    assert device.played == ()
    assert sum_test_sets(manifest=manifest) == []
