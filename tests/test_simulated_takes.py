"""Generated takes follow the agreed recording split (P-14, D-08, D-32, Q-04): long
music-like takes at one or two positions, short takes and sweeps at the others,
each take pairing its source samples `x` with the simulated mic samples `y` and
carrying what `split_takes` needs."""

import numpy
import pytest

import speaker_correction
from speaker_correction.portions import Portion, Reservations, split_takes
from speaker_correction.simulated_takes import (
    PASSAGES,
    PositionGroups,
    SimulatedTake,
    generate_simulated_takes,
    music_like,
    sweep,
)
from speaker_correction.simulation import (
    Room,
    SpeakerDistortion,
    fit_linear,
    held_out_error_by_position,
    no_stereo_correction,
    simulate_room,
)

SAMPLE_RATE = 8_000
LEVELS = {"L-26": 0.05, "L-20": 0.1}
DISTORTION = (SpeakerDistortion((0.2, 0.1)), SpeakerDistortion((-0.1,)))


def _room(delay: int, *reflections: tuple[int, float]) -> Room:
    response = numpy.zeros(max([delay, *(at for at, _ in reflections)]) + 1)
    response[delay] = 1.0
    for at, reflection in reflections:
        response[at] += reflection
    return Room(impulse_response=response, travel_delay=delay, sample_rate=SAMPLE_RATE)


def _volume() -> dict[str, tuple[Room, Room]]:
    """Two speakers heard at three training positions, a validation point between
    them and a point outside the volume."""
    return {
        "T0": (_room(2, (5, 0.5)), _room(4, (7, -0.4))),
        "T1": (_room(2, (6, -0.6)), _room(4, (9, 0.3))),
        "T2": (_room(3, (4, 0.2)), _room(3, (6, 0.5))),
        "H1": (_room(2, (5, -0.1)), _room(4, (8, 0.1))),
        "O1": (_room(1, (3, 0.4)), _room(5, (6, -0.2))),
    }


GROUPS = PositionGroups(
    long=("T0",),
    short=("T1", "T2"),
    held_out={"H1": "validation", "O1": "validation"},
)


def _generate(**overrides) -> list[SimulatedTake]:
    arguments = dict(
        volume=_volume(),
        speaker_distortion=DISTORTION,
        sample_rate=SAMPLE_RATE,
        seed=3,
        levels=LEVELS,
        positions=GROUPS,
        long_samples=4_000,
        short_samples=1_000,
        kind="pop",
    )
    arguments.update(overrides)
    return generate_simulated_takes(**arguments)


def _by_id(takes):
    return {take.take_id: take for take in takes}


# The recording split: long music at the long positions, short takes and sweeps elsewhere.


def test_long_music_plays_only_at_the_long_positions_in_every_passage_and_level():
    takes = _generate()

    long_takes = [t for t in takes if t.kind == "pop" and t.frames == 4_000]
    assert {t.position for t in long_takes} == {"T0"}
    assert {(t.passage, t.level) for t in long_takes} == {
        (passage, level) for passage in PASSAGES for level in LEVELS
    }


def test_two_long_positions_each_get_the_long_takes():
    groups = PositionGroups(long=("T0", "T1"), short=("T2",), held_out={"H1": "validation"})

    takes = _generate(positions=groups)

    long_positions = {t.position for t in takes if t.frames == 4_000}
    assert long_positions == {"T0", "T1"}


def test_the_other_positions_get_short_stereo_music_and_a_sweep_per_speaker():
    takes = _generate()

    for position in ("T1", "T2", "H1", "O1"):
        here = [t for t in takes if t.position == position]
        assert {t.frames for t in here} == {1_000}
        music = {(t.passage, t.level) for t in here if t.kind == "pop"}
        sweeps = {(t.passage, t.level) for t in here if t.kind == "sweep"}
        assert music == {("stereo", level) for level in LEVELS}
        assert sweeps == {(passage, level) for passage in ("left", "right") for level in LEVELS}


def test_the_long_positions_also_get_sweeps():
    takes = _generate()

    sweeps = [t for t in takes if t.position == "T0" and t.kind == "sweep"]
    assert {t.passage for t in sweeps} == {"left", "right"}
    assert {t.frames for t in sweeps} == {1_000}


@pytest.mark.parametrize(
    "groups, message",
    [
        (PositionGroups(long=(), short=("T1",)), "one or two"),
        (PositionGroups(long=("T0", "T1", "T2"), short=()), "one or two"),
        (PositionGroups(long=("T0",), short=("T0",)), "T0"),
        (PositionGroups(long=("T0",), short=("T1",), held_out={"T1": "validation"}), "T1"),
        (PositionGroups(long=("T0",), short=("T9",)), "T9"),
        (PositionGroups(long=("H1",), short=("T1",)), "H1"),
        (PositionGroups(long=("T0",), short=("T1",), held_out={"H1": "training"}), "training"),
    ],
)
def test_position_groups_that_break_the_plan_are_refused(groups, message):
    with pytest.raises(ValueError, match=message):
        _generate(positions=groups)


def test_the_long_takes_must_be_longer_than_the_short_ones():
    with pytest.raises(ValueError, match="long"):
        _generate(long_samples=1_000, short_samples=1_000)
    with pytest.raises(ValueError, match="short"):
        _generate(short_samples=0)


def test_a_sample_rate_that_differs_from_the_rooms_is_refused():
    with pytest.raises(ValueError, match="48000"):
        _generate(sample_rate=48_000)


def test_a_one_speaker_volume_is_refused():
    volume = {position: rooms[0] for position, rooms in _volume().items()}

    with pytest.raises(ValueError, match="two speakers"):
        _generate(volume=volume)


@pytest.mark.parametrize("levels", [{}, {"L-0": 0.0}, {"L-x": float("nan")}, {"L-3": 0.9}])
def test_levels_that_are_empty_not_positive_or_reach_full_scale_are_refused(levels):
    with pytest.raises(ValueError, match="level"):
        _generate(levels=levels)


def test_the_same_seed_gives_the_same_takes_and_another_seed_others():
    first, again, other = _generate(), _generate(), _generate(seed=4)

    assert [t.take_id for t in first] == [t.take_id for t in again]
    for a, b, c in zip(first, again, other, strict=True):
        numpy.testing.assert_array_equal(a.x, b.x)
        numpy.testing.assert_array_equal(a.y, b.y)
        # a sweep is the same whatever the seed; music is drawn from it
        assert numpy.array_equal(a.x, c.x) == (a.kind == "sweep")


# Passages that tell the two speaker paths apart (D-32).


def test_each_passage_relates_the_channels_as_d32_asks():
    takes = [t for t in _generate() if t.frames == 4_000 and t.level == "L-20"]
    by_passage = {t.passage: t.x for t in takes}

    left, right = by_passage["left"], by_passage["right"]
    assert numpy.all(left[1] == 0) and numpy.any(left[0] != 0)
    assert numpy.all(right[0] == 0) and numpy.any(right[1] != 0)
    opposite = by_passage["opposite"]
    numpy.testing.assert_array_equal(opposite[1], -opposite[0])
    stereo = by_passage["stereo"]
    correlation = numpy.corrcoef(stereo[0], stereo[1])[0, 1]
    assert 0.3 < correlation < 0.9


def test_each_playing_channel_is_at_its_level():
    for take in _generate():
        for channel in take.x:
            if numpy.any(channel != 0):
                rms = numpy.sqrt(numpy.mean(channel**2))
                assert rms == pytest.approx(LEVELS[take.level], rel=1e-9)
                assert numpy.max(numpy.abs(channel)) < 1.0


def test_the_passages_together_determine_both_speaker_paths():
    # left alone, right alone, stereo and opposite polarity: the source channels
    # are far from one fixed relation, unlike one ordinary stereo passage alone
    takes = [t for t in _generate() if t.frames == 4_000 and t.level == "L-20"]
    x = numpy.concatenate([t.x for t in takes], axis=1)

    singular = numpy.linalg.svd(x, compute_uv=False)
    assert singular[1] / singular[0] > 0.5


def test_music_like_material_falls_with_frequency_and_varies_in_level():
    rng = numpy.random.default_rng(0)
    signal = music_like(rng, 48_000, SAMPLE_RATE)

    spectrum = numpy.abs(numpy.fft.rfft(signal)) ** 2
    hz = numpy.fft.rfftfreq(signal.size, 1 / SAMPLE_RATE)
    low = spectrum[(hz >= 100) & (hz < 200)].mean()
    high = spectrum[(hz >= 2_000) & (hz < 3_000)].mean()
    assert low > 5 * high  # per hertz, pink-like, unlike white noise
    assert spectrum[hz < 20].sum() < 1e-12 * spectrum.sum()
    quarters = numpy.sqrt(numpy.mean(signal.reshape(24, -1) ** 2, axis=1))
    assert quarters.max() > 1.5 * quarters.min()


def test_music_like_material_peaks_no_more_than_about_12_db_above_its_rms():
    # mastered music is limited; unlimited noise peaks 15 to 20 dB above its RMS
    for seed in range(5):
        rng = numpy.random.default_rng(seed)
        signal = music_like(rng, 96_000, 48_000)
        rms = numpy.sqrt(numpy.mean(signal**2))
        assert rms == pytest.approx(1.0)
        assert 20 * numpy.log10(numpy.max(numpy.abs(signal)) / rms) < 12.0


def test_the_top_of_the_planned_level_range_is_accepted_for_long_takes():
    # RMS 0.2 (-14 dBFS) is the woofer slow limit and starting music level
    # (level-limits.md); the long takes exist to capture distortion there
    rate = 48_000
    room = Room(impulse_response=numpy.array([0.0, 1.0]), travel_delay=1, sample_rate=rate)
    takes = generate_simulated_takes(
        {"T0": (room, room), "T1": (room, room)},
        DISTORTION,
        sample_rate=rate,
        seed=0,
        levels={"L-14": 0.2},
        positions=PositionGroups(long=("T0",), short=("T1",)),
        long_samples=96_000,
        short_samples=4_800,
    )

    assert any(t.frames == 96_000 for t in takes)
    for take in takes:
        assert numpy.max(numpy.abs(take.x)) < 1.0


def _multitone(rng, frames, sample_rate):
    """A fixed multitone at unit RMS, whatever the generator draws."""
    t = numpy.arange(frames) / sample_rate
    signal = sum(numpy.sin(2 * numpy.pi * hz * t) for hz in (110.0, 470.0, 1_230.0))
    return signal / numpy.sqrt(numpy.mean(signal**2))


def test_a_supplied_stimulus_is_what_the_music_takes_play():
    volume = _volume()
    takes = _generate(stimulus=_multitone)

    music = [t for t in takes if t.kind == "pop"]
    assert music
    for take in music:
        tone = LEVELS[take.level] * _multitone(None, take.frames, SAMPLE_RATE)
        if take.passage == "left":
            numpy.testing.assert_allclose(take.x, [tone, 0 * tone], atol=1e-12)
        elif take.passage == "right":
            numpy.testing.assert_allclose(take.x, [0 * tone, tone], atol=1e-12)
        elif take.passage == "opposite":
            numpy.testing.assert_allclose(take.x, [tone, -tone], atol=1e-12)
        else:
            # mid and side are both the multitone: each channel is the tone at its level
            numpy.testing.assert_allclose(take.x, [tone, tone], atol=1e-12)
        expected = simulate_room(take.x, volume[take.position], DISTORTION)
        numpy.testing.assert_allclose(take.y, expected, atol=1e-12)


def test_a_sweep_covers_the_band_with_equal_energy_per_octave():
    signal = sweep(8_000, SAMPLE_RATE)

    assert numpy.max(numpy.abs(signal)) == pytest.approx(1.0, abs=1e-3)
    assert signal[0] == 0 and abs(signal[-1]) < 1e-12
    spectrum = numpy.abs(numpy.fft.rfft(signal)) ** 2
    hz = numpy.fft.rfftfreq(signal.size, 1 / SAMPLE_RATE)

    def octave(low):
        return spectrum[(hz >= low) & (hz < 2 * low)].sum()

    octaves = [octave(low) for low in (50, 100, 200, 400, 800, 1_600)]
    assert max(octaves) < 1.5 * min(octaves)
    assert spectrum[hz < 10].sum() < 0.01 * spectrum.sum()
    assert spectrum[hz > 0.47 * SAMPLE_RATE].sum() < 0.01 * spectrum.sum()


# Each take pairs x with y and carries its metadata.


def test_each_take_pairs_its_source_with_the_simulated_mic_at_its_position():
    volume = _volume()
    for take in _generate():
        assert take.x.shape == (2, take.frames)
        assert take.y.shape == (take.frames,)
        assert take.sample_rate == SAMPLE_RATE
        expected = simulate_room(take.x, volume[take.position], DISTORTION)
        numpy.testing.assert_allclose(take.y, expected, atol=1e-12)


def test_a_one_channel_take_is_that_speaker_alone_with_its_distortion():
    volume = _volume()
    left = next(t for t in _generate() if t.position == "T0" and t.passage == "left")

    alone = simulate_room(left.x[0], volume["T0"][0], DISTORTION[0])
    numpy.testing.assert_allclose(left.y, alone, atol=1e-12)


def test_each_take_carries_position_kind_level_and_source_group():
    takes = _generate()

    assert len({t.take_id for t in takes}) == len(takes)
    for take in takes:
        if take.kind == "sweep":
            assert take.source is None
        else:
            assert take.kind == "pop"
            assert take.source == (
                "pop-validation" if take.position in ("H1", "O1") else "pop-training"
            )
        assert take.excerpt


def test_the_split_puts_held_out_points_out_of_training():
    takes = _generate()

    split = split_takes(takes, portions=GROUPS.reservations())

    assert {t.position for t in split.training} == {"T0", "T1", "T2"}
    assert {t.position for t in split.validation} == {"H1", "O1"}
    assert split.locked_test_count == 0
    # split_takes keeps the takes themselves, with their samples
    assert all(isinstance(t, SimulatedTake) for t in split.training + split.validation)


def test_a_locked_test_point_gets_its_own_source_group():
    groups = PositionGroups(
        long=("T0",), short=("T1",), held_out={"H1": "validation", "O1": "locked_test"}
    )
    takes = _generate(positions=groups)

    sources = {t.position: t.source for t in takes if t.kind == "pop"}
    assert sources["O1"] == "pop-locked_test"
    split = split_takes(takes, portions=groups.reservations())
    assert split.locked_test_count == sum(t.position == "O1" for t in takes)
    assert groups.reservations() == Reservations(
        positions={"H1": Portion.VALIDATION, "O1": Portion.LOCKED_TEST}
    )


def test_the_validation_and_outside_points_are_scored_without_fitting_to_either():
    volume = _volume()
    split = split_takes(_generate(), portions=GROUPS.reservations())
    fitted = sorted({t.position for t in split.training})
    assert "H1" not in fitted and "O1" not in fitted
    fitting = next(t for t in split.training if t.passage == "stereo" and t.frames == 4_000)
    held_out = next(t for t in split.validation if t.passage == "stereo" and t.position == "H1")

    filters = fit_linear(
        volume,
        fitting.x,
        lookback_ms=11 / 8,
        lookahead_ms=4 / 48,
        sample_rate_hz=SAMPLE_RATE,
        linear_regularization=1e-3,
        positions=fitted,
    )
    errors = held_out_error_by_position(volume, filters, held_out.x, positions=["H1", "O1"])
    on_fitted = held_out_error_by_position(volume, filters, held_out.x, positions=fitted)
    uncorrected = held_out_error_by_position(volume, no_stereo_correction(4), held_out.x)
    # the same filters fitted to every point as well would do better at H1 and O1
    to_all = fit_linear(
        volume,
        fitting.x,
        lookback_ms=11 / 8,
        lookahead_ms=4 / 48,
        sample_rate_hz=SAMPLE_RATE,
        linear_regularization=1e-3,
    )
    if_fitted = held_out_error_by_position(volume, to_all, held_out.x, positions=["H1", "O1"])

    assert list(errors) == ["H1", "O1"]
    assert all(numpy.isfinite(e) and e > 0 for e in errors.values())
    assert numpy.mean(list(on_fitted.values())) < numpy.mean([uncorrected[p] for p in fitted])
    assert if_fitted["H1"] + if_fitted["O1"] < errors["H1"] + errors["O1"]


def test_generate_simulated_takes_is_exported():
    assert speaker_correction.generate_simulated_takes is generate_simulated_takes
