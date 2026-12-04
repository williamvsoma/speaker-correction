"""Takes are split into training, validation and locked test portions (D-31, P-38, P-39).

See 05-plan/experiment-design/portions.md for the rules these tests hold the split to.
"""

import pytest

from speaker_correction.portions import (
    FrozenChoices,
    LockedTestAlreadyOpened,
    LockedTestClosed,
    Portion,
    PortionOverlap,
    Reservations,
    Take,
    _forget_opened_locked_tests,
    open_locked_test,
    split_takes,
)


@pytest.fixture(autouse=True)
def fresh_locked_test_record():
    # each test opens the generated takes' locked test anew
    _forget_opened_locked_tests()
    yield
    _forget_opened_locked_tests()

RESERVED = Reservations(
    positions={"H1": "validation", "H2": "locked_test"},
    kinds={"speech": "locked_test", "solo piano": "validation"},
    sources={"track-v": "validation", "track-l": "locked_test"},
    days={"2027-02-01": "locked_test"},
)

FROZEN = FrozenChoices(methods=("linear", "linear+neural"), record="results/frozen-choices.toml")


def take(take_id, *, source=None, position="T0", level="L-12", kind="pop", day="2027-01-10",
         session="s1", excerpt=None, portion=None):
    return Take(
        take_id=take_id,
        source=source,
        excerpt=excerpt or (f"{source}:0" if source else take_id),
        position=position,
        level=level,
        kind=kind,
        day=day,
        session=session,
        portion=portion,
    )


def generated_takes():
    return [
        # training: pop at training positions, on two training days (P-38)
        take("t1", source="track-a", position="T0", day="2027-01-10"),
        take("t2", source="track-a", position="T3", day="2027-01-11", excerpt="track-a:30"),
        take("t3", source="track-b", position="T5", level="L-6"),
        # validation: a held-out position, a held-out source, a held-out kind
        take("v1", source="track-v", position="H1"),
        take("v2", source="track-v", position="T2", excerpt="track-v:30"),
        take("v3", source="track-p", position="T1", kind="solo piano"),
        # locked test: by position, by kind, by source, by day
        take("l1", source="track-l", position="H2", day="2027-01-10"),
        take("l2", source="track-s", position="T4", kind="speech", day="2027-01-11"),
        take("l3", source="track-l", position="T0", level="L-6", day="2027-02-01",
             session="s9", excerpt="track-l:30"),
        # a sweep is generated, not a source track: its position and day give its portion
        take("sweep-T0", position="T0", kind="sweep"),
        take("sweep-H2", position="H2", kind="sweep"),
    ]


def ids(takes):
    return sorted(t.take_id for t in takes)


# --- spelling


def test_portions_are_spelled_exactly_as_the_experiment_design_fixes():
    assert [p.value for p in Portion] == ["training", "validation", "locked_test"]
    assert Portion("locked_test") is Portion.LOCKED_TEST


@pytest.mark.parametrize("spelling", ["Training", "locked test", "locked-test", "test", "val"])
def test_any_other_spelling_of_a_portion_is_rejected(spelling):
    with pytest.raises(ValueError):
        Portion(spelling)
    with pytest.raises(ValueError):
        Reservations(positions={"H1": spelling})
    with pytest.raises(ValueError):
        take("t1", portion=spelling)


def test_a_reservation_holds_data_out_so_it_cannot_reserve_for_training():
    with pytest.raises(ValueError, match="training"):
        Reservations(positions={"T0": "training"})


def test_a_training_position_cannot_be_reserved():
    with pytest.raises(ValueError, match="T3"):
        Reservations(positions={"T3": "validation"})


# --- assigning a take


def test_each_take_lands_in_one_portion_by_the_strictest_count():
    split = split_takes(generated_takes(), portions=RESERVED)

    assert ids(split.training) == ["sweep-T0", "t1", "t2", "t3"]
    assert ids(split.validation) == ["v1", "v2", "v3"]
    assert split.locked_test_count == 4


def test_the_strictest_count_wins_when_a_take_is_held_out_twice():
    # a validation source at a locked_test position, and a validation kind on a locked_test day
    takes = [
        take("a", source="track-l", position="H2", kind="solo piano"),
        take("b", source="track-l", position="H2", kind="solo piano", day="2027-02-01",
             excerpt="track-l:9"),
    ]

    split = split_takes(takes, portions=RESERVED)

    assert split.training == () and split.validation == ()
    assert split.locked_test_count == 2


def test_a_take_at_a_held_out_position_is_never_training_data():
    split = split_takes(generated_takes(), portions=RESERVED)

    assert all(t.position not in ("H1", "H2") for t in split.training)


def test_a_take_with_no_reservation_against_it_is_training():
    split = split_takes([take("t1", source="track-a")], portions=Reservations())

    assert ids(split.training) == ["t1"]


def test_a_take_at_an_unreserved_held_out_position_is_rejected():
    # H3 is not in the position plan: it is not a training position and has no portion
    takes = [take("t1", source="track-a"), take("x1", source="track-a", position="H3",
                                                  excerpt="track-a:30")]

    with pytest.raises(PortionOverlap, match="x1.*H3"):
        split_takes(takes, portions=RESERVED)


def test_a_point_outside_the_volume_is_rejected_unless_reserved():
    outside = [take("o1", position="outside", kind="sweep")]

    with pytest.raises(PortionOverlap, match="o1.*outside"):
        split_takes(outside, portions=RESERVED)
    reserved = Reservations(positions={"outside": "locked_test"})
    assert split_takes(outside, portions=reserved).locked_test_count == 1


def test_a_declared_portion_that_matches_the_rules_is_kept():
    takes = [take("v1", source="track-v", position="H1", portion="validation")]

    split = split_takes(takes, portions=RESERVED)

    assert ids(split.validation) == ["v1"]


def test_a_declared_portion_that_disagrees_with_the_rules_is_rejected():
    takes = [take("v1", source="track-a", position="H1", portion="training")]

    with pytest.raises(PortionOverlap, match="v1.*training.*validation"):
        split_takes(takes, portions=RESERVED)


# --- group boundaries


def test_a_source_track_and_its_excerpts_stay_in_one_portion():
    takes = [
        take("a", source="track-a", position="T0"),
        take("b", source="track-a", position="H1", excerpt="track-a:30"),
    ]

    with pytest.raises(PortionOverlap, match="track-a"):
        split_takes(takes, portions=RESERVED)


def test_an_alternate_version_stays_with_its_source_track():
    # a remaster names the same source track, so it lands with the original
    takes = [
        take("orig", source="track-v", position="T0", excerpt="track-v:0"),
        take("remaster", source="track-v", position="T1", excerpt="track-v-remaster:0"),
    ]

    split = split_takes(takes, portions=RESERVED)

    assert ids(split.validation) == ["orig", "remaster"]


def test_a_validation_position_playing_a_locked_test_track_is_rejected():
    takes = [
        take("a", source="track-l", position="H2"),
        take("b", source="track-l", position="H1", excerpt="track-l:30"),
    ]

    # strictest count: both are locked_test, so the validation position held a locked_test take
    with pytest.raises(PortionOverlap, match="H1"):
        split_takes(takes, portions=RESERVED)


def test_sweeps_may_play_at_every_position():
    takes = [take(f"sweep-{p}", position=p, kind="sweep", excerpt="sweep") for p in
             ("T0", "H1", "H2")]

    split = split_takes(takes, portions=RESERVED)

    assert ids(split.training) == ["sweep-T0"]
    assert ids(split.validation) == ["sweep-H1"]
    assert split.locked_test_count == 1


def test_no_validation_take_is_recorded_on_a_different_day_test_day():
    takes = [
        take("t1", source="track-a", position="T0", day="d1"),
        take("v1", position="H1", kind="sweep", day="d2"),
        take("l1", position="H2", kind="sweep", day="d2"),
    ]

    with pytest.raises(PortionOverlap, match="v1.*d2"):
        split_takes(takes, portions=RESERVED)


def test_validation_on_a_training_day_with_locked_takes_is_kept():
    takes = [
        take("t1", source="track-a", position="T0", day="d1"),
        take("v1", position="H1", kind="sweep", day="d1"),
        take("l1", position="H2", kind="sweep", day="d1"),
    ]

    split = split_takes(takes, portions=RESERVED)

    assert ids(split.validation) == ["v1"]


def test_a_take_listed_twice_is_rejected():
    takes = [take("t1", source="track-a"), take("t1", source="track-a", position="T1")]

    with pytest.raises(PortionOverlap, match="t1"):
        split_takes(takes, portions=RESERVED)


def test_no_take_is_in_two_portions():
    split = split_takes(generated_takes(), portions=RESERVED)
    locked = open_locked_test(split, frozen_choices=FROZEN)

    training, validation = set(ids(split.training)), set(ids(split.validation))
    locked_ids = {t.take_id for t in locked.takes}
    assert not training & validation
    assert not training & locked_ids
    assert not validation & locked_ids
    assert len(training | validation | locked_ids) == len(generated_takes())


# --- the locked test


def test_fit_and_tuning_see_training_and_validation_only():
    split = split_takes(generated_takes(), portions=RESERVED)

    seen = ids(split.training + split.validation)

    assert not any(t.startswith("l") for t in seen)
    assert "sweep-H2" not in seen
    with pytest.raises(LockedTestClosed):
        split.locked_test  # noqa: B018
    assert "l1" not in repr(split)


def test_the_locked_test_cannot_be_opened_without_frozen_choices():
    split = split_takes(generated_takes(), portions=RESERVED)

    with pytest.raises(TypeError):
        open_locked_test(split)  # type: ignore[call-arg]
    with pytest.raises(ValueError, match="method"):
        open_locked_test(split, frozen_choices=FrozenChoices(methods=(), record="r.toml"))
    with pytest.raises(ValueError, match="record"):
        open_locked_test(split, frozen_choices=FrozenChoices(methods=("linear",), record=""))
    with pytest.raises(LockedTestClosed):
        split.locked_test  # noqa: B018


def test_the_locked_test_is_opened_once():
    split = split_takes(generated_takes(), portions=RESERVED)
    open_locked_test(split, frozen_choices=FROZEN)

    with pytest.raises(LockedTestAlreadyOpened):
        open_locked_test(split, frozen_choices=FROZEN)


def test_the_same_locked_portion_is_opened_once_whichever_split_it_came_from():
    open_locked_test(split_takes(generated_takes(), portions=RESERVED), frozen_choices=FROZEN)

    again = split_takes(generated_takes(), portions=RESERVED)
    with pytest.raises(LockedTestAlreadyOpened):
        open_locked_test(again, frozen_choices=FROZEN)


def test_a_locked_take_already_opened_is_not_opened_again_in_a_smaller_portion():
    open_locked_test(split_takes(generated_takes(), portions=RESERVED), frozen_choices=FROZEN)

    fewer = [t for t in generated_takes() if t.take_id != "l2"]
    with pytest.raises(LockedTestAlreadyOpened, match="l1"):
        open_locked_test(split_takes(fewer, portions=RESERVED), frozen_choices=FROZEN)


def test_a_method_named_twice_is_rejected():
    split = split_takes(generated_takes(), portions=RESERVED)

    with pytest.raises(ValueError, match="twice"):
        open_locked_test(
            split, frozen_choices=FrozenChoices(methods=("linear", "linear"), record="r.toml")
        )
    with pytest.raises(LockedTestClosed):
        split.locked_test  # noqa: B018


def test_a_different_locked_portion_can_still_be_opened():
    open_locked_test(split_takes(generated_takes(), portions=RESERVED), frozen_choices=FROZEN)

    other = split_takes([take("l9", source="track-l")], portions=RESERVED)
    assert len(open_locked_test(other, frozen_choices=FROZEN).takes) == 1


def test_opening_gives_every_method_the_same_comparison_batch():
    split = split_takes(generated_takes(), portions=RESERVED)

    batch = open_locked_test(split, frozen_choices=FROZEN)

    assert batch.methods == ("linear", "linear+neural")
    assert batch.frozen_choices == FROZEN
    linear, neural = batch.for_method("linear"), batch.for_method("linear+neural")
    assert [(c.method) for c in linear] == ["linear"] * 4
    # paired: same take, excerpt, level and position for each method (P-39)
    assert [(c.take_id, c.excerpt, c.level, c.position) for c in linear] == [
        (c.take_id, c.excerpt, c.level, c.position) for c in neural
    ]
    assert {c.excerpt for c in linear} == {"track-l:0", "track-s:0", "track-l:30", "sweep-H2"}
    assert {c.level for c in linear} == {"L-12", "L-6"}
    with pytest.raises(KeyError, match="neural only"):
        batch.for_method("neural only")


def test_locked_takes_are_tagged_by_position_kind_and_day_group():
    split = split_takes(generated_takes(), portions=RESERVED)

    batch = open_locked_test(split, frozen_choices=FROZEN)

    tags = {c.take_id: (c.position, c.kind, c.day_group) for c in batch.for_method("linear")}
    assert tags == {
        # 2027-01-10 and 2027-01-11 are training days; 2027-02-01 is not
        "l1": ("H2", "pop", "same-session"),
        "l2": ("T4", "speech", "same-session"),
        "l3": ("T0", "pop", "different-day"),
        "sweep-H2": ("H2", "sweep", "same-session"),
    }
    by_id = {c.take_id: c for c in batch.for_method("linear")}
    assert by_id["l3"].session == "s9"
    assert by_id["l1"].position_held_out is True
    assert by_id["l3"].position_held_out is False
    assert by_id["l2"].kind_held_out is True
    assert by_id["l1"].kind_held_out is False


def test_a_take_with_no_day_has_no_day_group():
    takes = [take("t1", source="track-a"), take("l1", source="track-l", day=None)]
    split = split_takes(takes, portions=RESERVED)

    batch = open_locked_test(split, frozen_choices=FROZEN)

    assert [c.day_group for c in batch.for_method("linear")] == [None]
