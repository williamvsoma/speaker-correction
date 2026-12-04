"""Training, validation and locked test portions of the takes (D-31, P-38, P-39).

Every experiment splits its takes here, so matching and holding out data work the
same way for every method. The rules are those of
`05-plan/experiment-design/portions.md`:

- a take's portion is the strictest of the counts reserved against it (its
  position, kind of sound, source track and day): `locked_test` over `validation`
  over `training`;
- a source track, with its excerpts and alternate versions, stays in one portion;
- a held-out position holds only takes of its own portion, so it is never
  training data;
- the locked test is not readable from a split: fit and tuning see `training`
  and `validation` only. `open_locked_test` hands it out once, after the choices
  are frozen, as one comparison batch that every method is scored on.
"""

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum

TRAINING_POSITION = re.compile(r"T[0-8]")
"""The nine training positions of the cube, `T0` to `T8` (D-06, Q-04)."""

SAME_SESSION = "same-session"
DIFFERENT_DAY = "different-day"


class Portion(StrEnum):
    """A held-out data portion, spelled as the take manifest spells it (D-31)."""

    TRAINING = "training"
    VALIDATION = "validation"
    LOCKED_TEST = "locked_test"


_STRICTNESS = (Portion.TRAINING, Portion.VALIDATION, Portion.LOCKED_TEST)


class PortionOverlap(ValueError):
    """The takes cross a portion boundary: a take, source track or held-out
    position would be in more than one portion."""


class LockedTestClosed(PermissionError):
    """The locked test is read only through `open_locked_test`, after the choices
    are frozen (D-31)."""


class LockedTestAlreadyOpened(RuntimeError):
    """The locked test is opened once (D-31)."""


_opened_locked_takes: set[str] = set()
"""The IDs of every locked take handed out so far. A locked take is opened once,
whichever `Split` it comes from, alone or among other takes."""


def _forget_opened_locked_tests() -> None:
    """Clear the record of opened locked portions. For tests only."""
    _opened_locked_takes.clear()


def _held_out(name: str, reserved: Mapping[str, str]) -> dict[str, Portion]:
    portions = {key: Portion(value) for key, value in reserved.items()}
    for key, portion in portions.items():
        if portion is Portion.TRAINING:
            raise ValueError(
                f"{name} {key!r} is reserved for training: a reservation holds data out, "
                "so it is validation or locked_test"
            )
    return portions


@dataclass(frozen=True)
class Reservations:
    """What is held out of training, and in which portion, on each count.

    Keys are position names (`H1`), kinds of sound, source tracks and days; values
    are `validation` or `locked_test`. A mapping gives each key one portion, so no
    position, kind, track or day is reserved for both.
    """

    positions: Mapping[str, str] = field(default_factory=dict)
    kinds: Mapping[str, str] = field(default_factory=dict)
    sources: Mapping[str, str] = field(default_factory=dict)
    days: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self):
        for name in ("positions", "kinds", "sources", "days"):
            object.__setattr__(self, name, _held_out(name[:-1], getattr(self, name)))
        for position in self.positions:
            if TRAINING_POSITION.fullmatch(position):
                raise ValueError(f"{position} is a training position and cannot be held out")

    def portion_of(self, take: "Take") -> Portion:
        """The strictest portion any count reserves the take for."""
        counts = [
            self.positions.get(take.position),
            self.kinds.get(take.kind),
            self.sources.get(take.source) if take.source is not None else None,
            self.days.get(take.day) if take.day is not None else None,
        ]
        return max(
            (Portion(c) for c in counts if c is not None),
            key=_STRICTNESS.index,
            default=Portion.TRAINING,
        )


@dataclass(frozen=True)
class Take:
    """One take and what the take manifest says of it.

    `source` is the source track it plays, or None for a generated sweep or
    multitone. An alternate version (a remaster, a live version, a one-channel or
    opposite-polarity passage) names the same source track. `excerpt` and `level`
    identify what was played, so methods are compared on the same excerpt at the
    same level (P-39). `portion`, when the manifest declares it, must agree with
    the rules.
    """

    take_id: str
    source: str | None
    excerpt: str
    position: str
    level: str
    kind: str
    day: str | None = None
    session: str | None = None
    portion: str | None = None

    def __post_init__(self):
        if self.portion is not None:
            object.__setattr__(self, "portion", Portion(self.portion))


@dataclass(frozen=True)
class FrozenChoices:
    """The frozen choices the locked test is opened under (D-31).

    `methods` are the methods compared; `record` names the committed record of
    the frozen choices (`05-plan/experiment-design/portions.md`).
    """

    methods: tuple[str, ...]
    record: str


@dataclass(frozen=True)
class Comparison:
    """One locked test take as one method is scored on it."""

    method: str
    take_id: str
    source: str | None
    excerpt: str
    level: str
    position: str
    kind: str
    session: str | None
    day_group: str | None
    """`same-session` or `different-day`, worked out from the training days;
    None when the take has no day."""
    position_held_out: bool
    kind_held_out: bool


@dataclass(frozen=True)
class ComparisonBatch:
    """The locked test, the same for every frozen method (P-39)."""

    frozen_choices: FrozenChoices
    takes: tuple[Take, ...]
    _comparisons: Mapping[str, tuple[Comparison, ...]] = field(repr=False)

    @property
    def methods(self) -> tuple[str, ...]:
        return self.frozen_choices.methods

    def for_method(self, method: str) -> tuple[Comparison, ...]:
        if method not in self._comparisons:
            raise KeyError(f"{method!r} is not among the frozen methods {self.methods}")
        return self._comparisons[method]


class Split:
    """Takes split into portions. Fit and tuning read `training` and `validation`;
    the locked test stays closed until `open_locked_test`."""

    def __init__(
        self,
        training: tuple[Take, ...],
        validation: tuple[Take, ...],
        locked_test: tuple[Take, ...],
        reservations: Reservations,
    ):
        self._training = training
        self._validation = validation
        self._locked_test = locked_test
        self._reservations = reservations
        self._opened = False

    @property
    def training(self) -> tuple[Take, ...]:
        return self._training

    @property
    def validation(self) -> tuple[Take, ...]:
        return self._validation

    @property
    def locked_test(self) -> tuple[Take, ...]:
        raise LockedTestClosed(
            "the locked test is opened with open_locked_test(split, frozen_choices=...), "
            "once, after every choice is frozen (D-31)"
        )

    @property
    def locked_test_count(self) -> int:
        """How many takes are locked: the count can be checked, the audio not read."""
        return len(self._locked_test)

    def __repr__(self) -> str:
        return (
            f"Split(training={len(self._training)} takes, "
            f"validation={len(self._validation)} takes, "
            f"locked_test={len(self._locked_test)} takes, closed={not self._opened})"
        )


def split_takes(takes: Iterable[Take], *, portions: Reservations) -> Split:
    """Split the takes into portions by the reservations, checking every boundary.

    Raises `PortionOverlap` when a take is listed twice, when a take is at a
    position that is neither a training position nor reserved, when a declared
    portion disagrees with the rules, when a source track would land in two
    portions, when a held-out position would hold a take of another portion, or
    when a validation take is recorded on a different-day test day.
    """
    takes = list(takes)
    assigned: dict[str, Portion] = {}
    for take in takes:
        if take.take_id in assigned:
            raise PortionOverlap(f"take {take.take_id!r} is listed more than once")
        if not TRAINING_POSITION.fullmatch(take.position) and (
            take.position not in portions.positions
        ):
            raise PortionOverlap(
                f"take {take.take_id!r} is at position {take.position!r}, which is neither "
                "a training position (T0 to T8) nor reserved for validation or locked_test: "
                "a held-out position belongs to exactly one held-out portion"
            )
        portion = portions.portion_of(take)
        if take.portion is not None and take.portion is not portion:
            raise PortionOverlap(
                f"take {take.take_id!r} is declared {take.portion} but the rules give "
                f"{portion}"
            )
        assigned[take.take_id] = portion

    by_source: dict[str, set[Portion]] = {}
    for take in takes:
        if take.source is not None:
            by_source.setdefault(take.source, set()).add(assigned[take.take_id])
    for source, found in by_source.items():
        if len(found) > 1:
            raise PortionOverlap(
                f"source track {source!r} is in {_names(found)}: its excerpts and "
                "alternate versions stay in one portion"
            )

    for take in takes:
        reserved = portions.positions.get(take.position)
        if reserved is not None and assigned[take.take_id] is not reserved:
            raise PortionOverlap(
                f"take {take.take_id!r} at {reserved} position {take.position} would be "
                f"{assigned[take.take_id]}: a held-out position holds only its own portion"
            )

    training_days = {
        t.day for t in takes if assigned[t.take_id] is Portion.TRAINING and t.day is not None
    }
    locked_days = {
        t.day for t in takes if assigned[t.take_id] is Portion.LOCKED_TEST and t.day is not None
    }
    for take in takes:
        if (
            assigned[take.take_id] is Portion.VALIDATION
            and take.day in locked_days
            and take.day not in training_days
        ):
            raise PortionOverlap(
                f"validation take {take.take_id!r} is recorded on day {take.day}, a "
                "different-day test day: no choice is tuned to that day"
            )

    def of(portion: Portion) -> tuple[Take, ...]:
        return tuple(t for t in takes if assigned[t.take_id] is portion)

    return Split(of(Portion.TRAINING), of(Portion.VALIDATION), of(Portion.LOCKED_TEST),
                 portions)


def open_locked_test(split: Split, *, frozen_choices: FrozenChoices) -> ComparisonBatch:
    """Open the locked test once, after the choices are frozen (D-31).

    Every frozen method gets the same takes, excerpts, levels and positions, so
    each comparison is paired (P-39). Each is tagged with its position, kind of
    sound and same-session or different-day group, for the results reported
    apart (D-31).
    """
    if not frozen_choices.methods:
        raise ValueError("the frozen choices name no method to compare")
    if not frozen_choices.record:
        raise ValueError("the frozen choices name no committed record")
    if len(set(frozen_choices.methods)) != len(frozen_choices.methods):
        raise ValueError(f"a method is named twice in {frozen_choices.methods}")
    locked_ids = {t.take_id for t in split._locked_test}
    if split._opened:
        raise LockedTestAlreadyOpened("this locked test has been opened already")
    already = locked_ids & _opened_locked_takes
    if already:
        raise LockedTestAlreadyOpened(
            f"locked takes {sorted(already)} have been opened already: a locked take "
            "is opened once (D-31)"
        )
    split._opened = True
    _opened_locked_takes.update(locked_ids)

    reservations = split._reservations
    training_days = {t.day for t in split.training if t.day is not None}

    def day_group(take: Take) -> str | None:
        if take.day is None:
            return None
        return SAME_SESSION if take.day in training_days else DIFFERENT_DAY

    locked = split._locked_test
    comparisons = {
        method: tuple(
            Comparison(
                method=method,
                take_id=t.take_id,
                source=t.source,
                excerpt=t.excerpt,
                level=t.level,
                position=t.position,
                kind=t.kind,
                session=t.session,
                day_group=day_group(t),
                position_held_out=t.position in reservations.positions,
                kind_held_out=t.kind in reservations.kinds,
            )
            for t in locked
        )
        for method in frozen_choices.methods
    }
    return ComparisonBatch(frozen_choices, locked, comparisons)


def _names(portions: set[Portion]) -> str:
    return " and ".join(p.value for p in _STRICTNESS if p in portions)
