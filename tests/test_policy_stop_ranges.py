"""rig/policy-stop-ranges.md stays compatible with the level guard (#184).

The policy is a document for William to approve, not code. What it shows of
`stop.expected_ranges`, the entries pilots establish and the narrowed entries the
deliberate stop trials use, must be entries the level guard takes as they stand
(rig/stop-rule.md § The keys William fills), or a range approved from it would
refuse every take. Nothing here plays or records.
"""

import re
import tomllib
from pathlib import Path

import numpy as np
import pytest

from speaker_correction.level_guard import (
    STIMULUS_KINDS,
    expected_range,
    policy_approved,
    wake_range,
)

POLICY = Path(__file__).resolve().parents[1] / "rig" / "policy-stop-ranges.md"
_TOML_BLOCK = re.compile(r"```toml\n(.*?)```", re.DOTALL)


def _blocks() -> list[str]:
    return _TOML_BLOCK.findall(POLICY.read_text(encoding="utf-8"))


def test_the_policy_awaits_williams_approval():
    assert POLICY.is_file()
    assert not policy_approved(POLICY)


def test_the_policy_shows_entries_for_every_kind_it_establishes():
    kinds = set()
    for block in _blocks():
        for entry in tomllib.loads(block).get("stop", {}).get("expected_ranges", []):
            kinds.add((entry["stimulus"], entry.get("speakers")))
    assert {("noise", "left"), ("wake", "both"), ("wake", "left"), ("wake", "right")} <= kinds
    assert ("silence", None) in kinds


@pytest.mark.parametrize("number", range(len(_blocks()) if POLICY.is_file() else 1))
def test_each_toml_block_holds_entries_the_level_guard_takes(tmp_path, number):
    block = _blocks()[number]
    entries = tomllib.loads(block)["stop"]["expected_ranges"]
    measured = tmp_path / "measured.toml"
    measured.write_text(block, encoding="utf-8")
    for entry in entries:
        position = entry["positions"][0]
        if entry["stimulus"] in STIMULUS_KINDS:
            found = expected_range(
                entry["stimulus"], entry["speakers"], position, measured=measured
            )
            assert (found.gain_low_db, found.gain_high_db) == (
                entry["gain_low_db"],
                entry["gain_high_db"],
            )
        elif entry["stimulus"] == "wake":
            found = wake_range(position, entry["speakers"], measured=measured)
            assert found.gain_high_db == entry["gain_high_db"]
    # A lookup checks every entry of the key, silence entries among them.
    assert any(entry["stimulus"] in STIMULUS_KINDS for entry in entries)


# How pilots and trials are armed, on the policy's own numbers (the review of #184).

from test_level_guard import FS, LATENCY, Rig  # noqa: E402

from speaker_correction.level_guard import GuardRefused, PilotBound, arm_pilot  # noqa: E402


def _bound_db() -> float:
    found = re.search(r"Claude suggests \*\*([0-9.]+) dB SPL peak\*\*", POLICY.read_text("utf-8"))
    return float(found.group(1))


def _committed_block() -> str:
    """The illustrative committed entries, the first TOML block."""
    return _blocks()[0]


def _trial_block(path: str) -> str:
    """The TOML block marked `# trial: <path>`: a trial copy's narrowed entry."""
    return next(b for b in _blocks() if b.startswith(f"# trial: {path}\n"))


def _committed_noise_left() -> dict:
    entries = tomllib.loads(_committed_block())["stop"]["expected_ranges"]
    return next(e for e in entries if (e["stimulus"], e.get("speakers")) == ("noise", "left"))


def _planned_level_dbfs() -> float:
    """A pilot's loudest second planned 6 dB under the bound from the entry's pilots:
    the highest pilot gain (gain_high_db less its 3 dB) and the crest."""
    entry = _committed_noise_left()
    return _bound_db() - 6.0 - (entry["gain_high_db"] - 3.0) - entry["crest_db"]


def _left_noise(level_dbfs: float, seconds: float = 12.0) -> np.ndarray:
    frames = round(seconds * FS)
    noise = np.random.default_rng(7).normal(size=frames)
    left = 10 ** (level_dbfs / 20) * noise / np.sqrt(np.mean(noise**2))
    return np.stack([left, np.zeros(frames)], axis=1)


def _arm(rig, bound_db, measured_text, **take):
    rig.write_measured(ceiling=False, ranges=False, extra=measured_text)
    return arm_pilot(
        PilotBound(bound_db, "William"),
        calibration=rig.calibration(),
        latency_frames=LATENCY,
        measured=rig.measured,
        **take,
    )


def test_a_pilot_armed_with_its_take_is_refused_once_another_entry_is_committed(tmp_path):
    # Why the policy arms pilots without their take: the committed noise/left entry
    # refuses a pilot for noise on the right.
    with pytest.raises(GuardRefused, match="no stop.expected_ranges entry"):
        _arm(
            Rig(tmp_path),
            _bound_db(),
            _committed_block(),
            stimulus="noise",
            speakers="right",
            position="T0",
        )


def test_a_pilot_armed_without_its_take_is_held_only_to_the_quiet_bound(tmp_path):
    guard = _arm(Rig(tmp_path), _bound_db(), _committed_block())
    assert guard.expected is None
    assert guard.ceiling_db_spl_peak == _bound_db()
    right = _left_noise(_planned_level_dbfs())[:, ::-1]
    guard.watch(right, FS, role="measurement")


def test_the_low_trial_range_admits_the_planned_take_and_holds_it_below_its_low_end(
    tmp_path,
):
    block = _trial_block("low")
    (entry,) = tomllib.loads(block)["stop"]["expected_ranges"]
    # Every window of the take is below the trial's low end.
    assert entry["gain_low_db"] > _committed_noise_left()["gain_high_db"] - 3.0
    guard = _arm(
        Rig(tmp_path), _bound_db(), block, stimulus="noise", speakers="left", position="T0"
    )
    assert guard.expected.gain_low_db == entry["gain_low_db"]
    level = _planned_level_dbfs()
    assert level + entry["gain_high_db"] + entry["crest_db"] <= _bound_db()
    guard.watch(_left_noise(level), FS, role="measurement")


def test_the_high_trial_range_admits_the_planned_take(tmp_path):
    block = _trial_block("high")
    guard = _arm(
        Rig(tmp_path), _bound_db(), block, stimulus="noise", speakers="left", position="T0"
    )
    guard.watch(_left_noise(_planned_level_dbfs()), FS, role="measurement")


def test_the_ceiling_trial_is_armed_without_the_takes_range(tmp_path):
    level = _planned_level_dbfs()
    entry = _committed_noise_left()
    peak = level + (entry["gain_high_db"] - 3.0) + entry["crest_db"]
    trial_bound = peak - 6.0
    drive = _left_noise(level)

    with pytest.raises(GuardRefused, match="pick a lower level"):
        _arm(
            Rig(tmp_path / "with"),
            trial_bound,
            _committed_block(),
            stimulus="noise",
            speakers="left",
            position="T0",
        ).watch(drive, FS, role="measurement")

    guard = _arm(Rig(tmp_path / "without"), trial_bound, _committed_block())
    assert guard.expected is None
    assert guard.ceiling_db_spl_peak == trial_bound
    guard.watch(drive, FS, role="measurement")
