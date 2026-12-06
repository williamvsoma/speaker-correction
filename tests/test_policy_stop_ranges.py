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
