"""The evidence for the runaway policy (P-22, #359): the runaway metric on
generated signals through the Python corrector with a stand-in residual, and
the committed result, proposal and pending policy. Generated signals only;
nothing plays."""

import json

import pytest

from speaker_correction import runaway_evidence
from speaker_correction.cli import main
from speaker_correction.runaway_evidence import (
    CASES,
    RESULT,
    RESULTS,
    compute_evidence,
    write_runaway_evidence,
)
from speaker_correction.runtime_runaway import POLICY, read_runaway_policy

SOME = ("pink -20", "tone at left gain", "silence", "tone 0.3 on silence", "gain +40 dB")
RATIOS = (24.0, 30.0)
DURATIONS = (0.0, 0.02)


@pytest.fixture(scope="module")
def evidence():
    cases = tuple(case for case in CASES if case.name in SOME)
    proposed = read_runaway_policy(POLICY, require_approved=False).policy
    return compute_evidence(
        proposed,
        cases=cases,
        ratios_db=RATIOS,
        durations_s=DURATIONS,
        windows_s=(proposed.window_s,),
        quiet_rules=(proposed.quiet,),
    )


@pytest.fixture(scope="module")
def committed():
    return json.loads((RESULTS / RESULT).read_text())


def point(result, ratio, duration):
    return next(g for g in result["grid"] if g["ratio_db"] == ratio and g["duration_s"] == duration)


def test_the_fits_boost_bounds_the_nominal_ratio(evidence):
    # Over the window, a speaker's output can only exceed the whole input by
    # its largest drive gain (Cauchy-Schwarz over both paths), and a little
    # for the time smearing and the stand-in's correction.
    for fit, bound in evidence["nominal_bound"].items():
        worst = bound["worst_sustained_ratio_db"]["0.02"]
        assert worst < bound["largest_drive_gain_db"] + 1.0, fit
    capped = evidence["fits"]["capped"]
    assert capped["allowed_boost_db"] == 20.0
    assert max(capped["largest_drive_gain_db"]) <= 20.0
    assert max(evidence["fits"]["large-boost"]["largest_drive_gain_db"]) > 20.0


def test_a_ratio_under_the_boost_fires_on_nominal_correction_and_one_above_does_not(evidence):
    under = point(evidence, 24.0, 0.02)
    # The uncapped fit passes a tone at its largest gain about 25 dB up.
    assert under["by_fit"]["large-boost"]["false_firings"] > 0
    assert under["by_fit"]["capped"]["false_firings"] == 0
    assert set(under["false_firing_cases"]) == {"tone at left gain (large-boost)"}
    for duration in DURATIONS:
        assert point(evidence, 30.0, duration)["false_firings"] == 0


def test_a_loud_runaway_is_caught_after_the_duration_and_within_a_block(evidence):
    for duration in DURATIONS:
        found = point(evidence, 30.0, duration)
        assert not found["missed"]
        for key in ("tone 0.3 on silence (capped)", "gain +40 dB (large-boost)"):
            detection = found["detections"][key]
            assert duration <= detection["delay_s"] < duration + 0.01, key
            assert 0 <= detection["switch_s"] - detection["delay_s"] < 256 / 48000


def test_the_proposed_policy_is_judged_with_no_false_firing(evidence):
    proposed = evidence["proposed"]
    assert proposed["ratio_db"] == 30.0 and proposed["duration_s"] == 0.02
    assert proposed["false_firings"] == 0 and not proposed["missed"]


def test_the_committed_result_holds_the_same_numbers(evidence, committed):
    # A subset regenerated here: the committed file was written by the same code.
    def subset(cases):
        return {key: value for key, value in cases.items() if key.split(" (")[0] in SOME}

    for ratio in RATIOS:
        for duration in DURATIONS:
            mine, theirs = point(evidence, ratio, duration), point(committed, ratio, duration)
            assert mine["false_firing_cases"] == subset(theirs["false_firing_cases"])
            assert mine["detections"] == subset(theirs["detections"])
    assert committed["fits"] == evidence["fits"]
    mine = {(c["case"], c["fit"]): c for c in evidence["cases"]}
    for entry in committed["cases"]:
        if (entry["case"], entry["fit"]) in mine:
            assert (
                entry["largest_ratio_db"] == mine[(entry["case"], entry["fit"])]["largest_ratio_db"]
            )


def test_the_committed_result_judges_the_committed_policy(committed):
    policy = read_runaway_policy(POLICY, require_approved=False).policy
    assert {k: committed["proposed"][k] for k in policy.describe()} == policy.describe()
    assert committed["proposed"]["false_firings"] == 0
    names = {c["case"] for c in committed["cases"]}
    assert names == {case.name for case in CASES}
    assert len(committed["grid"]) == len(runaway_evidence.RATIOS_DB) * len(
        runaway_evidence.DURATIONS_S
    )


def test_the_proposal_is_pending_and_cites_the_evidence():
    proposal = (RESULTS / "proposal.md").read_text()
    assert "Status: pending William's approval (#360)" in proposal
    for cited in ("result.json", "policy.toml", "P-40", "P-22", "#360", "#361"):
        assert cited in proposal


def test_the_command_writes_the_result_with_the_policy(tmp_path, monkeypatch):
    seen = {}

    def fake(proposed=None, **_):
        seen["proposed"] = proposed
        return {"judged": proposed.describe()}

    monkeypatch.setattr(runaway_evidence, "compute_evidence", fake)
    assert main(["runaway-evidence", "--output-dir", str(tmp_path)]) == 0
    written = json.loads((tmp_path / RESULT).read_text())
    assert written["judged"]["ratio_db"] == 30.0
    with pytest.raises(SystemExit):
        main(["runaway-evidence", "--output-dir", str(tmp_path), "--policy", "absent.toml"])


def test_a_malformed_policy_writes_nothing(tmp_path):
    bad = tmp_path / "policy.toml"
    bad.write_text('format = "something else"\n')
    with pytest.raises(ValueError):
        write_runaway_evidence(tmp_path / "out", bad)
    assert not (tmp_path / "out").exists()
