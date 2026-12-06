"""The long alignment test gives the verdict on the two-mic setup (#143, D-19,
Q-14, A-07, P-34).

Nothing here plays or records. The paired long takes are #142's
(`test_alignment_markers`): nine markers 2 s apart, the condenser on the
playback clock, the UMIK-1 on its own clock 26 ppm fast, each through its own
response and room. They are written to a take manifest and read back by their
IDs, so the markers are located in the recordings (#137), the clock is fitted
and the UMIK-1 put on the playback grid as a real take would be. Four takes:

- `long-good`: aligned throughout;
- `long-drift`: the UMIK-1 lands 0.15 sample late around the interior marker
  marker03, outside only the top band's tolerance;
- `long-end-unheard`: the UMIK-1 did not hear marker07, the last held-out
  marker, so nothing checks the end;
- `long-end-cut`: the UMIK-1's capture stopped before the end marker.
"""

import json

import numpy as np
import pytest
import test_alignment_markers as paired

from speaker_correction.long_alignment import (
    INCONCLUSIVE,
    PASS,
    RESULT_FOLDER,
    USE_XLR,
    check_long_alignment,
    default_held_out,
    write_long_alignment,
)
from speaker_correction.recorded_takes import ALIGNMENT_MODE_KEY, SHARED_CLOCK, TWO_MIC

GOOD, DRIFT, UNHEARD, CUT = "long-good", "long-drift", "long-end-unheard", "long-end-cut"
BANDS = tuple(paired.BANDS)


@pytest.fixture(scope="module")
def takes(tmp_path_factory):
    """The four takes in one manifest: (manifest, data folder)."""
    folder = tmp_path_factory.mktemp("long-alignment")
    built = paired.build()
    plan = built.plan
    cut_at = int(paired.UMIK_START + plan.frames[7] + 1.0 * paired.RATE)
    cases = {
        GOOD: {"fault": False},
        DRIFT: {},
        UNHEARD: {"fault": False, "silent": ("marker07",)},
        CUT: {"fault": False},
    }
    for take_id, options in cases.items():
        rng = np.random.default_rng(7)
        umik = paired.umik_input(built, rng, **options)
        if take_id == CUT:
            umik = umik[:cut_at]
        manifest, data = paired.write(folder, built, umik, paired.timing_input(built, rng), take_id)
    return manifest, data


def check(take_ids, takes, **options):
    manifest, data = takes
    return check_long_alignment(
        take_ids,
        paired.tolerances(),
        path_delay=paired.PATH_DELAY,
        manifest=manifest,
        data_folder=data,
        **options,
    )


def test_a_take_aligned_throughout_passes_with_evidence_at_the_start_throughout_and_end(takes):
    result = check([GOOD], takes)

    assert result.verdict == PASS
    report = result.result()
    assert report["name"] == "rig-alignment"
    assert report["take_ids"] == [GOOD]
    assert report["verdict"] == report["metrics"]["verdict"] == PASS
    assert report["metrics"]["failed_bands"] == []
    assert report["failing"] == [] and report["reasons"] == []
    assert list(report["bands"]) == list(BANDS)
    assert report["bands"]["high"]["tolerance_samples"] == pytest.approx(0.0625)
    assert report["alignment_mode"]["key"] == ALIGNMENT_MODE_KEY
    assert report["alignment_mode"]["proposed"] == TWO_MIC

    (take,) = report["takes"]
    assert take["take_id"] == GOOD and take["verdict"] == PASS
    assert take["held_out"] == list(paired.CHECKS)
    assert take["fit_markers"] == list(paired.FITS)
    assert take["path_delay_samples"] == paired.PATH_DELAY
    frames = take["fit_span"]["frames"]
    assert take["fit_span"]["markers"] == ["marker00", "marker08"]
    assert take["span"] == frames and take["fit_span"]["bracketed"]
    # The start, the stretch throughout and the end each have a usable check in
    # every band.
    coverage = take["coverage"]
    assert [i["checks"] for i in coverage["start"]["intervals"]] == [["marker01"]]
    assert [i["checks"] for i in coverage["interior"]["intervals"]] == [["marker03"], ["marker05"]]
    assert [i["checks"] for i in coverage["end"]["intervals"]] == [["marker07"]]
    assert all(coverage[part]["covered"] for part in ("start", "interior", "end"))
    assert all(coverage[part]["missing"] == [] for part in ("start", "interior", "end"))
    # Every residual is the held-out marker's, in samples, and well within.
    assert set(take["markers"]) == set(paired.CHECKS)
    for marker in take["markers"].values():
        assert set(marker["bands"]) == set(BANDS)
        for band in marker["bands"].values():
            assert abs(band["residual_samples"]) < 0.01 and band["within"]
    assert [take["markers"][m]["part"] for m in paired.CHECKS] == [
        "start",
        "interior",
        "interior",
        "end",
    ]
    for band, worst in report["metrics"]["worst_residual_samples"].items():
        assert worst < 0.01, band


def test_an_interior_drift_is_a_measured_failure_in_the_affected_band(takes):
    result = check([DRIFT], takes)

    assert result.verdict == USE_XLR
    report = result.result()
    assert report["metrics"]["failed_bands"] == ["high"]
    assert report["alignment_mode"]["proposed"] == SHARED_CLOCK
    (failing,) = report["failing"]
    assert failing["take_id"] == DRIFT
    assert (failing["marker"], failing["band"], failing["part"]) == ("marker03", "high", "interior")
    assert failing["residual_samples"] == pytest.approx(paired.FAULT, abs=0.005)
    assert failing["tolerance_samples"] == pytest.approx(0.0625)
    assert any("marker03" in reason and "high" in reason for reason in report["reasons"])
    (take,) = report["takes"]
    # The fault is one delay in every band; only the top band's tolerance is
    # tighter than it.
    bands = take["markers"]["marker03"]["bands"]
    assert [bands[b]["within"] for b in BANDS] == [True, True, False]
    assert take["failing"] == [{k: v for k, v in failing.items() if k != "take_id"}]
    assert report["metrics"]["worst_residual_samples"]["high"] == pytest.approx(0.15, abs=0.005)


def test_an_end_with_no_usable_check_is_inconclusive_and_names_the_missing_evidence(takes):
    result = check([UNHEARD], takes)

    assert result.verdict == INCONCLUSIVE
    report = result.result()
    assert report["failing"] == [] and report["metrics"]["failed_bands"] == []
    assert report["alignment_mode"]["proposed"] is None
    (take,) = report["takes"]
    coverage = take["coverage"]
    assert coverage["start"]["covered"] and coverage["interior"]["covered"]
    end = coverage["end"]
    assert not end["covered"]
    assert end["intervals"][0]["uncovered"] == list(BANDS)
    assert end["missing"] == ["marker06 to marker08: no usable held-out marker in low, mid, high"]
    # Capture quality: the marker was not found cleanly on the UMIK-1 (in its
    # noise the locator sees no single clear peak).
    (unusable,) = take["unusable"]
    assert (unusable["marker"], unusable["band"]) == ("marker07", None)
    assert unusable["reason"] in (
        "missing on the measurement mic",
        "ambiguous on the measurement mic",
    )
    assert take["markers"]["marker07"]["unusable"] == unusable["reason"]
    assert any(reason.startswith(f"{UNHEARD}: end:") for reason in report["reasons"])


def test_a_capture_that_stops_before_the_end_marker_is_inconclusive_at_the_end(takes):
    result = check([CUT], takes)

    assert result.verdict == INCONCLUSIVE
    (take,) = result.result()["takes"]
    assert take["fit_markers"] == ["marker00", "marker02", "marker04", "marker06"]
    assert take["unused_fit_markers"] == {"marker08": "not found on the measurement mic (missing)"}
    assert take["fit_span"]["markers"] == ["marker00", "marker06"]
    assert not take["fit_span"]["bracketed"]
    assert take["coverage"]["start"]["covered"] and take["coverage"]["interior"]["covered"]
    end = take["coverage"]["end"]
    assert not end["covered"] and end["intervals"] == []
    assert end["missing"] == ["the fit markers end at marker06, before the span's end"]
    assert take["markers"]["marker07"]["part"] == "end"
    assert take["markers"]["marker07"]["interval"] is None


def test_several_takes_give_one_verdict_a_failure_deciding_over_missing_evidence(takes):
    assert check([GOOD, UNHEARD], takes).verdict == INCONCLUSIVE
    both = check([UNHEARD, DRIFT, GOOD], takes)
    assert both.verdict == USE_XLR
    report = both.result()
    assert report["take_ids"] == [UNHEARD, DRIFT, GOOD]
    assert [t["verdict"] for t in report["takes"]] == [INCONCLUSIVE, USE_XLR, PASS]
    assert [(f["take_id"], f["marker"], f["band"]) for f in report["failing"]] == [
        (DRIFT, "marker03", "high")
    ]


def test_too_few_markers_for_a_clock_is_inconclusive_not_an_error(takes):
    # Holding out all but one fit marker leaves no clock to check.
    held = ("marker01", "marker02", "marker03", "marker04", "marker05", "marker06", "marker07")
    result = check([GOOD], takes, held_out=held + ("marker08",))

    assert result.verdict == INCONCLUSIVE
    (take,) = result.result()["takes"]
    assert take["fit_markers"] == ["marker00"]
    assert take["markers"] == {} and take["fit_span"] is None
    assert "1 usable fit marker(s), the clock needs two" in take["reasons"][0]


def test_a_clock_on_the_end_markers_alone_is_inconclusive_for_want_of_a_reference(takes):
    # The UMIK-1's aligned samples end at the end markers' arrivals, so neither
    # gives the fixed relative path reference.
    held = tuple(f"marker0{k}" for k in range(1, 8))
    result = check([GOOD], takes, held_out=held)

    assert result.verdict == INCONCLUSIVE
    (take,) = result.result()["takes"]
    assert take["fit_markers"] == ["marker00", "marker08"]
    assert take["markers"] == {} and take["failing"] == []
    assert take["reasons"][0].startswith("no fixed relative path reference:")
    assert all(not c["covered"] for c in take["coverage"].values())


def test_the_result_is_written_where_the_rig_results_live(takes, tmp_path):
    result = check([DRIFT], takes)

    path = write_long_alignment(result, tmp_path / "rig-alignment")

    assert path == tmp_path / "rig-alignment" / "result.json"
    assert json.loads(path.read_text()) == result.result()
    assert RESULT_FOLDER.parts[-2:] == ("results", "rig-alignment")


def test_the_default_held_out_markers_leave_both_ends_to_the_fit():
    plan = paired.build().plan
    assert default_held_out(plan) == paired.CHECKS


def test_inputs_that_cannot_be_checked_are_refused(takes):
    with pytest.raises(ValueError, match="at least one take"):
        check([], takes)
    with pytest.raises(ValueError, match="more than once"):
        check([GOOD, GOOD], takes)
    with pytest.raises(ValueError, match="no path delay for take 'long-drift'"):
        check_long_alignment(
            [GOOD, DRIFT],
            paired.tolerances(),
            path_delay={GOOD: paired.PATH_DELAY},
            manifest=takes[0],
            data_folder=takes[1],
        )
    with pytest.raises(ValueError, match="held-out markers not in the plan"):
        check([GOOD], takes, held_out=("marker99",))
