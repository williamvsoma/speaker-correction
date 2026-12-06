"""The level check's verdict from its steps: the first sign of limiting and the last
clean peak (#163, D-22, D-24, P-40).

The series are generated as in test_level_steps (#162): each step a take recorded
through the in-memory fake, its pressure built from the recording, written into a
temporary manifest. Burst steps run from -30 to -21 dBFS in 3 dB steps, their peaks
at about 67.0, 70.0, 73.0 and 76.0 dB SPL; noise steps from -36 to -27 dBFS. Where a
test asks for it the speaker turns its gain down by 2 dB from a given step on, as a
limiter would. Nothing here plays or records."""

import json
import math

import pytest
from test_level_steps import (
    BURST_LEVELS,
    DELAY,
    burst_series,
    burst_take,
    calibrated,
    clipped_copy,
    noise_series,
)

from speaker_correction.level_check import (
    BASELINE,
    BELOW_CEILING,
    CLEAN,
    CLEAN_THROUGH_CEILING,
    INCONCLUSIVE,
    LIMITING,
    NO_EVIDENCE,
    NOT_USED,
    OVER_CEILING,
    SHORT,
    check_level_steps,
    write_level_check,
)
from speaker_correction.level_steps import measure_level_steps

CRITERION_DB = 0.5
HIGH_CEILING = 100.0
"""A ceiling no generated step comes near."""


@pytest.fixture
def folders(tmp_path):
    data = tmp_path / "data"
    manifest = tmp_path / "rig" / "takes.toml"
    manifest.parent.mkdir()
    manifest.write_text("# The take manifest, for a test.\n", encoding="utf-8")
    return data, manifest


STEP_DB = 3.0
"""The planned input change of the next step, as the generated series step."""


def check(folders, take_ids, *, ceiling=HIGH_CEILING, criterion=CRITERION_DB, step=STEP_DB):
    data, manifest = folders
    steps = measure_level_steps(
        [calibrated(folders, t) for t in take_ids],
        delay_frames=DELAY,
        manifest=manifest,
        data_folder=data,
    )
    return steps, check_level_steps(
        steps, ceiling_spl_db=ceiling, shortfall_db=criterion, step_db=step
    )


def peaks(steps):
    return {s.take_id: s.spl_peak_db for s in steps.steps}


@pytest.mark.parametrize("kind", ["burst", "noise"])
def test_limiting_is_found_at_its_first_step_and_the_clean_peak_is_the_step_before(folders, kind):
    ids = (burst_series if kind == "burst" else noise_series)(folders, shortfall_from=3)

    steps, report = check(folders, ids)

    [series] = report.series
    assert series.outcome == LIMITING
    assert series.stop
    assert series.first_limiting.take_id == ids[2]
    assert series.first_limiting.shortfall_db == pytest.approx(2.0, abs=0.02)
    assert series.clean_peak.take_id == ids[1]
    assert series.clean_peak_spl_db == peaks(steps)[ids[1]]
    assert [s.verdict for s in series.steps] == [BASELINE, CLEAN, SHORT, NOT_USED]
    assert report.outcome == LIMITING
    assert report.clean_peak_spl_db == peaks(steps)[ids[1]]


def test_clean_steps_whose_next_step_would_pass_the_ceiling_are_clean_through_it(folders):
    ids = burst_series(folders)
    steps, _ = check(folders, ids)
    top = peaks(steps)[ids[-1]]
    ceiling = top + 1.5

    _, report = check(folders, ids, ceiling=ceiling)

    [series] = report.series
    assert series.outcome == CLEAN_THROUGH_CEILING
    assert series.stop
    assert series.first_limiting is None and series.first_failure is None
    assert series.clean_peak.take_id == ids[-1]
    assert series.clean_peak_spl_db == top
    assert series.next_peak_spl_db == pytest.approx(top + 3.0, abs=0.01)
    assert report.outcome == CLEAN_THROUGH_CEILING
    assert report.complete
    assert report.measured == {"levels.clean_peak_spl_db": top}
    assert report.measured_toml().endswith(f"[levels]\nclean_peak_spl_db = {top:.2f}\n")


def test_a_step_above_the_ceiling_never_extends_the_clean_range(folders):
    ids = burst_series(folders)
    steps, _ = check(folders, ids)
    ceiling = peaks(steps)[ids[-1]] - 1.0

    _, report = check(folders, ids, ceiling=ceiling)

    [series] = report.series
    assert [s.verdict for s in series.steps] == [BASELINE, CLEAN, CLEAN, OVER_CEILING]
    assert series.clean_peak.take_id == ids[2]
    assert series.outcome == CLEAN_THROUGH_CEILING
    assert "above the ceiling" in series.steps[-1].reason
    assert report.clean_peak_spl_db == peaks(steps)[ids[2]]


def test_a_step_above_the_ceiling_before_the_clean_steps_reach_it_is_inconclusive(folders):
    ids = [
        burst_take(folders, "b1", 1, -30.0),
        burst_take(folders, "b2", 2, -27.0),
        burst_take(folders, "b3", 3, -15.0),
    ]
    steps, _ = check(folders, ids)
    step2, step3 = peaks(steps)["b2"], peaks(steps)["b3"]
    ceiling = (step2 + 4.0 + step3) / 2
    assert step2 + 4.0 < ceiling < step3

    _, report = check(folders, ids, ceiling=ceiling)

    [series] = report.series
    assert [s.verdict for s in series.steps] == [BASELINE, CLEAN, OVER_CEILING]
    assert series.outcome == INCONCLUSIVE
    assert series.stop
    assert report.outcome == INCONCLUSIVE
    assert not report.complete
    assert report.measured == {"levels.clean_peak_spl_db": None}


def test_a_baseline_whose_next_step_would_pass_the_ceiling_does_not_go_on(folders):
    ids = burst_series(folders)[:1]
    steps, _ = check(folders, ids)
    peak = peaks(steps)[ids[0]]

    _, near = check(folders, ids, ceiling=peak + 0.5, step=3.0)
    _, far = check(folders, ids, ceiling=HIGH_CEILING, step=3.0)

    assert near.series[0].outcome != BELOW_CEILING
    assert near.series[0].outcome == INCONCLUSIVE
    assert near.series[0].stop
    assert near.series[0].next_peak_spl_db == pytest.approx(peak + 3.0)
    assert not near.complete
    assert far.series[0].outcome == BELOW_CEILING
    assert far.series[0].next_peak_spl_db == pytest.approx(peak + 3.0)


def test_a_first_step_above_the_ceiling_is_inconclusive(folders):
    ids = burst_series(folders)
    steps, _ = check(folders, ids)

    _, report = check(folders, ids, ceiling=peaks(steps)[ids[0]] - 1.0)

    [series] = report.series
    assert series.outcome == INCONCLUSIVE
    assert [s.verdict for s in series.steps] == [OVER_CEILING, NOT_USED, NOT_USED, NOT_USED]
    assert series.clean_peak is None
    assert report.clean_peak_spl_db is None
    assert not report.complete


def test_a_prefix_below_the_ceiling_goes_on_and_commits_nothing(folders):
    ids = burst_series(folders)

    for played in (1, 2, 3):
        _, report = check(folders, ids[:played])
        [series] = report.series
        assert series.outcome == BELOW_CEILING
        assert not series.stop
        assert report.outcome == BELOW_CEILING
        assert not report.complete
        assert report.measured == {"levels.clean_peak_spl_db": None}
        with pytest.raises(ValueError, match="below_ceiling"):
            report.measured_toml()
    assert series.clean_peak.take_id == ids[2]
    assert series.next_peak_spl_db == pytest.approx(series.clean_peak_spl_db + 3.0, abs=0.01)
    _, first = check(folders, ids[:1])
    assert first.series[0].clean_peak is None
    assert "no step compared yet" in first.series[0].reason


def test_a_clipped_step_stops_the_clean_range_before_it_though_later_steps_compare(folders):
    ids = [
        burst_take(folders, "b1", 1, BURST_LEVELS[0]),
        clipped_copy(folders, burst_take(folders, "b2-clean", 2, BURST_LEVELS[1]), "b2"),
        burst_take(folders, "b3", 3, BURST_LEVELS[2]),
    ]

    steps, report = check(folders, ids)

    assert steps.steps[2].in_step  # measure_level_steps compared b3 with b1
    [series] = report.series
    assert [s.verdict for s in series.steps] == [BASELINE, NO_EVIDENCE, NOT_USED]
    assert "clipped" in series.steps[1].reason
    assert series.outcome == INCONCLUSIVE
    assert series.stop
    assert series.clean_peak is None
    assert report.outcome == INCONCLUSIVE
    assert report.clean_peak_spl_db is None


def test_a_clipped_top_step_leaves_the_clean_peak_at_the_step_before(folders):
    ids = [burst_take(folders, f"b{n}", n, level) for n, level in enumerate(BURST_LEVELS[:3], 1)]
    ids.append(clipped_copy(folders, burst_take(folders, "b4-clean", 4, BURST_LEVELS[3]), "b4"))

    steps, report = check(folders, ids)

    [series] = report.series
    assert [s.verdict for s in series.steps] == [BASELINE, CLEAN, CLEAN, NO_EVIDENCE]
    assert series.outcome == INCONCLUSIVE
    assert series.clean_peak.take_id == "b3"
    assert report.clean_peak_spl_db == peaks(steps)["b3"]
    assert not report.complete


def test_a_skipped_step_number_ends_the_ordered_prefix(folders):
    ids = [burst_take(folders, f"b{n}", n, BURST_LEVELS[n - 1]) for n in (1, 2, 4)]

    _, report = check(folders, ids)

    [series] = report.series
    assert [s.verdict for s in series.steps] == [BASELINE, CLEAN, NO_EVIDENCE]
    assert series.steps[2].reason == "step 4 played where step 3 was due"
    assert series.outcome == INCONCLUSIVE
    assert series.clean_peak.take_id == "b2"


def test_the_shortfall_criterion_is_the_callers(folders):
    ids = burst_series(folders, shortfall_from=3)

    _, strict = check(folders, ids, criterion=0.5)
    _, loose = check(folders, ids, criterion=2.5)

    assert strict.series[0].outcome == LIMITING
    assert loose.series[0].outcome == BELOW_CEILING
    assert [s.verdict for s in loose.series[0].steps] == [BASELINE, CLEAN, CLEAN, CLEAN]


def test_a_step_rising_more_than_its_input_is_no_evidence(folders):
    ids = [
        burst_take(folders, "b1", 1, BURST_LEVELS[0]),
        burst_take(folders, "b2", 2, BURST_LEVELS[1], gain_db=2.0),
    ]

    _, report = check(folders, ids)

    [series] = report.series
    assert series.steps[1].verdict == NO_EVIDENCE
    assert "more than its input" in series.steps[1].reason
    assert series.outcome == INCONCLUSIVE


def test_the_check_is_limiting_if_any_series_is_and_its_clean_peak_the_lowest(folders, tmp_path):
    bursts = burst_series(folders)
    noise = noise_series(folders, shortfall_from=3)
    steps, _ = check(folders, bursts + noise)
    ceiling = peaks(steps)[bursts[-1]] + 1.0

    _, report = check(folders, bursts + noise, ceiling=ceiling)

    by_name = {s.series: s for s in report.series}
    assert by_name["lc-500hz-left"].outcome == CLEAN_THROUGH_CEILING
    assert by_name["lc-tweeter-left"].outcome == LIMITING
    assert report.outcome == LIMITING
    expected = min(peaks(steps)[bursts[-1]], peaks(steps)[noise[1]])
    assert report.clean_peak_spl_db == expected
    assert report.complete

    path = write_level_check(report, tmp_path / "results" / "rig-level-check")

    assert path.name == "result.json"
    written = json.loads(path.read_text(encoding="utf-8"))
    assert written["outcome"] == LIMITING
    assert written["ceiling_spl_db"] == ceiling
    assert written["shortfall_db"] == CRITERION_DB
    assert written["measured"] == {"levels.clean_peak_spl_db": expected}
    tweeter = next(s for s in written["series"] if s["series"] == "lc-tweeter-left")
    assert tweeter["first_limiting"] == noise[2]
    assert tweeter["clean_peak"] == noise[1]
    assert [s["verdict"] for s in tweeter["steps"]] == [BASELINE, CLEAN, SHORT, NOT_USED]
    assert "first sign of limiting at step 3" in report.describe()


@pytest.mark.parametrize(
    ("ceiling", "criterion", "step"),
    [
        (math.nan, 0.5, 3.0),
        (math.inf, 0.5, 3.0),
        (90.0, 0.0, 3.0),
        (90.0, -1.0, 3.0),
        (90.0, math.nan, 3.0),
        (90.0, 0.5, 0.0),
        (90.0, 0.5, -3.0),
        (90.0, 0.5, math.inf),
        (90.0, 0.5, math.nan),
    ],
)
def test_a_bad_ceiling_criterion_or_step_is_refused(folders, ceiling, criterion, step):
    ids = burst_series(folders)[:1]
    with pytest.raises(ValueError):
        check(folders, ids, ceiling=ceiling, criterion=criterion, step=step)
