"""The repeatability floor over minutes, an hour, a day and a mic remount
(measurement.md, P-34, Q-15, A-03, A-10).

Every take is generated and listed in a temporary take manifest. Its calibrated
pressure is built directly as a `CalibratedUmikTake` on the playback grid and
the pairs go through `measure_repeat_difference`, as recorded takes would.

The reference take holds a 250 Hz and a 2 kHz sine at 0.2 Pa peak, whole-cycle
over the interval. A repeat adds a 300 Hz sine in the low band and a 2.4 kHz
sine in the high band, so each band's residual relative to the reference is
exactly 20 log10(amplitude / 0.2). The planted residual (dB) is the band's
base, plus the drive level's step, plus the interval's step; the second pair of
a cell sits 1 dB lower. The cell (L-14, day) is never recorded. One pair at
L-26 over minutes is a remount (mount 1 -> mount 2), 3 dB above the same-mount
pairs.
"""

import json
import math
import tomllib
from datetime import datetime, timedelta

import numpy as np
import pytest

from speaker_correction import measure_repeat_difference, report_repeatability_floor
from speaker_correction.repeatability_floor import (
    EXCEEDS,
    UNASSESSED,
    WITHIN,
    Allowance,
    interval_of,
    write_repeatability_floor,
)
from speaker_correction.rig import read_measured
from speaker_correction.takes import MicInput, write_take
from speaker_correction.umik_take import CalibratedUmikTake

RATE = 48000
FRAMES = 24000
LOW = (176.77669529663686, 353.5533905932738)
HIGH = (1414.213562373095, 2828.42712474619)
BANDS = (LOW, HIGH)
REFERENCE_PEAK = 0.2
BASE_DB = {LOW: -50.0, HIGH: -40.0}
LEVEL_DB = {"L-26": 0.0, "L-14": 6.0}
INTERVAL_DB = {"minutes": 0.0, "hour": 5.0, "day": 10.0}
GAP_S = {"minutes": 300.0, "hour": 3700.0, "day": 86000.0}
REMOUNT_DB = 3.0
START = datetime(2026, 12, 5, 9, 0, 0)


def planted(band, level, interval, k=0):
    return BASE_DB[band] + LEVEL_DB[level] + INTERVAL_DB[interval] - k


def record(root, take_id, *, level, mount="mount 1", day="2026-12-05"):
    write_take(
        take_id,
        position="T0",
        level=level,
        day=day,
        stimulus="multitone",
        portion="training",
        capture={"session": "s1", "gain": "18 dB", "mount": mount},
        inputs=[
            MicInput(
                role="measurement",
                mic="UMIK-1 serial 7012345",
                samples=np.zeros((16, 1), dtype=np.int16),
                sample_rate=RATE,
                timing={"clock": "usb"},
            )
        ],
        manifest=root / "rig" / "takes.toml",
        data_folder=root / "data",
    )


def sine(f, peak):
    n = np.arange(FRAMES)
    return peak * np.sin(2 * np.pi * f * n / RATE + 0.4)


def pressure(take_id, samples):
    return CalibratedUmikTake(
        take_id=take_id,
        role="measurement",
        samples=np.asarray(samples, dtype=float).reshape(FRAMES, 1),
        sample_rate=RATE,
        units="Pa",
        pa_per_full_scale=13.2,
        grid="playback",
        usable_span=(0, FRAMES),
        correction_band_hz=(100.0, 10008.4),
        sensitivity_db=-1.378,
        estimate=None,
    )


REFERENCE = sine(250.0, REFERENCE_PEAK) + sine(2000.0, REFERENCE_PEAK)


class Rig:
    """Generated takes in a temporary manifest, with their start times."""

    def __init__(self, root):
        self.root = root
        (root / "rig").mkdir()
        self.manifest = root / "rig" / "takes.toml"
        self.manifest.write_text("# test manifest\n", encoding="utf-8")
        self.started = {}
        self.differences = []
        self.takes = []
        self.clock = START

    def pair(self, name, *, level, gap_s, low_db, high_db, mount="mount 1", repeat_level=None):
        a, b = f"{name}-a", f"{name}-b"
        start, stop = self.clock, self.clock + timedelta(seconds=gap_s)
        record(self.root, a, level=level, day=start.date().isoformat())
        record(self.root, b, level=repeat_level or level, mount=mount,
               day=stop.date().isoformat())
        self.started[a] = start.isoformat()
        self.started[b] = stop.isoformat()
        self.clock += timedelta(days=3)
        residual = sine(300.0, REFERENCE_PEAK * 10 ** (low_db / 20)) + sine(
            2400.0, REFERENCE_PEAK * 10 ** (high_db / 20)
        )
        takes = (pressure(a, REFERENCE), pressure(b, REFERENCE + residual))
        difference = measure_repeat_difference(*takes, bands=BANDS, manifest=self.manifest)
        self.takes.append(takes)
        self.differences.append(difference)
        return a, b


@pytest.fixture
def rig(tmp_path):
    rig = Rig(tmp_path)
    for level in LEVEL_DB:
        for interval in INTERVAL_DB:
            if (level, interval) == ("L-14", "day"):
                continue
            for k in range(2):
                rig.pair(
                    f"{level}-{interval}-{k}",
                    level=level,
                    gap_s=GAP_S[interval] + 7 * k,
                    low_db=planted(LOW, level, interval, k),
                    high_db=planted(HIGH, level, interval, k),
                )
    rig.remount = rig.pair(
        "remount",
        level="L-26",
        gap_s=900.0,
        low_db=planted(LOW, "L-26", "minutes") + REMOUNT_DB,
        high_db=planted(HIGH, "L-26", "minutes") + REMOUNT_DB,
        mount="mount 2",
    )
    return rig


ALLOWANCES = (Allowance(HIGH[0], HIGH[1], "L-26", -32.0),)


def report(rig, **changes):
    options = dict(started=rig.started, remount=rig.remount, allowances=ALLOWANCES)
    options.update(changes)
    return report_repeatability_floor(rig.differences, **options)


def test_each_band_level_and_interval_has_its_own_row(rig):
    result = report(rig)
    assert result.units == "Pa"
    assert not result.excluded
    for band in BANDS:
        for level in LEVEL_DB:
            for interval in INTERVAL_DB:
                row = result.row(band, level, interval)
                if (level, interval) == ("L-14", "day"):
                    assert row is None
                    continue
                assert row.count == 2
                assert row.remount is False
                assert row.relative_db_max == pytest.approx(
                    planted(band, level, interval), abs=1e-9
                )
                assert row.floor_db == row.relative_db_max
                assert row.relative_db_min == pytest.approx(
                    planted(band, level, interval, 1), abs=1e-9
                )
                assert row.relative_db_median == pytest.approx(
                    planted(band, level, interval, 0.5), abs=1e-9
                )
                expected = 10 * math.log10(
                    (10 ** (planted(band, level, interval) / 10)
                     + 10 ** (planted(band, level, interval, 1) / 10)) / 2
                )
                assert row.relative_db_power_mean == pytest.approx(expected, abs=1e-9)
                top = REFERENCE_PEAK * 10 ** (planted(band, level, interval) / 20) / np.sqrt(2)
                assert row.residual_rms_max == pytest.approx(top, rel=1e-9)
                names = [(p.reference, p.repeat) for p in row.pairs]
                assert names == [
                    (f"{level}-{interval}-{k}-a", f"{level}-{interval}-{k}-b") for k in range(2)
                ]
                gap = GAP_S[interval]
                assert row.gap_s_range == (gap, gap + 7)
                assert row.supported


def test_the_remount_is_its_own_row_and_comparison(rig):
    result = report(rig)
    for band in BANDS:
        row = result.row(band, "L-26", "minutes", remount=True)
        assert row.count == 1
        assert [(p.reference, p.repeat, p.gap_s) for p in row.pairs] == [
            ("remount-a", "remount-b", 900.0)
        ]
        assert row.floor_db == pytest.approx(
            planted(band, "L-26", "minutes") + REMOUNT_DB, abs=1e-9
        )
    comparison = result.remount
    assert result.remount_missing is None
    pair = comparison.pair
    assert (pair.reference, pair.repeat) == ("remount-a", "remount-b")
    assert (pair.reference_mount, pair.repeat_mount) == ("mount 1", "mount 2")
    assert pair.interval == "minutes" and pair.gap_s == 900.0 and pair.level == "L-26"
    low, high = comparison.bands
    assert low.above_same_mount_db == pytest.approx(REMOUNT_DB, abs=1e-9)
    assert high.above_same_mount_db == pytest.approx(REMOUNT_DB, abs=1e-9)
    assert low.verdict == UNASSESSED
    # -40 + 3 = -37 dB against -32: within.
    assert high.verdict == WITHIN


def test_the_unrecorded_cell_is_missing(rig):
    result = report(rig)
    missing = {((m.low_hz, m.high_hz), m.level, m.interval, m.remount) for m in result.missing}
    assert missing == {(LOW, "L-14", "day", False), (HIGH, "L-14", "day", False)}


def test_a_floor_above_the_allowance_exceeds_it(rig):
    result = report(rig)
    verdicts = {
        interval: result.row(HIGH, "L-26", interval).verdict for interval in INTERVAL_DB
    }
    # -40, -35 and -30 dB against -32 dB.
    assert verdicts == {"minutes": WITHIN, "hour": WITHIN, "day": EXCEEDS}
    assert result.row(HIGH, "L-26", "day").allowance_db == -32.0
    for row in result.rows:
        if (row.low_hz, row.high_hz, row.level) != (*HIGH, "L-26"):
            assert row.verdict == UNASSESSED and row.allowance_db is None


def test_result_json_and_measured_rows(rig, tmp_path):
    result = report(rig)
    path = write_repeatability_floor(result, tmp_path / "results" / "rig-repeatability")
    data = json.loads(path.read_text(encoding="utf-8"))
    assert path.name == "result.json"
    assert data["units"] == "Pa"
    assert len(data["pairs"]) == 11
    assert len(data["rows"]) == 2 * 5 + 2
    day = next(
        r for r in data["rows"]
        if r["level"] == "L-26" and r["interval"] == "day" and r["low_hz"] > 1000
    )
    assert day["take_ids"] == [["L-26-day-0-a", "L-26-day-0-b"], ["L-26-day-1-a", "L-26-day-1-b"]]
    assert day["gap_s"] == {"lowest": 86000.0, "highest": 86007.0}
    assert day["floor_db"] == -30.0 and day["verdict"] == "exceeds"
    assert data["remount"]["pair"]["mount"] == {"reference": "mount 1", "repeat": "mount 2"}
    assert data["remount"]["pair"]["started"]["reference"] == rig.started["remount-a"]
    assert {(m["level"], m["interval"]) for m in data["missing"]} == {("L-14", "day")}
    rows = data["measured"]["repeatability.floor"]
    assert len(rows) == 12

    measured = tmp_path / "measured.toml"
    measured.write_text(result.measured_toml(), encoding="utf-8")
    tomllib.loads(measured.read_text(encoding="utf-8"))
    floor = read_measured("repeatability.floor", measured)
    assert floor == result.measured_rows() == rows
    first = floor[0]
    assert set(first) == {
        "low_hz", "high_hz", "level", "interval", "remount", "pairs", "floor_db", "power_mean_db"
    }
    assert {(r["interval"], r["remount"]) for r in floor} == {
        ("minutes", False), ("hour", False), ("day", False), ("minutes", True)
    }


def test_pairs_that_cannot_be_placed_are_excluded_with_reasons(rig):
    a, b = rig.pair("other-level", level="L-26", repeat_level="L-14", gap_s=60,
                    low_db=-50, high_db=-40)
    c, d = rig.pair("six-hours", level="L-26", gap_s=6 * 3600, low_db=-50, high_db=-40)
    e, f = rig.pair("untimed", level="L-26", gap_s=60, low_db=-50, high_db=-40)
    del rig.started[f]
    result = report(rig)
    reasons = {(x.reference, x.repeat): " ".join(x.reasons) for x in result.excluded}
    assert "drive level differs" in reasons[(a, b)]
    assert "21600 s falls in no interval" in reasons[(c, d)]
    assert f"no start time for take {f!r}" in reasons[(e, f)]
    assert len(result.pairs) == 11
    assert "excluded" in result.describe()


def test_the_remount_is_missing_unless_designated_and_a_remount(rig):
    assert "no remount comparison was designated" in report(rig, remount=None).remount_missing
    same = report(rig, remount=("L-26-minutes-0-a", "L-26-minutes-0-b"))
    assert same.remount is None and "on one mounting" in same.remount_missing
    absent = report(rig, remount=("x", "y"))
    assert "not among the pairs" in absent.remount_missing
    assert json.loads(json.dumps(absent.result()))["remount"] is None


def test_intervals_by_gap():
    assert interval_of(0) == "minutes"
    assert interval_of(1800) == "minutes"
    assert interval_of(1801) == "hour"
    assert interval_of(3 * 3600) == "hour"
    assert interval_of(5 * 3600) is None
    assert interval_of(12 * 3600) == "day"
    assert interval_of(48 * 3600 + 1) is None


def test_pairs_in_other_units_are_refused(rig):
    a, b = "u-a", "u-b"
    record(rig.root, a, level="L-26")
    record(rig.root, b, level="L-26")
    ref = pressure(a, REFERENCE)
    rep = pressure(b, REFERENCE)
    relative = [
        CalibratedUmikTake(**{**vars(t), "units": "relative", "pa_per_full_scale": None})
        for t in (ref, rep)
    ]
    rig.differences.append(
        measure_repeat_difference(*relative, bands=BANDS, manifest=rig.manifest)
    )
    rig.started[a] = rig.started[b] = START.isoformat()
    with pytest.raises(ValueError, match="relative"):
        report(rig)


def test_an_allowance_at_a_level_with_no_pairs_reports_its_cells_missing(rig):
    allowance = Allowance(HIGH[0], HIGH[1], "L-8", -30.0)
    result = report(rig, allowances=(*ALLOWANCES, allowance))
    missing = {((m.low_hz, m.high_hz), m.level, m.interval, m.remount) for m in result.missing}
    assert missing == {
        (LOW, "L-14", "day", False),
        (HIGH, "L-14", "day", False),
        *((HIGH, "L-8", interval, False) for interval in INTERVAL_DB),
    }
    assert not any(r.level == "L-8" for r in result.rows)


def test_a_pair_given_twice_is_counted_once(rig):
    result = report_repeatability_floor(
        rig.differences + rig.differences[:1],
        started=rig.started,
        remount=rig.remount,
        allowances=ALLOWANCES,
    )
    first = rig.differences[0]
    key = (first.reference.take_id, first.repeat.take_id)
    assert len(result.pairs) == 11
    assert [(p.reference, p.repeat) for p in result.pairs].count(key) == 1
    assert result.row(LOW, first.reference.level, "minutes").count == 2
    assert [(e.reference, e.repeat, e.reasons) for e in result.excluded] == [
        (*key, (f"pair already given (as {key[0]} -> {key[1]})",))
    ]


def test_a_pair_given_again_swapped_is_counted_once(rig):
    reference, repeat = rig.takes[0]
    swapped = measure_repeat_difference(repeat, reference, bands=BANDS, manifest=rig.manifest)
    result = report_repeatability_floor(
        rig.differences + [swapped],
        started=rig.started,
        remount=rig.remount,
        allowances=ALLOWANCES,
    )
    first = rig.differences[0]
    a, b = first.reference.take_id, first.repeat.take_id
    assert len(result.pairs) == 11
    assert result.row(LOW, first.reference.level, "minutes").count == 2
    assert result.row(HIGH, first.reference.level, "minutes").count == 2
    assert [(e.reference, e.repeat, e.reasons) for e in result.excluded] == [
        (b, a, (f"pair already given (as {a} -> {b})",))
    ]


def test_the_remount_designated_swapped_is_found(rig):
    a, b = rig.remount
    result = report(rig, remount=(b, a))
    assert result.remount_missing is None
    assert (result.remount.pair.reference, result.remount.pair.repeat) == (a, b)


def test_a_start_time_off_its_recorded_day_is_excluded(rig):
    a, b = rig.pair("late", level="L-26", gap_s=60, low_db=-50, high_db=-40)
    recorded = datetime.fromisoformat(rig.started[b]).date().isoformat()
    moved = datetime.fromisoformat(rig.started[b]) + timedelta(days=1)
    rig.started[b] = moved.isoformat()
    result = report(rig)
    reasons = {(x.reference, x.repeat): x.reasons for x in result.excluded}
    assert reasons[(a, b)] == (
        f"start time {moved.isoformat()} of take {b!r} is not on its recorded day {recorded}",
    )
    assert len(result.pairs) == 11
