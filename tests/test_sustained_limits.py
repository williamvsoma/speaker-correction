"""The pre-check takes its four sustained limits from `rig/measured.toml` once
William has measured them on his music (Q-24), and the agreed starting values
until then (P-28). Loading or checking never writes the file (ADR 0003, Q-22).
Nothing here plays or records."""

import math
from pathlib import Path

import numpy
import pytest
import soundfile

from speaker_correction import precheck as precheck_module
from speaker_correction.precheck import (
    STARTING_SUSTAINED_LIMITS,
    TWEETER_FAST_LIMIT_DBFS,
    TWEETER_SLOW_LIMIT_DBFS,
    WOOFER_FAST_LIMIT_DBFS,
    WOOFER_SLOW_LIMIT_DBFS,
    SustainedLimits,
    load_sustained_limits,
    main,
    precheck,
    precheck_file,
)
from speaker_correction.rig import MEASURED_PATH, MissingMeasurement
from speaker_correction.sustained import SustainedLevels, SustainedMeasurement, SustainedState

SAMPLE_RATE = 48000

KEYS = (
    "sustained_limits.woofer_fast_dbfs",
    "sustained_limits.woofer_slow_dbfs",
    "sustained_limits.tweeter_fast_dbfs",
    "sustained_limits.tweeter_slow_dbfs",
)

MEASURED = """\
[levels]
listening_spl_db = 78.0

[sustained_limits]
woofer_fast_dbfs = -8.0
woofer_slow_dbfs = -12.0
tweeter_fast_dbfs = -20.0
tweeter_slow_dbfs = -25.5
"""


def write_measured(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "measured.toml"
    path.write_text(text, encoding="utf-8")
    return path


def without(text: str, key: str) -> str:
    name = key.split(".")[1]
    return "".join(line for line in text.splitlines(keepends=True) if not line.startswith(name))


def tone(level_dbfs: float, frequency: float, seconds: float) -> numpy.ndarray:
    t = numpy.arange(round(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    return math.sqrt(2 * 10 ** (level_dbfs / 10)) * numpy.sin(2 * numpy.pi * frequency * t)


def test_the_starting_limits_are_the_four_agreed_values():
    assert STARTING_SUSTAINED_LIMITS == SustainedLimits(
        woofer_fast=-11.0, woofer_slow=-14.0, tweeter_fast=-24.0, tweeter_slow=-27.0
    )
    assert STARTING_SUSTAINED_LIMITS == SustainedLimits(
        woofer_fast=WOOFER_FAST_LIMIT_DBFS,
        woofer_slow=WOOFER_SLOW_LIMIT_DBFS,
        tweeter_fast=TWEETER_FAST_LIMIT_DBFS,
        tweeter_slow=TWEETER_SLOW_LIMIT_DBFS,
    )


@pytest.mark.parametrize("text", ["", "[levels]\nlistening_spl_db = 78.0\n"])
def test_with_no_sustained_limits_table_the_loader_supplies_the_starting_values(tmp_path, text):
    path = write_measured(tmp_path, text)

    assert load_sustained_limits(path) == STARTING_SUSTAINED_LIMITS


def test_the_committed_file_is_the_default_and_gives_limits():
    # Before Q-24 it gives the starting values, after it William's four.
    assert load_sustained_limits() == load_sustained_limits(MEASURED_PATH)


def test_measured_limits_are_read_from_the_four_keys(tmp_path):
    path = write_measured(tmp_path, MEASURED)

    assert load_sustained_limits(path) == SustainedLimits(
        woofer_fast=-8.0, woofer_slow=-12.0, tweeter_fast=-20.0, tweeter_slow=-25.5
    )


def test_a_whole_number_of_decibels_is_read_as_a_float(tmp_path):
    path = write_measured(tmp_path, MEASURED.replace("-8.0", "-8"))

    limits = load_sustained_limits(path)

    assert limits.woofer_fast == -8.0
    assert type(limits.woofer_fast) is float


@pytest.mark.parametrize("key", KEYS)
def test_a_table_missing_one_of_the_four_names_the_missing_key(tmp_path, key):
    path = write_measured(tmp_path, without(MEASURED, key))

    with pytest.raises(MissingMeasurement) as raised:
        load_sustained_limits(path)

    assert raised.value.key == key
    assert key in str(raised.value)
    assert str(path) in str(raised.value)


def test_an_empty_table_names_the_first_missing_key(tmp_path):
    path = write_measured(tmp_path, "[sustained_limits]\n")

    with pytest.raises(MissingMeasurement, match="sustained_limits.woofer_fast_dbfs"):
        load_sustained_limits(path)


def test_sustained_limits_that_are_not_a_table_are_refused(tmp_path):
    path = write_measured(tmp_path, "sustained_limits = -14.0\n")

    with pytest.raises(ValueError, match="sustained_limits"):
        load_sustained_limits(path)


@pytest.mark.parametrize("value", ['"-8.0"', "true", "nan", "inf", "-inf", "[-8.0]"])
def test_a_limit_that_is_not_a_finite_number_of_decibels_is_refused(tmp_path, value):
    path = write_measured(tmp_path, MEASURED.replace("-8.0", value))

    with pytest.raises(ValueError, match="sustained_limits.woofer_fast_dbfs"):
        load_sustained_limits(path)


def test_a_key_the_loader_does_not_know_is_refused(tmp_path):
    # A misspelt key would otherwise sit unread beside the four.
    path = write_measured(tmp_path, MEASURED + "tweeter_fast_dbs = -10.0\n")

    with pytest.raises(ValueError, match="sustained_limits.tweeter_fast_dbs"):
        load_sustained_limits(path)


def test_loading_leaves_the_file_unchanged(tmp_path):
    path = write_measured(tmp_path, MEASURED)
    before = path.read_bytes()

    load_sustained_limits(path)

    assert path.read_bytes() == before


def test_limits_cannot_be_changed_once_loaded(tmp_path):
    limits = load_sustained_limits(write_measured(tmp_path, MEASURED))

    with pytest.raises(AttributeError):
        limits.woofer_fast = 0.0  # type: ignore[misc]


# A 6 s bass tone at -9.5 dBFS: its fast average settles at -9.5, its slow one
# stays near -15.6. Over the starting woofer fast limit (-11) by 1.5 dB; within
# the measured -8.0.
BASS = tone(-9.5, 100, 6)
# A 6 s 15 kHz tone at -22 dBFS: over the starting tweeter fast limit (-24) by
# 2 dB; within the measured -20.0.
HIGH = tone(-22.0, 15000, 6)


def test_measured_limits_drive_the_comparison(tmp_path):
    measured = load_sustained_limits(write_measured(tmp_path, MEASURED))

    assert [f.limit for f in precheck(BASS, SAMPLE_RATE, STARTING_SUSTAINED_LIMITS).failures] == [
        "woofer fast average"
    ]
    assert [f.limit for f in precheck(HIGH, SAMPLE_RATE, STARTING_SUSTAINED_LIMITS).failures] == [
        "tweeter fast average"
    ]
    assert precheck(BASS, SAMPLE_RATE, measured).plays
    assert precheck(HIGH, SAMPLE_RATE, measured).plays


def test_a_stricter_measured_limit_refuses_what_the_starting_one_lets_play(tmp_path):
    # 6 s at -13 dBFS: within every starting limit; the measured woofer fast limit
    # of -14 refuses it by 1 dB.
    samples = tone(-13.0, 100, 6)
    stricter = MEASURED.replace("woofer_fast_dbfs = -8.0", "woofer_fast_dbfs = -14.0")
    path = write_measured(tmp_path, stricter)

    assert precheck(samples, SAMPLE_RATE, STARTING_SUSTAINED_LIMITS).plays
    [failure] = precheck(samples, SAMPLE_RATE, load_sustained_limits(path)).failures
    assert failure.limit == "woofer fast average"
    assert failure.excess_db == pytest.approx(1.0, abs=0.05)


@pytest.mark.parametrize(
    "field, name",
    [
        ("woofer_fast", "woofer fast average"),
        ("woofer_slow", "woofer slow average"),
        ("tweeter_fast", "tweeter fast average"),
        ("tweeter_slow", "tweeter slow average"),
    ],
)
def test_each_supplied_limit_is_the_one_compared(monkeypatch, field, name):
    levels = SustainedLevels(
        woofer_fast=-30.0, woofer_slow=-30.0, tweeter_fast=-30.0, tweeter_slow=-30.0
    )
    monkeypatch.setattr(
        precheck_module,
        "measure_sustained",
        lambda _, rate, __: SustainedMeasurement(levels, SustainedState.cold(rate)),
    )
    limits = SustainedLimits(
        woofer_fast=-29.0, woofer_slow=-29.0, tweeter_fast=-29.0, tweeter_slow=-29.0
    )
    stricter = SustainedLimits(**{**limits.__dict__, field: -31.0})

    assert precheck(BASS, SAMPLE_RATE, limits).plays
    [failure] = precheck(BASS, SAMPLE_RATE, stricter).failures
    assert failure.limit == name
    assert failure.excess_db == pytest.approx(1.0)


def test_with_no_limits_supplied_the_check_loads_them_from_the_rig_file(monkeypatch, tmp_path):
    path = write_measured(tmp_path, MEASURED)
    monkeypatch.setattr(precheck_module, "MEASURED_PATH", path)

    assert precheck(BASS, SAMPLE_RATE).plays
    assert precheck_file(write_wav(tmp_path, BASS)).plays


def write_wav(tmp_path: Path, samples: numpy.ndarray) -> Path:
    path = tmp_path / "bass.wav"
    soundfile.write(path, samples, SAMPLE_RATE, subtype="FLOAT")
    return path


def test_checking_a_signal_leaves_the_supplied_limits_and_the_file_unchanged(tmp_path):
    path = write_measured(tmp_path, MEASURED)
    before = path.read_bytes()
    limits = load_sustained_limits(path)
    copy = SustainedLimits(**limits.__dict__)

    precheck(BASS, SAMPLE_RATE, limits)
    precheck(tone(0.0, 100, 1), SAMPLE_RATE, limits)  # refused, at full scale peak + 3 dB

    assert limits == copy
    assert path.read_bytes() == before


def test_the_command_takes_a_measured_file(tmp_path, capsys):
    wav = write_wav(tmp_path, BASS)
    path = write_measured(tmp_path, MEASURED)

    starting = tmp_path / "starting"
    starting.mkdir()

    assert main(["--measured", str(path), str(wav)]) == 0
    assert main(["--measured", str(write_measured(starting, "")), str(wav)]) == 1
    assert "woofer fast average exceeds its limit by 1.5" in capsys.readouterr().out


def test_the_command_refuses_to_judge_against_an_incomplete_table(tmp_path, capsys):
    wav = write_wav(tmp_path, BASS)
    path = write_measured(tmp_path, without(MEASURED, "sustained_limits.tweeter_slow_dbfs"))

    with pytest.raises(SystemExit) as exited:
        main(["--measured", str(path), str(wav)])

    assert exited.value.code == 2
    assert "sustained_limits.tweeter_slow_dbfs" in capsys.readouterr().err


def test_the_command_refuses_to_judge_without_the_measured_file(tmp_path, capsys):
    wav = write_wav(tmp_path, BASS)
    missing = tmp_path / "missing.toml"

    with pytest.raises(SystemExit) as exited:
        main(["--measured", str(missing), str(wav)])

    assert exited.value.code == 2
    assert str(missing) in capsys.readouterr().err
