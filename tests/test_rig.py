"""Numbers from the rig are read from rig/measured.toml by key (ADR 0003)."""

import tomllib
from pathlib import Path

import pytest

from speaker_correction.rig import MEASURED_PATH, MissingMeasurement, read_measured


def write_measured(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "measured.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_a_top_level_key_is_read_from_the_file(tmp_path):
    path = write_measured(tmp_path, "repeatability_floor_db = -42.5\n")

    assert read_measured("repeatability_floor_db", path) == -42.5


def test_a_key_in_a_table_is_read_by_its_dotted_name(tmp_path):
    path = write_measured(tmp_path, "[levels]\nlistening_spl_db = 78.0\n")

    assert read_measured("levels.listening_spl_db", path) == 78.0


def test_a_missing_key_names_the_key_and_the_file(tmp_path):
    path = write_measured(tmp_path, "[levels]\nlistening_spl_db = 78.0\n")

    with pytest.raises(MissingMeasurement) as raised:
        read_measured("levels.ceiling_dbfs", path)

    message = str(raised.value)
    assert "levels.ceiling_dbfs" in message
    assert str(path) in message
    assert raised.value.key == "levels.ceiling_dbfs"
    assert raised.value.path == path


def test_a_key_below_a_value_that_is_not_a_table_is_missing(tmp_path):
    path = write_measured(tmp_path, "levels = 3\n")

    with pytest.raises(MissingMeasurement, match="levels.listening_spl_db"):
        read_measured("levels.listening_spl_db", path)


def test_the_committed_file_is_valid_toml_and_the_default_for_the_reader():
    assert MEASURED_PATH.name == "measured.toml"
    assert MEASURED_PATH.parent.name == "rig"
    with MEASURED_PATH.open("rb") as file:
        tomllib.load(file)

    with pytest.raises(MissingMeasurement, match="no.such.key"):
        read_measured("no.such.key")
