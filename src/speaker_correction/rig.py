"""Numbers from the rig (ADR 0003).

A rig issue ends by committing what it measured to `rig/measured.toml`. Code
reads each number by key, so a key the rig has yet to supply fails with an
error that names the key and the file, never with a guessed value.
"""

import tomllib
from pathlib import Path
from typing import Any

MEASURED_PATH = Path(__file__).resolve().parents[2] / "rig" / "measured.toml"


class MissingMeasurement(LookupError):
    """The measured-values file has no such key: its rig issue has yet to commit it."""

    def __init__(self, key: str, path: Path):
        self.key = key
        self.path = path
        super().__init__(
            f"{path} has no measured key {key!r}: the rig issue that measures it "
            "has yet to commit it (ADR 0003)"
        )


def read_measured(key: str, path: Path = MEASURED_PATH) -> Any:
    """The value under `key` in the measured-values file.

    A key in a TOML table is named with dots, as in `levels.listening_spl_db`.
    Raises `MissingMeasurement` when the file does not hold the key.
    """
    with Path(path).open("rb") as file:
        value: Any = tomllib.load(file)
    for part in key.split("."):
        if not isinstance(value, dict) or part not in value:
            raise MissingMeasurement(key, Path(path))
        value = value[part]
    return value
