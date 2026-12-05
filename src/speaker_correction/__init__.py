"""The offline system: everything that does not run while music plays (ADR 0001)."""

import importlib.metadata

from speaker_correction.simulation import fit_linear, held_out_error, simulate_room

__all__ = ["fit_linear", "held_out_error", "simulate_room"]

__version__ = importlib.metadata.version("speaker-correction")
