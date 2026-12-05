"""The offline system: everything that does not run while music plays (ADR 0001)."""

import importlib.metadata

from speaker_correction.loss import waveform_error
from speaker_correction.simulation import fit_linear, held_out_error, simulate_room
from speaker_correction.weighting import iso226_weighting

__all__ = ["fit_linear", "held_out_error", "iso226_weighting", "simulate_room", "waveform_error"]

__version__ = importlib.metadata.version("speaker-correction")
