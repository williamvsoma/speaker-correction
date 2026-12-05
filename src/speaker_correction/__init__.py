"""The offline system: everything that does not run while music plays (ADR 0001)."""

import importlib.metadata

from speaker_correction.loss import effort_penalty, waveform_error
from speaker_correction.simulation import fit_linear, held_out_error, simulate_room

__all__ = [
    "effort_penalty",
    "fit_linear",
    "held_out_error",
    "simulate_room",
    "waveform_error",
]

__version__ = importlib.metadata.version("speaker-correction")
