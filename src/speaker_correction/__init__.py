"""The offline system: everything that does not run while music plays (ADR 0001)."""

import importlib.metadata

from speaker_correction.alignment import align_speakers, estimate_arrival_times
from speaker_correction.loss import effort_penalty, erb_weighting, waveform_error
from speaker_correction.simulation import (
    LinearFilters,
    SpeakerDistortion,
    apply_linear,
    fit_linear,
    generate_room,
    held_out_error,
    simulate_room,
    simulated_distortion,
)
from speaker_correction.weighting import iso226_weighting

__all__ = [
    "LinearFilters",
    "SpeakerDistortion",
    "align_speakers",
    "apply_linear",
    "effort_penalty",
    "erb_weighting",
    "estimate_arrival_times",
    "fit_linear",
    "generate_room",
    "held_out_error",
    "iso226_weighting",
    "simulate_room",
    "simulated_distortion",
    "waveform_error",
]

__version__ = importlib.metadata.version("speaker-correction")
