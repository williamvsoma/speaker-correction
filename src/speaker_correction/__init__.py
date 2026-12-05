"""The offline system: everything that does not run while music plays (ADR 0001)."""

import importlib.metadata

from speaker_correction.alignment import align_speakers, estimate_arrival_times
from speaker_correction.boost import BoostResponse, boost_response
from speaker_correction.cross_feed_constraint import constrain_cross_feed
from speaker_correction.forward_model import fit_forward_model, predict_mics
from speaker_correction.linear_baseline import (
    fit_linear_baseline,
    select_linear_baseline,
    tune_linear_baseline,
)
from speaker_correction.loss import (
    effort_penalty,
    erb_weighting,
    waveform_error,
    waveform_error_by_position,
)
from speaker_correction.repeat_difference import measure_repeat_difference
from speaker_correction.shared_target import (
    score_predictions,
    stereo_target,
    synthetic_bass_rolloff,
    take_targets,
    with_bass_rolloff,
)
from speaker_correction.simulated_takes import generate_simulated_takes
from speaker_correction.simulation import (
    LinearFilters,
    SpeakerDistortion,
    apply_linear,
    fit_linear,
    generate_listening_volume,
    generate_room,
    held_out_error,
    held_out_error_by_position,
    simulate_room,
    simulated_distortion,
)
from speaker_correction.umik_calibration import read_umik_90_calibration
from speaker_correction.umik_phase import estimate_umik_phase
from speaker_correction.umik_take import calibrate_umik_take
from speaker_correction.weighting import iso226_weighting

__all__ = [
    "BoostResponse",
    "LinearFilters",
    "SpeakerDistortion",
    "align_speakers",
    "apply_linear",
    "boost_response",
    "calibrate_umik_take",
    "constrain_cross_feed",
    "effort_penalty",
    "erb_weighting",
    "estimate_arrival_times",
    "estimate_umik_phase",
    "fit_forward_model",
    "fit_linear",
    "fit_linear_baseline",
    "generate_listening_volume",
    "generate_simulated_takes",
    "generate_room",
    "held_out_error",
    "held_out_error_by_position",
    "iso226_weighting",
    "measure_repeat_difference",
    "predict_mics",
    "read_umik_90_calibration",
    "score_predictions",
    "select_linear_baseline",
    "simulate_room",
    "simulated_distortion",
    "stereo_target",
    "synthetic_bass_rolloff",
    "take_targets",
    "tune_linear_baseline",
    "waveform_error",
    "waveform_error_by_position",
    "with_bass_rolloff",
]

__version__ = importlib.metadata.version("speaker-correction")
