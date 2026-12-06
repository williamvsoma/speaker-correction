"""The offline system: everything that does not run while music plays (ADR 0001)."""

import importlib.metadata

from speaker_correction.accepted_stretches import load_accepted_stretches
from speaker_correction.alignment import align_speakers, estimate_arrival_times
from speaker_correction.boost import BoostResponse, boost_response
from speaker_correction.cross_feed_constraint import constrain_cross_feed
from speaker_correction.cross_feed_measurement import measure_cross_feed
from speaker_correction.drift_check import predict_neighbour_sweeps
from speaker_correction.forward_model import fit_forward_model, predict_mics
from speaker_correction.linear_baseline import (
    fit_linear_baseline,
    select_linear_baseline,
    tune_linear_baseline,
)
from speaker_correction.log_sweep import LogSweep, generate_log_sweep
from speaker_correction.loss import (
    effort_penalty,
    erb_weighting,
    waveform_error,
    waveform_error_by_position,
)
from speaker_correction.multitone import Multitone, generate_multitone
from speaker_correction.multitone_distortion import measure_multitone_distortion
from speaker_correction.music_shaped_noise import MusicShapedNoise, generate_music_shaped_noise
from speaker_correction.pink_noise import PinkNoise, generate_pink_noise
from speaker_correction.processed_output import check_processed_output
from speaker_correction.repeat_difference import measure_repeat_difference
from speaker_correction.repeatability_floor import report_repeatability_floor
from speaker_correction.room_stretch import estimate_room_stretch
from speaker_correction.shared_target import (
    score_predictions,
    stereo_target,
    synthetic_bass_rolloff,
    take_targets,
    with_bass_rolloff,
)
from speaker_correction.simulated_scoring import score_simulated_corrector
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
from speaker_correction.sum_test_floor import estimate_sum_test_floor
from speaker_correction.sweep_spacing import check_long_take_neighbours, check_sweep_spacing
from speaker_correction.timing_tolerances import timing_tolerances
from speaker_correction.tone_burst import ToneBurst, generate_tone_burst
from speaker_correction.umik_calibration import read_umik_90_calibration
from speaker_correction.umik_phase import estimate_umik_phase
from speaker_correction.umik_take import calibrate_umik_take
from speaker_correction.weighting import iso226_weighting

__all__ = [
    "BoostResponse",
    "LinearFilters",
    "LogSweep",
    "Multitone",
    "MusicShapedNoise",
    "PinkNoise",
    "SpeakerDistortion",
    "ToneBurst",
    "align_speakers",
    "apply_linear",
    "boost_response",
    "calibrate_umik_take",
    "check_long_take_neighbours",
    "check_processed_output",
    "check_sweep_spacing",
    "constrain_cross_feed",
    "effort_penalty",
    "erb_weighting",
    "estimate_arrival_times",
    "estimate_sum_test_floor",
    "estimate_room_stretch",
    "estimate_umik_phase",
    "fit_forward_model",
    "fit_linear",
    "fit_linear_baseline",
    "generate_listening_volume",
    "generate_log_sweep",
    "generate_multitone",
    "generate_music_shaped_noise",
    "generate_pink_noise",
    "generate_simulated_takes",
    "generate_tone_burst",
    "generate_room",
    "held_out_error",
    "held_out_error_by_position",
    "iso226_weighting",
    "load_accepted_stretches",
    "measure_cross_feed",
    "measure_multitone_distortion",
    "measure_repeat_difference",
    "predict_mics",
    "predict_neighbour_sweeps",
    "read_umik_90_calibration",
    "report_repeatability_floor",
    "score_predictions",
    "score_simulated_corrector",
    "select_linear_baseline",
    "simulate_room",
    "simulated_distortion",
    "stereo_target",
    "synthetic_bass_rolloff",
    "take_targets",
    "timing_tolerances",
    "tune_linear_baseline",
    "waveform_error",
    "waveform_error_by_position",
    "with_bass_rolloff",
]

__version__ = importlib.metadata.version("speaker-correction")
