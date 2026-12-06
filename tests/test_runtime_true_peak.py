"""The true-peak pre-check on the live block path (P-35, P-27) and its reference
for the Rust corrector, runtime/reference/precheck/true-peak/: Python's true
peak and verdict for each channel of a safe signal, a sample overshoot, an
intersample overshoot that spans a block boundary and a loud tone refused
where a cut would ring above full scale. Generated signals only. The three
overshoot scenarios fail the pre-check by design; nothing here plays."""

import json
from pathlib import Path

import numpy
import pytest

from speaker_correction.cli import main
from speaker_correction.precheck import FULL_SCALE, precheck
from speaker_correction.runtime_true_peak import (
    BOUNDARY,
    COMMITTED,
    DELAY,
    FILES,
    PEAK_TOLERANCE,
    SCENARIOS,
    TAIL,
    VERDICT_MARGIN,
    cut_peaks,
    first_refused_frame,
    generate_scenario,
    interval_peaks,
    read_true_peak_reference,
    streamed_true_peak,
    write_true_peak_reference,
)
from speaker_correction.simulation import SAMPLE_RATE
from speaker_correction.true_peak import HALF_LENGTH, true_peak

ROOT = Path(__file__).resolve().parents[1]
STALE = "is stale: regenerate it with `uv run speaker-correction runtime-reference`"
VERDICTS = {
    "safe": ("plays", "plays"),
    "sample-overshoot": ("plays", "refused"),
    "intersample-overshoot": ("refused", "plays"),
    "loud-tone-overshoot": ("refused", "plays"),
}
CUT_PARTITIONS = [[1], [7], [64], [256], [1000, 3], [1, 63, 240, 997]]


def loud_tone(frames: int, rise: int) -> numpy.ndarray:
    """A low tone of 0.95 that rises over `rise` frames: loud enough that a
    hard cut at one of its crests rings above full scale."""
    n = numpy.arange(frames)
    return 0.95 * numpy.cos(numpy.pi * 0.02 * n + 0.2856) * numpy.clip(n / rise, 0, 1) ** 2


def checked_output(signal: numpy.ndarray, passed: int) -> numpy.ndarray:
    """What the check lets out of `signal`, without its hold: the frames that
    passed, then silence."""
    output = numpy.array(signal, dtype=numpy.float64)
    output[:, passed:] = 0.0
    return output


@pytest.fixture(scope="module")
def committed():
    return read_true_peak_reference(COMMITTED)


def test_the_committed_reference_is_what_the_generator_writes(tmp_path):
    write_true_peak_reference(tmp_path)

    assert COMMITTED == ROOT / "runtime" / "reference" / "precheck" / "true-peak"
    for name in FILES:
        assert (COMMITTED / name).read_bytes() == (tmp_path / name).read_bytes(), (
            f"runtime/reference/precheck/true-peak/{name} {STALE}"
        )
    assert sorted(path.name for path in COMMITTED.iterdir()) == sorted([*FILES, "README.md"])


def test_the_command_writes_the_true_peak_reference(tmp_path, capsys):
    assert main(["runtime-reference", "--output-dir", str(tmp_path)]) == 0

    folder = tmp_path / "precheck" / "true-peak"
    assert sorted(path.name for path in folder.iterdir()) == sorted(FILES)
    assert str(folder) in capsys.readouterr().out


def test_each_scenario_records_python_peak_and_verdict_per_channel(committed):
    metadata = committed.metadata
    assert metadata["delay"] == DELAY == HALF_LENGTH
    assert metadata["tail"] == TAIL == 2 * HALF_LENGTH
    assert metadata["peak_tolerance"] == PEAK_TOLERANCE
    assert list(metadata["scenarios"]) == list(SCENARIOS)
    for name, signal in committed.inputs.items():
        recorded = metadata["scenarios"][name]
        for channel, entry in enumerate(recorded["channels"]):
            peak = true_peak(signal[channel])
            assert entry["true_peak"] == pytest.approx(peak, abs=1e-12)
            assert entry["sample_peak"] == pytest.approx(
                float(numpy.abs(signal[channel]).max()), abs=0
            )
            assert entry["verdict"] == VERDICTS[name][channel]
            assert entry["verdict"] == ("refused" if peak > FULL_SCALE else "plays")
            assert abs(peak - FULL_SCALE) >= VERDICT_MARGIN


def test_the_verdicts_agree_with_the_pre_check(committed):
    for name, signal in committed.inputs.items():
        verdict = precheck(signal.T, SAMPLE_RATE)
        failed = {(f.speaker, f.limit) for f in verdict.failures}
        expected = set()
        for channel, entry in enumerate(committed.metadata["scenarios"][name]["channels"]):
            if entry["verdict"] == "refused":
                expected.add((channel, "true peak"))
                if entry["sample_peak"] > FULL_SCALE:
                    expected.add((channel, "sample peak"))
        assert failed == expected, f"{name}: {verdict}"


def test_the_sample_overshoot_is_a_stored_sample_and_the_intersample_one_is_not(committed):
    channels = committed.metadata["scenarios"]["sample-overshoot"]["channels"]
    assert channels[1]["sample_peak"] > FULL_SCALE
    channels = committed.metadata["scenarios"]["intersample-overshoot"]["channels"]
    assert channels[0]["sample_peak"] < FULL_SCALE < channels[0]["true_peak"]


def test_the_intersample_overshoot_lies_between_the_frames_either_side_of_the_boundary():
    signal = generate_scenario("intersample-overshoot")[0]
    peaks = interval_peaks(signal)
    over = numpy.flatnonzero(peaks > FULL_SCALE) - HALF_LENGTH
    assert over.tolist() == [BOUNDARY - 1]
    assert abs(signal[BOUNDARY - 1]) < FULL_SCALE and abs(signal[BOUNDARY]) < FULL_SCALE
    assert first_refused_frame(signal) == BOUNDARY - 1


def test_interval_peaks_read_every_point_true_peak_reads():
    for name in SCENARIOS:
        for signal in generate_scenario(name):
            assert interval_peaks(signal).max() == pytest.approx(true_peak(signal), abs=1e-15)


def test_the_waveform_before_a_frame_depends_only_on_the_next_half_length_samples():
    rng = numpy.random.default_rng(349)
    signal = rng.normal(scale=0.1, size=600)
    changed = signal.copy()
    changed[400:] = rng.normal(scale=0.5, size=200)
    before, after = interval_peaks(signal), interval_peaks(changed)
    unaffected = 400 - DELAY  # frames whose interval needs no sample from 400 on
    # Equal to the FFT convolution's rounding.
    numpy.testing.assert_allclose(
        before[: HALF_LENGTH + unaffected], after[: HALF_LENGTH + unaffected], rtol=0, atol=1e-12
    )
    assert abs(before[HALF_LENGTH + unaffected] - after[HALF_LENGTH + unaffected]) > 1e-6


@pytest.mark.parametrize("partition", [[1], [7], [64], [240], [1200], [2400], [1, 63, 240, 997]])
def test_the_streamed_check_matches_the_whole_signal_over_any_partition(committed, partition):
    for name, signal in committed.inputs.items():
        streamed = streamed_true_peak(signal, partition)
        for channel, entry in enumerate(committed.metadata["scenarios"][name]["channels"]):
            assert streamed.peaks[channel] == pytest.approx(entry["true_peak"], abs=PEAK_TOLERANCE)
            assert streamed.refused[channel] == entry["first_refused_frame"]
        assert streamed.passed == committed.metadata["scenarios"][name]["passed"]


def test_the_streamed_check_never_passes_a_frame_before_it_is_verified(committed):
    signal = committed.inputs["intersample-overshoot"]
    streamed = streamed_true_peak(signal, [240])
    for received, verified, passed in streamed.history:
        assert verified == max(received - DELAY, 0)
        assert passed <= verified
        assert passed <= BOUNDARY - 1


def test_cut_peaks_read_the_waveform_of_the_frames_so_far_followed_by_silence():
    signal = numpy.random.default_rng(3492).normal(scale=0.3, size=400)
    peaks = cut_peaks(signal)
    for frame in [0, 1, 62, 63, 64, 200, 399]:
        cut = signal.copy()
        cut[frame + 1 :] = 0.0
        # Intervals frame - 63 to frame + 63, which the cut touches.
        touched = interval_peaks(cut)[max(frame + 1, 0) : frame + 2 * HALF_LENGTH]
        assert peaks[frame] == pytest.approx(max(touched.max(), abs(signal[frame])), abs=1e-12)


def test_a_hard_cut_of_a_loud_tone_that_plays_whole_is_refused():
    # Its whole-signal verdict is plays, yet a cut at a crest rings above full
    # scale: the check refuses it from there, as any later refusal would cut it.
    signal = loud_tone(3000, 1000) * numpy.clip((3000 - numpy.arange(3000)) / 1000, 0, 1) ** 2
    assert true_peak(signal) <= FULL_SCALE
    refused = first_refused_frame(signal)
    assert refused is not None
    assert true_peak(checked_output(signal[None], refused)[0]) <= FULL_SCALE
    cut = signal.copy()
    cut[refused + 1 :] = 0.0
    assert true_peak(cut) > FULL_SCALE


@pytest.mark.parametrize("partition", CUT_PARTITIONS)
def test_a_loud_tone_refused_mid_stream_is_cut_without_an_overshoot(partition):
    left = loud_tone(5000, 1000)
    left[3000] = 1.5
    signal = numpy.stack([left, numpy.zeros_like(left)])
    # The input's own waveform passes full scale only near the stored sample
    # of 1.5; a cut there, at 2997, would ring to 1.083.
    late = signal.copy()
    late[0, 2997:] = 0.0
    assert true_peak(late[0]) > FULL_SCALE
    streamed = streamed_true_peak(signal, partition)
    assert streamed.refused == (first_refused_frame(left), None)
    assert streamed.passed < 2997
    output = checked_output(signal, streamed.passed)
    for channel in range(2):
        assert true_peak(output[channel]) <= FULL_SCALE


@pytest.mark.parametrize("partition", CUT_PARTITIONS)
def test_no_scenario_is_let_out_with_an_overshoot(committed, partition):
    for name, signal in committed.inputs.items():
        streamed = streamed_true_peak(signal, partition)
        output = checked_output(signal, streamed.passed)
        for channel in range(2):
            assert true_peak(output[channel]) <= FULL_SCALE, (name, channel)


def test_the_loud_tone_scenario_is_refused_long_before_its_overshoot(committed):
    entry = committed.metadata["scenarios"]["loud-tone-overshoot"]
    left = committed.inputs["loud-tone-overshoot"][0]
    over = numpy.flatnonzero(interval_peaks(left) > FULL_SCALE) - HALF_LENGTH
    assert entry["channels"][0]["first_refused_frame"] < over[0]
    assert entry["channels"][1]["first_refused_frame"] is None


def test_metadata_is_json_with_every_scenario_file(committed):
    metadata = json.loads((COMMITTED / "metadata.json").read_text())
    for name in SCENARIOS:
        assert metadata["scenarios"][name]["file"] in FILES
