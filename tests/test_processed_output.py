"""The offline gate on a processed version (#24, P-01, P-24, P-27, P-35): the
playback pre-check runs on the floating-point samples the program preparing the
comparison files produced, before any file encoding could clip an overshoot. Only
a passing version is eligible for playback; a refused one keeps its samples as
they were and says which limit failed and by how much. Generated signals only;
no audio device is touched and nothing plays."""

import math
import subprocess
import sys

import numpy
import pytest

from speaker_correction import precheck as precheck_module
from speaker_correction.precheck import FULL_SCALE, precheck
from speaker_correction.processed_output import (
    InvalidProcessedOutput,
    check_processed_output,
)

SAMPLE_RATE = 48000


@pytest.fixture(autouse=True)
def starting_limits(monkeypatch, tmp_path):
    """The agreed starting limits (P-28), whatever rig/measured.toml later holds."""
    empty = tmp_path / "measured.toml"
    empty.write_text("", encoding="utf-8")
    monkeypatch.setattr(precheck_module, "MEASURED_PATH", empty)


def held_tone(level_dbfs: float, frequency: float, seconds: float) -> numpy.ndarray:
    t = numpy.arange(round(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    return math.sqrt(2) * 10 ** (level_dbfs / 20) * numpy.sin(2 * numpy.pi * frequency * t)


def faded(samples: numpy.ndarray, fade: int) -> numpy.ndarray:
    envelope = numpy.ones(samples.size)
    ramp = 0.5 - 0.5 * numpy.cos(numpy.pi * numpy.arange(fade) / fade)
    envelope[:fade] = ramp
    envelope[samples.size - fade :] = ramp[::-1]
    return envelope * samples


def music_like() -> numpy.ndarray:
    """A processed stereo excerpt within every limit: 1 s of 1 kHz at -18 dBFS."""
    left = faded(held_tone(-18, 1000, 1), 480)
    return numpy.column_stack([left, 0.5 * left])


def above_full_scale() -> numpy.ndarray:
    """A processed version whose boost took one floating-point sample to 1.3."""
    samples = music_like()
    samples[2000, 1] = 1.3
    return samples


def intersample_overshoot() -> numpy.ndarray:
    """Every stored sample within full scale, the waveform between them at 1.2:
    samples 45 degrees off the crests of a quarter-rate tone."""
    n = numpy.arange(120)
    burst = faded(1.2 * numpy.sin(numpy.pi / 2 * n + numpy.pi / 4), 24)
    left = numpy.concatenate([numpy.zeros(480), burst, numpy.zeros(480)])
    return numpy.column_stack([left, numpy.zeros_like(left)])


def sustained_violation() -> numpy.ndarray:
    """A treble boost holding the right tweeter at -20 dBFS for 4 s, over its fast
    limit of -24 dBFS, every peak well within full scale."""
    right = faded(held_tone(-20, 10000, 4), 480)
    return numpy.column_stack([numpy.zeros_like(right), right])


INVALID = {
    "above full scale": (above_full_scale, {"sample peak", "true peak"}, 1),
    "intersample overshoot": (intersample_overshoot, {"true peak"}, 0),
    "sustained violation": (sustained_violation, {"tweeter fast average"}, 1),
}


def test_a_passing_version_is_valid_and_eligible_unchanged():
    samples = music_like()
    original = samples.copy()

    check = check_processed_output(samples, SAMPLE_RATE)

    assert check.valid
    assert check.failures == ()
    assert check.verdict.plays
    playable = check.for_playback()
    assert numpy.array_equal(playable, original)
    assert playable.dtype == original.dtype
    assert numpy.array_equal(samples, original)


@pytest.mark.parametrize("name", list(INVALID))
def test_a_version_failing_a_limit_is_invalid_and_reports_the_failed_limit(name):
    make, limits, speaker = INVALID[name]
    samples = make()

    check = check_processed_output(samples, SAMPLE_RATE)

    assert not check.valid
    assert {failure.limit for failure in check.failures} == limits
    assert {failure.speaker for failure in check.failures} == {speaker}
    assert all(failure.excess_db > 0 for failure in check.failures)
    assert check.failures == precheck(samples, SAMPLE_RATE).failures
    assert str(check).startswith("invalid: refused: speaker")


def test_an_intersample_overshoot_is_refused_with_every_stored_sample_within_full_scale():
    samples = intersample_overshoot()
    assert numpy.max(numpy.abs(samples)) < FULL_SCALE

    [failure] = check_processed_output(samples, SAMPLE_RATE).failures

    assert failure.limit == "true peak"
    assert failure.full_scale
    assert failure.measured_dbfs == pytest.approx(20 * math.log10(1.2), abs=0.01)


@pytest.mark.parametrize("name", list(INVALID))
def test_a_refused_version_keeps_its_original_samples_and_is_not_eligible(name):
    samples = INVALID[name][0]()
    original = samples.copy()

    check = check_processed_output(samples, SAMPLE_RATE)

    assert numpy.array_equal(samples, original)  # the caller's array is untouched
    assert numpy.array_equal(check.samples, original)  # the overshoot is still there
    assert not check.samples.flags.writeable
    with pytest.raises(InvalidProcessedOutput) as refused:
        check.for_playback()
    assert refused.value.check is check
    assert str(check.failures[0]) in str(refused.value)


def test_the_check_holds_its_own_copy_of_the_samples():
    samples = above_full_scale()

    check = check_processed_output(samples, SAMPLE_RATE)
    samples[:] = 0.0  # the caller reuses its buffer

    assert numpy.max(check.samples) == pytest.approx(1.3)
    assert not check.valid


def test_samples_already_in_an_integer_encoding_are_refused_as_an_error():
    # An integer encoding cannot hold an overshoot: it was clipped before the gate.
    pcm = numpy.round(music_like() * 32767).astype(numpy.int16)

    with pytest.raises(TypeError, match="floating-point"):
        check_processed_output(pcm, SAMPLE_RATE)


def test_the_limits_pass_through_to_the_pre_check():
    samples = sustained_violation()
    lenient = precheck_module.SustainedLimits(-11.0, -14.0, -10.0, -27.0)

    assert not check_processed_output(samples, SAMPLE_RATE).valid
    check = check_processed_output(samples, SAMPLE_RATE, limits=lenient)

    assert check.valid
    assert check.verdict.projected is not None


def test_the_playback_history_passes_through_to_the_pre_check():
    """A version valid from a cold start is invalid straight after a loud tweeter
    tone: the running averages it starts from are the tone's (P-24)."""
    right = faded(held_tone(-24.5, 10000, 1), 480)
    samples = numpy.column_stack([numpy.zeros_like(right), right])
    after_loud_tone = precheck(sustained_violation(), SAMPLE_RATE).projected

    cold = check_processed_output(samples, SAMPLE_RATE)
    warm = check_processed_output(samples, SAMPLE_RATE, state=after_loud_tone)

    assert cold.valid
    assert not warm.valid
    assert {failure.limit for failure in warm.failures} == {"tweeter fast average"}
    assert {failure.speaker for failure in warm.failures} == {1}


def test_the_gate_reaches_no_audio_device():
    probe = (
        "import sys, speaker_correction.processed_output; "
        "print('speaker_correction.audio_device' in sys.modules, "
        "'sounddevice' in sys.modules)"
    )
    loaded = subprocess.run(
        [sys.executable, "-c", probe], check=True, capture_output=True, text=True
    ).stdout.split()

    assert loaded == ["False", "False"]


def test_the_package_exports_the_gate():
    import speaker_correction

    assert speaker_correction.check_processed_output is check_processed_output
