"""The playback function sends only signals that pass the pre-check (P-27, #118).

Every signal goes through the pre-check on both channels before the device gets it;
a refused one delivers no frame and reports the failed limit and its excess. The
session keeps the playback history: sounds carry on into each other, silence lets
the averages fall, a refused sound adds nothing and an interrupted one adds the part
that played. Nothing plays: the device is the in-memory fake, the clock a stand-in."""

import math

import numpy
import pytest

from speaker_correction import precheck as precheck_module
from speaker_correction.audio_device import (
    AUDIOBOX,
    TIMING,
    UMIK_1,
    FakeAudioDevice,
    InputIdentity,
    Played,
    ScriptedInput,
    Stopped,
)
from speaker_correction.measurement import play_and_capture, two_mic_setup
from speaker_correction.playback import PlaybackRefused, PlaybackSession, play_checked
from speaker_correction.precheck import (
    STARTING_SUSTAINED_LIMITS,
    advance_silence,
    cold_state,
    played,
    precheck,
    shortest_rest,
)

SAMPLE_RATE = 48000


@pytest.fixture(autouse=True)
def starting_limits(monkeypatch, tmp_path):
    """The starting limits (P-28), whatever William later commits (Q-24)."""
    empty = tmp_path / "measured.toml"
    empty.write_text("", encoding="utf-8")
    monkeypatch.setattr(precheck_module, "MEASURED_PATH", empty)


class Clock:
    """A stand-in for the session's clock: seconds, moved on by the test."""

    def __init__(self):
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def device(frames: int = 0, interrupt_at: int | None = None) -> FakeAudioDevice:
    """The fake, with the UMIK-1 and an AudioBox input scripted for `frames` when
    given, the AudioBox's capture interrupted at `interrupt_at`."""
    inputs = []
    if frames:
        rng = numpy.random.default_rng(1)
        for channel, (place, clock) in enumerate([(UMIK_1, UMIK_1), (AUDIOBOX, AUDIOBOX)]):
            identity = InputIdentity(
                role=f"input-{channel}", device=place, channel=0, mic="", clock=clock
            )
            samples = rng.integers(-(2**23), 2**23, size=frames, dtype=numpy.int32)
            cut = interrupt_at if place == AUDIOBOX else None
            inputs.append(ScriptedInput(identity, samples, interrupt_at=cut))
    return FakeAudioDevice(inputs, output_channels=2, sample_rate=SAMPLE_RATE)


def amplitude_for_dbfs(level_dbfs: float) -> float:
    return math.sqrt(2) * 10 ** (level_dbfs / 20)


def tone(level_dbfs: float, seconds: float, frequency: float) -> numpy.ndarray:
    t = numpy.arange(round(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    samples = amplitude_for_dbfs(level_dbfs) * numpy.sin(2 * numpy.pi * frequency * t)
    fade = 480  # fades keep the waveform from overshooting full scale at the ends
    ramp = 0.5 - 0.5 * numpy.cos(numpy.pi * numpy.arange(fade) / fade)
    samples[:fade] *= ramp
    samples[-fade:] *= ramp[::-1]
    return samples


def quiet(frames: int) -> numpy.ndarray:
    return 0.001 * numpy.sin(2 * numpy.pi * 440 * numpy.arange(frames) / SAMPLE_RATE)


def on(speaker: int, signal: numpy.ndarray) -> numpy.ndarray:
    """`signal` on one speaker's channel, the other quiet."""
    channels = [quiet(signal.size), quiet(signal.size)]
    channels[speaker] = signal
    return numpy.column_stack(channels)


def true_peak_burst() -> numpy.ndarray:
    """Samples all within full scale whose waveform peaks at about 1.2 between them."""
    n = numpy.arange(4800)
    burst = 1.2 * numpy.sin(2 * numpy.pi * (SAMPLE_RATE / 4) * n / SAMPLE_RATE + numpy.pi / 4)
    window = numpy.zeros(n.size)
    window[2000:2800] = 1
    return burst * window


def sample_peak() -> numpy.ndarray:
    signal = quiet(4800)
    signal[100] = 1.5
    return signal


# The repeated-sound fixture of #19: 20 s of 15 kHz at -25.5 dBFS. Alone its slow
# average stays under the -27 dBFS tweeter limit; straight after itself it climbs
# 0.87 dB over.
REPEATED = on(0, tone(-25.5, 20, 15000))

VIOLATIONS = {
    "sample peak": sample_peak,
    "true peak": true_peak_burst,
    "woofer fast average": lambda: tone(-9, 6, 100),
    "woofer slow average": lambda: tone(-12.5, 60, 100),
    "tweeter fast average": lambda: tone(-20, 4, 10000),
    "tweeter slow average": lambda: tone(-25.5, 60, 15000),
}


def test_a_passing_signal_goes_to_the_device_unchanged():
    fake = device()
    signal = 0.01 * numpy.random.default_rng(0).standard_normal((4800, 2))
    original = signal.copy()

    play = play_checked(signal, device=fake)

    assert fake.log == [Played(frames=4800, channels=2)]
    numpy.testing.assert_array_equal(fake.played[0], original)
    assert fake.played[0].dtype == original.dtype
    assert play.verdict.plays
    # What the device got is the copy that was checked: changing the caller's array
    # afterwards changes neither.
    signal[:] = 1.0
    numpy.testing.assert_array_equal(play.samples, original)
    assert not play.samples.flags.writeable


def test_float32_samples_go_to_the_device_as_float32():
    fake = device()
    signal = (0.01 * numpy.random.default_rng(0).standard_normal((480, 2))).astype(numpy.float32)

    play_checked(signal, device=fake)

    assert fake.played[0].dtype == numpy.float32
    numpy.testing.assert_array_equal(fake.played[0], signal)


@pytest.mark.parametrize("speaker", [0, 1])
@pytest.mark.parametrize("limit", list(VIOLATIONS))
def test_a_failure_on_either_channel_delivers_no_frame_and_reports_limit_and_excess(limit, speaker):
    fake = device()
    signal = on(speaker, VIOLATIONS[limit]())

    with pytest.raises(PlaybackRefused) as refused:
        play_checked(signal, device=fake)

    assert fake.played == ()
    assert not any(isinstance(entry, Played) for entry in fake.log)
    expected = precheck(signal, SAMPLE_RATE, STARTING_SUSTAINED_LIMITS)
    assert refused.value.verdict == expected
    named = [failure for failure in refused.value.failures if failure.limit == limit]
    assert [failure.speaker for failure in named] == [speaker]
    assert named[0].excess_db > 0
    assert f"{limit} exceeds its limit by {named[0].excess_db:.2f} dB" in str(refused.value)


def test_the_limits_are_the_measured_ones_once_committed(monkeypatch, tmp_path):
    measured = tmp_path / "committed.toml"
    measured.write_text(
        "[sustained_limits]\n"
        "woofer_fast_dbfs = -11.0\nwoofer_slow_dbfs = -14.0\n"
        "tweeter_fast_dbfs = -30.0\ntweeter_slow_dbfs = -33.0\n",
        encoding="utf-8",
    )
    signal = on(0, tone(-29, 2, 10000))  # within the starting -24 dBFS, over a measured -30

    play_checked(signal, device=device())  # the starting limits
    monkeypatch.setattr(precheck_module, "MEASURED_PATH", measured)
    fake = device()
    with pytest.raises(PlaybackRefused, match="tweeter fast average"):
        play_checked(signal, device=fake)
    assert fake.played == ()
    with pytest.raises(PlaybackRefused):
        PlaybackSession(device()).play_checked(signal)


def test_a_signal_not_one_float_channel_per_speaker_never_plays():
    fake = device()
    with pytest.raises(ValueError, match="frames, 2"):
        play_checked(quiet(480), device=fake)
    with pytest.raises(ValueError, match="frames, 2"):
        play_checked(quiet(480)[:, None], device=fake)
    with pytest.raises(ValueError, match="floating-point"):
        play_checked(numpy.zeros((480, 2), dtype=numpy.int32), device=fake)
    assert fake.log == []


def test_sustained_state_carries_over_from_one_sound_to_the_next():
    clock = Clock()
    fake = device()
    session = PlaybackSession(fake, clock=clock)

    session.play_checked(REPEATED)
    clock.now += 20  # it plays to its end
    session.stop()
    assert session.history == played(cold_state(SAMPLE_RATE), REPEATED, SAMPLE_RATE)

    with pytest.raises(PlaybackRefused) as refused:
        session.play_checked(REPEATED)  # straight after
    [failure] = refused.value.failures
    assert (failure.limit, failure.speaker) == ("tweeter slow average", 0)
    assert failure.excess_db == pytest.approx(0.87, abs=0.01)
    assert len(fake.played) == 1


def test_actual_silence_lets_the_averages_fall():
    clock = Clock()
    fake = device()
    session = PlaybackSession(fake, clock=clock)
    session.play_checked(REPEATED)
    clock.now += 20
    session.stop()
    after_first = session.history
    rest = shortest_rest(after_first, REPEATED, SAMPLE_RATE, STARTING_SUSTAINED_LIMITS)

    clock.now += rest - 0.2
    with pytest.raises(PlaybackRefused):
        session.play_checked(REPEATED)
    assert session.history == advance_silence(after_first, rest - 0.2)

    clock.now += 0.2
    session.play_checked(REPEATED)
    assert len(fake.played) == 2
    # Both averages of both bands fell over the rest, the fast one faster.
    [before, _] = after_first
    [rested, _] = session.history
    assert rested.tweeter_fast < before.tweeter_fast * 1e-6
    assert rested.tweeter_slow < before.tweeter_slow


def test_a_refused_sound_adds_no_energy():
    clock = Clock()
    session = PlaybackSession(device(), clock=clock)
    session.play_checked(on(1, tone(-30, 2, 1000)))
    clock.now += 2
    session.stop()
    before = session.history

    with pytest.raises(PlaybackRefused):
        session.play_checked(on(0, tone(-20, 4, 10000)))  # tweeter fast, 3.96 dB over

    assert session.history == before  # no time passed: as it was
    clock.now += 5
    with pytest.raises(PlaybackRefused):
        session.play_checked(on(0, tone(-20, 4, 10000)))
    assert session.history == advance_silence(before, 5)  # only the silence counted


def test_an_interrupted_sound_adds_the_part_that_played():
    clock = Clock()
    session = PlaybackSession(device(), clock=clock)
    signal = on(0, tone(-26, 4, 10000))

    session.play_checked(signal)
    clock.now += 1.5  # stopped after 1.5 s of 4
    session.stop()

    prefix = signal[: round(1.5 * SAMPLE_RATE)]
    assert session.history == played(cold_state(SAMPLE_RATE), prefix, SAMPLE_RATE)
    assert session.history != played(cold_state(SAMPLE_RATE), signal, SAMPLE_RATE)


def test_the_frames_the_caller_saw_go_out_count_when_the_clock_says_fewer():
    clock = Clock()
    session = PlaybackSession(device(), clock=clock)
    signal = on(0, tone(-26, 4, 10000))

    session.play_checked(signal)
    clock.now += 0.5
    session.stop(frames_played=96000)

    assert session.history == played(cold_state(SAMPLE_RATE), signal[:96000], SAMPLE_RATE)


def test_one_sound_at_a_time():
    session = PlaybackSession(device(), clock=Clock())
    session.play_checked(on(0, quiet(480)))
    with pytest.raises(RuntimeError, match="stop it"):
        session.play_checked(on(0, quiet(480)))
    session.stop()
    session.play_checked(on(0, quiet(480)))


def test_measurement_playback_goes_through_the_check():
    fake = device(frames=9600)
    session = PlaybackSession(fake, clock=Clock())
    setup = two_mic_setup()

    with pytest.raises(PlaybackRefused, match="true peak"):
        play_and_capture(on(1, true_peak_burst()), session=session, setup=setup)

    assert fake.played == ()
    assert session.history == cold_state(SAMPLE_RATE)


def test_an_interrupted_take_adds_the_frames_captured_before_the_interruption():
    fake = device(frames=9600, interrupt_at=2500)
    clock = Clock()
    session = PlaybackSession(fake, clock=clock)
    signal = on(0, tone(-30, 0.1, 1000))

    capture = play_and_capture(signal, session=session, setup=two_mic_setup(), block_frames=1000)

    assert capture.interrupted
    assert fake.log[-1] == Stopped(was_playing=True)
    assert session.history == played(cold_state(SAMPLE_RATE), signal[:3000], SAMPLE_RATE)
    assert capture.recording(TIMING).samples.shape == (2500,)
