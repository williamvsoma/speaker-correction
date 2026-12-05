"""The simulated speaker's distortion (P-09, H1): a level-dependent polynomial
on the drive, before the linear room, whose parameters and mic-domain
contribution are known as ground truth."""

import numpy
import pytest

import speaker_correction
from speaker_correction.simulation import (
    Room,
    SpeakerDistortion,
    generate_input,
    generate_room,
    simulate_room,
    simulated_distortion,
)

SAMPLE_RATE = 48_000


def known_room():
    """Direct sound at 3 samples with gain 0.5, and one reflection of -0.25 at 7."""
    response = numpy.zeros(10)
    response[3] = 0.5
    response[7] = -0.25
    return Room(impulse_response=response, travel_delay=3, sample_rate=SAMPLE_RATE)


def delay_room(delay=5, gain=0.5):
    response = numpy.zeros(delay + 1)
    response[delay] = gain
    return Room(impulse_response=response, travel_delay=delay, sample_rate=SAMPLE_RATE)


def test_the_package_exposes_the_distortion():
    for name in ("simulate_room", "simulated_distortion", "generate_room"):
        assert callable(getattr(speaker_correction, name))
    assert speaker_correction.SpeakerDistortion is SpeakerDistortion


def test_the_distortion_is_traced_through_a_known_room_impulse_response():
    u = generate_input(seed=1, frames=200, rms=0.3)
    distortion = SpeakerDistortion(coefficients=(0.2, -0.1))
    room = known_room()

    driven = u + 0.2 * u**2 - 0.1 * u**3
    expected = numpy.zeros_like(u)
    expected[3:] += 0.5 * driven[:-3]
    expected[7:] += -0.25 * driven[:-7]

    numpy.testing.assert_allclose(simulate_room(u, room, distortion), expected, atol=1e-12)


def test_without_distortion_the_mic_signal_is_the_linear_room():
    u = generate_input(seed=2, frames=4_800)
    room = generate_room(seed=1)

    numpy.testing.assert_allclose(simulate_room(u, room), room.play(u), atol=1e-12)
    numpy.testing.assert_allclose(
        simulate_room(u, room, SpeakerDistortion(coefficients=())), room.play(u), atol=1e-12
    )


def test_the_nonlinear_contribution_and_the_linear_one_sum_to_the_mic_signal():
    u = generate_input(seed=3, frames=4_800, rms=0.3)
    room = generate_room(seed=2)
    distortion = SpeakerDistortion(coefficients=(0.1, 0.05, -0.02))

    nonlinear = simulated_distortion(u, room, distortion)
    linear = simulate_room(u, room)

    mic = simulate_room(u, room, distortion)
    numpy.testing.assert_allclose(linear + nonlinear, mic, atol=1e-12)
    assert numpy.sqrt(numpy.mean(nonlinear**2)) > 1e-3
    numpy.testing.assert_allclose(
        simulated_distortion(u, room, SpeakerDistortion(coefficients=())), 0, atol=1e-15
    )


def test_the_distortion_depends_on_level():
    u = generate_input(seed=4, frames=4_800, rms=0.1)
    room = generate_room(seed=3)
    distortion = SpeakerDistortion(coefficients=(0.3,))

    quiet = simulated_distortion(u, room, distortion)
    loud = simulated_distortion(2 * u, room, distortion)

    # Second order: twice the drive gives four times the distortion.
    numpy.testing.assert_allclose(loud, 4 * quiet, atol=1e-12)


def test_the_coefficients_are_kept_as_given():
    distortion = SpeakerDistortion(coefficients=[0.2, -0.1])

    assert distortion.coefficients == (0.2, -0.1)
    with pytest.raises(ValueError, match="finite"):
        SpeakerDistortion(coefficients=(float("nan"),))


def amplitude_at(signal, frequency):
    """The amplitude of the sinusoid at `frequency`, which must sit on a bin."""
    spectrum = numpy.fft.rfft(signal) / signal.size * 2
    return abs(spectrum[round(frequency * signal.size / SAMPLE_RATE)])


def steady(signal, room):
    """One second after the room has filled, so every tone sits on an FFT bin."""
    start = room.impulse_response.size
    return signal[start : start + SAMPLE_RATE]


def tone(frequency, amplitude, frames):
    return amplitude * numpy.sin(2 * numpy.pi * frequency * numpy.arange(frames) / SAMPLE_RATE)


@pytest.mark.parametrize("level", [0.1, 0.4])
def test_a_tone_gives_known_harmonics_at_two_drive_levels(level):
    room = delay_room(gain=0.5)
    a2, a3 = 0.2, 0.1
    distortion = SpeakerDistortion(coefficients=(a2, a3))
    u = tone(1_000, level, 2 * SAMPLE_RATE)

    mic = steady(simulate_room(u, room, distortion), room)

    # u = A sin: a2 u² holds A²/2 at 2f, a3 u³ holds A³/4 at 3f and 3A³/4 at f.
    assert amplitude_at(mic, 1_000) == pytest.approx(0.5 * (level + 0.75 * a3 * level**3))
    assert amplitude_at(mic, 2_000) == pytest.approx(0.5 * a2 * level**2 / 2)
    assert amplitude_at(mic, 3_000) == pytest.approx(0.5 * a3 * level**3 / 4)
    assert amplitude_at(mic, 4_000) == pytest.approx(0, abs=1e-12)


def test_the_second_harmonic_rises_twice_as_fast_as_the_drive():
    room = delay_room()
    distortion = SpeakerDistortion(coefficients=(0.2,))
    quiet = steady(simulate_room(tone(1_000, 0.1, 2 * SAMPLE_RATE), room, distortion), room)
    loud = steady(simulate_room(tone(1_000, 0.2, 2 * SAMPLE_RATE), room, distortion), room)

    # +6 dB of drive gives +6 dB of fundamental and +12 dB of second harmonic.
    fundamental = 20 * numpy.log10(amplitude_at(loud, 1_000) / amplitude_at(quiet, 1_000))
    second = 20 * numpy.log10(amplitude_at(loud, 2_000) / amplitude_at(quiet, 2_000))
    assert fundamental == pytest.approx(6.02, abs=0.01)
    assert second == pytest.approx(12.04, abs=0.01)


@pytest.mark.parametrize("level", [0.1, 0.4])
def test_two_tones_give_known_intermodulation_at_two_drive_levels(level):
    room = delay_room(gain=0.5)
    a2 = 0.2
    distortion = SpeakerDistortion(coefficients=(a2,))
    u = tone(1_000, level, 2 * SAMPLE_RATE) + tone(1_300, level, 2 * SAMPLE_RATE)

    nonlinear = steady(simulated_distortion(u, room, distortion), room)

    # a2 (A sin x + A sin y)² holds a2 A² at the sum and at the difference.
    assert amplitude_at(nonlinear, 2_300) == pytest.approx(0.5 * a2 * level**2)
    assert amplitude_at(nonlinear, 300) == pytest.approx(0.5 * a2 * level**2)
