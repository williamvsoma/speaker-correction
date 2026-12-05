"""Every simulated method is scored against the same stereo target (P-33, P-12,
P-41, D-03): built once from the original input at each mic position, each
speaker delayed by its own first arrival there plus one common lookahead, one
calibration gain across levels, and the simulated speakers' known bass
roll-off, flat above it."""

import numpy
import pytest
import scipy.signal

import speaker_correction.simulation as simulation
from speaker_correction.alignment import align_speakers
from speaker_correction.loss import erb_weighting, waveform_error
from speaker_correction.shared_target import (
    BassRolloff,
    Target,
    score_predictions,
    stereo_target,
    synthetic_bass_rolloff,
    take_targets,
    with_bass_rolloff,
)
from speaker_correction.simulated_takes import PositionGroups, generate_simulated_takes
from speaker_correction.simulation import (
    Room,
    SpeakerDistortion,
    apply_linear,
    fit_linear,
    generate_listening_volume,
    generate_stereo_input,
    held_out_error,
    held_out_error_by_position,
    no_stereo_correction,
    simulate_room,
    target,
)

RATE = 48_000
# The centre of the volume, and 10 cm to the left of it (y points left).
PLACES = {"centre": (0.0, 0.0, 0.0), "left10": (0.0, 0.1, 0.0)}


def _delayed(signal: numpy.ndarray, delay: int) -> numpy.ndarray:
    out = numpy.zeros_like(signal)
    out[delay:] = signal[: signal.size - delay]
    return out


@pytest.fixture(scope="module")
def volume():
    return generate_listening_volume(seed=0, positions=PLACES, speakers=2, length_s=0.03)


def test_the_centre_is_equidistant_and_the_off_centre_mic_hears_the_left_speaker_first(volume):
    centre_left, centre_right = (room.travel_delay for room in volume["centre"])
    off_left, off_right = (room.travel_delay for room in volume["left10"])

    assert centre_left == centre_right
    # Ten centimetres to the left, the left speaker is about 10 cm nearer at ±30°:
    # about 0.29 ms, 14 samples at 48 kHz (training.md, Target).
    assert off_right - off_left == pytest.approx(0.29e-3 * RATE, abs=1.5)


def test_the_target_delays_each_speaker_by_its_own_first_arrival_plus_one_lookahead(volume):
    x = generate_stereo_input(seed=1, frames=4_000)
    lookahead = 24

    built = stereo_target(volume, x, lookahead_ms=0.5, calibration_gain=0.7)

    assert built.lookahead == lookahead
    assert built.sample_rate == RATE
    for position, rooms in volume.items():
        left, right = (room.travel_delay for room in rooms)
        assert built.arrivals[position] == (left, right)
        expected = 0.7 * (
            _delayed(x[0], left + lookahead) + _delayed(x[1], right + lookahead)
        )
        numpy.testing.assert_allclose(built.samples[position], expected, atol=1e-15)
    # Off centre, one common delay for both speakers would not be the target.
    common = 0.7 * _delayed(x[0] + x[1], volume["left10"][0].travel_delay + lookahead)
    assert numpy.max(numpy.abs(built.samples["left10"] - common)) > 0.1


def test_a_solo_passage_targets_the_playing_speaker_alone(volume):
    x = generate_stereo_input(seed=2, frames=4_000)
    x[1] = 0.0

    built = stereo_target(volume, x, lookahead_ms=0.5)

    left = volume["left10"][0].travel_delay
    numpy.testing.assert_array_equal(built.samples["left10"], _delayed(x[0], left + 24))


def test_at_gain_one_and_no_roll_off_it_is_the_simulation_target(volume):
    x = generate_stereo_input(seed=3, frames=2_000)

    built = stereo_target(volume, x, lookahead_ms=1.0, positions=["left10"])

    assert list(built.samples) == ["left10"]
    numpy.testing.assert_array_equal(
        built.samples["left10"], target(volume, x, 48, positions=["left10"])["left10"]
    )
    one = stereo_target(volume["centre"], x, lookahead_ms=1.0)
    numpy.testing.assert_array_equal(one.samples, target(volume["centre"], x, 48))


def test_given_arrival_times_replace_the_rooms_own(volume):
    x = generate_stereo_input(seed=4, frames=2_000)

    built = stereo_target(
        volume, x, lookahead_ms=0.0, arrival_times={"centre": (300, 310), "left10": (1, 2)}
    )

    numpy.testing.assert_array_equal(
        built.samples["centre"], _delayed(x[0], 300) + _delayed(x[1], 310)
    )
    with pytest.raises(ValueError, match="arrival"):
        stereo_target(volume, x, lookahead_ms=0.0, arrival_times={"centre": (300, 310)})
    with pytest.raises(ValueError, match="arrival"):
        stereo_target(volume, x, lookahead_ms=0.0, arrival_times={"centre": (1,), "left10": (1,)})


def test_the_target_is_its_own_read_only_copy(volume):
    x = generate_stereo_input(seed=5, frames=1_000)
    built = stereo_target(volume, x, lookahead_ms=0.0)
    x[:] = 0.0

    assert numpy.any(built.input != 0.0)
    assert numpy.any(built.samples["centre"] != 0.0)
    with pytest.raises(ValueError):
        built.samples["centre"][0] = 1.0
    with pytest.raises(ValueError):
        built.input[0, 0] = 1.0


def test_the_target_refuses_bad_settings(volume):
    x = generate_stereo_input(seed=6, frames=1_000)
    for gain in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="calibration"):
            stereo_target(volume, x, lookahead_ms=0.0, calibration_gain=gain)
    with pytest.raises(ValueError, match="lookahead"):
        stereo_target(volume, x, lookahead_ms=-1.0)
    with pytest.raises(ValueError, match="two channels"):
        stereo_target(volume, x[0], lookahead_ms=0.0)
    with pytest.raises(ValueError, match="sample rate"):
        stereo_target(
            volume, x, lookahead_ms=0.0, bass_rolloff=synthetic_bass_rolloff(45.0, 8_000)
        )


SMALL_RATE = 8_000
LEVELS = {"L-26": 0.05, "L-20": 0.1}


def _small_room(delay: int, *reflections: tuple[int, float]) -> Room:
    response = numpy.zeros(max([delay, *(at for at, _ in reflections)]) + 1)
    response[delay] = 1.0
    for at, gain in reflections:
        response[at] += gain
    return Room(response, delay, SMALL_RATE)


def test_one_calibration_gain_keeps_the_relative_levels_of_the_generated_excerpts():
    volume = {
        "T0": (_small_room(2, (5, 0.5)), _small_room(4, (7, -0.4))),
        "T1": (_small_room(3, (6, -0.6)), _small_room(3, (9, 0.3))),
    }
    takes = generate_simulated_takes(
        volume,
        None,
        sample_rate=SMALL_RATE,
        seed=1,
        levels=LEVELS,
        positions=PositionGroups(long=("T0",), short=("T1",)),
        long_samples=2_000,
        short_samples=800,
    )

    targets = take_targets(takes, volume, lookahead_ms=1.0, calibration_gain=0.3)

    assert set(targets) == {take.take_id for take in takes}
    for take in takes:
        built = targets[take.take_id]
        assert built.calibration_gain == 0.3
        numpy.testing.assert_array_equal(built.input, take.x)
        numpy.testing.assert_array_equal(
            built.samples[take.position],
            0.3 * target(volume, take.x, 8, positions=[take.position])[take.position],
        )
    # The same excerpt at L-20 is twice L-26 in the source, and so in the target.
    for take in takes:
        if take.level != "L-20":
            continue
        quiet = next(
            t for t in takes if t.excerpt == take.excerpt and t.position == take.position
            and t.level == "L-26"
        )
        loud_rms = numpy.sqrt(numpy.mean(targets[take.take_id].samples[take.position] ** 2))
        quiet_rms = numpy.sqrt(numpy.mean(targets[quiet.take_id].samples[take.position] ** 2))
        assert loud_rms / quiet_rms == pytest.approx(2.0, rel=1e-12)
        # The level is kept against what the mic records at that level.
        assert numpy.sqrt(numpy.mean(take.y**2)) / numpy.sqrt(
            numpy.mean(quiet.y**2)
        ) == pytest.approx(loud_rms / quiet_rms, rel=1e-12)


def test_the_synthetic_bass_roll_off_fades_below_its_corner_and_is_flat_above():
    rolloff = synthetic_bass_rolloff(45.0, RATE)

    assert isinstance(rolloff, BassRolloff)
    assert rolloff.corner_hz == 45.0
    assert rolloff.sample_rate == RATE
    frequencies = numpy.array([22.5, 45.0, 90.0, 180.0, 1_000.0, 10_000.0, 23_000.0])
    _, response = scipy.signal.freqz(rolloff.impulse_response, worN=frequencies, fs=RATE)
    gain_db = 20 * numpy.log10(numpy.abs(response))
    # Fourth order: -24 dB an octave below, -3 dB at the corner, flat above.
    assert gain_db[0] == pytest.approx(-24.1, abs=0.2)
    assert gain_db[1] == pytest.approx(-3.0, abs=0.05)
    assert numpy.all(numpy.abs(gain_db[2:]) < 0.02)
    # Minimum phase and causal: it starts at once, with no delay of its own.
    assert numpy.argmax(numpy.abs(rolloff.impulse_response)) == 0
    # It is a Butterworth high-pass, minimum phase (target.md, Roll-off as a filter),
    # kept until its tail has faded.
    impulse = numpy.zeros(rolloff.impulse_response.size)
    impulse[0] = 1.0
    sos = scipy.signal.butter(4, 45.0, "highpass", fs=RATE, output="sos")
    numpy.testing.assert_allclose(
        rolloff.impulse_response, scipy.signal.sosfilt(sos, impulse), atol=1e-15
    )
    tail = rolloff.impulse_response[-RATE // 100 :]
    assert numpy.sum(tail**2) < 1e-12 * numpy.sum(rolloff.impulse_response**2)


def test_the_target_follows_the_bass_roll_off_and_is_unchanged_above_it(volume):
    x = generate_stereo_input(seed=7, frames=24_000)
    rolloff = synthetic_bass_rolloff(45.0, RATE)

    flat = stereo_target(volume, x, lookahead_ms=0.5)
    rolled = stereo_target(volume, x, lookahead_ms=0.5, bass_rolloff=rolloff)

    assert rolled.bass_rolloff is rolloff
    assert flat.bandwidth_hz == (0.0, RATE / 2)
    assert rolled.bandwidth_hz == (45.0, RATE / 2)
    for position in volume:
        expected = rolloff.apply(flat.samples[position])
        numpy.testing.assert_allclose(rolled.samples[position], expected, atol=1e-12)
        # Above 180 Hz the level is unchanged (the minimum-phase fade turns the
        # phase near its corner, not the level); below the corner most is gone.
        high = scipy.signal.butter(8, 180.0, "highpass", fs=RATE, output="sos")
        low = scipy.signal.butter(8, 22.5, "lowpass", fs=RATE, output="sos")
        above_flat = scipy.signal.sosfilt(high, flat.samples[position])
        above_rolled = scipy.signal.sosfilt(high, rolled.samples[position])
        assert numpy.sum(above_rolled**2) / numpy.sum(above_flat**2) == pytest.approx(
            1.0, abs=0.005
        )
        below_flat = scipy.signal.sosfilt(low, flat.samples[position])
        below_rolled = scipy.signal.sosfilt(low, rolled.samples[position])
        assert numpy.sum(below_rolled**2) < 0.05 * numpy.sum(below_flat**2)


def test_speakers_with_the_known_roll_off_meet_the_matched_target_uncorrected():
    rolloff = synthetic_bass_rolloff(45.0, RATE)
    anechoic = {"centre": (Room(numpy.eye(1, 300, 280)[0], 280, RATE),) * 2}
    rolled_off = with_bass_rolloff(anechoic, rolloff)
    x = generate_stereo_input(seed=8, frames=24_000)
    drive = apply_linear(x, no_stereo_correction(lookahead=0))
    mic = simulate_room(drive, rolled_off)

    matched = stereo_target(rolled_off, x, lookahead_ms=0.0, bass_rolloff=rolloff)
    unmatched = stereo_target(rolled_off, x, lookahead_ms=0.0)

    assert rolled_off["centre"][0].travel_delay == 280
    assert waveform_error(mic["centre"], matched.samples["centre"]) < 1e-20
    assert waveform_error(mic["centre"], unmatched.samples["centre"]) > 1e-5


def test_fit_linear_fits_to_the_supplied_target(volume):
    x = generate_stereo_input(seed=9, frames=3_000)
    options = dict(lookback_ms=4.0, sample_rate_hz=RATE, linear_regularization=1e-6)
    built = stereo_target(volume, x, lookahead_ms=1.0)
    halved = stereo_target(volume, x, lookahead_ms=1.0, calibration_gain=0.5)

    plain = fit_linear(volume, x, lookahead_ms=1.0, **options)
    supplied = fit_linear(volume, x, target=built, **options)
    half = fit_linear(volume, x, target=halved, **options)

    assert supplied.lookahead == 48
    for name in simulation.PATHS:
        numpy.testing.assert_allclose(
            getattr(supplied, name), getattr(plain, name), rtol=0, atol=1e-9
        )
        numpy.testing.assert_allclose(
            getattr(half, name), 0.5 * getattr(plain, name), rtol=0, atol=1e-9
        )


def test_fit_linear_refuses_a_target_that_does_not_match_its_fit(volume):
    x = generate_stereo_input(seed=10, frames=3_000)
    built = stereo_target(volume, x, lookahead_ms=1.0, positions=["centre"])
    options = dict(lookback_ms=1.0, sample_rate_hz=RATE)

    with pytest.raises(ValueError, match="input"):
        fit_linear(volume, generate_stereo_input(seed=11, frames=3_000), target=built, **options)
    with pytest.raises(ValueError, match="lookahead"):
        fit_linear(volume, x, target=built, lookahead_ms=2.0, **options)
    with pytest.raises(ValueError, match="left10"):
        fit_linear(volume, x, target=built, **options)


def test_held_out_scores_use_the_supplied_target(volume):
    x = generate_stereo_input(seed=12, frames=3_000)
    held_out = generate_stereo_input(seed=13, frames=3_000)
    filters = fit_linear(volume, x, lookback_ms=1.0, lookahead_ms=1.0, sample_rate_hz=RATE)
    scoring = stereo_target(volume, held_out, lookahead_ms=1.0)

    assert held_out_error_by_position(
        volume, filters, held_out, target=scoring
    ) == held_out_error_by_position(volume, filters, held_out)
    halved = stereo_target(volume, held_out, lookahead_ms=1.0, calibration_gain=0.5)
    assert held_out_error(volume, filters, held_out, target=halved) != pytest.approx(
        held_out_error(volume, filters, held_out)
    )
    with pytest.raises(ValueError, match="lookahead"):
        held_out_error(volume, no_stereo_correction(lookahead=0), held_out, target=scoring)


def test_bypass_linear_and_corrected_are_scored_on_identical_target_samples_and_bandwidth(
    volume, monkeypatch
):
    distortion = (SpeakerDistortion((0.2,)), SpeakerDistortion((-0.1,)))
    x = generate_stereo_input(seed=14, frames=6_000)
    held_out = generate_stereo_input(seed=15, frames=6_000)
    rolloff = synthetic_bass_rolloff(45.0, RATE)
    rolled_off = with_bass_rolloff(volume, rolloff)
    # Aligned at the off-centre position, so the nearer left speaker waits.
    alignment = align_speakers(
        {position: tuple(r.travel_delay for r in rooms) for position, rooms in volume.items()},
        "left10",
    )
    assert alignment[0] > 0
    fitting = stereo_target(rolled_off, x, lookahead_ms=2.0, bass_rolloff=rolloff)
    scoring = stereo_target(rolled_off, held_out, lookahead_ms=2.0, bass_rolloff=rolloff)
    filters = fit_linear(
        rolled_off, x, target=fitting, lookback_ms=2.0, sample_rate_hz=RATE, alignment=alignment
    )
    linear_drive = apply_linear(held_out, filters)
    # A stand-in for the neural stage: the linear drive with each speaker's
    # known second-order distortion taken back off.
    corrected_drive = linear_drive - numpy.array([0.2, -0.1])[:, None] * linear_drive**2
    drives = {
        "bypass": apply_linear(held_out, no_stereo_correction(filters.lookahead, alignment)),
        "linear": linear_drive,
        "corrected": corrected_drive,
    }
    predictions = {
        method: simulate_room(drive, rolled_off, distortion) for method, drive in drives.items()
    }
    weighting = erb_weighting(RATE)
    seen = []

    def recording(y, d, weighting="none"):
        seen.append(d)
        return waveform_error(y, d, weighting)

    monkeypatch.setattr("speaker_correction.shared_target.waveform_error", recording)
    scores = score_predictions(predictions, scoring, weighting)

    assert list(scores.errors) == ["bypass", "linear", "corrected"]
    assert len(seen) == 3 * len(volume)
    for index, d in enumerate(seen):
        position = list(volume)[index % len(volume)]
        assert d is scoring.samples[position]
    assert scores.bandwidth_hz == (45.0, RATE / 2)
    assert scores.target is scoring
    for position in volume:
        assert scores.active_bands[position].dtype == bool
        assert numpy.count_nonzero(scores.active_bands[position]) > 30
    errors = scores.errors
    for position in volume:
        assert errors["corrected"][position] < errors["linear"][position]
        assert errors["linear"][position] < errors["bypass"][position]


def test_score_predictions_refuses_a_prediction_of_another_length_or_position(volume):
    x = generate_stereo_input(seed=16, frames=1_000)
    built = stereo_target(volume, x, lookahead_ms=0.0)
    mic = simulate_room(x, volume)

    with pytest.raises(ValueError, match="positions"):
        score_predictions({"bypass": {"centre": mic["centre"]}}, built)
    with pytest.raises(ValueError, match="shape"):
        score_predictions(
            {"bypass": {position: y[:-1] for position, y in mic.items()}}, built
        )
    assert isinstance(built, Target)
