"""Fixed sweep markers are located to a fraction of a sample in each mic stream of a
long take, so the clock estimate has a time for the same event on both recordings
(#137, D-19, D-23, P-11, P-34).

Nothing here plays or records. Each take is generated: the timeline is built by
`long_take` on a schedule scaled down to seconds, and each mic stream is made from
it, every marker sweep passed through that mic's impulse response and placed at a
known fractional position, over low noise. A reflection near the direct sound
moves the cross-correlation's peak by a few hundredths of a sample; on one mic's
fixed path it moves every marker alike, so the markers' spacing, which the clock
estimate reads, is kept to a thousandth of a sample. The timing mic is on the playback clock
(it knows where playback began); the measurement mic is on its own clock, which
runs fast, so its markers slide further apart than the plan's."""

import warnings

import numpy as np
import pytest

from speaker_correction.audio_device import MEASUREMENT, TIMING
from speaker_correction.log_sweep import LogSweep, log_sweep_waveform
from speaker_correction.long_take import MarkerCheck, MarkerSchedule, long_take
from speaker_correction.precheck import STARTING_SUSTAINED_LIMITS, cold_state
from speaker_correction.sweep_markers import (
    AMBIGUOUS,
    CLIPPED,
    FOUND,
    MISSING,
    MicMarkers,
    locate_in_recording,
    locate_sweep_markers,
)
from speaker_correction.takes import MicInput, write_take

RATE = 48000
FULL_SCALE = 2**23
MARKER = LogSweep(start_hz=100.0, stop_hz=16_000.0, duration_s=0.5, level_dbfs=-24.0)
SECONDS = MarkerSchedule("test-two-second", 2.0)

TIMING_IR = {0: 1.0, 23: 0.45, 71: -0.3, 190: 0.2}
MEASUREMENT_IR = {0: 1.0, 11: -0.5, 57: 0.35, 300: 0.25}
OTHER_TIMING_IR = {0: 1.0, 5: 0.3, 140: -0.4}
OTHER_MEASUREMENT_IR = {0: -1.0, 31: 0.5, 97: 0.3, 410: -0.2}
"""Sparse impulse responses: the direct sound at tap 0, the strongest, then
reflections. The two mics hear different rooms, and so do the two takes."""


def built_take():
    rng = np.random.default_rng(7)
    noise = rng.standard_normal((round(5 * RATE), 2)) * 10 ** (-30 / 20)
    return long_take(
        noise,
        "generated noise -30 dBFS seed 7",
        MARKER,
        SECONDS,
        RATE,
        limits=STARTING_SUSTAINED_LIMITS,
        history=cold_state(RATE),
        lead_s=0.1,
        tail_s=0.4,
    )


def delayed(signal: np.ndarray, fraction: float, pad: int = 512) -> np.ndarray:
    """`signal` delayed by `fraction` of a sample (band-limited), padded by `pad`."""
    padded = np.concatenate([np.zeros(pad), signal, np.zeros(pad)])
    n = len(padded)
    spectrum = np.fft.rfft(padded)
    spectrum *= np.exp(-2j * np.pi * np.fft.rfftfreq(n) * fraction)
    return np.fft.irfft(spectrum, n)


def place(stream: np.ndarray, signal: np.ndarray, position: float, pad: int = 512) -> None:
    whole = int(np.floor(position))
    piece = delayed(signal, position - whole, pad)
    stream[whole - pad : whole - pad + len(piece)] += piece


def heard(ir: dict[int, float]) -> np.ndarray:
    """The marker sweep as a mic hears it through `ir`, at amplitude 0.05."""
    response = np.zeros(max(ir) + 1)
    for tap, gain in ir.items():
        response[tap] = gain
    return np.convolve(log_sweep_waveform(MARKER, RATE) * 0.05, response)


def stream(frames, positions, ir, *, seed, extra=()):
    """A mic's 24-bit samples: each marker sweep heard through `ir` at its
    position (None: not heard), over noise at -80 dBFS; `extra` adds
    (position, gain) copies."""
    rng = np.random.default_rng(seed)
    out = rng.standard_normal(frames) * 10 ** (-80 / 20)
    sweep = heard(ir)
    for position in positions:
        if position is not None:
            place(out, sweep, position)
    for position, gain in extra:
        place(out, sweep * gain, position)
    return out


def to_24_bit(samples: np.ndarray) -> np.ndarray:
    return np.clip(np.round(samples * FULL_SCALE), -FULL_SCALE, FULL_SCALE - 1).astype(np.int32)


def write(tmp_path, take_id, built, timing, measurement, playback_starts_at):
    manifest, data = tmp_path / "takes.toml", tmp_path / "data"
    write_take(
        take_id,
        position="T0",
        level="listening",
        day="2026-12-05",
        stimulus=built.stimulus,
        portion="training",
        inputs=[
            MicInput(
                role=MEASUREMENT,
                mic="UMIK-1",
                samples=to_24_bit(measurement),
                sample_rate=RATE,
                timing={"start_frame": 912, "end_frame": 912 + len(measurement)},
            ),
            MicInput(
                role=TIMING,
                mic="PreSonus M7",
                samples=to_24_bit(timing),
                sample_rate=RATE,
                timing={
                    "start_frame": 40,
                    "end_frame": 40 + len(timing),
                    "playback_starts_at": playback_starts_at,
                },
            ),
        ],
        markers=built.plan.table(),
        manifest=manifest,
        data_folder=data,
    )
    return manifest, data


@pytest.fixture(scope="module")
def built():
    return built_take()


def known_positions(plan, start, delay, ppm=0.0):
    """Where each marker's direct sound lies in a mic's samples: playback began at
    `start`, the sound took `delay` samples, the mic's clock runs `ppm` fast."""
    return [start + (frame * (1 + ppm * 1e-6)) + delay for frame in plan.frames]


def test_markers_are_located_to_a_fraction_of_a_sample_in_both_mic_streams(tmp_path, built):
    plan = built.plan
    frames = plan.drive_frames + RATE
    timing_known = known_positions(plan, 2400, 96.37)
    measurement_known = known_positions(plan, 9600, 140.81, ppm=50.0)
    timing = stream(frames, timing_known, TIMING_IR, seed=1)
    measurement = stream(frames, measurement_known, MEASUREMENT_IR, seed=2)
    manifest, data = write(tmp_path, "long0001", built, timing, measurement, 2400)

    located = locate_sweep_markers("long0001", manifest=manifest, data_folder=data)

    assert located.take_id == "long0001"
    assert located.plan == plan
    assert [mic.role for mic in located.mics] == [MEASUREMENT, TIMING]
    assert located.mic(TIMING).playback_starts_at == 2400
    assert located.mic(MEASUREMENT).playback_starts_at is None
    for role, known in [(TIMING, timing_known), (MEASUREMENT, measurement_known)]:
        mic = located.mic(role)
        assert [match.marker for match in mic.matches] == list(plan.ids)
        assert all(match.status == FOUND for match in mic.matches)
        errors = [match.position - k for match, k in zip(mic.matches, known, strict=True)]
        assert max(abs(e) for e in errors) < 0.1, (role, errors)
        assert max(errors) - min(errors) < 0.002, (role, errors)
        assert mic.positions() == {m.marker: m.position for m in mic.matches}
        assert mic.flagged() == ()


def test_each_match_keeps_its_fit_and_check_roles(tmp_path, built):
    plan = built.plan
    frames = plan.drive_frames + RATE
    known = known_positions(plan, 2400, 50.5)
    signal = stream(frames, known, TIMING_IR, seed=3)
    matches = locate_in_recording(to_24_bit(signal), plan, playback_starts_at=2400)
    assert all(match.fit for match in matches)
    assert matches[0].check is None and matches[-1].check is None
    assert [match.check for match in matches[1:-1]] == list(plan.checks)
    assert matches[1].check == MarkerCheck("marker01", ("marker00", "marker02"))


def test_missing_ambiguous_and_clipped_markers_are_flagged_and_keep_their_ids(
    tmp_path, built
):
    plan = built.plan
    frames = plan.drive_frames + RATE
    timing_known = known_positions(plan, -1200, 61.62)
    measurement_known = known_positions(plan, 4800, 210.13, ppm=-30.0)
    heard_timing = list(timing_known)
    heard_timing[1] = None
    timing = stream(frames, heard_timing, OTHER_TIMING_IR, seed=4)
    measurement = stream(
        frames,
        measurement_known,
        OTHER_MEASUREMENT_IR,
        seed=5,
        extra=[(measurement_known[2] + 0.15 * RATE, 0.95), (measurement_known[3], 400.0)],
    )
    manifest, data = write(tmp_path, "long0002", built, timing, measurement, -1200)

    located = locate_sweep_markers("long0002", manifest=manifest, data_folder=data)

    timing_mic, measurement_mic = located.mic(TIMING), located.mic(MEASUREMENT)
    assert [m.status for m in timing_mic.matches] == [
        FOUND, MISSING, FOUND, FOUND, FOUND, FOUND,
    ]  # fmt: skip
    assert [m.status for m in measurement_mic.matches] == [
        FOUND, FOUND, AMBIGUOUS, CLIPPED, FOUND, FOUND,
    ]  # fmt: skip
    assert [m.marker for m in timing_mic.flagged()] == ["marker01"]
    assert [m.marker for m in measurement_mic.flagged()] == ["marker02", "marker03"]
    assert timing_mic.matches[1].position is None
    assert "marker01" not in timing_mic.positions()
    assert set(measurement_mic.positions()) == {"marker00", "marker01", "marker04", "marker05"}
    for mic, known in [(timing_mic, timing_known), (measurement_mic, measurement_known)]:
        errors = [
            match.position - k
            for match, k in zip(mic.matches, known, strict=True)
            if match.status == FOUND
        ]
        assert max(abs(e) for e in errors) < 0.1, (mic.role, errors)
        assert max(errors) - min(errors) < 0.002, (mic.role, errors)


def test_a_recording_that_ends_early_misses_its_last_markers(built):
    plan = built.plan
    known = known_positions(plan, 0, 30.25)
    signal = stream(plan.frames[-2] + RATE // 4, known[:-2], TIMING_IR, seed=6)
    matches = locate_in_recording(signal, plan, playback_starts_at=0)
    assert [m.status for m in matches] == [FOUND] * 4 + [MISSING] * 2
    assert [m.marker for m in matches[-2:]] == ["marker04", "marker05"]
    assert all(abs(m.position - k) < 0.1 for m, k in zip(matches[:4], known, strict=False))


def test_digital_silence_is_missing_and_never_offered_to_the_clock(built):
    plan = built.plan
    silent = np.zeros(plan.drive_frames + RATE, np.int32)
    known = known_positions(plan, 0, 30.25)
    partly = to_24_bit(stream(plan.drive_frames + RATE, known, TIMING_IR, seed=9))
    partly[int(known[2] - 0.6 * RATE) : int(known[3]) - 600] = 0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        all_silent = locate_in_recording(silent, plan, playback_starts_at=0)
        one_silent = locate_in_recording(partly, plan, playback_starts_at=0)
    for matches, missing in ((all_silent, set(plan.ids)), (one_silent, {plan.ids[2]})):
        mic = MicMarkers(role=TIMING, mic="PreSonus M7", sample_rate=RATE, matches=tuple(matches))
        assert {m.marker for m in matches if m.status == MISSING} == missing
        assert {m.marker for m in mic.flagged()} == missing
        assert missing.isdisjoint(mic.positions())
        assert len(mic.positions()) == len(plan.ids) - len(missing)
        for m in matches:
            assert np.isfinite(m.peak_ratio) and np.isfinite(m.runner_up)
            if m.status == MISSING:
                assert m.position is None


def test_a_float_recording_has_no_full_scale_unless_given(built):
    plan = built.plan
    known = known_positions(plan, 0, 30.25)
    signal = stream(plan.drive_frames + RATE, known, TIMING_IR, seed=8)
    loud = np.clip(signal * 400, -1, 1)
    assert all(m.status == FOUND for m in locate_in_recording(loud, plan))
    clipped = locate_in_recording(loud, plan, full_scale=1.0)
    assert all(m.status == CLIPPED for m in clipped)


def test_an_own_clock_input_that_began_recording_well_before_playback_finds_every_marker(
    tmp_path, built
):
    """The UMIK-1's capture opens before playback starts, and its timing does not
    say how long before. Here playback begins 1.2 s into it, well past
    `search_s`: its first marker is searched for over the start allowance, and
    the rest are placed from it. The test schedule puts a marker every 2 s and the
    allowance stays clear of the next marker, so the gap is kept under the 1.5 s
    between the end of one marker's sweep and the start of the next."""
    plan = built.plan
    frames = plan.drive_frames + 3 * RATE
    timing_known = known_positions(plan, 2400, 96.37)
    measurement_known = known_positions(plan, round(1.2 * RATE), 140.81, ppm=-180.0)
    timing = stream(frames, timing_known, TIMING_IR, seed=10)
    measurement = stream(frames, measurement_known, MEASUREMENT_IR, seed=11)
    manifest, data = write(tmp_path, "long0004", built, timing, measurement, 2400)

    located = locate_sweep_markers("long0004", manifest=manifest, data_folder=data)

    mic = located.mic(MEASUREMENT)
    assert [m.status for m in mic.matches] == [FOUND] * len(plan.ids)
    errors = [m.position - k for m, k in zip(mic.matches, measurement_known, strict=True)]
    assert max(abs(e) for e in errors) < 0.1, errors
    first = mic.matches[0]
    assert first.window[0] == 0 and first.window[1] < plan.frames[1]
    assert all(m.window[1] - m.window[0] < 1.1 * RATE for m in mic.matches[1:])


@pytest.mark.parametrize("gap_s", [0.0, 0.05])
def test_an_own_clock_input_that_did_not_hear_its_first_marker_reports_it_missing(
    built, gap_s
):
    """With no marker found yet, the first window of an input on its own clock runs
    on towards the next marker. Where the first marker was not heard, the start
    of the next one's sweep must not be taken for it: it is missing, and every
    other marker is found under its own ID."""
    plan = built.plan
    known = known_positions(plan, round(gap_s * RATE), 140.81, ppm=-180.0)
    signal = to_24_bit(
        stream(plan.drive_frames + 3 * RATE, [None, *known[1:]], MEASUREMENT_IR, seed=12)
    )

    matches = locate_in_recording(signal, plan)

    assert [m.marker for m in matches] == list(plan.ids)
    assert matches[0].status == MISSING and matches[0].position is None
    assert [m.status for m in matches[1:]] == [FOUND] * (len(plan.ids) - 1)
    errors = [m.position - k for m, k in zip(matches[1:], known[1:], strict=True)]
    assert max(abs(e) for e in errors) < 0.1, errors


def test_the_start_allowance_is_refused_when_negative(built):
    with pytest.raises(ValueError, match="positive"):
        locate_in_recording(np.zeros(100), built.plan, start_allowance_s=-1.0)


def test_takes_and_streams_that_cannot_be_searched_are_refused(tmp_path, built):
    plan = built.plan
    manifest, data = tmp_path / "takes.toml", tmp_path / "data"

    def silent(take_id, rate, markers):
        write_take(
            take_id,
            position="T0",
            level="listening",
            day="2026-12-05",
            stimulus="generated",
            portion="training",
            inputs=[MicInput(TIMING, "PreSonus M7", np.zeros(100, np.int32), rate)],
            markers=markers,
            manifest=manifest,
            data_folder=data,
        )

    silent("sweep0001", RATE, None)
    with pytest.raises(ValueError, match="no sweep markers"):
        locate_sweep_markers("sweep0001", manifest=manifest, data_folder=data)
    silent("long0003", 44100, plan.table())
    with pytest.raises(ValueError, match="44100 Hz"):
        locate_sweep_markers("long0003", manifest=manifest, data_folder=data)
    with pytest.raises(ValueError, match="one channel"):
        locate_in_recording(np.zeros((100, 2)), plan)
    with pytest.raises(ValueError, match="positive"):
        locate_in_recording(np.zeros(100), plan, ambiguity=0)
