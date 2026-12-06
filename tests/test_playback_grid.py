"""Mic takes expose samples on the playback grid (#140, D-19, D-23, P-11, P-34).

Nothing here plays or records. Each take is generated and written to a take
manifest in a temporary folder. The sound at the measurement mic is a known
band-limited waveform: forty tones between 20 Hz and 20 kHz with random phases,
so it has no symmetry that would hide a flipped polarity. Its value at any
playback-grid position, whole or fractional, is known exactly.

The UMIK-1 samples that waveform on its own clock. It opens an unknown,
fractional number of samples before playback, and its rate differs from the
playback clock by a different amount between each pair of markers, so the true
clock is piecewise straight through the markers and the #139 map fitted to them
is exact. What is left to check is the resampling onto the playback grid. A
real clock's rate drifts smoothly; here it jumps at each marker, by up to 23 ppm.
That kink is worth less than a 24-bit count (jumps of 300 ppm cost about 18).

The XLR fallback records on the playback clock, so its samples are the grid's
already, at the origin the capture supplies."""

import hashlib

import numpy as np
import pytest

from speaker_correction.audio_device import AUDIOBOX, MEASUREMENT, TIMING, UMIK_1
from speaker_correction.log_sweep import LogSweep
from speaker_correction.long_take import MarkerSchedule, plan_markers
from speaker_correction.playback_clock import fit_playback_clock
from speaker_correction.playback_grid import (
    HALF_WIDTH,
    UnavailableSamples,
    prepare_playback_grid_take,
)
from speaker_correction.precheck import STARTING_SUSTAINED_LIMITS, cold_state
from speaker_correction.sweep_markers import FOUND, MarkerMatch, MicMarkers, TakeMarkers
from speaker_correction.sweep_stimulus import sweep_stimulus
from speaker_correction.takes import Drive, MicInput, load_take, write_take

RATE = 48000
FULL_SCALE = 2**23
ORIGIN = 2400  # the timing mic's sample where playback began
TIMING_DELAY = 96.37  # drive frame to the timing mic's arrival, playback samples
PATH_DELAY = 44.81  # the UMIK-1's path less the timing mic's, playback samples
UMIK_START = 8123.37  # the UMIK-1 sample at which playback began
PPM = (26.0, 41.0, 18.0, 33.0, 12.0)  # the UMIK-1 runs fast by this, interval by interval

rng = np.random.default_rng(140)
TONES = rng.uniform(20.0, 20_000.0, 40)
PHASES = rng.uniform(0.0, 2 * np.pi, 40)
AMPLITUDES = rng.uniform(0.2, 1.0, 40)
PEAK = 0.4 * FULL_SCALE / AMPLITUDES.sum()


def sound(position):
    """The sound at the measurement mic, in 24-bit counts, at playback-grid
    `position` (samples since playback began, on the playback clock)."""
    g = np.atleast_1d(np.asarray(position, dtype=float))
    out = np.zeros(len(g))
    for f, phi, a in zip(TONES, PHASES, AMPLITUDES, strict=True):
        out += a * np.cos(2 * np.pi * f * g / RATE + phi)
    return out * PEAK


@pytest.fixture(scope="module")
def plan():
    marker = sweep_stimulus(
        LogSweep(100.0, 16_000.0, 0.5, -24.0),
        RATE,
        limits=STARTING_SUSTAINED_LIMITS,
        history=cold_state(RATE),
        lead_s=0.1,
        tail_s=0.4,
    )
    return plan_markers(5 * RATE, marker, MarkerSchedule("test-two-second", 2.0))


def arrivals(plan):
    """Where each marker reached the UMIK-1 on the playback grid."""
    return np.array(plan.frames, dtype=float) + TIMING_DELAY + PATH_DELAY


def umik_knots(plan):
    """The UMIK-1 sample of each marker's arrival: its clock runs at 1 + PPM[k]
    of the playback clock between markers k and k + 1."""
    g = arrivals(plan)
    assert len(PPM) == len(g) - 1
    first = UMIK_START + g[0] * (1 + PPM[0] * 1e-6)
    steps = np.diff(g) * (1 + np.array(PPM) * 1e-6)
    return np.concatenate([[first], first + np.cumsum(steps)])


def umik_to_playback(plan, m):
    """The true clock, inverted: the playback-grid position of UMIK-1 sample `m`,
    straight between markers and carried on beyond them."""
    g, k = arrivals(plan), umik_knots(plan)
    m = np.asarray(m, dtype=float)
    out = np.interp(m, k, g)
    out = np.where(m < k[0], g[0] + (m - k[0]) / (1 + PPM[0] * 1e-6), out)
    return np.where(m > k[-1], g[-1] + (m - k[-1]) / (1 + PPM[-1] * 1e-6), out)


def located(plan):
    """The markers as #137 would locate them: every one found, at its known
    position, on both mics."""

    def mic(role, name, positions, start):
        return MicMarkers(
            role,
            name,
            RATE,
            tuple(
                MarkerMatch(
                    marker=i,
                    status=FOUND,
                    position=float(p),
                    scheduled=float(f),
                    window=(0, 1),
                    peak_ratio=500.0,
                    runner_up=0.3,
                    fit=True,
                    check=None,
                )
                for i, f, p in zip(plan.ids, plan.frames, positions, strict=True)
            ),
            playback_starts_at=start,
        )

    timing = ORIGIN + np.array(plan.frames, dtype=float) + TIMING_DELAY
    return TakeMarkers(
        take_id="long0001",
        plan=plan,
        mics=(
            mic(MEASUREMENT, "UMIK-1", umik_knots(plan), None),
            mic(TIMING, "PreSonus M7", timing, ORIGIN),
        ),
    )


def umik_recording(plan, *, after_last=RATE):
    """The UMIK-1's 24-bit samples: the sound where each of its samples was taken,
    from its first sample to `after_last` samples past the last marker."""
    frames = int(umik_knots(plan)[-1]) + after_last
    return np.round(sound(umik_to_playback(plan, np.arange(frames)))).astype(np.int32)


def write(tmp_path, inputs, take_id="long0001"):
    manifest, data = tmp_path / "takes.toml", tmp_path / "data"
    write_take(
        take_id,
        position="T0",
        level="listening",
        day="2026-12-05",
        stimulus="generated tones seed 140",
        portion="training",
        inputs=inputs,
        manifest=manifest,
        data_folder=data,
    )
    return manifest, data


def umik_take(tmp_path, plan, **kwargs):
    umik = MicInput(MEASUREMENT, "UMIK-1", umik_recording(plan, **kwargs), RATE, {"start_frame": 0})
    timing = MicInput(
        TIMING,
        "PreSonus M7",
        np.zeros(1000, np.int32),
        RATE,
        {"start_frame": 0, "playback_starts_at": ORIGIN},
    )
    return write(tmp_path, [umik, timing])


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_the_umik_take_is_resampled_onto_the_playback_grid_over_the_fit_span(tmp_path, plan):
    manifest, data = umik_take(tmp_path, plan)
    source = (
        data / load_take("long0001", manifest=manifest, data_folder=data).input(MEASUREMENT).file
    )
    before = sha256(source)
    clock = fit_playback_clock(located(plan), path_delay=PATH_DELAY)

    grid = prepare_playback_grid_take("long0001", clock=clock, manifest=manifest, data_folder=data)

    assert grid.take_id == "long0001"
    assert (grid.role, grid.mic) == (MEASUREMENT, "UMIK-1")
    assert grid.sample_rate == RATE
    assert grid.clock is clock
    assert grid.full_scale == FULL_SCALE
    g = arrivals(plan)
    start, stop = grid.valid
    assert (start, stop) == (int(np.ceil(g[0])), int(np.floor(g[-1])) + 1)
    # Each sample sits at its playback-grid position: index less the origin.
    assert grid.samples.dtype == np.float64
    assert not grid.samples.flags.writeable
    positions = np.arange(len(grid.samples)) - grid.playback_origin
    np.testing.assert_array_equal(grid.positions, positions)
    inside = (positions >= start) & (positions < stop)
    # Amplitude and polarity kept: the waveform itself, to a few 24-bit counts in
    # a peak of 0.4 of full scale, near the start and end as well as between.
    error = grid.samples[inside] - sound(positions[inside])
    assert np.abs(error).max() < 4.0, np.abs(error).max()
    assert np.abs(error[:200]).max() < 4.0
    assert np.abs(error[-200:]).max() < 4.0
    np.testing.assert_allclose(
        grid.segment(start, start + 5), sound(np.arange(start, start + 5)), atol=4.0
    )
    # Outside the fit span the samples are unavailable, and say so.
    assert np.isnan(grid.samples[~inside]).all()
    assert (~inside).sum() > 0
    with pytest.raises(UnavailableSamples, match="outside"):
        grid.segment(start - 1, start + 10)
    with pytest.raises(UnavailableSamples, match="outside"):
        grid.segment(stop - 10, stop + 1)
    # The source FLAC is untouched and still loads against its checksum.
    assert sha256(source) == before
    load_take("long0001", manifest=manifest, data_folder=data)


def test_a_recording_that_ends_inside_the_interpolation_window_loses_those_samples(tmp_path, plan):
    manifest, data = umik_take(tmp_path, plan, after_last=10)
    clock = fit_playback_clock(located(plan), path_delay=PATH_DELAY)

    grid = prepare_playback_grid_take("long0001", clock=clock, manifest=manifest, data_folder=data)

    start, stop = grid.valid
    assert stop < arrivals(plan)[-1]
    last = umik_knots(plan)[-1] + 10 - 1  # the recording's last sample
    assert umik_to_playback(plan, last) - (stop - 1) == pytest.approx(HALF_WIDTH, abs=1.0)
    positions = grid.positions
    inside = (positions >= start) & (positions < stop)
    error = grid.samples[inside] - sound(positions[inside])
    assert np.abs(error[-200:]).max() < 4.0
    assert np.isnan(grid.samples[~inside]).all()


def test_a_shared_clock_xlr_take_keeps_its_samples_at_the_supplied_origin(tmp_path):
    samples = np.round(sound(np.arange(-1500, 20_000) + 0.5)).astype(np.int32)
    xlr = MicInput(
        MEASUREMENT,
        "XLR measurement mic",
        samples,
        RATE,
        {"start_frame": 0, "playback_starts_at": 1500},
    )
    manifest, data = write(tmp_path, [xlr], take_id="xlr0001")
    source = (
        data / load_take("xlr0001", manifest=manifest, data_folder=data).input(MEASUREMENT).file
    )
    before = sha256(source)

    grid = prepare_playback_grid_take("xlr0001", manifest=manifest, data_folder=data)

    assert grid.clock is None
    assert grid.mic == "XLR measurement mic"
    assert grid.playback_origin == 1500
    assert grid.valid == (-1500, len(samples) - 1500)
    np.testing.assert_array_equal(grid.samples, samples)
    assert grid.samples.dtype == np.float64
    np.testing.assert_array_equal(grid.segment(0, 3), samples[1500:1503])
    with pytest.raises(UnavailableSamples):
        grid.segment(-1501, 0)
    assert sha256(source) == before

    # An origin supplied by the caller is used as given, and must agree with the
    # capture's when it has one.
    again = prepare_playback_grid_take(
        "xlr0001", playback_starts_at=1500, manifest=manifest, data_folder=data
    )
    np.testing.assert_array_equal(again.samples, samples)
    with pytest.raises(ValueError, match="1500"):
        prepare_playback_grid_take(
            "xlr0001", playback_starts_at=1499, manifest=manifest, data_folder=data
        )


def test_a_shared_clock_take_without_an_origin_takes_it_from_the_caller(tmp_path):
    samples = np.arange(-50, 50, dtype=np.int32)
    xlr = MicInput(
        MEASUREMENT,
        "XLR measurement mic",
        samples,
        RATE,
        {"start_frame": 0},
        settings={"clock": AUDIOBOX},
    )
    manifest, data = write(tmp_path, [xlr], take_id="xlr0002")

    grid = prepare_playback_grid_take(
        "xlr0002", playback_starts_at=50, manifest=manifest, data_folder=data
    )

    assert grid.playback_origin == 50
    assert grid.valid == (-50, 50)
    np.testing.assert_array_equal(grid.segment(-2, 2), [-2, -1, 0, 1])


def test_takes_that_cannot_be_put_on_the_grid_are_refused(tmp_path, plan):
    manifest, data = umik_take(tmp_path, plan)
    clock = fit_playback_clock(located(plan), path_delay=PATH_DELAY)
    with pytest.raises(ValueError, match="own clock"):
        prepare_playback_grid_take("long0001", manifest=manifest, data_folder=data)
    with pytest.raises(ValueError, match="playback clock"):
        prepare_playback_grid_take(
            "long0001", role=TIMING, clock=clock, manifest=manifest, data_folder=data
        )
    other = type(clock)(**{**clock.__dict__, "take_id": "long0002"})
    with pytest.raises(ValueError, match="long0002"):
        prepare_playback_grid_take("long0001", clock=other, manifest=manifest, data_folder=data)
    with pytest.raises(ValueError, match="own clock"):
        prepare_playback_grid_take(
            "long0001", clock=clock, playback_starts_at=5, manifest=manifest, data_folder=data
        )


def test_a_caller_origin_is_refused_for_an_input_on_its_own_clock(tmp_path, plan):
    # The capture names each input's clock: the UMIK-1's is not the playback
    # clock, the clock of the timing input that records where playback began.
    umik = MicInput(
        MEASUREMENT,
        "UMIK-1",
        umik_recording(plan),
        RATE,
        {"start_frame": 0},
        settings={"clock": UMIK_1},
    )
    timing = MicInput(
        TIMING,
        "PreSonus M7",
        np.zeros(1000, np.int32),
        RATE,
        {"start_frame": 0, "playback_starts_at": ORIGIN},
        settings={"clock": AUDIOBOX},
    )
    manifest, data = write(tmp_path, [umik, timing])
    with pytest.raises(ValueError, match="own clock"):
        prepare_playback_grid_take(
            "long0001", playback_starts_at=8123, manifest=manifest, data_folder=data
        )


def test_a_caller_origin_is_refused_for_a_umik_when_no_input_names_its_clock(tmp_path, plan):
    manifest, data = umik_take(tmp_path, plan)
    with pytest.raises(ValueError, match="own clock"):
        prepare_playback_grid_take(
            "long0001", playback_starts_at=8123, manifest=manifest, data_folder=data
        )


def umik_on_its_clock(plan):
    return MicInput(
        MEASUREMENT,
        "UMIK-1",
        umik_recording(plan),
        RATE,
        {"start_frame": 0},
        settings={"clock": UMIK_1},
    )


def test_a_caller_origin_is_refused_for_a_umik_that_is_the_only_input(tmp_path, plan):
    # D-19: the UMIK-1 is always on its own clock, even when no input records
    # where playback began.
    manifest, data = write(tmp_path, [umik_on_its_clock(plan)])
    with pytest.raises(ValueError, match="own clock"):
        prepare_playback_grid_take(
            "long0001", playback_starts_at=10, manifest=manifest, data_folder=data
        )


def test_a_caller_origin_is_refused_for_a_umik_when_no_input_records_the_origin(tmp_path, plan):
    timing = MicInput(
        TIMING,
        "PreSonus M7",
        np.zeros(1000, np.int32),
        RATE,
        {"start_frame": 0},
        settings={"clock": AUDIOBOX},
    )
    manifest, data = write(tmp_path, [umik_on_its_clock(plan), timing])
    with pytest.raises(ValueError, match="own clock"):
        prepare_playback_grid_take(
            "long0001", playback_starts_at=10, manifest=manifest, data_folder=data
        )


def test_a_caller_origin_is_refused_for_an_input_off_the_drive_clock(tmp_path):
    # The drive names the playback clock; an input on another clock is on its own.
    xlr = MicInput(
        MEASUREMENT,
        "XLR measurement mic",
        np.arange(-50, 50, dtype=np.int32),
        RATE,
        {"start_frame": 0},
        settings={"clock": "another interface"},
    )
    drive = Drive(
        samples=np.zeros((100, 2), np.int32),
        sample_rate=RATE,
        routing={"left": 0, "right": 1},
        playback={"clock": AUDIOBOX, "start_frame": 0, "end_frame": 100},
    )
    manifest, data = tmp_path / "takes.toml", tmp_path / "data"
    write_take(
        "xlr0003",
        position="T0",
        level="listening",
        day="2026-12-05",
        stimulus="generated tones seed 140",
        portion="training",
        inputs=[xlr],
        drive=drive,
        manifest=manifest,
        data_folder=data,
    )
    with pytest.raises(ValueError, match="own clock"):
        prepare_playback_grid_take(
            "xlr0003", playback_starts_at=50, manifest=manifest, data_folder=data
        )
