"""The acoustic sum residual of one matched left, right and both set (#174, D-14,
D-16, A-01, A-09, Q-25).

Nothing here plays or records. Three takes of one sum test set are generated and
written to a take manifest in a temporary folder, as the measurement program
would leave them: the routed drive with its `sum_test` table, and one mic on the
playback clock (the XLR fallback) whose recording starts at a different sample in
each take, so the residual is only zero if the takes are put on the playback grid.

The acoustics are known. Both speakers play the same samples. Each speaker
distorts them its own way (left v + 0.3 v^2, right v - 0.2 v^3), and the right
speaker's sound reaches the mic at the same time in opposite polarity, 0.7 as
loud, so the two partly cancel. Air and room are linear (A-01): the both take is
the left take plus the right take, plus, where a test asks for it, a known extra
signal that neither solo holds.

Calibrated pressure is passed in the representation `calibrate_umik_take`
returns, built here directly: no UMIK-1 calibration file is read."""

import numpy as np
import pytest

from speaker_correction.audio_device import AUDIOBOX, MEASUREMENT
from speaker_correction.measurement import quantize_drive
from speaker_correction.playback_grid import prepare_playback_grid_take
from speaker_correction.precheck import STARTING_SUSTAINED_LIMITS, cold_state
from speaker_correction.sum_residual import SumResidualMismatch, measure_sum_residual
from speaker_correction.sum_test import matched_set
from speaker_correction.takes import Drive, MicInput, write_take
from speaker_correction.umik_take import CalibratedUmikTake

RATE = 48000
FRAMES = 9600  # the drive, 0.2 s
PA_PER_FULL_SCALE = 13.2
SET_ID = "sum-T0-listening"
ORIGINS = {"left": 1000, "right": 1373, "both": 777}  # where each recording's playback began
TAILS = {"left": 2400, "right": 2000, "both": 2600}  # recorded after the drive ended
SETTLE = 200  # each pressure's usable span starts this many samples in
EXTRA_HZ = 3000.0

rng = np.random.default_rng(174)
STIMULUS = 0.05 * rng.standard_normal(FRAMES)


def room(delay, gain):
    """A speaker's path to the mic: a direct sound and a weaker reflection."""
    h = np.zeros(400)
    h[delay] = gain
    h[delay + 150] = 0.3 * gain
    return h


ROOMS = {"left": room(40, 2.0), "right": room(40, -1.4)}
DISTORT = {"left": lambda v: v + 0.3 * v**2, "right": lambda v: v - 0.2 * v**3}


def extra_signal(positions):
    """A tone burst only the both take holds, from grid position 2000 to 6000."""
    burst = (positions >= 2000) & (positions < 6000)
    return np.where(burst, 0.02 * np.sin(2 * np.pi * EXTRA_HZ * positions / RATE), 0.0)


def speaker_pressure(speaker, drive, positions):
    """What one speaker alone puts at the mic, in pascals, at grid `positions`."""
    sound = np.convolve(DISTORT[speaker](drive), ROOMS[speaker])
    out = np.zeros(len(positions))
    inside = (positions >= 0) & (positions < len(sound))
    out[inside] = sound[positions[inside]]
    return out


def pressure_at(routing, drive, positions, extra):
    """The pressure at the mic in one take at grid `positions`."""
    plays = ("left", "right") if routing == "both" else (routing,)
    out = sum(
        speaker_pressure(s, drive[:, i], positions)
        for i, s in enumerate(("left", "right"))
        if s in plays
    )
    if routing == "both" and extra:
        out = out + extra_signal(positions)
    return out


@pytest.fixture
def folders(tmp_path):
    return tmp_path / "takes.toml", tmp_path / "data"


def routed_set():
    return matched_set(
        STIMULUS,
        STIMULUS,
        set_id=SET_ID,
        repeat=1,
        sample_rate=RATE,
        limits=STARTING_SUSTAINED_LIMITS,
        history=cold_state(RATE),
    )


def write_set(folders, *, extra=True, changes=None, clip=None, channels=None):
    """Write the three takes and return, by routing, its grid take and its
    calibrated pressure. `changes` maps a routing to manifest fields to change;
    `clip` names a routing whose recording touches the 24-bit rail once;
    `channels` maps a routing to the interface channel its mic is on (0)."""
    channels = channels or {}
    manifest, data = folders
    changes = changes or {}
    grids, pressures = {}, {}
    for routing, routed in routed_set().items():
        drive = routed.samples
        origin = ORIGINS[routing]
        positions = np.arange(-origin, FRAMES + TAILS[routing])
        pa = pressure_at(routing, drive, positions, extra)
        counts = np.round(pa / PA_PER_FULL_SCALE * 2**23).astype(np.int32)
        if clip == routing:
            counts[origin + 500] = 2**23 - 1
        take_id = f"sum-1-{routing}"
        fields = dict(
            position="T0",
            level="listening",
            day="2026-12-06",
            stimulus="noise seed 174",
            portion="validation",
            capture={"setup": "xlr", "sample_rate": RATE, "frames": len(positions)},
            sum_test=routed.manifest_table(),
            inputs=[
                MicInput(
                    MEASUREMENT,
                    "XLR measurement mic",
                    counts,
                    RATE,
                    {"start_frame": 0, "playback_starts_at": origin},
                    settings={
                        "device": AUDIOBOX,
                        "channel": channels.get(routing, 0),
                        "clock": AUDIOBOX,
                    },
                )
            ],
            drive=Drive(
                samples=quantize_drive(np.asarray(drive)),
                sample_rate=RATE,
                routing={"left": 0, "right": 1},
                playback={
                    "clock": AUDIOBOX,
                    "start_frame": 0,
                    "end_frame": FRAMES,
                    "frames": FRAMES,
                    "frames_played": FRAMES,
                },
            ),
        )
        fields.update(changes.get(routing, {}))
        write_take(take_id, manifest=manifest, data_folder=data, **fields)
        grid = prepare_playback_grid_take(take_id, manifest=manifest, data_folder=data)
        grids[routing] = grid
        pressures[routing] = calibrated(take_id, pa)
    return grids, pressures


def calibrated(take_id, pa, *, units="Pa", scale=PA_PER_FULL_SCALE, settle=SETTLE):
    """Pressure in the representation `calibrate_umik_take` returns, for the
    whole valid span of the take's playback-grid samples."""
    samples = np.asarray(pa, dtype=float).reshape(-1, 1)
    samples.flags.writeable = False
    return CalibratedUmikTake(
        take_id=take_id,
        role=MEASUREMENT,
        samples=samples,
        sample_rate=RATE,
        units=units,
        pa_per_full_scale=scale,
        grid="playback",
        usable_span=(settle, len(samples)),
        correction_band_hz=(100.0, 10_000.0),
        sensitivity_db=None,
        estimate=None,
    )


def measure(folders, grids, pressures, **kwargs):
    manifest, data = folders
    return measure_sum_residual(
        SET_ID, 1, pressure=pressures, grid=grids, manifest=manifest, data_folder=data, **kwargs
    )


def test_the_residual_is_the_extra_signal_in_the_both_take(folders):
    grids, pressures = write_set(folders, extra=True)

    result = measure(folders, grids, pressures)

    start, stop = result.span
    # The common span: the latest usable start and the earliest usable end.
    assert start == max(SETTLE - ORIGINS[r] for r in ORIGINS)
    assert stop == min(FRAMES + TAILS[r] for r in TAILS)
    positions = np.arange(start, stop)
    expected = extra_signal(positions)
    assert np.abs(result.residual - expected).max() < 1e-12 * np.abs(expected).max()
    assert result.takes == {"left": "sum-1-left", "right": "sum-1-right", "both": "sum-1-both"}
    assert result.units == "Pa"
    assert result.clipping == ()


def test_without_the_extra_signal_the_residual_is_zero_within_numerical_precision(folders):
    grids, pressures = write_set(folders, extra=False)

    result = measure(folders, grids, pressures)

    # Each speaker's own distortion and their partial cancellation are in the
    # solo takes, so the signed sum leaves nothing but rounding.
    peak = np.abs(result.both).max()
    assert peak > 0.05
    assert np.abs(result.residual).max() < 1e-14 * peak
    assert result.residual_db < result.both_db - 250


def test_the_solos_add_with_their_signs(folders):
    grids, pressures = write_set(folders, extra=False)

    result = measure(folders, grids, pressures)

    left, right = result.aligned["left"], result.aligned["right"]
    np.testing.assert_array_equal(result.solo_sum, left + right)
    # Partial cancellation: the both take is quieter than the left take alone.
    assert np.sqrt(np.mean(result.both**2)) < 0.5 * np.sqrt(np.mean(left**2))
    for band in result.bands:
        assert band.solo_sum_db == pytest.approx(band.both_db, abs=1e-6)


def test_the_extra_signal_shows_in_its_own_band(folders):
    grids, pressures = write_set(folders, extra=True)

    result = measure(folders, grids, pressures)

    [band] = [b for b in result.bands if b.low_hz <= EXTRA_HZ < b.high_hz]
    start, stop = result.span
    burst = extra_signal(np.arange(start, stop))
    # Nearly all of the burst's energy is in its octave; the level is dB SPL.
    expected = 10 * np.log10(np.mean(burst**2) / 20e-6**2)
    assert band.residual_db == pytest.approx(expected, abs=0.1)
    assert band.supported
    others = [b.residual_db for b in result.bands if b is not band]
    assert max(others) < band.residual_db - 20
    # The bands' powers add up to no more than the whole residual.
    total = sum(10 ** (b.residual_db / 10) for b in result.bands)
    assert 10 * np.log10(total) <= result.residual_db + 1e-9
    assert "sum test set 'sum-T0-listening' repeat 1" in result.describe()


def test_the_residual_is_not_normalised_take_by_take(folders):
    grids, pressures = write_set(folders, extra=True)
    louder = {r: calibrated(p.take_id, 2 * p.samples[:, 0]) for r, p in pressures.items()}

    quiet = measure(folders, grids, pressures)
    loud = measure(folders, grids, louder)

    np.testing.assert_allclose(loud.residual, 2 * quiet.residual, rtol=0, atol=1e-15)
    assert loud.residual_db - quiet.residual_db == pytest.approx(20 * np.log10(2), abs=1e-9)
    # Only the both take louder: the residual grows by what the both take gained.
    changed = measure(folders, grids, dict(pressures, both=louder["both"]))
    np.testing.assert_allclose(changed.residual, quiet.residual + quiet.both, atol=1e-15)


def test_relative_pressure_gives_levels_re_full_scale(folders):
    grids, pressures = write_set(folders, extra=True)
    relative = {
        r: calibrated(p.take_id, p.samples[:, 0] / PA_PER_FULL_SCALE, units="relative", scale=None)
        for r, p in pressures.items()
    }

    pa = measure(folders, grids, pressures)
    rel = measure(folders, grids, relative)

    assert rel.units == "relative"
    shift = 20 * np.log10(PA_PER_FULL_SCALE / 20e-6)
    assert pa.residual_db - rel.residual_db == pytest.approx(shift, abs=1e-6)


def test_a_clipped_take_is_reported_with_its_take_id(folders):
    grids, pressures = write_set(folders, extra=True, clip="right")

    result = measure(folders, grids, pressures)

    assert [(c.take_id, c.role, c.samples) for c in result.clipping] == [
        ("sum-1-right", MEASUREMENT, 1)
    ]
    assert not result.clean
    assert "sum-1-right" in result.describe()


def mismatch(folders, grids, pressures):
    with pytest.raises(SumResidualMismatch) as raised:
        measure(folders, grids, pressures)
    return raised.value


def test_pressure_in_other_units_or_on_another_constant_is_refused(folders):
    grids, pressures = write_set(folders)
    left, right = pressures["left"], pressures["right"]
    other_units = dict(
        pressures,
        left=calibrated(left.take_id, left.samples[:, 0], units="relative", scale=None),
    )
    other_scale = dict(pressures, right=calibrated(right.take_id, right.samples[:, 0], scale=14.0))

    assert [t for t, _ in mismatch(folders, grids, other_units).problems] == ["sum-1-left"]
    error = mismatch(folders, grids, other_scale)
    assert [t for t, _ in error.problems] == ["sum-1-right"]
    assert "14.0" in str(error)


def test_pressure_or_grid_of_another_take_or_length_is_refused(folders):
    grids, pressures = write_set(folders)
    swapped = dict(pressures, left=pressures["right"])
    both = pressures["both"]
    short = dict(pressures, both=calibrated(both.take_id, both.samples[:-1, 0]))
    wrong_grid = dict(grids, right=grids["both"])

    assert "pressure given is of take 'sum-1-right'" in str(mismatch(folders, grids, swapped))
    assert [t for t, _ in mismatch(folders, grids, short).problems] == ["sum-1-both"]
    assert "grid take given is of take 'sum-1-both'" in str(
        mismatch(folders, wrong_grid, pressures)
    )


def test_capture_that_differs_between_the_takes_is_refused(folders):
    gain = {"capture": {"setup": "xlr", "sample_rate": RATE, "input_gain_db": 30}}
    grids, pressures = write_set(folders, changes={"right": gain})

    error = mismatch(folders, grids, pressures)

    assert error.problems == (("sum-1-right", "capture input_gain_db 30, the both take's None"),)


def test_another_mic_setting_is_refused(folders):
    # The left take's mic is on another channel of the interface.
    grids, pressures = write_set(folders, channels={"left": 1})

    error = mismatch(folders, grids, pressures)

    assert error.problems == (("sum-1-left", "input setting channel 1, the both take's 0"),)


def test_a_take_at_another_mic_position_is_refused(folders):
    grids, pressures = write_set(folders, changes={"left": {"position": "T1"}})

    error = mismatch(folders, grids, pressures)

    assert error.problems == (("sum-1-left", "its position is 'T1', the both take's 'T0'"),)


def test_a_solo_naming_other_speaker_samples_than_the_both_take_is_refused(folders):
    other = matched_set(
        STIMULUS,
        -STIMULUS,
        set_id=SET_ID,
        repeat=1,
        sample_rate=RATE,
        limits=STARTING_SUSTAINED_LIMITS,
        history=cold_state(RATE),
    )["right"]
    drive = Drive(
        quantize_drive(np.array(other.samples)), RATE, {"left": 0, "right": 1}, playback()
    )
    grids, pressures = write_set(
        folders, changes={"right": {"sum_test": other.manifest_table(), "drive": drive}}
    )

    error = mismatch(folders, grids, pressures)

    assert error.problems == (
        ("sum-1-right", "the right speaker's samples are not those it gets in the both take"),
    )


def playback(frames_played=FRAMES):
    return {
        "clock": AUDIOBOX,
        "start_frame": 0,
        "end_frame": frames_played,
        "frames": FRAMES,
        "frames_played": frames_played,
    }


def test_a_drive_that_is_not_the_sets_samples_or_did_not_play_whole_is_refused(folders):
    other = np.array(routed_set()["left"].samples)
    other[100, 0] += 2**-23
    drive = Drive(quantize_drive(other), RATE, {"left": 0, "right": 1}, playback(FRAMES - 10))
    grids, pressures = write_set(folders, changes={"left": {"drive": drive}})

    error = mismatch(folders, grids, pressures)

    assert [take for take, _ in error.problems] == ["sum-1-left", "sum-1-left"]
    assert "saved drive is not the samples its set names" in str(error)
    assert "did not play whole" in str(error)


def test_a_solo_whose_other_speaker_is_not_silent_is_refused(folders):
    leaky = np.array(routed_set()["right"].samples)
    leaky[50, 0] = 2**-23
    drive = Drive(quantize_drive(leaky), RATE, {"left": 0, "right": 1}, playback())
    grids, pressures = write_set(folders, changes={"right": {"drive": drive}})

    error = mismatch(folders, grids, pressures)

    assert error.problems == (("sum-1-right", "the left speaker is not silent in the right take"),)


def test_takes_with_no_common_span_are_refused(folders):
    grids, pressures = write_set(folders)
    both = pressures["both"]
    late = dict(
        pressures, both=calibrated(both.take_id, both.samples[:, 0], settle=len(both.samples))
    )

    assert "no grid position in common" in str(mismatch(folders, grids, late))


def test_an_unknown_set_or_missing_pressure_is_refused(folders):
    grids, pressures = write_set(folders)
    manifest, data = folders

    with pytest.raises(SumResidualMismatch, match="no such set"):
        measure_sum_residual(
            SET_ID, 2, pressure=pressures, grid=grids, manifest=manifest, data_folder=data
        )
    with pytest.raises(SumResidualMismatch, match="no pressure is given for the left take"):
        measure(folders, grids, {r: pressures[r] for r in ("right", "both")})


def test_a_recording_that_changed_since_the_take_is_refused(folders):
    grids, pressures = write_set(folders)
    _, data = folders
    (data / grids["both"].file).write_bytes(b"not the take")

    error = mismatch(folders, grids, pressures)

    assert [take for take, _ in error.problems] == ["sum-1-both"]
