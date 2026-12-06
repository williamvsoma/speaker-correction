"""The sum test's own floor from repeated interleaved sets (#175, D-16, A-09, Q-25).

Nothing here plays or records. Repeats of one sum test set are generated and
written to a take manifest in a temporary folder as the measurement program would
leave them (the routed drive with its `sum_test` table, one XLR mic on the
playback clock, a recording starting at another sample in each take, and the
warm-up in the capture table). Each repeat's residual comes from
`measure_sum_residual`.

The acoustics are known and exactly linear: the both take is the left take plus
the right take. Each recording then gets its own known noise, independent and of
equal variance unless a test says otherwise, so the floor of the three-take
comparison is 10 log10(3/2) = 1.76 dB above the difference between two takes.
Where a test asks for it, the both take of every repeat also holds the same
extra signal: a stable joint term."""

import math
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

import speaker_correction
from speaker_correction.audio_device import AUDIOBOX, MEASUREMENT
from speaker_correction.measurement import quantize_drive
from speaker_correction.playback_grid import prepare_playback_grid_take
from speaker_correction.precheck import STARTING_SUSTAINED_LIMITS, cold_state
from speaker_correction.sum_residual import measure_sum_residual
from speaker_correction.sum_test import ROUTINGS, matched_set
from speaker_correction.sum_test_floor import (
    ABOVE_FLOOR,
    INCONCLUSIVE,
    REPRODUCIBLE_EXCESS,
    WITHIN_FLOOR,
    SumTestFloorMismatch,
    estimate_sum_test_floor,
)
from speaker_correction.takes import Drive, MicInput, write_take
from speaker_correction.umik_take import CalibratedUmikTake

RATE = 48000
FRAMES = 24000  # the drive, 0.5 s
PA_PER_FULL_SCALE = 13.2
SET_ID = "sum-T0-listening"
TAIL = 2400
SETTLE = 200
NOISE_PA = 0.002  # each recording's own noise, RMS
EXTRA_HZ = 3000.0
EXTRA_PA = 0.003  # the stable joint term's amplitude
WARM_UP = "pink -30 dBFS 60 s"
START = datetime(2026, 12, 6, 10, 0)

rng = np.random.default_rng(175)
STIMULUS = 0.05 * rng.standard_normal(FRAMES)


def room(delay, gain):
    h = np.zeros(400)
    h[delay] = gain
    h[delay + 150] = 0.3 * gain
    return h


ROOMS = {"left": room(40, 2.0), "right": room(40, -1.4)}
DISTORT = {"left": lambda v: v + 0.3 * v**2, "right": lambda v: v - 0.2 * v**3}


def speaker_pressure(speaker, drive, positions):
    sound = np.convolve(DISTORT[speaker](drive), ROOMS[speaker])
    out = np.zeros(len(positions))
    inside = (positions >= 0) & (positions < len(sound))
    out[inside] = sound[positions[inside]]
    return out


def joint_term(positions):
    return EXTRA_PA * np.sin(2 * np.pi * EXTRA_HZ * positions / RATE)


def calibrated(take_id, pa, *, units="Pa", scale=PA_PER_FULL_SCALE):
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
        usable_span=(SETTLE, len(samples)),
        correction_band_hz=(100.0, 10_000.0),
        sensitivity_db=None,
        estimate=None,
    )


def write_repeats(
    folder,
    repeats=6,
    *,
    noise=None,
    common=0.0,
    extra=None,
    stimulus=None,
    warm_up=None,
    orders=None,
    clip=None,
    seed=0,
):
    """Write `repeats` repeats of the set and return their residuals and the takes'
    start times. `noise` maps a routing to its noise RMS (NOISE_PA each by
    default); `common` is the RMS of a noise every take of a repeat shares;
    `extra(repeat)` the joint term's scale in that repeat's both take (0 none);
    `stimulus(repeat)` that repeat's left samples; `warm_up(repeat, routing)` the
    capture's warm-up; `orders(repeat)` the order the three play in (rotated by
    default); `clip` a (repeat, routing) touching the rail."""
    noise = noise or dict.fromkeys(ROUTINGS, NOISE_PA)
    manifest, data = folder / "takes.toml", folder / "data"
    generator = np.random.default_rng(seed)
    residuals, started = [], {}
    clock = START
    for k in range(1, repeats + 1):
        left = STIMULUS if stimulus is None else stimulus(k)
        routed = matched_set(
            left,
            STIMULUS,
            set_id=SET_ID,
            repeat=k,
            sample_rate=RATE,
            limits=STARTING_SUSTAINED_LIMITS,
            history=cold_state(RATE),
        )
        order = orders(k) if orders else ROUTINGS[k % 3 :] + ROUTINGS[: k % 3]
        grids, pressures = {}, {}
        shared = None
        for routing in order:
            origin = 700 + 97 * k + 31 * ROUTINGS.index(routing)
            positions = np.arange(-origin, FRAMES + TAIL)
            if shared is None:
                shared = common * generator.standard_normal(FRAMES + TAIL + 2000)
            drive = routed[routing].samples
            plays = ("left", "right") if routing == "both" else (routing,)
            pa = sum(
                speaker_pressure(s, drive[:, i], positions)
                for i, s in enumerate(("left", "right"))
                if s in plays
            )
            if routing == "both" and extra is not None:
                pa = pa + extra(k) * joint_term(positions)
            pa = pa + noise[routing] * generator.standard_normal(len(positions))
            pa = pa + shared[positions + 2000]
            counts = np.round(pa / PA_PER_FULL_SCALE * 2**23).astype(np.int32)
            if clip == (k, routing):
                counts[origin + 500] = 2**23 - 1
            take_id = f"sum-{k}-{routing}"
            capture = {"setup": "xlr", "sample_rate": RATE, "frames": len(positions)}
            w = WARM_UP if warm_up is None else warm_up(k, routing)
            if w is not None:
                capture["warm_up"] = w
            write_take(
                take_id,
                position="T0",
                level="listening",
                day="2026-12-06",
                stimulus="noise seed 175",
                portion="validation",
                capture=capture,
                sum_test=routed[routing].manifest_table(),
                inputs=[
                    MicInput(
                        MEASUREMENT,
                        "XLR measurement mic",
                        counts,
                        RATE,
                        {"start_frame": 0, "playback_starts_at": origin},
                        settings={"device": AUDIOBOX, "channel": 0, "clock": AUDIOBOX},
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
                manifest=manifest,
                data_folder=data,
            )
            grids[routing] = prepare_playback_grid_take(
                take_id, manifest=manifest, data_folder=data
            )
            pressures[routing] = calibrated(take_id, pa)
            started[take_id] = clock
            clock += timedelta(minutes=1)
        residuals.append(
            measure_sum_residual(
                SET_ID, k, pressure=pressures, grid=grids, manifest=manifest, data_folder=data
            )
        )
    return residuals, started, manifest


def estimate(written, **kwargs):
    residuals, started, manifest = written
    return estimate_sum_test_floor(
        residuals, **{"started": started, "manifest": manifest, **kwargs}
    )


@pytest.fixture(scope="module")
def independent(tmp_path_factory):
    return write_repeats(tmp_path_factory.mktemp("independent"))


@pytest.fixture(scope="module")
def stable_joint_term(tmp_path_factory):
    return write_repeats(tmp_path_factory.mktemp("joint"), extra=lambda k: 1.0)


def band_of(result, hz):
    [band] = [b for b in result.bands if b.low_hz <= hz < b.high_hz]
    return band


def power(db):
    return 10 ** (db / 10)


def test_equal_independent_noise_puts_the_floor_1_8_db_above_a_two_take_difference(
    independent,
):
    result = estimate(independent)

    expected = 10 * math.log10(3 / 2)
    supported = [b for b in result.bands if b.supported]
    assert len(supported) >= 5
    for band in supported:
        # Each band holds a few hundred bins or more over 6 repeats.
        assert band.floor_to_two_take_db == pytest.approx(expected, abs=0.35)
    floor = sum(power(b.floor_db) for b in supported)
    two_take = sum(power(b.two_take_db) for b in supported)
    assert 10 * math.log10(floor / two_take) == pytest.approx(expected, abs=0.1)
    # The floor is the known noise of three recordings in each band.
    for band in supported:
        share = (band.high_hz - band.low_hz) / (RATE / 2)
        known = 10 * math.log10(3 * NOISE_PA**2 * share / 20e-6**2)
        assert band.floor_db == pytest.approx(known, abs=0.5)
        # Independent recordings: the floor is the three conditions' variability.
        assert band.dependence_db == pytest.approx(0.0, abs=0.35)
        for routing in ROUTINGS:
            assert band.variability_db[routing] == pytest.approx(
                known - 10 * math.log10(3), abs=0.5
            )
        assert band.status == WITHIN_FLOOR
        assert band.persistent_db < band.floor_db - 6
        assert len(band.repeat_residual_db) == 6
    assert result.gaps == ()
    assert result.verdict == WITHIN_FLOOR
    assert result.repeats == (1, 2, 3, 4, 5, 6)


def test_a_stable_joint_term_stays_visible_above_the_repeat_variability(stable_joint_term):
    result = estimate(stable_joint_term)

    band = band_of(result, EXTRA_HZ)
    assert band.supported
    assert band.status == ABOVE_FLOOR
    # The persistent residual is the joint term, debiased of the noise left in a
    # mean of six repeats; the floor in its band is the noise alone.
    start, stop = result.span
    term = joint_term(np.arange(start, stop))
    expected = 10 * math.log10(np.mean(term**2) / 20e-6**2)
    assert band.persistent_db == pytest.approx(expected, abs=0.3)
    share = (band.high_hz - band.low_hz) / (RATE / 2)
    assert band.floor_db == pytest.approx(
        10 * math.log10(3 * NOISE_PA**2 * share / 20e-6**2), abs=0.5
    )
    assert band.persistent_to_floor_db > 4  # 5.0 dB expected
    # Every repeat's residual holds it.
    assert min(band.repeat_residual_db) > band.floor_db + 3
    assert [b for b in result.above_floor] == [band]
    assert result.verdict == REPRODUCIBLE_EXCESS
    assert "above_floor" in result.describe()
    assert result.result()["verdict"] == REPRODUCIBLE_EXCESS


def test_a_joint_term_in_one_repeat_only_is_repeat_variability_not_a_persistent_residual(
    tmp_path,
):
    written = write_repeats(tmp_path, extra=lambda k: 3.0 if k == 2 else 0.0)

    result = estimate(written)

    band = band_of(result, EXTRA_HZ)
    assert band.status == WITHIN_FLOOR
    # The floor in that band rises by the burst's share of one repeat in six.
    start, stop = result.span
    term = 3.0 * joint_term(np.arange(start, stop))
    assert band.floor_db > 10 * math.log10(np.mean(term**2) / 6 / 20e-6**2) - 0.5
    assert result.verdict == WITHIN_FLOOR


def test_noise_the_three_recordings_share_is_counted_as_it_acts_on_the_residual(tmp_path):
    # Only a noise common to the three takes of each repeat: in a residual it
    # appears once (both - left - right), not three times.
    written = write_repeats(tmp_path, noise=dict.fromkeys(ROUTINGS, 0.0), common=NOISE_PA)

    result = estimate(written)

    for band in (b for b in result.bands if b.supported):
        assert band.dependence_db == pytest.approx(-10 * math.log10(3), abs=0.35)
        share = (band.high_hz - band.low_hz) / (RATE / 2)
        assert band.floor_db == pytest.approx(
            10 * math.log10(NOISE_PA**2 * share / 20e-6**2), abs=0.5
        )
    assert "exchangeable" in result.dependence
    assert "dependence" in result.describe()


def test_unequal_noise_is_read_in_each_condition(tmp_path):
    noise = {"left": NOISE_PA, "right": NOISE_PA, "both": 2 * NOISE_PA}
    result = estimate(write_repeats(tmp_path, noise=noise))

    band = band_of(result, 1000.0)
    assert band.variability_db["both"] - band.variability_db["left"] == pytest.approx(6.02, abs=0.6)
    # Floor: 1 + 1 + 4 noise powers; two-take difference: 2 (1 + 1 + 4) / 3.
    assert band.floor_to_two_take_db == pytest.approx(10 * math.log10(3 / 2), abs=0.35)
    assert band.floor_db - band.variability_db["left"] == pytest.approx(10 * math.log10(6), abs=0.6)


def test_takes_without_start_times_leave_the_interleaving_unshown(independent):
    residuals, started, manifest = independent

    result = estimate_sum_test_floor(residuals, manifest=manifest)

    assert result.order is None
    assert result.verdict == INCONCLUSIVE
    assert any("interleaving is not shown" in gap for gap in result.gaps)


def test_start_times_mixing_aware_and_naive_are_a_gap_naming_the_takes(independent):
    residuals, started, manifest = independent
    mixed = dict(started)
    mixed["sum-2-right"] = started["sum-2-right"].replace(tzinfo=UTC)
    mixed["sum-3-both"] = started["sum-3-both"].replace(tzinfo=UTC).isoformat()

    result = estimate_sum_test_floor(residuals, started=mixed, manifest=manifest)

    assert result.order is None
    assert result.verdict == INCONCLUSIVE
    [gap] = [g for g in result.gaps if "time zone" in g]
    assert "'sum-2-right', 'sum-3-both'" in gap
    assert "'sum-1-left'" in gap
    assert "interleaving is not shown" in gap


def test_a_start_time_that_does_not_read_as_iso_is_a_gap_naming_the_take(independent):
    residuals, started, manifest = independent
    bad = {**started, "sum-1-both": "ten past ten", "sum-2-left": 1765015800}

    result = estimate_sum_test_floor(residuals, started=bad, manifest=manifest)

    assert result.order is None
    assert result.verdict == INCONCLUSIVE
    [gap] = [g for g in result.gaps if "not a time" in g]
    assert "'sum-1-both' ('ten past ten')" in gap
    assert "'sum-2-left' (1765015800)" in gap
    assert "interleaving is not shown" in gap


def test_repeats_not_played_one_after_another_are_not_interleaved(independent):
    residuals, started, manifest = independent
    # Every left take first, then every right take, then every both take.
    blocked = {
        take: START + timedelta(minutes=10 * ROUTINGS.index(take.split("-")[2]) + k)
        for k, take in enumerate(started)
    }

    result = estimate_sum_test_floor(residuals, started=blocked, manifest=manifest)

    assert any("not interleaved" in gap for gap in result.gaps)
    assert result.verdict == INCONCLUSIVE


def test_every_repeat_in_one_order_is_a_gap(tmp_path):
    written = write_repeats(tmp_path, repeats=3, orders=lambda k: ROUTINGS)

    result = estimate(written)

    assert result.order == (ROUTINGS,) * 3
    assert [g for g in result.gaps if "order effect" in g]
    assert result.verdict == INCONCLUSIVE


def test_unmatched_or_unrecorded_warm_up_is_a_gap(tmp_path):
    def warm_up(k, routing):
        if (k, routing) == (2, "left"):
            return None
        return "pink -20 dBFS 60 s" if (k, routing) == (3, "both") else WARM_UP

    result = estimate(write_repeats(tmp_path, repeats=3, warm_up=warm_up))

    assert result.gaps == (
        "no warm-up recorded (capture warm_up) for take(s) 'sum-2-left'",
        f"the warm-ups are not matched: {WARM_UP!r} before 'sum-1-left', 'sum-1-right', "
        "'sum-1-both', 'sum-2-right', 'sum-2-both', 'sum-3-left', 'sum-3-right'; "
        "'pink -20 dBFS 60 s' before 'sum-3-both'",
    )


def test_two_repeats_or_a_clipped_take_are_gaps(tmp_path):
    result = estimate(write_repeats(tmp_path, repeats=2, clip=(2, "right")))

    assert result.gaps == (
        "only 2 repeats: at least 3 are needed to read the repeat variability",
        f"repeat 2 take 'sum-2-right' {MEASUREMENT} is clipped (1 samples)",
    )
    assert result.verdict == INCONCLUSIVE
    assert "evidence gaps" in result.describe()


def test_repeats_of_other_samples_or_mismatched_residuals_are_refused(tmp_path, independent):
    other = write_repeats(tmp_path, repeats=3, stimulus=lambda k: -STIMULUS if k == 3 else STIMULUS)
    with pytest.raises(SumTestFloorMismatch) as raised:
        estimate(other)
    assert [p for p in raised.value.problems if "speakers' samples" in p] == [
        "repeat 3 take 'sum-3-left': its speakers' samples are not those of repeat 1's "
        "'sum-1-left'",
        "repeat 3 take 'sum-3-both': its speakers' samples are not those of repeat 1's "
        "'sum-1-both'",
    ]

    residuals, started, manifest = independent
    with pytest.raises(SumTestFloorMismatch, match="repeat 1 is given twice"):
        estimate_sum_test_floor([residuals[0], residuals[0]], manifest=manifest)
    with pytest.raises(SumTestFloorMismatch, match="two repeats or more"):
        estimate_sum_test_floor(residuals[:1], manifest=manifest)


def test_the_result_is_plain_json(independent):
    import json

    result = estimate(independent).result()

    text = json.dumps(result, allow_nan=False)
    assert json.loads(text)["verdict"] == WITHIN_FLOOR
    assert set(result["bands"][0]) >= {"floor_db", "two_take_db", "persistent_db", "status"}
    assert result["order"][0] == ["right", "both", "left"]


def test_the_package_root_gives_it_and_loads_no_audio_device():
    import subprocess
    import sys

    assert speaker_correction.estimate_sum_test_floor is estimate_sum_test_floor
    code = (
        "import sys, speaker_correction; "
        "assert speaker_correction.estimate_sum_test_floor; "
        "assert 'speaker_correction.audio_device' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
