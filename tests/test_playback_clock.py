"""The sweep markers found on both mics of a long take define a map from the
UMIK-1's clock to the playback clock (#139, D-19, P-11, P-34).

Nothing here plays or records. Each take is synthetic: a marker plan on the real
ten-minute schedule, and the position of every marker in each mic's samples,
worked out from a known model. The timing mic is on the playback clock and
records the interface's capture origin, the sample where playback began. Each
marker reaches it after its fixed path delay. The UMIK-1 opens an unknown time
before playback and its clock runs fast by a rate error that changes through the
take. Its path to the speakers is longer than the timing mic's by a fixed
relative path delay, which comes from a separate reference, never from the
markers."""

import numpy as np
import pytest

from speaker_correction.audio_device import MEASUREMENT, TIMING
from speaker_correction.log_sweep import LogSweep
from speaker_correction.long_take import TEN_MINUTES, plan_markers
from speaker_correction.playback_clock import fit_playback_clock
from speaker_correction.precheck import STARTING_SUSTAINED_LIMITS, cold_state
from speaker_correction.sweep_markers import (
    FOUND,
    MISSING,
    MarkerMatch,
    MicMarkers,
    TakeMarkers,
)
from speaker_correction.sweep_stimulus import sweep_stimulus

RATE = 48000
ORIGIN = 3517  # interface capture sample where playback began
TIMING_DELAY = 412.38  # drive frame to the timing mic's arrival, playback samples
PATH_DELAY = 61.27  # the UMIK-1's path less the timing mic's, playback samples
UMIK_START = 91_234.6  # UMIK-1 sample at the moment playback began
PPM_AT_START = 26.0
PPM_PER_HOUR = -3.0  # the rate error changes as the take goes on


@pytest.fixture(scope="module")
def plan():
    marker = sweep_stimulus(
        LogSweep(100.0, 16_000.0, 1.0, -24.0),
        RATE,
        limits=STARTING_SUSTAINED_LIMITS,
        history=cold_state(RATE),
        lead_s=0.25,
        tail_s=0.75,
    )
    return plan_markers(45 * 60 * RATE, marker, TEN_MINUTES)


def umik_at(playback):
    """The UMIK-1 sample at `playback` samples since playback began (playback
    clock): its rate error starts at PPM_AT_START and changes linearly."""
    g = np.asarray(playback, dtype=float)
    slope = PPM_PER_HOUR * 1e-6 / (3600 * RATE)
    return UMIK_START + g + PPM_AT_START * 1e-6 * g + slope * g**2 / 2


def arrivals(plan):
    """Where each marker reaches the UMIK-1, in samples since playback began on
    the playback clock: its drive frame plus the UMIK-1's whole path delay."""
    return np.array(plan.frames, dtype=float) + TIMING_DELAY + PATH_DELAY


def take(plan, *, timing=None, measurement=None, missing=()):
    """Synthetic TakeMarkers: every marker FOUND at its known position on both
    mics, less those in `missing` (pairs of role and ID); `timing` and
    `measurement` replace positions by ID."""
    timing_known = {
        i: ORIGIN + f + TIMING_DELAY for i, f in zip(plan.ids, plan.frames, strict=True)
    }
    umik_known = dict(zip(plan.ids, umik_at(arrivals(plan)).tolist(), strict=True))
    timing_known.update(timing or {})
    umik_known.update(measurement or {})
    checks = {c.marker: c for c in plan.checks}

    def mic(role, name, known, start):
        matches = []
        for marker_id, frame in zip(plan.ids, plan.frames, strict=True):
            gone = (role, marker_id) in missing
            matches.append(
                MarkerMatch(
                    marker=marker_id,
                    status=MISSING if gone else FOUND,
                    position=None if gone else known[marker_id],
                    scheduled=float(frame),
                    window=(0, 1),
                    peak_ratio=0.0 if gone else 500.0,
                    runner_up=0.0 if gone else 0.3,
                    fit=marker_id in plan.fit,
                    check=checks.get(marker_id),
                )
            )
        return MicMarkers(role, name, RATE, tuple(matches), playback_starts_at=start)

    return TakeMarkers(
        take_id="long0001",
        plan=plan,
        mics=(
            mic(MEASUREMENT, "UMIK-1", umik_known, None),
            mic(TIMING, "PreSonus M7", timing_known, ORIGIN),
        ),
    )


def test_the_map_puts_each_fit_marker_where_it_reached_the_umik_on_the_playback_grid(plan):
    clock = fit_playback_clock(take(plan), path_delay=PATH_DELAY)

    expected = arrivals(plan)
    assert clock.fit_markers == plan.ids
    np.testing.assert_allclose(clock.playback_positions, expected, atol=1e-6)
    np.testing.assert_allclose(clock.measurement_positions, umik_at(expected), atol=1e-6)
    np.testing.assert_allclose(clock.to_playback(umik_at(expected)), expected, atol=1e-6)
    np.testing.assert_allclose(clock.to_measurement(expected), umik_at(expected), atol=1e-6)
    assert clock.capture_origin == ORIGIN
    assert clock.path_delay == PATH_DELAY
    assert clock.span == pytest.approx((expected[0], expected[-1]))


def test_each_interval_gives_the_umik_rate_with_the_path_delay_kept_out(plan):
    clock = fit_playback_clock(take(plan), path_delay=PATH_DELAY)
    shifted = fit_playback_clock(take(plan), path_delay=PATH_DELAY + 37.5)

    expected = arrivals(plan)
    assert [(i.first, i.last) for i in clock.intervals] == list(
        zip(plan.ids[:-1], plan.ids[1:], strict=True)
    )
    for interval, a, b in zip(clock.intervals, expected[:-1], expected[1:], strict=True):
        # The mean rate error over the interval: the rate at its midpoint.
        middle_hours = (a + b) / 2 / RATE / 3600
        assert interval.rate_ppm == pytest.approx(
            PPM_AT_START + PPM_PER_HOUR * middle_hours, abs=1e-6
        )
        assert interval.playback_span == pytest.approx((a, b))
    rates = [i.rate_ppm for i in clock.intervals]
    assert rates[0] > rates[-1]  # the rate error changed through the take
    assert [i.rate_ppm for i in shifted.intervals] == pytest.approx(rates, abs=1e-9)
    np.testing.assert_allclose(
        np.array(shifted.playback_positions) - clock.playback_positions, 37.5, atol=1e-9
    )


def test_between_markers_the_map_is_monotonic_and_follows_the_umik_clock(plan):
    clock = fit_playback_clock(take(plan), path_delay=PATH_DELAY)

    grid = np.linspace(clock.span[0] - RATE, clock.span[1] + RATE, 200_001)
    umik = clock.to_measurement(grid)
    assert np.all(np.diff(umik) > 0)
    np.testing.assert_allclose(clock.to_playback(umik), grid, atol=1e-6)
    # The rate error changes by 3 ppm an hour, so a straight line between markers
    # ten minutes apart is off by at most slope * spacing**2 / 8 in between.
    spacing = plan.interval_frames
    bound = abs(PPM_PER_HOUR) * 1e-6 / (3600 * RATE) * spacing**2 / 8
    inside = (grid >= clock.span[0]) & (grid <= clock.span[1])
    error = np.abs(umik[inside] - umik_at(grid[inside]))
    assert error.max() <= bound * 1.001
    assert error.max() > bound * 0.9


def test_a_held_out_check_marker_can_move_without_changing_the_map(plan):
    check = plan.ids[2]
    clock = fit_playback_clock(take(plan), path_delay=PATH_DELAY, held_out={check})
    moved = take(
        plan,
        timing={check: ORIGIN + plan.frames[2] + TIMING_DELAY + 25.0},
        measurement={check: float(umik_at(arrivals(plan)[2])) - 40.0},
    )
    again = fit_playback_clock(moved, path_delay=PATH_DELAY, held_out={check})

    assert check not in clock.fit_markers
    assert clock.unused == {check: "held out as a check"}
    assert again == clock
    # Not held out, the same move would change it.
    assert fit_playback_clock(moved, path_delay=PATH_DELAY) != fit_playback_clock(
        take(plan), path_delay=PATH_DELAY
    )


def test_markers_not_found_on_both_mics_are_left_out_with_their_reason(plan):
    clock = fit_playback_clock(
        take(plan, missing={(TIMING, "marker01"), (MEASUREMENT, "marker03")}),
        path_delay=PATH_DELAY,
    )
    assert clock.fit_markers == ("marker00", "marker02", "marker04", "marker05")
    assert clock.unused == {
        "marker01": "not found on the timing mic (missing)",
        "marker03": "not found on the measurement mic (missing)",
    }
    assert clock.bracketed
    # Interpolated across the gap, the map still lands on the markers it used.
    np.testing.assert_allclose(
        clock.to_playback(clock.measurement_positions), clock.playback_positions, atol=1e-9
    )


def test_fit_markers_that_do_not_bracket_the_analysis_span_are_flagged(plan):
    whole = fit_playback_clock(take(plan), path_delay=PATH_DELAY)
    assert whole.analysis_frames == (plan.frames[0], plan.frames[-1])
    assert whole.bracketed

    no_end = take(plan, missing={(MEASUREMENT, plan.ids[-1])})
    short = fit_playback_clock(no_end, path_delay=PATH_DELAY)
    assert not short.bracketed
    assert short.span[1] == pytest.approx(arrivals(plan)[-2])
    inside = (plan.frames[1] + 100, plan.frames[3])
    assert fit_playback_clock(no_end, path_delay=PATH_DELAY, analysis_frames=inside).bracketed
    held_first = fit_playback_clock(
        take(plan), path_delay=PATH_DELAY, held_out={plan.ids[0]}, analysis_frames=inside
    )
    assert held_first.bracketed
    assert not fit_playback_clock(
        take(plan), path_delay=PATH_DELAY, held_out={plan.ids[0]}
    ).bracketed


def test_a_fit_that_cannot_be_made_is_refused(plan):
    with pytest.raises(ValueError, match="needs two"):
        fit_playback_clock(
            take(plan, missing={(MEASUREMENT, i) for i in plan.ids[1:]}), path_delay=0.0
        )
    with pytest.raises(ValueError, match="not in the plan"):
        fit_playback_clock(take(plan), path_delay=0.0, held_out={"marker99"})
    with pytest.raises(ValueError, match="do not follow"):
        fit_playback_clock(take(plan, measurement={"marker02": 0.0}), path_delay=0.0)
    with pytest.raises(ValueError, match="number of samples"):
        fit_playback_clock(take(plan), path_delay=float("nan"))
    with pytest.raises(ValueError, match="ends before"):
        fit_playback_clock(take(plan), path_delay=0.0, analysis_frames=(10, 5))
    swapped = take(plan)
    swapped = type(swapped)(swapped.take_id, plan, tuple(reversed(swapped.mics)))
    with pytest.raises(ValueError, match="playback clock"):
        fit_playback_clock(
            swapped, path_delay=0.0, measurement_role=TIMING, timing_role=MEASUREMENT
        )
