"""The output check's runaway metric (P-22), Python reference: each speaker's
corrected output against the input, the ratio, the duration and the
quiet-input rule. Generated signals only; nothing plays."""

import math

import numpy
import pytest

from speaker_correction.runtime_runaway import (
    POLICY,
    QuietInput,
    RunawayMeter,
    RunawayPolicy,
    read_runaway_policy,
    runaway_firings,
    runaway_ratio_db,
)

RATE = 48_000


def policy(ratio_db=12.0, duration_s=0.01, rule="floor", floor_dbfs=-60.0, window_s=0.005):
    return RunawayPolicy(
        ratio_db=ratio_db,
        duration_s=duration_s,
        quiet=QuietInput(rule=rule, floor_dbfs=floor_dbfs),
        window_s=window_s,
    )


def naive_firings(corrected, newest, chosen, block, hold=0):
    """The metric sample by sample, written out plainly."""
    fraction = -math.expm1(-1 / (chosen.window_s * RATE))
    duration = chosen.duration_frames(RATE)
    floor = 10 ** (chosen.quiet.floor_dbfs / 10)
    out, average, counts = [0.0, 0.0], 0.0, [0, 0]
    averages = []
    firings, fired_at = [], None
    for n in range(corrected.shape[1]):
        average += fraction * (newest[0, n] ** 2 + newest[1, n] ** 2 - average)
        averages.append(average)
        inp = max(averages[max(0, n - hold) :])
        for s in range(2):
            out[s] += fraction * (corrected[s, n] ** 2 - out[s])
            if chosen.quiet.rule == "floor":
                over = out[s] > 10 ** (chosen.ratio_db / 10) * max(inp, floor)
            else:
                over = inp >= floor and out[s] > 10 ** (chosen.ratio_db / 10) * inp
            counts[s] = counts[s] + 1 if over else 0
            if counts[s] >= duration and fired_at is None:
                fired_at = n
        if (n + 1) % block == 0 or n + 1 == corrected.shape[1]:
            if fired_at is not None:
                firings.append(fired_at)
                out, counts, fired_at = [0.0, 0.0], [0, 0], None
    return firings


def alternating(frames, amplitude):
    """A signal whose square is `amplitude`² at every frame."""
    return amplitude * (-1.0) ** numpy.arange(frames)


def noise(frames, rms, seed):
    return numpy.random.default_rng(seed).normal(scale=rms, size=(2, frames))


def test_passing_the_input_through_never_fires_and_reads_half_the_input_power():
    x = noise(9600, 0.1, 1)
    chosen = policy(ratio_db=3.0, duration_s=0.0)
    assert runaway_firings(x, x, chosen, 0, block=240) == []
    ratio = runaway_ratio_db(x, x, chosen, 0)
    # Each speaker carries one of two equal channels: -3 dB of the whole input.
    assert numpy.abs(ratio[:, 4800:].mean(axis=1) + 3.01).max() < 0.2


def test_a_step_in_gain_fires_where_the_running_averages_say():
    frames, onset, gain_db = 4800, 1000, 20.0
    a = 0.01
    x = numpy.stack([alternating(frames, a), numpy.zeros(frames)])
    y = x.copy()
    y[0, onset:] *= 10 ** (gain_db / 20)
    chosen = policy(ratio_db=12.0, duration_s=0.002, window_s=0.005)
    firings = runaway_firings(y, x, chosen, 0, block=1)
    # Closed form, both averages from rest with q = 1 - f: the input's is
    # a²(1 - q^(n+1)); the output's is the same plus (G² - 1)a²(1 - q^(n-onset+1))
    # from the onset on.
    q = math.exp(-1 / (0.005 * RATE))
    g2, r2 = 10 ** (gain_db / 10), 10 ** (12.0 / 10)
    n = numpy.arange(frames)
    inp = a**2 * (1 - q ** (n + 1))
    out = inp + numpy.where(n >= onset, (g2 - 1) * a**2 * (1 - q ** (n - onset + 1)), 0.0)
    over = out > r2 * numpy.maximum(inp, 1e-6)
    first_over = numpy.flatnonzero(over)[0]
    assert onset < first_over < onset + 0.005 * RATE
    assert firings[0].frame == first_over + chosen.duration_frames() - 1
    assert firings[0].speakers == (firings[0].frame, None)
    assert firings[0].ratio_db[0] > 12.0


def test_an_excess_shorter_than_the_duration_does_not_fire_and_a_longer_one_does():
    frames = 9600
    x = noise(frames, 0.05, 2)
    chosen = policy(ratio_db=10.0, duration_s=0.02, window_s=0.002)
    for length_s, fires in ((0.01, False), (0.04, True)):
        y = x.copy()
        burst = slice(4000, 4000 + round(length_s * RATE))
        y[:, burst] *= 10.0  # +20 dB
        assert bool(runaway_firings(y, x, chosen, 0, block=64)) is fires


@pytest.mark.parametrize(
    "rule, level_dbfs, fires",
    [
        ("floor", -40.0, True),  # floor -60 + ratio 12 = -48: above, fires
        ("floor", -50.0, False),  # under -48: never fires
        ("skip", -10.0, False),  # silence is not judged
    ],
)
def test_on_silence_the_quiet_input_rule_decides(rule, level_dbfs, fires):
    frames = 9600
    silent = numpy.zeros((2, frames))
    y = silent.copy()
    y[1, 2000:] = alternating(frames - 2000, 10 ** (level_dbfs / 20))
    chosen = policy(ratio_db=12.0, duration_s=0.01, rule=rule, floor_dbfs=-60.0)
    firings = runaway_firings(y, silent, chosen, 0, block=128)
    assert bool(firings) is fires
    if fires:
        assert firings[0].speakers[0] is None and firings[0].speakers[1] is not None


def test_quiet_input_under_the_floor_is_judged_against_the_floor():
    frames = 9600
    x = noise(frames, 10 ** (-80 / 20), 3)
    y = x * 10 ** (20 / 20)  # +20 dB of -80 dBFS: -60, under floor + ratio
    assert runaway_firings(y, x, policy(ratio_db=12.0, floor_dbfs=-60.0), 0, block=64) == []
    assert runaway_firings(y, x, policy(ratio_db=12.0, floor_dbfs=-90.0), 0, block=64)


def test_the_first_firing_is_the_same_frame_for_every_block_partition():
    frames = 4800
    x = noise(frames, 0.05, 4)
    y = x.copy()
    y[0, 1500:] *= 8.0
    y[1, 3100:] += 0.3 * numpy.sin(2 * numpy.pi * 1000 * numpy.arange(frames - 3100) / RATE)
    chosen = policy(ratio_db=12.0, duration_s=0.004, window_s=0.003)
    firsts = {
        block: runaway_firings(y, x, chosen, 37, block)[0].frame for block in (1, 7, 64, 240, 4800)
    }
    assert len(set(firsts.values())) == 1, firsts

    meter = RunawayMeter(chosen, 37)
    position, partition, first = 0, (1, 64, 333, 7, 480, 2, 128, 5), None
    while position < frames and first is None:
        for size in partition:
            got = meter.block(y[:, position : position + size], x[:, position : position + size])
            position += size
            if got is not None:
                first = got.frame
                break
    assert first == firsts[1]


def test_the_hold_covers_output_that_leads_or_trails_the_bypass_by_the_lookahead():
    # A burst on silence; the drive is the burst delayed by the lookahead (the
    # bypass), plus pre-ringing from as early as the newest input's own frame.
    frames, lookahead = 9600, 480
    x = numpy.zeros((2, frames))
    x[:, 2000:2480] = noise(480, 0.3, 7)
    y = numpy.zeros_like(x)
    y[:, 2000 + lookahead : 2480 + lookahead] = x[:, 2000:2480]
    y[:, 2000 : 2000 + lookahead] = 0.05 * noise(lookahead, 1.0, 8)  # pre-ring
    chosen = policy(ratio_db=12.0, duration_s=0.002, window_s=0.002)
    assert runaway_firings(y, x, chosen, lookahead, block=64) == []
    # Without the hold, the bypass alone fires once the newest input is silent.
    assert runaway_firings(y, x, chosen, 0, block=64)
    # Read against the bypass itself (input delayed), the pre-ring fires.
    bypass = numpy.zeros_like(x)
    bypass[:, lookahead:] = x[:, :-lookahead]
    assert runaway_firings(y, bypass, chosen, 0, block=64)[0].frame < 2000 + lookahead


@pytest.mark.parametrize("hold", [0, 50])
@pytest.mark.parametrize("block", [1, 64, 240])
def test_every_firing_matches_the_sample_by_sample_metric(block, hold):
    frames = 4800
    x = noise(frames, 0.05, 5)
    y = x.copy()
    y[0, 1200:] *= 6.0
    y[:, 3000:3600] = 0.0
    y[:, 3600:] += 0.4
    for rule in ("floor", "skip"):
        chosen = policy(ratio_db=10.0, duration_s=0.003, window_s=0.002, rule=rule)
        got = [firing.frame for firing in runaway_firings(y, x, chosen, hold, block)]
        assert got == naive_firings(y, x, chosen, block, hold)
        assert len(got) > 1


def test_after_a_firing_the_output_average_starts_again_from_rest():
    frames = 4800
    x = noise(frames, 0.05, 6)
    y = x * 10.0
    chosen = policy(ratio_db=12.0, duration_s=0.002, window_s=0.002)
    firings = runaway_firings(y, x, chosen, 0, block=240)
    gaps = numpy.diff([f.frame for f in firings])
    # From rest the output average needs time to cross, then the duration runs.
    assert len(firings) > 3 and gaps.min() > chosen.duration_frames()
    for previous, firing in zip(firings, firings[1:], strict=False):
        assert firing.frame >= previous.block_end + chosen.duration_frames() - 1


def test_runaway_ratio_marks_skipped_frames():
    silent = numpy.zeros((2, 480))
    ratio = runaway_ratio_db(silent, silent, policy(rule="skip"), 0)
    assert numpy.isnan(ratio).all()
    ratio = runaway_ratio_db(silent, silent, policy(rule="floor"), 0)
    assert numpy.isneginf(ratio).all()


@pytest.mark.parametrize(
    "fields",
    [
        {"ratio_db": 0.0},
        {"ratio_db": math.nan},
        {"duration_s": -1.0},
        {"window_s": 0.0},
        {"rule": "hold"},
        {"floor_dbfs": 0.0},
        {"floor_dbfs": math.inf},
        {"ratio_db": True},
    ],
)
def test_bad_parameters_are_refused(fields):
    with pytest.raises(ValueError):
        policy(**fields)


def test_shapes_are_checked():
    with pytest.raises(ValueError):
        runaway_firings(numpy.zeros((1, 10)), numpy.zeros((1, 10)), policy(), 0, block=4)
    with pytest.raises(ValueError):
        runaway_firings(numpy.zeros((2, 10)), numpy.zeros((2, 9)), policy(), 0, block=4)
    with pytest.raises(ValueError):
        runaway_firings(numpy.zeros((2, 10)), numpy.zeros((2, 10)), policy(), 0, block=0)


GOOD = """\
format = "speaker-correction runaway policy"
version = 1
status = "{status}"
{approved}
[metric]
sample_rate = 48000
ratio_db = 24.0
duration_s = 0.05
window_s = 0.01

[metric.quiet_input]
rule = "floor"
floor_dbfs = -60.0
"""


def write(tmp_path, text):
    path = tmp_path / "policy.toml"
    path.write_text(text)
    return path


def test_an_approved_policy_reads_back():
    pass


def test_policy_files_are_read_and_checked(tmp_path):
    approved = write(tmp_path, GOOD.format(status="approved", approved='approved_by = "William"'))
    read = read_runaway_policy(approved)
    assert read.status == "approved" and read.approved_by == "William"
    assert read.policy == policy(ratio_db=24.0, duration_s=0.05, window_s=0.01)

    pending = write(tmp_path, GOOD.format(status="pending", approved=""))
    with pytest.raises(ValueError, match="not approved"):
        read_runaway_policy(pending)
    assert read_runaway_policy(pending, require_approved=False).status == "pending"

    for text in (
        GOOD.format(status="approved", approved=""),  # by whom?
        GOOD.format(status="pending", approved='approved_by = "William"'),
        GOOD.format(status="maybe", approved=""),
        GOOD.format(status="approved", approved='approved_by = "William"').replace(
            "version = 1", "version = 2"
        ),
        GOOD.format(status="approved", approved='approved_by = "William"').replace(
            "ratio_db = 24.0\n", ""
        ),
        GOOD.format(status="approved", approved='approved_by = "William"').replace(
            "48000", "44100"
        ),
        GOOD.format(status="approved", approved='approved_by = "William"').replace(
            'rule = "floor"', 'rule = "hold"'
        ),
        "status = [",
    ):
        with pytest.raises(ValueError):
            read_runaway_policy(write(tmp_path, text))
    with pytest.raises(FileNotFoundError):
        read_runaway_policy(tmp_path / "absent.toml")


def test_the_committed_policy_is_pending_and_readable():
    read = read_runaway_policy(POLICY, require_approved=False)
    assert read.status == "pending" and read.approved_by is None
    with pytest.raises(ValueError, match="not approved"):
        read_runaway_policy(POLICY)
