"""Independent sweeps report alignment error by band throughout a take (#142, D-19,
P-11, P-17, P-34, A-07).

Nothing here plays or records. A paired long take is generated: the drive is a
`long_take` timeline on a schedule scaled down to seconds (a marker every 2 s, nine
in all), low noise as its material. Each mic hears it through its own response:
the condenser (the timing mic, on the playback clock) through a high-pass and one
set of reflections, the UMIK-1 through a gentle low-pass and another set, and
later by the fixed relative path delay. The UMIK-1 samples its sound on its own
clock, which opens an unknown, fractional number of samples before playback and
runs fast by 26 ppm. A timing fault can be added at an interior marker: around
that marker, and nowhere near its neighbours, the UMIK-1's clock slips so its
samples land late on the playback grid by a known amount.

The even markers fit the clock; the odd ones are withheld and rechecked. The
markers are given where they were placed, as #137 would find them."""

from dataclasses import replace

import numpy as np
import pytest
import scipy.signal
from scipy.special import i0

from speaker_correction.alignment_markers import (
    INCOMPLETE,
    OUTSIDE,
    WITHIN,
    RelativePath,
    check_alignment_markers,
    relative_path_reference,
)
from speaker_correction.audio_device import MEASUREMENT, TIMING
from speaker_correction.log_sweep import LogSweep
from speaker_correction.long_take import MarkerSchedule, long_take
from speaker_correction.playback_clock import fit_playback_clock
from speaker_correction.playback_grid import prepare_playback_grid_take
from speaker_correction.precheck import STARTING_SUSTAINED_LIMITS, cold_state
from speaker_correction.sweep_markers import FOUND, MISSING, MarkerMatch, MicMarkers, TakeMarkers
from speaker_correction.takes import MicInput, write_take
from speaker_correction.timing_tolerances import timing_tolerances

RATE = 48000
FULL_SCALE = 2**23
ORIGIN = 2400  # the condenser's sample where playback began
TIMING_DELAY = 96.37  # drive frame to the condenser's arrival, playback samples
PATH_DELAY = 44.81  # the UMIK-1's path less the condenser's, playback samples
UMIK_START = 8123.37  # the UMIK-1 sample at which playback began
PPM = 26.0  # the UMIK-1 runs fast by this
MARKER = LogSweep(start_hz=100.0, stop_hz=16_000.0, duration_s=0.5, level_dbfs=-24.0)
SECONDS = MarkerSchedule("test-two-second", 2.0)
LEAD_S, TAIL_S = 0.1, 0.4

FAULTED = "marker03"  # an interior withheld marker
FAULT = 0.15  # samples late on the playback grid, around FAULTED only
CHECKS = ("marker01", "marker03", "marker05", "marker07")
FITS = ("marker00", "marker02", "marker04", "marker06", "marker08")

BANDS = {"low": (100.0, 1000.0), "mid": (1000.0, 4000.0), "high": (4000.0, 16_000.0)}
"""At 7.5 degrees: 1.0, 0.25 and 0.0625 sample. The fault is outside only the last."""

TIMING_ROOM = {0: 1.0, 23: 0.45, 71: -0.3, 190: 0.2}
UMIK_ROOM = {0: 1.0, 11: -0.5, 57: 0.35, 300: 0.25}


def tolerances():
    return timing_tolerances(BANDS, 7.5)


@pytest.fixture(scope="module")
def built():
    return build()


def build():
    """The long take's timeline: nine markers, 2 s apart, low noise between."""
    rng = np.random.default_rng(142)
    material = rng.standard_normal((8 * RATE, 2)) * 10 ** (-40 / 20)
    return long_take(
        material,
        "generated noise -40 dBFS seed 142",
        MARKER,
        SECONDS,
        RATE,
        limits=STARTING_SUSTAINED_LIMITS,
        history=cold_state(RATE),
        lead_s=LEAD_S,
        tail_s=TAIL_S,
    )


def room(taps):
    response = np.zeros(max(taps) + 1)
    for tap, gain in taps.items():
        response[tap] = gain
    return response


def heard(drive, taps, filter_sos, delay, before, after):
    """What a mic hears of `drive` (both speakers) on the playback grid, through
    its room `taps` and its own response `filter_sos`, `delay` samples after the
    drive: entry `i` is grid position `i - before`, up to `after` past the drive."""
    mono = 0.25 * drive.sum(axis=1)
    sound = scipy.signal.sosfilt(filter_sos, np.convolve(mono, room(taps)))
    out = np.zeros(before + len(drive) + after)
    out[before : before + len(sound)] = sound[: len(out) - before]
    n = len(out)
    spectrum = np.fft.rfft(out) * np.exp(-2j * np.pi * np.fft.rfftfreq(n) * delay)
    return np.fft.irfft(spectrum, n)


def timing_input(built, rng):
    sos = scipy.signal.butter(2, 60.0, "highpass", fs=RATE, output="sos")
    sound = heard(built.drive, TIMING_ROOM, sos, TIMING_DELAY, ORIGIN, RATE)
    return sound + rng.standard_normal(len(sound)) * 10 ** (-95 / 20)


def fault_at(plan, position):
    """How late the UMIK-1 lands on the grid at playback position `position`: FAULT
    over the faulted marker's sweep and tail, easing to nothing 0.8 s either side,
    well before its neighbours' windows."""
    if FAULTED is None:
        return np.zeros_like(position)
    frame = plan.frames[plan.ids.index(FAULTED)]
    start, end, ease = frame - 0.1 * RATE, frame + 0.6 * RATE, 0.8 * RATE
    distance = np.maximum(start - position, position - end).clip(0, None)
    return FAULT * np.where(distance < ease, 0.5 + 0.5 * np.cos(np.pi * distance / ease), 0.0)


def umik_input(built, rng, *, fault=True, silent=(), moved=None):
    """The UMIK-1's samples: the sound at the UMIK-1 where each of its samples was
    taken. `silent` names markers it did not hear; `moved`, (marker, room), one it
    heard through another mixture of the room."""
    drive = np.array(built.drive)
    lead, tail = round(LEAD_S * RATE), round(TAIL_S * RATE)

    def block(marker):
        frame = built.plan.frames[built.plan.ids.index(marker)]
        return slice(frame - lead, frame + built.plan.sweep_frames + tail)

    for marker in silent:
        drive[block(marker)] = 0.0
    before = 10_000
    sos = scipy.signal.butter(1, 14_000.0, "lowpass", fs=RATE, output="sos")
    delay = TIMING_DELAY + PATH_DELAY
    if moved is None:
        sound = heard(drive, UMIK_ROOM, sos, delay, before, RATE)
    else:
        marker, taps = moved
        alone = np.zeros_like(drive)
        alone[block(marker)] = drive[block(marker)]
        drive[block(marker)] = 0.0
        sound = heard(drive, UMIK_ROOM, sos, delay, before, RATE)
        sound += heard(alone, taps, sos, delay, before, RATE)
    frames = int(UMIK_START + (len(sound) - before - 200) * (1 + PPM * 1e-6))
    straight = (np.arange(frames) - UMIK_START) / (1 + PPM * 1e-6)
    late = fault_at(built.plan, straight) if fault else 0.0
    out = read(sound, straight - late + before)
    return out + rng.standard_normal(len(out)) * 10 ** (-95 / 20)


def read(signal, at, half=48, beta=14.0):
    """`signal` band-limited at fractional indices `at` (a Kaiser-windowed sinc,
    longer than the one under test), zero beyond its ends."""
    padded = np.concatenate([np.zeros(half), signal, np.zeros(half)])
    at = np.asarray(at) + half
    out = np.empty(len(at))
    offsets = np.arange(-half + 1, half + 1)
    for s in range(0, len(at), 1 << 15):
        t = at[s : s + (1 << 15)]
        base = np.floor(t).astype(np.int64)
        x = offsets[None, :] - (t - base)[:, None]
        taps = np.sinc(x) * i0(beta * np.sqrt(np.clip(1 - (x / half) ** 2, 0, None))) / i0(beta)
        idx = np.clip(base[:, None] + offsets, 0, len(padded) - 1)
        out[s : s + (1 << 15)] = np.einsum("ij,ij->i", padded[idx], taps)
    return out


def to_24_bit(samples):
    return np.clip(np.round(samples * FULL_SCALE), -FULL_SCALE, FULL_SCALE - 1).astype(np.int32)


def write(tmp_path, built, umik, timing, take_id="long0142"):
    manifest, data = tmp_path / "takes.toml", tmp_path / "data"
    write_take(
        take_id,
        position="T0",
        level="listening",
        day="2026-12-05",
        stimulus=built.stimulus,
        portion="training",
        inputs=[
            MicInput(MEASUREMENT, "UMIK-1", to_24_bit(umik), RATE, {"start_frame": 0}),
            MicInput(
                TIMING,
                "PreSonus M7",
                to_24_bit(timing),
                RATE,
                {"start_frame": 0, "playback_starts_at": ORIGIN},
            ),
        ],
        markers=built.plan.table(),
        manifest=manifest,
        data_folder=data,
    )
    return manifest, data


def located(plan, take_id="long0142", missing=()):
    """The markers where they were placed, as #137 finds them; `missing` are not
    found on the UMIK-1."""

    def mic(role, name, positions, start, gone):
        return MicMarkers(
            role,
            name,
            RATE,
            tuple(
                MarkerMatch(
                    marker=i,
                    status=MISSING if i in gone else FOUND,
                    position=None if i in gone else float(p),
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

    frames = np.array(plan.frames, dtype=float)
    umik = UMIK_START + (frames + TIMING_DELAY + PATH_DELAY) * (1 + PPM * 1e-6)
    return TakeMarkers(
        take_id=take_id,
        plan=plan,
        mics=(
            mic(MEASUREMENT, "UMIK-1", umik, None, set(missing)),
            mic(TIMING, "PreSonus M7", ORIGIN + frames + TIMING_DELAY, ORIGIN, ()),
        ),
    )


def aligned(tmp_path, built, *, fault=True, silent=(), moved=None):
    """The take written, its clock fitted on the even markers and both mics on the
    playback grid: (markers, UMIK-1, condenser)."""
    rng = np.random.default_rng(7)
    umik = umik_input(built, rng, fault=fault, silent=silent, moved=moved)
    manifest, data = write(tmp_path, built, umik, timing_input(built, rng))
    markers = located(built.plan, missing=silent)
    clock = fit_playback_clock(markers, path_delay=PATH_DELAY, held_out=CHECKS)
    assert clock.fit_markers == FITS
    umik = prepare_playback_grid_take("long0142", clock=clock, manifest=manifest, data_folder=data)
    timing = prepare_playback_grid_take(
        "long0142", role=TIMING, manifest=manifest, data_folder=data
    )
    return markers, umik, timing


@pytest.fixture(scope="module")
def good(tmp_path_factory, built):
    return aligned(tmp_path_factory.mktemp("good"), built, fault=False)


@pytest.fixture(scope="module")
def faulted(tmp_path_factory, built):
    return aligned(tmp_path_factory.mktemp("faulted"), built)


@pytest.fixture(scope="module")
def remixed(tmp_path_factory, built):
    """marker05 reaches the UMIK-1 through a changed mixture of reflections."""
    taps = {0: 1.0, 11: -0.5, 40: 0.5, 300: 0.25}
    return aligned(tmp_path_factory.mktemp("remixed"), built, fault=False, moved=("marker05", taps))


@pytest.fixture(scope="module")
def end_unheard(tmp_path_factory, built):
    return aligned(tmp_path_factory.mktemp("unheard"), built, fault=False, silent=("marker07",))


def test_a_good_run_is_within_tolerance_in_every_band_at_the_start_throughout_and_end(good, built):
    markers, umik, timing = good
    reference = relative_path_reference(markers, umik, timing)

    check = check_alignment_markers(markers, umik, timing, reference, tolerances())

    assert reference.path_delay == PATH_DELAY
    assert reference.markers == FITS[1:-1]  # the end blocks run past the aligned span
    assert check.take_id == "long0142"
    assert check.reference is reference
    assert check.span == (built.plan.frames[0], built.plan.frames[-1])
    # Only the withheld sweeps are rechecked, every one in the span.
    assert tuple(m.marker for m in check.markers) == CHECKS
    residuals = check.residuals()
    assert set(residuals) == set(CHECKS)
    for marker in CHECKS:
        assert set(residuals[marker]) == set(BANDS)
        for band, value in residuals[marker].items():
            assert abs(value) < 0.01, (marker, band, value)
    assert check.outside() == ()
    assert check.unusable() == ()
    # Each fit interval, from the first to the last, holds a usable check.
    assert [(c.first, c.last) for c in check.coverage] == list(zip(FITS, FITS[1:], strict=False))
    assert all(c.covered for c in check.coverage)
    assert check.bracketed and check.complete
    assert check.verdict == WITHIN


def test_a_timing_fault_at_an_interior_marker_is_outside_tolerance_in_the_affected_band(faulted):
    markers, umik, timing = faulted
    reference = relative_path_reference(markers, umik, timing)

    check = check_alignment_markers(markers, umik, timing, reference, tolerances())

    faulted = next(m for m in check.markers if m.marker == FAULTED)
    assert faulted.interval == ("marker02", "marker04")
    # One delay in every band, the fault's, signed late; the level unchanged.
    for band in BANDS:
        assert faulted.band(band).residual == pytest.approx(FAULT, abs=0.005)
        assert abs(faulted.band(band).level_db) < 0.01
    # Outside only where the tolerance is tighter than the fault: the top band.
    assert [b.within for b in faulted.bands] == [True, True, False]
    assert check.outside() == ((FAULTED, "high"),)
    assert check.verdict == OUTSIDE
    # The other withheld markers, either side, are untouched by it.
    for marker in ("marker01", "marker05", "marker07"):
        assert all(abs(v) < 0.01 for v in check.residuals()[marker].values())
    assert check.complete


def test_missing_end_evidence_is_incomplete_and_names_what_is_unusable(end_unheard):
    markers, umik, timing = end_unheard
    reference = relative_path_reference(markers, umik, timing)
    policy = timing_tolerances({**BANDS, "top": (16_000.0, 20_000.0)}, 7.5)

    check = check_alignment_markers(markers, umik, timing, reference, policy)

    assert check.verdict == INCOMPLETE
    assert not check.complete and check.outside() == ()
    unusable = check.unusable()
    assert ("marker07", None, "missing on the measurement mic") in unusable
    # The marker's sweep stops at 16 kHz: no evidence above it at any marker.
    top = [(m, b) for m, b, why in unusable if b == "top"]
    assert top == [("marker01", "top"), ("marker03", "top"), ("marker05", "top")]
    assert all("outside the marker's sweep" in why for _, b, why in unusable if b == "top")
    last = check.coverage[-1]
    assert (last.first, last.last, last.checks) == ("marker06", "marker08", ("marker07",))
    assert last.uncovered == ("low", "mid", "high", "top")
    assert any(gap.startswith("marker06 to marker08") for gap in check.gaps())
    # Without the top band, only the end lacks evidence.
    check = check_alignment_markers(markers, umik, timing, reference, tolerances())
    assert [c.covered for c in check.coverage] == [True, True, True, False]
    assert check.verdict == INCOMPLETE


def test_the_fixed_reference_takes_out_the_mics_different_responses(good):
    markers, umik, timing = good
    reference = relative_path_reference(markers, umik, timing)
    # The same path delay alone, as if the two mics and their rooms were alike:
    # their different responses and mixtures are then read as timing.
    bare = RelativePath(
        reference.take_id,
        RATE,
        PATH_DELAY,
        (),
        reference.frequencies,
        np.ones_like(reference.shape),
    )

    check = check_alignment_markers(markers, umik, timing, bare, tolerances())

    for marker in check.markers:
        assert all(b.unusable.startswith("its phase spreads") for b in marker.bands)
        assert abs(marker.band("mid").level_db) > 1.0
    assert check.residuals() == {} and not check.complete
    # The reference is kept as given for every window, and one measured on other
    # markers of the same take agrees with the fit markers' own.
    other = relative_path_reference(markers, umik, timing, ids=("marker03", "marker05"))
    check = check_alignment_markers(markers, umik, timing, other, tolerances())
    assert check.reference is other
    for marker, values in check.residuals().items():
        if marker in ("marker01", "marker07"):
            assert all(abs(v) < 0.01 for v in values.values()), (marker, values)


def test_inputs_that_do_not_belong_together_are_refused(good):
    markers, umik, timing = good
    reference = relative_path_reference(markers, umik, timing)
    policy = tolerances()

    with pytest.raises(ValueError, match="not aligned by a clock map"):
        check_alignment_markers(markers, timing, timing, reference, policy)
    with pytest.raises(ValueError, match="must be on the playback clock"):
        check_alignment_markers(markers, umik, umik, reference, policy)
    other = TakeMarkers("long9999", markers.plan, markers.mics)
    with pytest.raises(ValueError, match="different takes"):
        check_alignment_markers(other, umik, timing, reference, policy)
    with pytest.raises(ValueError, match="tolerances are at 44100"):
        check_alignment_markers(
            markers, umik, timing, reference, timing_tolerances(BANDS, 7.5, 44100)
        )
    moved = replace(reference, path_delay=PATH_DELAY + 1.0)
    with pytest.raises(ValueError, match="path delay"):
        check_alignment_markers(markers, umik, timing, moved, policy)
    short = replace(reference, frequencies=reference.frequencies[:-5])
    with pytest.raises(ValueError, match="frequencies"):
        check_alignment_markers(markers, umik, timing, short, policy)
    with pytest.raises(ValueError, match="empty"):
        check_alignment_markers(markers, umik, timing, reference, policy, span=(10, 10))
    with pytest.raises(ValueError, match="cannot be a reference"):
        relative_path_reference(markers, umik, timing, ids=("marker00",))
    with pytest.raises(ValueError, match="no marker"):
        relative_path_reference(markers, umik, timing, ids=("marker99",))


def test_a_changed_room_mixture_is_not_read_as_clock_error(remixed):
    markers, umik, timing = remixed
    reference = relative_path_reference(markers, umik, timing)

    check = check_alignment_markers(markers, umik, timing, reference, tolerances())

    # A clock error is one delay in every band with the phase on its line; the
    # changed reflections bend the phase instead, so no band gives a residual.
    remixed_marker = next(m for m in check.markers if m.marker == "marker05")
    for band in remixed_marker.bands:
        assert band.residual is None and band.spread_deg > 10.0
        assert band.unusable.startswith("its phase spreads")
    assert check.outside() == ()
    assert check.coverage[2].uncovered == ("low", "mid", "high")
    assert check.verdict == INCOMPLETE
    # The others keep their residuals near zero, their phase within a degree.
    for marker in check.markers:
        if marker.marker != "marker05":
            assert all(b.spread_deg < 1.0 and abs(b.residual) < 0.01 for b in marker.bands)


def test_the_requested_span_chooses_the_markers_and_the_intervals_to_cover(good, built):
    markers, umik, timing = good
    reference = relative_path_reference(markers, umik, timing)
    frames = built.plan.frames

    first_half = check_alignment_markers(
        markers, umik, timing, reference, tolerances(), span=(frames[0], frames[4])
    )

    assert tuple(m.marker for m in first_half.markers) == ("marker01", "marker03")
    assert [(c.first, c.last) for c in first_half.coverage] == [
        ("marker00", "marker02"),
        ("marker02", "marker04"),
    ]
    assert first_half.verdict == WITHIN

    # A span reaching before the first fit marker has nothing to align it there.
    early = check_alignment_markers(
        markers, umik, timing, reference, tolerances(), span=(frames[0] - RATE, frames[8])
    )
    assert not early.bracketed
    assert early.gaps()[0].startswith("the fit markers do not bracket the span")
    assert early.verdict == INCOMPLETE
