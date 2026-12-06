"""Converter distortion from electrical loopback takes, compared with their exact
multitone stimulus (#171).

The loopback takes are generated: a multitone take recorded through the in-memory
fake with the AudioBox's output wired back to its input, the loopback being the
drive at a known gain and converter latency, a known noise and, where asked, one
injected harmonic. A clipped loopback is written as a take directly, as the live
capture guard would stop it. Nothing here plays or records."""

import dataclasses
import json
import math

import numpy as np
import pytest

from speaker_correction.audio_device import AUDIOBOX, FakeAudioDevice, InputIdentity, ScriptedInput
from speaker_correction.converter_distortion import (
    BELOW_FLOOR,
    DISTORTION_UNITS,
    LEVEL_UNITS,
    RESOLVED,
    UNRESOLVABLE,
    measure_converter_distortion,
    write_converter_distortion,
)
from speaker_correction.measurement import loopback_setup
from speaker_correction.multitone import Multitone
from speaker_correction.multitone_stimulus import multitone_stimulus, record_multitone_take
from speaker_correction.playback import PlaybackSession
from speaker_correction.precheck import STARTING_SUSTAINED_LIMITS, cold_state
from speaker_correction.takes import MicInput, load_take, write_take

RATE = 48000
LIMITS = STARTING_SUSTAINED_LIMITS
FULL = 2**23
PLAYBACK_FRAME = 1234
LATENCY = 37
"""The converters' round trip, in frames, beyond where playback began."""

TONES = Multitone(
    frequencies_hz=(200.0, 700.0, 2500.0),
    relative_levels_db=(0.0, -2.0, -6.0),
    duration_s=2.0,
    level_dbfs=-20.0,
)
INJECTED_HZ = 1400.0
"""The second harmonic of 700 Hz, which no other product falls on."""


@pytest.fixture
def folders(tmp_path):
    data = tmp_path / "data"
    manifest = tmp_path / "rig" / "takes.toml"
    manifest.parent.mkdir()
    manifest.write_text("# The take manifest, for a test.\n", encoding="utf-8")
    return data, manifest


def loopback_samples(drive, *, gain_db=-0.5, noise_dbfs=-115.0, harmonic=None, seed=0):
    """The loopback the fake gives back, as 24-bit integers: playback's first frame
    at PLAYBACK_FRAME, the left output LATENCY frames later at `gain_db`, with white
    noise at `noise_dbfs` RMS and, for `harmonic=(hz, dbfs)`, a cosine at that RMS
    while the tones sound."""
    frames = len(drive)
    out = np.zeros(frames)
    start = PLAYBACK_FRAME + LATENCY
    out[start:] = 10 ** (gain_db / 20) * drive[: frames - start, 0]
    if harmonic is not None:
        frequency, level = harmonic
        sounding = np.abs(out) > 0
        n = np.arange(frames)
        out += (
            sounding * math.sqrt(2) * 10 ** (level / 20) * np.cos(2 * np.pi * frequency * n / RATE)
        )
    rng = np.random.default_rng(seed)
    out += 10 ** (noise_dbfs / 20) * rng.standard_normal(frames)
    return np.clip(np.rint(out * FULL), -FULL, FULL - 1).astype(np.int32)


def record(folders, take_id, tones=TONES, **loopback):
    data, manifest = folders
    made = multitone_stimulus(
        tones,
        RATE,
        limits=LIMITS,
        history=cold_state(RATE),
        speakers=("left",),
        lead_s=0.05,
        tail_s=0.2,
        settle_s=0.5,
    )
    box = InputIdentity(role="loopback", device=AUDIOBOX, channel=1, mic="", clock=AUDIOBOX)
    samples = loopback_samples(made.drive, **loopback)
    device = FakeAudioDevice(
        [ScriptedInput(box, samples)], output_channels=2, playback_frame=PLAYBACK_FRAME
    )
    session = PlaybackSession(device, limits=LIMITS, clock=lambda: 0.0)
    return record_multitone_take(
        made,
        take_id=take_id,
        session=session,
        setup=loopback_setup(channel=1),
        position="loopback",
        level=f"{tones.level_dbfs:g} dBFS",
        day="2026-12-06",
        portion="training",
        manifest=manifest,
        data_folder=data,
    )


def copy_take(folders, source, take_id, *, samples=None, stimulus=None, drive=None, timing=None):
    """Write take `source` again as `take_id`, with its loopback's samples, stimulus,
    drive or timing replaced."""
    data, manifest = folders
    take = load_take(source, manifest=manifest, data_folder=data)
    item = take.input("loopback")
    write_take(
        take_id,
        position=take.position,
        level=take.level,
        day=take.day,
        stimulus=take.stimulus if stimulus is None else stimulus,
        portion=take.portion.value,
        capture=dict(take.capture),
        inputs=[
            MicInput(
                role=item.role,
                mic=item.mic,
                samples=item.samples if samples is None else samples,
                sample_rate=item.sample_rate,
                timing=dict(item.timing) if timing is None else timing,
                settings=dict(item.settings),
            )
        ],
        drive=take.drive if drive is None else drive,
        manifest=manifest,
        data_folder=data,
    )
    return take_id


def measure(folders, *take_ids, **options):
    data, manifest = folders
    return measure_converter_distortion(take_ids, manifest=manifest, data_folder=data, **options)


def product(result, frequency):
    [found] = [p for p in result.products if p.frequency_hz == frequency]
    return found


def test_an_injected_harmonic_is_recovered_at_its_level(folders):
    take_id = record(folders, "loop-h2", harmonic=(INJECTED_HZ, -110.0))

    [result] = measure(folders, take_id).takes

    assert result.usable, result.problems
    h2 = product(result, INJECTED_HZ)
    assert h2.status == RESOLVED
    assert h2.sources == ("H2(700 Hz)",)
    assert h2.level_dbfs == pytest.approx(-110.0, abs=0.1)
    assert h2.relative_db == pytest.approx(h2.level_dbfs - result.driven_dbfs, abs=1e-9)
    assert h2.relative_db == pytest.approx(-110.0 - (-20.5), abs=0.15)
    # The drive that played has nothing there: the loopback added it.
    assert h2.stimulus_dbfs < -140
    # Nothing else stands above the floor.
    assert [p.frequency_hz for p in result.products_with(RESOLVED)] == [INJECTED_HZ]
    [band] = [b for b in result.bands if b.low_hz <= INJECTED_HZ < b.high_hz]
    assert band.resolved == 1
    assert band.distortion_db == pytest.approx(h2.relative_db)
    assert band.floor_db < h2.relative_db - 10
    assert result.total_distortion_db == pytest.approx(h2.relative_db)


def test_the_driven_tones_are_read_in_the_drive_and_the_loopback(folders):
    take_id = record(folders, "loop-clean", gain_db=-0.5)

    [result] = measure(folders, take_id).takes

    assert [d.frequency_hz for d in result.driven] == [200.0, 700.0, 2500.0]
    total = 10 * math.log10(sum(10 ** (d.drive_dbfs / 10) for d in result.driven))
    # The window holds whole cycles of none of them exactly, so the levels are
    # read through the window, within a few hundredths of a dB.
    assert total == pytest.approx(-20.0, abs=0.05)
    for tone in result.driven:
        assert tone.gain_db == pytest.approx(-0.5, abs=0.01)
    assert result.driven_dbfs == pytest.approx(-20.5, abs=0.05)


def test_a_clean_loopback_resolves_no_product_and_reports_its_floor(folders):
    take_id = record(folders, "loop-clean")

    [result] = measure(folders, take_id).takes

    assert result.usable
    assert result.products_with(RESOLVED) == ()
    assert result.total_distortion_db is None
    assert len(result.products_with(BELOW_FLOOR)) > 20
    floors = [b.floor_db for b in result.bands if b.floor_db is not None]
    assert len(floors) == len(result.bands)
    # White noise at -115 dBFS read in 1.5 s windows: far below the injected case.
    for band in result.bands:
        assert -170 < band.floor_dbfs < -140
        assert band.floor_db == pytest.approx(band.floor_dbfs - result.driven_dbfs)
        assert band.distortion_db is None


def test_a_clipped_loopback_is_unusable_and_keeps_what_the_manifest_says(folders):
    clean = record(folders, "loop-clean")
    data, manifest = folders
    samples = load_take(clean, manifest=manifest, data_folder=data).input("loopback").samples
    clipped = np.clip(samples.astype(np.int64) * 20, -FULL, FULL - 1).astype(np.int32)
    take_id = copy_take(folders, clean, "loop-clipped", samples=clipped)

    report = measure(folders, clean, take_id)
    [ok, result] = report.takes

    assert ok.usable
    assert not result.usable
    assert result.clipped
    assert "clipped" in result.problems[0]
    assert result.take_id == "loop-clipped"
    assert result.frequencies_hz == (200.0, 700.0, 2500.0)
    assert result.drive_level_dbfs == -20.0
    assert report.unusable == (result,)
    assert {row.take_ids for row in report.rows} == {("loop-clean",)}


def test_invalid_loopbacks_are_unusable_with_their_reasons(folders):
    data, manifest = folders
    clean = record(folders, "loop-clean")
    take = load_take(clean, manifest=manifest, data_folder=data)
    samples = take.input("loopback").samples
    tampered = take.drive.samples.copy()
    tampered[5000, 0] += 10
    rng = np.random.default_rng(1)
    noise = np.rint(rng.standard_normal(len(samples)) * 1e-5 * FULL).astype(np.int32)
    timing = {k: v for k, v in take.input("loopback").timing.items() if k != "playback_starts_at"}
    short = samples[: len(samples) // 2]
    copies = {
        "not-multitone": dict(stimulus="pink noise"),
        "tampered": dict(drive=dataclasses.replace(take.drive, samples=tampered)),
        "unconnected": dict(samples=noise),
        "own-clock": dict(timing=timing),
        "short": dict(samples=short),
    }
    for name, change in copies.items():
        copy_take(folders, clean, name, **change)

    report = measure(folders, *copies, "missing")
    reasons = {t.take_id: " ".join(t.problems) for t in report.takes}

    assert not report.usable
    assert "not a multitone" in reasons["not-multitone"]
    assert "drive is not its stimulus" in reasons["tampered"]
    assert "connected" in reasons["unconnected"]
    assert "playback clock" in reasons["own-clock"]
    assert "missing" in reasons["short"]
    assert "cannot be read" in reasons["missing"]
    by_id = {t.take_id: t for t in report.takes}
    assert by_id["tampered"].frequencies_hz == (200.0, 700.0, 2500.0)
    assert by_id["not-multitone"].frequencies_hz == ()


def test_products_that_cannot_be_read_apart_are_named(folders):
    tones = Multitone(
        frequencies_hz=(1000.0, 2000.0, 10000.0),
        relative_levels_db=(0.0, 0.0, -6.0),
        duration_s=2.0,
        level_dbfs=-20.0,
    )
    take_id = record(folders, "loop-grid", tones=tones)

    [result] = measure(folders, take_id).takes

    assert result.usable, result.problems
    unresolvable = {p.frequency_hz: p for p in result.products_with(UNRESOLVABLE)}
    assert "falls on driven tone 2000 Hz" in unresolvable[2000.0].reason
    assert "H2(1000 Hz)" in unresolvable[2000.0].sources
    assert "Nyquist" in unresolvable[30000.0].reason
    # 2000 - 1000 = 1000 Hz falls on the driven tone too.
    assert "1000 Hz" in unresolvable[1000.0].reason
    assert all(p.level_dbfs is None for p in unresolvable.values())
    assert sum(b.unresolvable for b in result.bands) <= len(unresolvable)


def test_the_estimate_is_written_as_json_by_band_and_drive_level(folders, tmp_path):
    record(folders, "loop-20", harmonic=(INJECTED_HZ, -110.0))
    quieter = dataclasses.replace(TONES, level_dbfs=-30.0)
    record(folders, "loop-30", tones=quieter)
    clean = record(folders, "loop-clean")
    data, manifest = folders
    samples = load_take(clean, manifest=manifest, data_folder=data).input("loopback").samples
    clipped = np.clip(samples.astype(np.int64) * 20, -FULL, FULL - 1).astype(np.int32)
    copy_take(folders, clean, "loop-clipped", samples=clipped)

    report = measure(folders, "loop-20", "loop-30", "loop-clean", "loop-clipped")
    path = write_converter_distortion(report, tmp_path / "rig-converter-distortion")

    assert path == tmp_path / "rig-converter-distortion" / "result.json"
    written = json.loads(path.read_text(encoding="utf-8"))
    assert written["result"] == "rig-converter-distortion"
    assert written["units"]["level"] == LEVEL_UNITS
    assert written["units"]["relative"] == DISTORTION_UNITS
    assert written["take_ids"] == ["loop-20", "loop-30", "loop-clean", "loop-clipped"]
    assert [u["take_id"] for u in written["unusable"]] == ["loop-clipped"]
    rows = written["rows"]
    assert {row["drive_level_dbfs"] for row in rows} == {-30.0, -20.0}
    [h2_row] = [
        r
        for r in rows
        if r["drive_level_dbfs"] == -20.0 and r["band_hz"][0] <= INJECTED_HZ < r["band_hz"][1]
    ]
    assert h2_row["take_ids"] == ["loop-20", "loop-clean"]
    assert h2_row["distortion_take_id"] == "loop-20"
    assert h2_row["distortion_db"] == pytest.approx(-110.0 - (-20.5), abs=0.15)
    assert all(r["distortion_db"] is None for r in rows if r["drive_level_dbfs"] == -30.0)
    takes = {t["take_id"]: t for t in written["takes"]}
    assert takes["loop-clipped"]["usable"] is False
    assert takes["loop-clipped"]["driven_frequencies_hz"] == [200.0, 700.0, 2500.0]
    [resolved] = [p for p in takes["loop-20"]["products"] if p["status"] == RESOLVED]
    assert resolved["frequency_hz"] == INJECTED_HZ
    assert takes["loop-clean"]["products_below_floor"] > 20
    assert len(takes["loop-clean"]["bands"]) == len(report.bands_hz)


def test_bad_arguments_are_refused(folders):
    with pytest.raises(ValueError, match="one or more"):
        measure(folders)
    with pytest.raises(ValueError, match="once"):
        measure(folders, "a", "a")
    with pytest.raises(ValueError, match="max_harmonic"):
        measure(folders, "a", max_harmonic=1)
