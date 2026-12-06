"""Takes are saved as lossless FLAC in the data folder and named in the take
manifest, `rig/takes.toml`, by ID, path and checksum (ADR 0004)."""

import hashlib
import tomllib
from pathlib import Path

import numpy as np
import pytest
import soundfile

import speaker_correction.takes as takes
from speaker_correction.takes import (
    DATA_FOLDER,
    MANIFEST_PATH,
    ChangedRecording,
    DuplicateTake,
    MicInput,
    MissingRecording,
    OutsideDataFolder,
    UnknownTake,
    load_take,
    write_take,
)


@pytest.fixture
def folders(tmp_path):
    """An isolated data folder and manifest, never the real ones."""
    data = tmp_path / "data"
    manifest = tmp_path / "rig" / "takes.toml"
    manifest.parent.mkdir()
    manifest.write_text("# The take manifest, for a test.\n", encoding="utf-8")
    return data, manifest


def pcm24(frames, channels, seed):
    rng = np.random.default_rng(seed)
    return rng.integers(-(2**23), 2**23, size=(frames, channels), dtype=np.int32)


def pcm16(frames, channels, seed):
    rng = np.random.default_rng(seed)
    return rng.integers(-(2**15), 2**15, size=(frames, channels), dtype=np.int16)


def umik(seed=1):
    return MicInput(
        role="room",
        mic="UMIK-1 serial 700-1234",
        samples=pcm24(4800, 1, seed),
        sample_rate=48000,
        timing={"clock": "usb", "first_marker_sample": 1203, "drift_ppm": -3.5},
    )


def condenser(seed=2):
    return MicInput(
        role="timing",
        mic="PreSonus M7",
        samples=pcm16(9600, 2, seed),
        sample_rate=96000,
        timing={"clock": "interface", "first_marker_sample": 2410},
    )


def write(folders, take_id="t0001", inputs=None, **overrides):
    data, manifest = folders
    fields = dict(
        position="T0",
        level="listening",
        day="2026-12-05",
        stimulus="sweep-20s-48k sha256:ab12",
        portion="training",
        capture={"session": "s1", "interface": "audio interface 0"},
    )
    fields.update(overrides)
    return write_take(
        take_id,
        inputs=inputs if inputs is not None else [umik()],
        manifest=manifest,
        data_folder=data,
        **fields,
    )


def entries(manifest: Path):
    with manifest.open("rb") as file:
        return tomllib.load(file).get("take", [])


def test_a_take_round_trips_its_samples_sample_rate_and_metadata(folders):
    data, manifest = folders
    write(folders)

    take = load_take("t0001", manifest=manifest, data_folder=data)

    assert take.take_id == "t0001"
    assert take.position == "T0"
    assert take.level == "listening"
    assert take.day == "2026-12-05"
    assert take.stimulus == "sweep-20s-48k sha256:ab12"
    assert take.portion == "training"
    assert take.capture == {"session": "s1", "interface": "audio interface 0"}
    [room] = take.inputs
    assert room.role == "room"
    assert room.mic == "UMIK-1 serial 700-1234"
    assert room.sample_rate == 48000
    assert room.samples.dtype == np.int32
    np.testing.assert_array_equal(room.samples, umik().samples)
    assert room.timing == {"clock": "usb", "first_marker_sample": 1203, "drift_ppm": -3.5}


def test_a_take_with_both_mics_keeps_each_input_apart(folders):
    data, manifest = folders
    write(folders, inputs=[umik(), condenser()])

    take = load_take("t0001", manifest=manifest, data_folder=data)

    assert [i.role for i in take.inputs] == ["room", "timing"]
    room, timing = take.input("room"), take.input("timing")
    assert room.mic == "UMIK-1 serial 700-1234"
    assert timing.mic == "PreSonus M7"
    assert (room.sample_rate, timing.sample_rate) == (48000, 96000)
    assert timing.samples.dtype == np.int16
    np.testing.assert_array_equal(room.samples, umik().samples)
    np.testing.assert_array_equal(timing.samples, condenser().samples)
    assert timing.timing == {"clock": "interface", "first_marker_sample": 2410}


def test_a_one_dimensional_signal_is_one_channel(folders):
    data, manifest = folders
    mono = umik()
    write(folders, inputs=[MicInput("room", mono.mic, mono.samples[:, 0], 48000)])

    room = load_take("t0001", manifest=manifest, data_folder=data).input("room")

    assert room.samples.shape == (4800, 1)
    np.testing.assert_array_equal(room.samples[:, 0], mono.samples[:, 0])


def test_the_manifest_names_each_flac_by_relative_path_and_checksum(folders):
    data, manifest = folders
    write(folders, inputs=[umik(), condenser()])

    [entry] = entries(manifest)
    assert entry["id"] == "t0001"
    assert entry["portion"] == "training"
    assert entry["position"] == "T0"
    assert entry["level"] == "listening"
    assert entry["day"] == "2026-12-05"
    for item in entry["input"]:
        relative = Path(item["file"])
        assert not relative.is_absolute()
        path = data / relative
        assert path.suffix == ".flac"
        assert soundfile.info(path).format == "FLAC"
        assert item["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()


def test_the_manifest_keeps_its_comments_and_earlier_takes(folders):
    data, manifest = folders
    write(folders, "t0001")
    write(folders, "t0002", portion="validation", position="H1")

    assert manifest.read_text(encoding="utf-8").startswith("# The take manifest, for a test.")
    assert [e["id"] for e in entries(manifest)] == ["t0001", "t0002"]
    assert load_take("t0002", manifest=manifest, data_folder=data).portion == "validation"
    assert load_take("t0001", manifest=manifest, data_folder=data).position == "T0"


@pytest.mark.parametrize("portion", ["training", "validation", "locked_test"])
def test_each_portion_is_spelled_as_the_experiment_design_fixes(folders, portion):
    data, manifest = folders
    write(folders, portion=portion)

    assert entries(manifest)[0]["portion"] == portion
    assert load_take("t0001", manifest=manifest, data_folder=data).portion == portion


@pytest.mark.parametrize("portion", ["locked test", "Training", "test", "locked-test"])
def test_another_spelling_of_a_portion_is_refused(folders, portion):
    data, manifest = folders
    with pytest.raises(ValueError):
        write(folders, portion=portion)

    assert entries(manifest) == []
    assert not data.exists() or not any(data.rglob("*.flac"))


def test_an_unknown_take_id_is_named(folders):
    data, manifest = folders
    write(folders)

    with pytest.raises(UnknownTake, match="t0009"):
        load_take("t0009", manifest=manifest, data_folder=data)


def test_a_missing_recording_is_refused(folders):
    data, manifest = folders
    write(folders)
    (data / entries(manifest)[0]["input"][0]["file"]).unlink()

    with pytest.raises(MissingRecording, match="t0001"):
        load_take("t0001", manifest=manifest, data_folder=data)


def test_a_changed_recording_is_refused(folders):
    data, manifest = folders
    write(folders)
    path = data / entries(manifest)[0]["input"][0]["file"]
    other = umik(seed=99)
    soundfile.write(path, other.samples << 8, 48000, format="FLAC", subtype="PCM_24")

    with pytest.raises(ChangedRecording, match="t0001"):
        load_take("t0001", manifest=manifest, data_folder=data)


def edit_first_input(manifest: Path, key: str, old: str, new: str):
    text = manifest.read_text(encoding="utf-8")
    line = f'{key} = "{old}"'
    assert line in text
    manifest.write_text(text.replace(line, f'{key} = "{new}"', 1), encoding="utf-8")


@pytest.mark.parametrize(
    "path",
    ["../outside.flac", "/tmp/outside.flac", "takes/../../outside.flac"],
)
def test_a_file_outside_the_data_folder_is_refused(folders, path):
    data, manifest = folders
    write(folders)
    inside = entries(manifest)[0]["input"][0]["file"]
    outside = (data / path).resolve() if not path.startswith("/") else Path(path)
    # The outside file holds the very bytes the checksum names.
    if not path.startswith("/"):
        outside.write_bytes((data / inside).read_bytes())
    edit_first_input(manifest, "file", inside, path)

    with pytest.raises(OutsideDataFolder, match="t0001"):
        load_take("t0001", manifest=manifest, data_folder=data)


def test_a_symlink_out_of_the_data_folder_is_refused(folders, tmp_path):
    data, manifest = folders
    write(folders)
    inside = data / entries(manifest)[0]["input"][0]["file"]
    outside = tmp_path / "elsewhere.flac"
    outside.write_bytes(inside.read_bytes())
    inside.unlink()
    inside.symlink_to(outside)

    with pytest.raises(OutsideDataFolder, match="t0001"):
        load_take("t0001", manifest=manifest, data_folder=data)


def test_an_input_with_no_checksum_is_refused(folders):
    data, manifest = folders
    write(folders)
    text = manifest.read_text(encoding="utf-8")
    kept = [line for line in text.splitlines() if not line.startswith("sha256 = ")]
    manifest.write_text("\n".join(kept) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="sha256"):
        load_take("t0001", manifest=manifest, data_folder=data)


def test_a_duplicate_take_id_is_refused_and_the_first_take_kept(folders):
    data, manifest = folders
    write(folders)
    before = manifest.read_bytes()

    with pytest.raises(DuplicateTake, match="t0001"):
        write(folders, inputs=[umik(seed=5)])

    assert manifest.read_bytes() == before
    room = load_take("t0001", manifest=manifest, data_folder=data).input("room")
    np.testing.assert_array_equal(room.samples, umik().samples)


def test_a_manifest_listing_a_take_twice_is_refused_on_load(folders):
    data, manifest = folders
    write(folders)
    text = manifest.read_text(encoding="utf-8")
    manifest.write_text(text + text[text.index("[[take]]") :], encoding="utf-8")

    with pytest.raises(DuplicateTake, match="t0001"):
        load_take("t0001", manifest=manifest, data_folder=data)


def test_a_recording_left_in_the_data_folder_is_not_overwritten(folders):
    data, manifest = folders
    write(folders)
    manifest.write_text("# emptied\n", encoding="utf-8")

    with pytest.raises(DuplicateTake, match="t0001"):
        write(folders, inputs=[umik(seed=5)])

    assert entries(manifest) == []


def test_a_failed_write_leaves_no_manifest_entry_and_no_recording(folders, monkeypatch):
    data, manifest = folders
    write(folders, "t0001")
    before = manifest.read_bytes()
    real_write = soundfile.write
    calls = []

    def fail_on_second_input(*args, **kwargs):
        calls.append(args)
        if len(calls) == 2:
            raise OSError("disk full")
        return real_write(*args, **kwargs)

    monkeypatch.setattr(takes.soundfile, "write", fail_on_second_input)

    with pytest.raises(OSError, match="disk full"):
        write(folders, "t0002", inputs=[umik(), condenser()])

    assert manifest.read_bytes() == before
    assert sorted(p.name for p in (data / "takes").iterdir()) == ["t0001"]
    with pytest.raises(UnknownTake):
        load_take("t0002", manifest=manifest, data_folder=data)


def test_a_failed_manifest_write_removes_the_recording(folders, monkeypatch):
    data, manifest = folders

    def fail(*args, **kwargs):
        raise OSError("read-only file system")

    monkeypatch.setattr(takes.os, "replace", fail)

    with pytest.raises(OSError, match="read-only"):
        write(folders)

    assert entries(manifest) == []
    assert not any((data / "takes").iterdir())


@pytest.mark.parametrize(
    "samples",
    [
        np.zeros((10, 1)),  # floating point: FLAC holds integer PCM
        np.full((10, 1), 2**23, dtype=np.int32),  # beyond 24 bits
        np.zeros((10, 1), dtype=np.int8),
        np.zeros((0, 1), dtype=np.int16),
    ],
)
def test_samples_flac_cannot_hold_exactly_are_refused(folders, samples):
    data, manifest = folders
    with pytest.raises(ValueError):
        write(folders, inputs=[MicInput("room", "UMIK-1", samples, 48000)])

    assert entries(manifest) == []


@pytest.mark.parametrize("take_id", ["", "../t1", "a/b", ".hidden", "t 1"])
def test_a_take_id_that_is_not_a_plain_name_is_refused(folders, take_id):
    with pytest.raises(ValueError):
        write(folders, take_id)


def test_two_inputs_with_one_role_are_refused(folders):
    with pytest.raises(ValueError, match="room"):
        write(folders, inputs=[umik(), umik()])


def test_a_take_needs_an_input(folders):
    with pytest.raises(ValueError):
        write(folders, inputs=[])


def test_text_with_quotes_and_unicode_survives_the_manifest(folders):
    data, manifest = folders
    stimulus = 'Sjøen "live"\\\t\x7f track ♪ 𝄞'
    write(folders, stimulus=stimulus, capture={"note": "line\nbreak"})

    take = load_take("t0001", manifest=manifest, data_folder=data)
    assert take.stimulus == stimulus
    assert take.capture == {"note": "line\nbreak"}


def test_the_committed_manifest_is_the_default_and_lists_valid_takes():
    assert MANIFEST_PATH.parts[-2:] == ("rig", "takes.toml")
    assert DATA_FOLDER == Path.home() / "data" / "speaker-correction"
    with MANIFEST_PATH.open("rb") as file:
        listed = tomllib.load(file).get("take", [])
    ids = [entry["id"] for entry in listed]
    assert len(ids) == len(set(ids))
    for entry in listed:
        assert entry["portion"] in ("training", "validation", "locked_test")
        assert all(item["sha256"] for item in entry["input"])


def test_a_level_check_take_keeps_its_series_and_step(folders):
    data, manifest = folders
    write(folders, level_check={"series": "tweeter-T0-1", "step": 3})

    take = load_take("t0001", manifest=manifest, data_folder=data)

    assert take.level_check == {"series": "tweeter-T0-1", "step": 3}
    [entry] = entries(manifest)
    assert entry["level_check"] == {"series": "tweeter-T0-1", "step": 3}
    write(folders, take_id="t0002")
    assert load_take("t0002", manifest=manifest, data_folder=data).level_check is None
    assert "level_check" not in entries(manifest)[1]


def test_a_level_check_table_of_other_than_plain_values_is_refused(folders):
    data, manifest = folders
    with pytest.raises(takes.TakeError, match="level_check"):
        write(folders, level_check={"series": ["a"], "step": 1})
    assert entries(manifest) == []
