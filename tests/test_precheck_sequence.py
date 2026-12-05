"""The averages carry on from one sound to the next (level-limits.md, The check;
#19): the pre-check projects each speaker's state from the running averages it
is given, and leaves the playback history to the caller. Nothing plays."""

import dataclasses
import math

import numpy
import pytest

from speaker_correction import precheck as precheck_module
from speaker_correction.precheck import (
    TWEETER_SLOW_LIMIT_DBFS,
    advance_silence,
    cold_state,
    main,
    played,
    precheck,
)
from speaker_correction.sustained import (
    SustainedLevels,
    SustainedMeasurement,
    SustainedState,
    measure_sustained,
)

SAMPLE_RATE = 48000


@pytest.fixture(autouse=True)
def starting_limits(monkeypatch, tmp_path):
    """The starting limits (P-28), whatever William later commits (Q-24)."""
    empty = tmp_path / "measured.toml"
    empty.write_text("", encoding="utf-8")
    monkeypatch.setattr(precheck_module, "MEASURED_PATH", empty)


def amplitude_for_dbfs(level_dbfs: float) -> float:
    return math.sqrt(2) * 10 ** (level_dbfs / 20)


def high_tone(level_dbfs: float, seconds: float, frequency: float = 15000) -> numpy.ndarray:
    t = numpy.arange(round(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    samples = amplitude_for_dbfs(level_dbfs) * numpy.sin(2 * numpy.pi * frequency * t)
    fade = 480  # fades keep the waveform from overshooting full scale at the ends
    ramp = 0.5 - 0.5 * numpy.cos(numpy.pi * numpy.arange(fade) / fade)
    samples[:fade] *= ramp
    samples[-fade:] *= ramp[::-1]
    return samples


def noise(seconds: float, seed: int, level: float) -> numpy.ndarray:
    return level * numpy.random.default_rng(seed).standard_normal(round(seconds * SAMPLE_RATE))


# The repeated-sound fixture: 20 s of 15 kHz at -25.5 dBFS. Alone, its slow average
# climbs 1 - exp(-1) of the way, to -27.49 dBFS, under the -27 limit. Played again
# straight after, the slow average carries on and climbs to 1 - exp(-2) of the way,
# -26.13 dBFS: 0.87 dB over.
REPEATED = high_tone(-25.5, 20)
QUIET = 0.001 * numpy.sin(2 * numpy.pi * 440 * numpy.arange(REPEATED.size) / SAMPLE_RATE)


def test_a_fresh_session_starts_with_cold_averages():
    [left, right] = cold_state(SAMPLE_RATE)

    assert left == right == SustainedState.cold(SAMPLE_RATE)
    assert len(cold_state(SAMPLE_RATE, speakers=1)) == 1


def test_without_a_state_the_check_starts_cold():
    stereo = numpy.column_stack([REPEATED, QUIET])

    assert precheck(stereo, SAMPLE_RATE) == precheck(
        stereo, SAMPLE_RATE, state=cold_state(SAMPLE_RATE)
    )


def test_the_projected_state_is_given_for_each_channel_with_both_bands_and_averages():
    stereo = numpy.column_stack([REPEATED, QUIET])

    verdict = precheck(stereo, SAMPLE_RATE)

    left, right = verdict.projected
    assert left == measure_sustained(REPEATED, SAMPLE_RATE).state
    assert right == measure_sustained(QUIET, SAMPLE_RATE).state
    assert left.tweeter_slow > 1000 * right.tweeter_slow
    assert left.woofer_fast >= 0 and left.woofer_slow >= 0 and left.tweeter_fast > 0


def test_the_repeated_sound_plays_from_a_cold_start():
    assert precheck(numpy.column_stack([REPEATED, QUIET]), SAMPLE_RATE).plays


def test_the_repeated_sound_is_refused_when_the_played_sound_is_carried_forward():
    stereo = numpy.column_stack([REPEATED, QUIET])
    first = precheck(stereo, SAMPLE_RATE)
    assert first.plays

    second = precheck(stereo, SAMPLE_RATE, state=first.projected)

    [failure] = second.failures
    assert (failure.speaker, failure.limit) == (0, "tweeter slow average")
    expected = -25.5 + 10 * math.log10(1 - math.exp(-2)) - TWEETER_SLOW_LIMIT_DBFS
    assert failure.excess_db == pytest.approx(expected, abs=0.05)


def test_each_speaker_carries_its_own_history():
    # The left speaker has just played the sound; the right has played only the quiet
    # tone. The same sound is refused on the left and plays on the right.
    after = precheck(numpy.column_stack([REPEATED, QUIET]), SAMPLE_RATE).projected

    left_again = precheck(numpy.column_stack([REPEATED, QUIET]), SAMPLE_RATE, state=after)
    right_now = precheck(numpy.column_stack([QUIET, REPEATED]), SAMPLE_RATE, state=after)

    assert [f.speaker for f in left_again.failures] == [0]
    assert right_now.plays


def test_a_rest_long_enough_lets_the_repeated_sound_play_again():
    after = precheck(numpy.column_stack([REPEATED, QUIET]), SAMPLE_RATE).projected

    assert not precheck(
        numpy.column_stack([REPEATED, QUIET]), SAMPLE_RATE, state=advance_silence(after, 5)
    ).plays
    assert precheck(
        numpy.column_stack([REPEATED, QUIET]), SAMPLE_RATE, state=advance_silence(after, 60)
    ).plays


def run(pieces: list[numpy.ndarray]) -> tuple[list, tuple]:
    state = cold_state(SAMPLE_RATE)
    measured = []
    for piece in pieces:
        verdict = precheck(piece, SAMPLE_RATE, state=state)
        measured.append(verdict)
        state = verdict.projected
    return measured, state


def test_a_contiguous_sequence_checked_in_pieces_reads_as_the_whole(monkeypatch):
    # Separate left and right histories: bass noise on the left, bright noise on the
    # right, then a rest on the left while the right goes on.
    left = numpy.concatenate([noise(8, 1, 0.2), numpy.zeros(SAMPLE_RATE), noise(3, 2, 0.05)])
    right = numpy.diff(noise(12, 3, 0.05), prepend=0)
    stereo = numpy.column_stack([left, right])
    seen: list[SustainedLevels] = []
    measure = precheck_module.measure_sustained

    def spying(samples, sample_rate, state=None):
        measurement: SustainedMeasurement = measure(samples, sample_rate, state)
        seen.append(measurement.levels)
        return measurement

    monkeypatch.setattr(precheck_module, "measure_sustained", spying)

    _, whole_state = run([stereo])
    whole_levels = list(seen)
    seen.clear()
    _, piece_state = run(numpy.split(stereo, [SAMPLE_RATE, 5 * SAMPLE_RATE + 17, 9 * SAMPLE_RATE]))

    for speaker in (0, 1):
        by_piece = seen[speaker::2]
        for field in dataclasses.fields(SustainedLevels):
            highest = max(getattr(levels, field.name) for levels in by_piece)
            assert highest == pytest.approx(getattr(whole_levels[speaker], field.name), abs=1e-9)
        for field in dataclasses.fields(SustainedState):
            assert getattr(piece_state[speaker], field.name) == pytest.approx(
                getattr(whole_state[speaker], field.name), rel=1e-12, abs=1e-15
            )
    assert piece_state[0] != piece_state[1]


def test_a_sequence_over_a_limit_only_as_a_whole_is_refused_on_the_piece_that_crosses_it():
    # Ten sweeps in a row are judged as one long sound: three 20 s pieces of the
    # repeated sound, back to back, each fine alone.
    pieces, _ = run([numpy.column_stack([REPEATED, QUIET])] * 3)

    assert [verdict.plays for verdict in pieces] == [True, False, False]


def test_checking_a_candidate_leaves_the_input_state_unchanged():
    state = precheck(numpy.column_stack([REPEATED, QUIET]), SAMPLE_RATE).projected
    before = [dataclasses.astuple(speaker) for speaker in state]

    precheck(numpy.column_stack([REPEATED, REPEATED]), SAMPLE_RATE, state=state)

    assert [dataclasses.astuple(speaker) for speaker in state] == before


def test_a_refused_sound_contributes_nothing_to_the_history():
    # The caller carries forward only what played: after a refusal the history is
    # the state it checked from, and the next sound is judged from there.
    history = precheck(numpy.column_stack([REPEATED, QUIET]), SAMPLE_RATE).projected
    before = [dataclasses.astuple(speaker) for speaker in history]
    loud = numpy.column_stack([high_tone(-20, 4, 10000), QUIET[: 4 * SAMPLE_RATE]])

    refused = precheck(loud, SAMPLE_RATE, state=history)

    assert not refused.plays
    assert [dataclasses.astuple(speaker) for speaker in history] == before
    # The projection includes the refused sound; the history does not.
    assert refused.projected[0].tweeter_fast > 3 * history[0].tweeter_fast
    # Played again from the history, the sound the history holds is refused as before.
    second = precheck(numpy.column_stack([REPEATED, QUIET]), SAMPLE_RATE, state=history)
    assert [(f.speaker, f.limit) for f in second.failures] == [(0, "tweeter slow average")]


def test_the_caller_can_carry_forward_the_samples_it_played():
    # Playback stopped after 7 s of 20: the history takes those 7 s only.
    stereo = numpy.column_stack([REPEATED, QUIET])
    stopped = 7 * SAMPLE_RATE

    history = played(cold_state(SAMPLE_RATE), stereo[:stopped], SAMPLE_RATE)

    assert history == precheck(stereo[:stopped], SAMPLE_RATE).projected
    assert history != precheck(stereo, SAMPLE_RATE).projected
    remainder = precheck(stereo[stopped:], SAMPLE_RATE, state=history).projected
    whole = precheck(stereo, SAMPLE_RATE).projected
    for speaker in (0, 1):
        for field in dataclasses.fields(SustainedState):
            assert getattr(remainder[speaker], field.name) == pytest.approx(
                getattr(whole[speaker], field.name), rel=1e-12, abs=1e-15
            )


def test_a_state_for_the_wrong_number_of_speakers_is_an_error():
    with pytest.raises(ValueError, match="speaker"):
        precheck(REPEATED, SAMPLE_RATE, state=cold_state(SAMPLE_RATE))
    with pytest.raises(ValueError, match="speaker"):
        played(cold_state(SAMPLE_RATE, speakers=1), numpy.column_stack([QUIET, QUIET]), SAMPLE_RATE)


def test_a_state_at_another_sample_rate_is_an_error():
    with pytest.raises(ValueError, match="sample rate"):
        precheck(numpy.column_stack([QUIET, QUIET]), SAMPLE_RATE, state=cold_state(44100))


def test_a_signal_that_is_not_finite_projects_no_state_and_cannot_be_played_into_history():
    samples = QUIET.copy()
    samples[10] = math.nan

    assert precheck(samples, SAMPLE_RATE).projected is None
    with pytest.raises(ValueError, match="finite"):
        played(cold_state(SAMPLE_RATE, speakers=1), samples, SAMPLE_RATE)


def write(path, samples, sample_rate=SAMPLE_RATE):
    import soundfile

    soundfile.write(path, samples, sample_rate, subtype="FLOAT")


def test_the_command_checks_files_in_sequence(tmp_path, capsys):
    path = tmp_path / "repeated.wav"
    write(path, numpy.column_stack([REPEATED, QUIET]))

    assert main([str(path), str(path)]) == 0
    assert main(["--in-sequence", str(path), str(path)]) == 1
    out = capsys.readouterr().out.splitlines()
    assert out[-2].endswith("plays: within every limit checked")
    assert "speaker 0: tweeter slow average exceeds its limit by 0.8" in out[-1]
    assert main(["--in-sequence", "--rest", "60", str(path), str(path)]) == 0


def test_the_command_refuses_a_rest_outside_a_sequence(tmp_path, capsys):
    path = tmp_path / "repeated.wav"
    write(path, numpy.column_stack([REPEATED, QUIET]))

    with pytest.raises(SystemExit) as exit:
        main(["--rest", "5", str(path), str(path)])
    assert exit.value.code == 2
    assert "--rest only applies with --in-sequence" in capsys.readouterr().err


def test_the_command_refuses_a_negative_rest(tmp_path, capsys):
    path = tmp_path / "repeated.wav"
    write(path, numpy.column_stack([REPEATED, QUIET]))

    with pytest.raises(SystemExit) as exit:
        main(["--in-sequence", "--rest", "-1", str(path), str(path)])
    assert exit.value.code == 2
    assert "--rest must be a finite number of seconds, 0 or more, not -1" in capsys.readouterr().err


def test_the_command_refuses_an_infinite_rest(tmp_path, capsys):
    path = tmp_path / "repeated.wav"
    write(path, numpy.column_stack([REPEATED, QUIET]))

    with pytest.raises(SystemExit) as exit:
        main(["--in-sequence", "--rest", "inf", str(path), str(path)])
    assert exit.value.code == 2
    captured = capsys.readouterr()
    assert "--rest must be a finite number of seconds, 0 or more, not inf" in captured.err
    assert captured.out == ""


@pytest.mark.parametrize("seconds", [math.inf, math.nan, -1.0])
def test_a_rest_is_a_finite_number_of_seconds(seconds):
    with pytest.raises(ValueError, match="a rest is a finite number of seconds, 0 or more"):
        advance_silence(cold_state(SAMPLE_RATE), seconds)


@pytest.mark.parametrize(
    ("samples", "sample_rate"),
    [
        (numpy.column_stack([QUIET, QUIET]), 44100),
        (QUIET, SAMPLE_RATE),
    ],
    ids=["another sample rate", "another channel count"],
)
def test_the_command_refuses_a_file_that_cannot_carry_on_the_sequence(
    tmp_path, capsys, samples, sample_rate
):
    first = tmp_path / "first.wav"
    write(first, numpy.column_stack([QUIET, QUIET]))
    second = tmp_path / "second.wav"
    write(second, samples, sample_rate)

    with pytest.raises(SystemExit) as exit:
        main(["--in-sequence", str(first), str(second)])
    assert exit.value.code == 2
    err = capsys.readouterr().err
    assert f"{second}:" in err
    assert f"{first}:" not in err
