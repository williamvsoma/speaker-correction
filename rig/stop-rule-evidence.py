"""Generated evidence for the proposed stop rule in rig/stop-rule.md (P-35).

Evidence only: nothing here plays, records or enforces the policy, and no code
reads this file. It builds generated capture (a simulated listening volume, a
calibrated mic with room noise and a device latency, 24-bit samples) and prints
the numbers rig/stop-rule.md quotes.

Run: uv run --locked python rig/stop-rule-evidence.py
"""

import numpy as np

from speaker_correction.simulated_takes import music_like, sweep
from speaker_correction.simulation import CUBE_POSITIONS, generate_listening_volume, simulate_room

FS = 48_000
REFERENCE_PA = 20e-6
MIC_FULL_SCALE_DB_SPL_PEAK = 115.0
"""Assumed: a UMIK-1 at its nominal -18 dBFS for a 94 dB SPL sine reaches full
scale near 115 dB SPL peak. The rig's value comes from calibration.k_pa_per_fs."""
K_PA_PER_FS = REFERENCE_PA * 10 ** (MIC_FULL_SCALE_DB_SPL_PEAK / 20)
NOISE_DB_SPL = 35.0
"""Room noise and mic self-noise together, unweighted, as white noise."""
PA_PER_UNIT = 0.25
"""Pascals per unit of simulated mic signal: music at -20 dBFS RMS in both
speakers reads about 76 dB SPL at the centre."""
LATENCY = 1440
"""The simulated device's play-to-capture latency, 30 ms, which the guard uses."""
BLOCK = 2400
"""The proposed capture block: 50 ms."""
WINDOWS_S = (0.1, 0.25, 0.5, 1.0, 2.0)
WINDOW_S = 1.0
"""The proposed window."""
MARGIN_DB = 3.0
"""The proposed margin on each side of the commissioned range."""


def db(power: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore"):
        return 10 * np.log10(np.maximum(power, 1e-30))


def capture(drive: np.ndarray, rooms, noise_seed: int, extra=None) -> np.ndarray:
    """What the mic's converter gives: native 24-bit codes for the drive
    (speakers, frames) played into `rooms`, plus noise and any `extra`
    pressure, delayed by the device latency."""
    pressure = PA_PER_UNIT * simulate_room(drive, rooms)[: drive.shape[1]]
    if extra is not None:
        pressure = pressure + extra
    pressure = np.concatenate([np.zeros(LATENCY), pressure])[: drive.shape[1]]
    rng = np.random.default_rng(noise_seed)
    pressure = pressure + REFERENCE_PA * 10 ** (NOISE_DB_SPL / 20) * rng.normal(size=pressure.size)
    top = 2**23 - 1
    return np.clip(np.rint(pressure / K_PA_PER_FS * 2**23), -top - 1, top).astype(np.int32)


def calibrated(codes: np.ndarray) -> np.ndarray:
    """Pascals: the codes as a fraction of full scale, times k_pa_per_fs."""
    return codes.astype(np.float64) / 2**23 * K_PA_PER_FS


def window_ends(frames: int, window_s: float, start: int = 0, stop: int | None = None):
    """The end of each block whose window lies within [start, stop)."""
    n = round(window_s * FS)
    stop = frames if stop is None else stop
    ends = np.arange(BLOCK, frames + 1, BLOCK)
    return ends[(ends - n >= start) & (ends <= stop)]


def mic_level(pa: np.ndarray, window_s: float, ends: np.ndarray) -> np.ndarray:
    """RMS level in dB SPL over the window ending at each of `ends`."""
    n = round(window_s * FS)
    cumulative = np.concatenate([[0.0], np.cumsum(pa**2)])
    return db((cumulative[ends] - cumulative[ends - n]) / n / REFERENCE_PA**2)


def drive_level(drive: np.ndarray, window_s: float, ends: np.ndarray, latency: int) -> np.ndarray:
    """RMS level in dBFS of the drive summed in power over the speakers, over
    the window ending `latency` frames before each of `ends`."""
    n = round(window_s * FS)
    cumulative = np.concatenate([[0.0], np.cumsum(np.sum(drive**2, axis=0))])
    shifted = ends - latency
    return db((cumulative[shifted] - cumulative[shifted - n]) / n)


def playback_gain(drive, pa, window_s, ends, latency: int = LATENCY):
    """The mic level minus the drive level: dB SPL at 0 dBFS RMS. The guard
    takes the latency to be `latency`."""
    return mic_level(pa, window_s, ends) - drive_level(drive, window_s, ends, latency)


def stimuli(seconds: float, seed: int) -> dict[str, np.ndarray]:
    """Drives (2, frames) at levels the starting limits allow (level-limits.md)."""
    frames = round(seconds * FS)
    rng = np.random.default_rng(seed)
    silent = np.zeros(frames)
    mid = music_like(rng, frames, FS)
    side = music_like(rng, frames, FS)
    left, right = mid + 0.5 * side, mid - 0.5 * side
    music = 0.1 * np.stack([left / np.std(left), right / np.std(right)])
    noise = 10 ** (-22 / 20) * music_like(np.random.default_rng(seed + 100), frames, FS)
    tone = sweep(frames, FS)
    tone = 10 ** (-24 / 20) * tone / np.sqrt(np.mean(tone**2))
    return {
        "music, both, -20 dBFS": music,
        "noise, left, -22 dBFS": np.stack([noise, silent]),
        "sweep, left, -24 dBFS": np.stack([tone, silent]),
    }


SECONDS = 14.0
ACTIVE = (2 * FS, 12 * FS)
"""The part of each 14 s stimulus scored: the first and last 2 s are dropped."""


def section(title: str) -> None:
    print()
    print(title)


def spread(volume) -> None:
    section("1. Spread (max - min) over the active 10 s, centre, by window, dB")
    print("   " + " " * 24 + "".join(f"{w:>8.2f}s" for w in WINDOWS_S))
    for name, drive in stimuli(SECONDS, seed=1).items():
        pa = calibrated(capture(drive, volume["centre"], noise_seed=7))
        absolute, relative = [], []
        for window in WINDOWS_S:
            ends = window_ends(pa.size, window, *ACTIVE)
            level = mic_level(pa, window, ends)
            gain = playback_gain(drive, pa, window, ends)
            absolute.append(level.max() - level.min())
            relative.append(gain.max() - gain.min())
        print(f"   {name:24s}" + "".join(f"{v:9.1f}" for v in absolute) + "   mic level")
        print(f"   {'':24s}" + "".join(f"{v:9.1f}" for v in relative) + "   playback gain")


def commissioned_range(drive, rooms, noise_seed=7, window_s=WINDOW_S):
    pa = calibrated(capture(drive, rooms, noise_seed))
    ends = window_ends(pa.size, window_s, *ACTIVE)
    gain = playback_gain(drive, pa, window_s, ends)
    return float(gain.min()), float(gain.max())


def repeat_excerpt_level_latency(volume) -> None:
    section(f"2. Playback gain over {WINDOW_S} s windows, centre: commissioned range, and")
    print("   how far other conditions fall outside it (dB below the low end / above the high end)")
    first = stimuli(SECONDS, seed=1)
    other = stimuli(SECONDS, seed=2)
    room = volume["centre"]
    for name, drive in first.items():
        low, high = commissioned_range(drive, room)
        print(f"   {name}: commissioned {low:.1f} to {high:.1f} dB SPL at 0 dBFS")
        cases = {
            "repeat, new noise": (drive, 8),
            "another excerpt": (other[name], 8),
            "30 dB quieter": (drive * 10 ** (-30 / 20), 8),
            "40 dB quieter": (drive * 10 ** (-40 / 20), 8),
        }
        for label, (d, seed) in cases.items():
            lo, hi = commissioned_range(d, room, noise_seed=seed)
            print(
                f"     {label:20s} {lo:6.1f} to {hi:6.1f}:"
                f" {low - lo:+5.1f} below, {hi - high:+5.1f} above"
            )
        pa = calibrated(capture(drive, room, 8))
        ends = window_ends(pa.size, WINDOW_S, *ACTIVE)
        for error_ms in (25, 50, 100):
            guessed = LATENCY + round(error_ms * FS / 1000)
            gain = playback_gain(drive, pa, WINDOW_S, ends, latency=guessed)
            print(
                f"     latency off by {error_ms:3d} ms {gain.min():6.1f} to {gain.max():6.1f}:"
                f" {low - gain.min():+5.1f} below, {gain.max() - high:+5.1f} above"
            )


def across_positions(volume) -> None:
    section(f"3. Playback gain range ({WINDOW_S} s) at the nine training positions")
    for name, drive in stimuli(SECONDS, seed=1).items():
        low, high = commissioned_range(drive, volume["centre"])
        ranges = {p: commissioned_range(drive, volume[p]) for p in CUBE_POSITIONS}
        below = max(low - lo for lo, _ in ranges.values())
        above = max(hi - high for _, hi in ranges.values())
        print(f"   {name}: up to {below:+.1f} dB below, {above:+.1f} dB above the centre's range")


STRAY_DB_SPL = (80.0, 85.0, 90.0)
"""RMS levels at the mic of the stray sound tried in item 4."""


def stray(frames: int, onset: int, level_db_spl: float) -> np.ndarray:
    """0.5 s of white noise at `level_db_spl` RMS at the mic from `onset`, in
    pascals (seed 11)."""
    burst = np.zeros(frames)
    rng = np.random.default_rng(11)
    amplitude = REFERENCE_PA * 10 ** (level_db_spl / 20)
    burst[onset : onset + FS // 2] = amplitude * rng.normal(size=FS // 2)
    return burst


def detection(volume) -> None:
    section(
        f"4. Time from fault onset (6.0 s) to the first block outside the range, music, centre;"
        f"\n   range = commissioned min - {MARGIN_DB:.0f} to max + {MARGIN_DB:.0f} dB;"
        " '-' = not detected in 4 s"
    )
    drive = stimuli(SECONDS, seed=1)["music, both, -20 dBFS"]
    room = volume["centre"]
    onset = 6 * FS
    faults: dict[str, tuple[np.ndarray, np.ndarray | None, bool]] = {}
    for label, gain_db in (("+6", 6.0), ("+10", 10.0), ("-6", -6.0), ("-10", -10.0)):
        changed = np.ones(drive.shape[1])
        changed[onset:] = 10 ** (gain_db / 20)
        faults[f"knob {label} dB"] = (changed, None, False)
    faults["left speaker muted"] = (np.ones(drive.shape[1]), None, True)
    silenced = np.where(np.arange(drive.shape[1]) < onset, 1.0, 0.0)
    faults["both speakers muted"] = (silenced, None, False)
    for level in STRAY_DB_SPL:
        burst = stray(drive.shape[1], onset, level)
        faults[f"stray 0.5 s at {level:.0f} dB SPL"] = (np.ones(drive.shape[1]), burst, False)
    print("   " + " " * 26 + "".join(f"{w:>8.2f}s" for w in WINDOWS_S))
    for label, (acoustic_gain, extra, left_muted) in faults.items():
        heard = drive * acoustic_gain
        if left_muted:
            heard = heard.copy()
            heard[0, onset:] = 0
        pressure = PA_PER_UNIT * simulate_room(heard, room)[: heard.shape[1]] + (
            0 if extra is None else extra
        )
        pa = calibrated(capture(np.zeros_like(drive), room, 7, extra=pressure))
        cells = []
        for window in WINDOWS_S:
            low, high = commissioned_range(drive, room, window_s=window)
            low, high = low - MARGIN_DB, high + MARGIN_DB
            ends = window_ends(pa.size, window, ACTIVE[0], onset + 4 * FS)
            ends = ends[ends > onset]
            gain = playback_gain(drive, pa, window, ends)
            out = np.flatnonzero((gain < low) | (gain > high))
            cells.append(f"{(ends[out[0]] - onset) / FS:8.2f}s" if out.size else "        -")
        print(f"   {label:26s}" + "".join(cells))
    for level in STRAY_DB_SPL:
        burst = stray(drive.shape[1], onset, level)
        alone = 20 * np.log10(np.max(np.abs(burst)) / REFERENCE_PA)
        heard = PA_PER_UNIT * simulate_room(drive, room)[: drive.shape[1]] + burst
        together = calibrated(capture(np.zeros_like(drive), room, 7, extra=heard))
        peak = 20 * np.log10(np.max(np.abs(together)) / REFERENCE_PA)
        print(
            f"   stray at {level:.0f} dB SPL RMS: its own sample peak {alone:.1f},"
            f" with the music {peak:.1f} dB SPL peak"
        )


def crest(volume) -> None:
    section(f"5. Sample peak at the mic over the loudest {WINDOW_S} s window's RMS (centre)")
    for name, drive in stimuli(SECONDS, seed=1).items():
        pa = calibrated(capture(drive, volume["centre"], 7))
        peak = 20 * np.log10(np.max(np.abs(pa)) / REFERENCE_PA)
        ends = window_ends(pa.size, WINDOW_S)
        loudest = float(mic_level(pa, WINDOW_S, ends).max())
        print(
            f"   {name}: peak {peak:.1f} dB SPL peak, loudest window {loudest:.1f} dB SPL,"
            f" {peak - loudest:.1f} dB apart"
        )


def silence_and_edges(volume) -> None:
    section(f"6. Expected silence, then music from 2.0 to 4.0 s ({WINDOW_S} s window, centre)")
    drive = np.zeros((2, 7 * FS))
    drive[:, 2 * FS : 4 * FS] = stimuli(2.0, seed=1)["music, both, -20 dBFS"]
    pa = calibrated(capture(drive, volume["centre"], 7))
    ends = window_ends(pa.size, WINDOW_S)
    level = mic_level(pa, WINDOW_S, ends)
    for t in (1.5, 2.0, 2.05, 2.5, 3.0, 3.05, 4.0, 4.05, 4.5, 5.0, 5.05, 6.0):
        print(f"   window ending {t:4.2f} s: {level[np.argmin(np.abs(ends / FS - t))]:6.1f} dB SPL")


def clipped_and_missing(volume) -> None:
    section("7. Clipped and missing capture, as 24-bit codes")
    amplitude = REFERENCE_PA * 10 ** ((MIC_FULL_SCALE_DB_SPL_PEAK + 1) / 20)
    tone = amplitude * np.sin(2 * np.pi * 1000 * np.arange(FS // 10) / FS)
    codes = capture(np.zeros((2, tone.size)), volume["centre"], 3, extra=tone)
    rails = int(np.sum((codes == 2**23 - 1) | (codes == -(2**23))))
    print(f"   1 kHz tone 1 dB over the mic's full scale: {rails} of {codes.size} at a rail")
    quiet = capture(np.zeros((2, FS)), volume["centre"], 3)
    changes = np.flatnonzero(np.diff(quiet) != 0)
    edges = np.concatenate([[-1], changes, [quiet.size - 1]])
    print(
        f"   1 s of noise floor alone ({NOISE_DB_SPL:.0f} dB SPL): the longest run of one code"
        f" is {int(np.max(np.diff(edges)))} samples; RMS {np.std(quiet):.0f} codes"
    )


TOLERANCE_DB = 0.5
"""The proposed tolerance between the drive sent and the drive planned, per block."""


def block_level(drive: np.ndarray) -> np.ndarray:
    """Level in dBFS of each 50 ms block of the drive, summed over the speakers."""
    blocks = drive.shape[1] // BLOCK
    power = np.sum(drive[:, : blocks * BLOCK] ** 2, axis=0).reshape(blocks, BLOCK)
    return db(power.mean(axis=1))


def wrong_level(volume) -> None:
    section("8. A wrong playback level: the drive 10 dB above the planned -20 dBFS from 6.0 s")
    planned = stimuli(SECONDS, seed=1)["music, both, -20 dBFS"]
    room = volume["centre"]
    onset = 6 * FS
    sent = planned.copy()
    sent[:, onset:] *= 10 ** (10 / 20)

    def codes(drive):
        return np.rint(drive * 2**23) / 2**23

    clean = block_level(codes(planned)) - block_level(planned)
    print(
        f"   drive as planned, as 24-bit codes: largest difference per 50 ms block"
        f" {np.max(np.abs(clean)):.4f} dB"
    )
    difference = block_level(codes(sent)) - block_level(planned)
    out = np.flatnonzero(np.abs(difference) > TOLERANCE_DB)
    print(
        f"   drive 10 dB high: first block more than {TOLERANCE_DB} dB off the plan"
        f" ends at {(out[0] + 1) * BLOCK / FS:.2f} s, before it is played"
    )
    pa = calibrated(capture(sent, room, 7))
    low, high = commissioned_range(planned, room)
    scored = window_ends(pa.size, WINDOW_S, ACTIVE[0], onset + 4 * FS)
    scored = scored[scored > onset]
    gain = playback_gain(sent, pa, WINDOW_S, scored)
    outside = int(np.sum((gain < low - MARGIN_DB) | (gain > high + MARGIN_DB)))
    peak = 20 * np.log10(np.max(np.abs(pa)) / REFERENCE_PA)
    print(
        f"   the mic checks: playback gain {gain.min():.1f} to {gain.max():.1f} dB after 6.0 s,"
        f" range {low - MARGIN_DB:.1f} to {high + MARGIN_DB:.1f}, {outside} windows outside;"
        f" sample peak {peak:.1f} dB SPL peak"
    )


def main() -> None:
    volume = generate_listening_volume(seed=0, speakers=2, length_s=0.3)
    print(
        f"Generated volume seed 0, two speakers, 0.3 s rooms; mic full scale"
        f" {MIC_FULL_SCALE_DB_SPL_PEAK:.0f} dB SPL peak; noise floor {NOISE_DB_SPL:.0f} dB SPL;"
        f" latency {LATENCY / FS * 1000:.0f} ms; blocks of {BLOCK / FS * 1000:.0f} ms."
    )
    spread(volume)
    repeat_excerpt_level_latency(volume)
    across_positions(volume)
    detection(volume)
    crest(volume)
    silence_and_edges(volume)
    clipped_and_missing(volume)
    wrong_level(volume)


if __name__ == "__main__":
    main()
