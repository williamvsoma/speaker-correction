"""Generated evidence for the proposed interface flatness policy in
rig/policy-interface-flatness.md (A-05).

Evidence only: nothing here plays, records or enforces the policy, and no code
reads this file. It builds generated loopback captures (the exact 24-bit drive of a
log sweep, through a modelled output-to-input path, with converter noise, put on
the 24-bit grid and clipped at full scale) and prints the numbers the policy
quotes, item by item. It reads no rig data.

Run: uv run --locked python rig/interface-flatness-evidence.py
"""

import numpy as np
from scipy import signal

from speaker_correction.log_sweep import LogSweep, log_sweep_waveform
from speaker_correction.repeat_difference import octave_bands

FS = 48_000
TOP = 2**23
"""24-bit codes: full scale is 2**23."""

LEVEL_DBFS = -24.0
"""The sweep's RMS level: the level-limits table's 10 s sweep (level-limits.md)."""
DURATION_S = 10.0
SWEEP_HZ = (10.0, 22_000.0)
"""The proposed sweep's endpoints: beyond 20 Hz and 20 kHz by more than the
smoothing's half-width, so every band edge's smoothing window is resolved."""
TAIL_S = 1.0
LEAD_S = DURATION_S + TAIL_S + 0.5
"""Silence before the sweep at least as long as the analysed span (the sweep and
its tail), so the recording's own silence can be divided by the sweep for the
noise response."""

NOISE_DBFS = -100.0
"""Converter noise at the input, white, RMS. The AudioBox's ADC and DAC are rated
at 105 dB dynamic range, A-weighted; 5 dB is left for the weighting and for the
DAC's noise reaching the input."""

SMOOTHING_OCTAVES = 1 / 6
GRID_PER_OCTAVE = 48
GAIN_BAND_HZ = (250.0, 4000.0)
RESOLUTION_DB = 20.0
REGULARIZATION_DB = 40.0
"""As sweep_response.RESOLUTION_DB and REGULARIZATION_DB."""

_OCTAVES = octave_bands()
BANDS = ((20.0, _OCTAVES[0][1]), *_OCTAVES[1:-1], (_OCTAVES[-1][0], 20_000.0))
"""The analysis bands: the repeatability floor's octave bands, 31.25 Hz to 16 kHz,
the lowest starting at 20 Hz and the highest ending at 20 kHz."""
EDGE_DB = 0.5
INNER_DB = 0.25
TOLERANCES = tuple(EDGE_DB if i in (0, len(BANDS) - 1) else INNER_DB for i in range(len(BANDS)))
"""The proposed allowed deviation, dB either way, per band."""
UNCERTAINTY_SHARE = 0.25
"""A band is assessed only where its noise bias and the repeats' disagreement each
stay within this share of its tolerance."""


def drive(start_hz=SWEEP_HZ[0], stop_hz=SWEEP_HZ[1], level_dbfs=LEVEL_DBFS):
    """The exact drive: silence, the sweep at its RMS level on the 24-bit grid,
    silence. Returns (drive, sweep_window, sweep)."""
    sweep = LogSweep(start_hz, stop_hz, DURATION_S, level_dbfs)
    wave = log_sweep_waveform(sweep, FS)
    wave = wave * 10 ** (level_dbfs / 20) / np.sqrt(np.mean(wave**2))
    wave = np.rint(wave * TOP) / TOP
    lead, tail = round(LEAD_S * FS), round(TAIL_S * FS)
    full = np.concatenate([np.zeros(lead), wave, np.zeros(tail)])
    return full, (lead, lead + wave.size), sweep


def capture(played, *, gain_db=0.0, sos=(), noise_dbfs=NOISE_DBFS, seed=0):
    """What the input gives: the drive through the modelled path, plus noise, on
    the 24-bit grid, clipped at full scale. Returns (samples, clipped_frames)."""
    y = played * 10 ** (gain_db / 20)
    for section in sos:
        y = signal.sosfilt(section, y)
    rng = np.random.default_rng(seed)
    y = y + 10 ** (noise_dbfs / 20) * rng.normal(size=y.size)
    codes = np.rint(y * TOP)
    clipped = int(np.count_nonzero((codes >= TOP - 1) | (codes <= -TOP)))
    return np.clip(codes, -TOP, TOP - 1) / TOP, clipped


def divide(played, window, sweep, recorded):
    """The loopback's frequency response, the recording divided by the sweep that
    played as sweep_response divides it; the same division of the recording's
    silence before the sweep (the noise response); each bin's resolved flag."""
    start, end = window
    exact = played[start:end]
    span = end - start + round(TAIL_S * FS)
    size = 1 << (span + exact.size - 1).bit_length()
    f = np.fft.rfftfreq(size, 1 / FS)
    spectrum = np.fft.rfft(exact, size)
    power = np.abs(spectrum) ** 2
    density = power * f
    inside = (f >= sweep.start_hz) & (f <= sweep.stop_hz)
    typical = float(np.median(density[inside]))
    resolved = (f > 0) & (density >= typical * 10 ** (-RESOLUTION_DB / 10))
    floor = np.full_like(power, np.inf)
    floor[1:] = typical * 10 ** (-REGULARIZATION_DB / 10) / f[1:]
    inverse = np.conj(spectrum) / (power + floor)
    h = np.fft.rfft(recorded[start : start + span], size) * inverse
    noise = np.fft.rfft(recorded[:span], size) * inverse
    return f, h, noise, resolved


def grid():
    octaves = np.log2(20_000.0 / 20.0)
    return 20.0 * 2 ** np.linspace(0, octaves, int(round(octaves * GRID_PER_OCTAVE)) + 1)


def smooth(f, power, points):
    """Power averaged over a sixth of an octave centred on each point, and the bin
    range each average covers."""
    half = 2 ** (SMOOTHING_OCTAVES / 2)
    cumulative = np.concatenate([[0.0], np.cumsum(power)])
    lo = np.searchsorted(f, points / half)
    hi = np.searchsorted(f, points * half, side="right")
    return (cumulative[hi] - cumulative[lo]) / np.maximum(hi - lo, 1), lo, hi


def analyse(f, h, noise, resolved):
    """On the grid: the smoothed magnitude in dB after removing one overall gain
    (the mean over the gain band), the gain, whether every bin of the smoothing
    window is resolved, and the noise bias bound in dB."""
    points = grid()
    level, lo, hi = smooth(f, np.abs(h) ** 2, points)
    noise_power, _, _ = smooth(f, np.abs(noise) ** 2, points)
    bad = np.concatenate([[0], np.cumsum(~resolved)])
    ok = (hi > lo) & (bad[hi] - bad[lo] == 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        db = 10 * np.log10(level)
        bias = 10 * np.log10(1 + noise_power / level)
    in_gain = (points >= GAIN_BAND_HZ[0]) & (points <= GAIN_BAND_HZ[1])
    gain = float(np.mean(db[in_gain]))
    return points, db - gain, gain, ok, bias


def band_rows(first, repeat):
    """Per band: worst signed deviation of the mean of the two repeat takes, the first
    take's noise bias bound, the repeats' disagreement and the band's status."""
    points, dev, _, ok, bias = first
    _, dev2, _, ok2, _ = repeat
    rows = []
    for (low, high), tol in zip(BANDS, TOLERANCES, strict=True):
        sel = (points >= low) & (points <= high)
        mean = (dev[sel] + dev2[sel]) / 2
        worst = float(mean[np.argmax(np.abs(mean))])
        noise = float(np.max(bias[sel]))
        spread = float(np.max(np.abs(dev[sel] - dev2[sel])))
        if not (ok[sel].all() and ok2[sel].all()):
            status = "unassessed: not resolved by the sweep"
        elif noise > UNCERTAINTY_SHARE * tol:
            status = "unassessed: noise"
        elif spread > UNCERTAINTY_SHARE * tol:
            status = "unassessed: repeats disagree"
        elif abs(worst) <= tol:
            status = "within"
        else:
            status = "exceeds"
        rows.append((low, high, tol, worst, noise, spread, status))
    return rows


def run(made, **path):
    played, window, sweep = made
    first, clipped = capture(played, seed=0, **path)
    again, clipped_again = capture(played, seed=1, **path)
    a = analyse(*divide(played, window, sweep, first))
    b = analyse(*divide(played, window, sweep, again))
    return band_rows(a, b), a[2], clipped + clipped_again


def show(title, rows, gain, clipped):
    print(f"  {title}: gain {gain:+.3f} dB, clipped frames {clipped}")
    for low, high, tol, worst, noise, spread, status in rows:
        print(
            f"    {low:8.1f} to {high:8.1f} Hz (±{tol} dB): worst {worst:+.3f} dB, "
            f"noise bias {noise:.4f} dB, repeats {spread:.4f} dB: {status}"
        )


def summary(rows):
    counts = {}
    for row in rows:
        counts[row[-1]] = counts.get(row[-1], 0) + 1
    return ", ".join(f"{n} {status}" for status, n in counts.items())


def high_pass(corner_hz):
    return signal.butter(1, corner_hz, "highpass", fs=FS, output="sos")


def low_pass(corner_hz):
    return signal.butter(1, corner_hz, "lowpass", fs=FS, output="sos")


def peaking(centre_hz, gain_db, q):
    """An RBJ peaking biquad as second-order sections."""
    a = 10 ** (gain_db / 40)
    w = 2 * np.pi * centre_hz / FS
    alpha = np.sin(w) / (2 * q)
    b = [1 + alpha * a, -2 * np.cos(w), 1 - alpha * a]
    den = [1 + alpha / a, -2 * np.cos(w), 1 - alpha / a]
    return signal.tf2sos(b, den)


def shelf(corner_hz, gain_db):
    """An RBJ high shelf (slope 1) as second-order sections."""
    a = 10 ** (gain_db / 40)
    w = 2 * np.pi * corner_hz / FS
    alpha = np.sin(w) / 2 * np.sqrt(2)
    c = np.cos(w)
    root = 2 * np.sqrt(a) * alpha
    b = [
        a * ((a + 1) + (a - 1) * c + root),
        -2 * a * ((a - 1) + (a + 1) * c),
        a * ((a + 1) + (a - 1) * c - root),
    ]
    den = [(a + 1) - (a - 1) * c + root, 2 * ((a - 1) - (a + 1) * c), (a + 1) - (a - 1) * c - root]
    return signal.tf2sos(b, den)


def exact_response(sos, frequencies):
    out = np.ones(len(frequencies), dtype=complex)
    for section in sos:
        out = out * signal.sosfreqz(section, worN=np.asarray(frequencies), fs=FS)[1]
    return out


def main():
    made = drive()
    peak = 20 * np.log10(np.max(np.abs(made[0])))
    print(
        f"Sweep {SWEEP_HZ[0]:g} Hz to {SWEEP_HZ[1]:g} Hz, {DURATION_S:g} s, "
        f"{LEVEL_DBFS} dBFS RMS (peak {peak:.2f} dBFS); noise {NOISE_DBFS} dBFS RMS; "
        f"{FS} Hz, 24-bit. Two repeat takes per case (noise seeds 0 and 1).\n"
    )

    print("1. A loopback of constant gain (-0.5 dB): what noise alone leaves.")
    show("flat", *run(made, gain_db=-0.5))

    print("\n2. The same flat loopback at lower sweep levels, noise fixed.")
    for level in (-44.0, -64.0, -74.0, -84.0):
        rows, _, _ = run(drive(level_dbfs=level))
        worst = max(abs(r[3]) for r in rows)
        noise = max(r[4] for r in rows)
        spread = max(r[5] for r in rows)
        print(
            f"  {level} dBFS: worst {worst:.3f} dB, noise bias up to {noise:.3f} dB, "
            f"repeats up to {spread:.3f} dB; {summary(rows)}"
        )
        for row in rows:
            if row[-1] != "within":
                print(f"    {row[0]:8.1f} to {row[1]:8.1f} Hz: worst {row[3]:+.3f} dB: {row[-1]}")

    print("\n3. Modelled paths (exact response of the model in brackets).")
    probes = (20.0, 50.0, 100.0, 1000.0, 3000.0, 20_000.0)
    cases = {
        "two 3 Hz first-order high-passes (coupling)": [high_pass(3.0), high_pass(3.0)],
        "first-order low-pass at 22 kHz (droop at the top)": [low_pass(22_000.0)],
        "two 10 Hz first-order high-passes (coupling)": [high_pass(10.0), high_pass(10.0)],
        "two 5 Hz first-order high-passes (coupling)": [high_pass(5.0), high_pass(5.0)],
        "high shelf -0.5 dB from 2 kHz (tilt)": [shelf(2000.0, -0.5)],
        "dip -1 dB at 3 kHz, Q 2": [peaking(3000.0, -1.0, 2.0)],
        "narrow dip -3 dB at 1 kHz, Q 10": [peaking(1000.0, -3.0, 10.0)],
    }
    for name, sos in cases.items():
        show(name, *run(made, sos=sos))
        exact = exact_response(sos, probes)
        print(
            "      ["
            + "; ".join(
                f"{p:g} Hz {20 * np.log10(abs(e)):+.3f} dB {np.degrees(np.angle(e)):+.1f} deg"
                for p, e in zip(probes, exact, strict=True)
            )
            + "]"
        )

    print("\n4. A clipped loopback: the path 24 dB too hot, the sweep's peaks over full scale.")
    show("gain +24 dB", *run(made, gain_db=24.0))

    print("\n5. A flat loopback swept only from 20 Hz to 20 kHz.")
    show("20 Hz to 20 kHz sweep", *run(drive(20.0, 20_000.0)))


if __name__ == "__main__":
    main()
