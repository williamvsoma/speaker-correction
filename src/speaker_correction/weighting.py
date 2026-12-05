"""The equal-loudness candidate for the error weighting (D-12, P-02, Q-10).

`iso226_weighting` builds the fixed short error filter of training.md, "How the
weighting is built", at a simulated listening level supplied by the caller, so
experiments can compare it before the rig's level is measured.

Source: the equal-loudness contours of ISO 226:2003, formula (1) with the
parameters of its Table 1 (Suzuki and Takeshima 2004), at the 29 third-octave
frequencies from 20 Hz to 12.5 kHz. The 2023 revision moves the curves by at
most 0.3 dB above 10 phon (06-research/iso-226.md).

Sensitivity: the ear's sensitivity at f relative to 1 kHz is the SPL the contour
needs at 1 kHz over the SPL it needs at f. The filter's gain is that ratio, so
it is normalised to 0 dB at 1 kHz: an error at 1 kHz counts as in the unweighted
sample MSE, a quieter-sounding bass error counts less, a 3 kHz error more.

Between contour frequencies the sensitivity in dB is interpolated linearly in
log frequency. Beyond them the end values are held: the 20 Hz value down to DC,
the 12.5 kHz value up to the Nyquist frequency. Holding rather than extrapolating
keeps the filter's gain bounded where the standard says nothing.

The filter is minimum phase, so its energy comes first and the least is lost to
the tail the error drops past the signal's end; its phase does not change the
error of a long signal. It is about 43 ms long (2064 taps at 48 kHz), within
0.25 dB of the contour from 25 Hz to 12.5 kHz and within 1.1 dB at 20 Hz.
"""

import math

import numpy

FREQUENCIES_HZ = numpy.array(
    [20, 25, 31.5, 40, 50, 63, 80, 100, 125, 160, 200, 250, 315, 400, 500, 630, 800,
     1000, 1250, 1600, 2000, 2500, 3150, 4000, 5000, 6300, 8000, 10000, 12500]
)  # fmt: skip
"""The contour frequencies of ISO 226:2003, Table 1."""

_EXPONENT = numpy.array(
    [0.532, 0.506, 0.480, 0.455, 0.432, 0.409, 0.387, 0.367, 0.349, 0.330, 0.315,
     0.301, 0.288, 0.276, 0.267, 0.259, 0.253, 0.250, 0.246, 0.244, 0.243, 0.243,
     0.243, 0.242, 0.242, 0.245, 0.254, 0.271, 0.301]
)  # fmt: skip
"""alpha_f: the exponent of loudness perception."""

_TRANSFER_DB = numpy.array(
    [-31.6, -27.2, -23.0, -19.1, -15.9, -13.0, -10.3, -8.1, -6.2, -4.5, -3.1, -2.0,
     -1.1, -0.4, 0.0, 0.3, 0.5, 0.0, -2.7, -4.1, -1.0, 1.7, 2.5, 1.2, -2.1, -7.1,
     -11.2, -10.7, -3.1]
)  # fmt: skip
"""L_U: the magnitude of the linear transfer function, normalised at 1 kHz."""

_THRESHOLD_DB = numpy.array(
    [78.5, 68.7, 59.5, 51.1, 44.0, 37.5, 31.5, 26.5, 22.1, 17.9, 14.4, 11.4, 8.6,
     6.2, 4.4, 3.0, 2.2, 2.4, 3.5, 1.7, -1.3, -4.2, -6.0, -5.4, -1.5, 6.0, 12.6,
     13.9, 12.3]
)  # fmt: skip
"""T_f: the threshold of hearing, dB SPL."""

LOWEST_LEVEL_PHON = 20.0
HIGHEST_LEVEL_PHON = 90.0
"""ISO 226:2003 specifies its contours from 20 to 90 phon (to 80 phon from
5 kHz up); below 20 phon they are informative only."""

FILTER_DURATION_S = 0.043
"""The error filter's length: long enough for the 20-25 Hz bend of the contour."""

_DESIGN_GRID = 1 << 18
"""Points of the FFT on which the minimum-phase filter is designed."""


def iso226_contour(listening_level_phon: float) -> tuple[numpy.ndarray, numpy.ndarray]:
    """The contour frequencies (Hz) and the SPL (dB) the ISO 226:2003 contour at
    `listening_level_phon` needs at each."""
    level = _check_level(listening_level_phon)
    loudness = (
        4.47e-3 * (10 ** (0.025 * level) - 1.15)
        + (0.4 * 10 ** ((_THRESHOLD_DB + _TRANSFER_DB) / 10 - 9)) ** _EXPONENT
    )
    spl = 10 / _EXPONENT * numpy.log10(loudness) - _TRANSFER_DB + 94
    return FREQUENCIES_HZ.copy(), spl


def iso226_weighting(sample_rate_hz: float, listening_level_phon: float) -> numpy.ndarray:
    """The taps of the equal-loudness error filter at the simulated listening
    level `listening_level_phon`, for signals at `sample_rate_hz`.

    Pass them as the `weighting` of `fit_linear`, `held_out_error` or
    `waveform_error`. Source, normalisation (0 dB at 1 kHz) and the handling
    beyond 20 Hz-12.5 kHz are in this module's docstring.
    """
    if not (math.isfinite(sample_rate_hz) and sample_rate_hz > 2_000):
        raise ValueError(
            f"a sample rate of {sample_rate_hz} Hz does not reach 1 kHz, where the "
            "weighting is normalised"
        )
    frequencies, spl = iso226_contour(listening_level_phon)
    sensitivity_db = spl[frequencies == 1000] - spl

    grid = numpy.fft.rfftfreq(_DESIGN_GRID, 1 / sample_rate_hz)
    held = numpy.clip(grid, frequencies[0], frequencies[-1])
    gain_db = numpy.interp(numpy.log(held), numpy.log(frequencies), sensitivity_db)
    taps = _minimum_phase(gain_db * math.log(10) / 20, round(FILTER_DURATION_S * sample_rate_hz))
    return taps


def _minimum_phase(log_gain: numpy.ndarray, taps: int) -> numpy.ndarray:
    """The first `taps` samples of the minimum-phase filter with natural-log gain
    `log_gain` on a one-sided FFT grid, by folding its real cepstrum, with a
    half-Hann fade over the last quarter."""
    points = 2 * (log_gain.size - 1)
    cepstrum = numpy.fft.irfft(log_gain, points)
    folded = numpy.zeros(points)
    folded[0] = cepstrum[0]
    folded[1 : points // 2] = 2 * cepstrum[1 : points // 2]
    folded[points // 2] = cepstrum[points // 2]
    response = numpy.fft.irfft(numpy.exp(numpy.fft.rfft(folded)), points)[:taps].copy()
    fade = taps // 4
    response[taps - fade :] *= numpy.hanning(2 * fade)[fade:]
    return response


def _check_level(listening_level_phon: float) -> float:
    level = float(listening_level_phon)
    if not LOWEST_LEVEL_PHON <= level <= HIGHEST_LEVEL_PHON:
        raise ValueError(
            f"a listening level of {listening_level_phon} phon is outside the ISO 226 "
            f"contours ({LOWEST_LEVEL_PHON:g} to {HIGHEST_LEVEL_PHON:g} phon)"
        )
    return level
