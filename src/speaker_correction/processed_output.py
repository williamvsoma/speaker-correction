"""The offline gate on a processed version: a version that fails the playback
pre-check is invalid (P-01, P-24, P-27, P-35).

The program that prepares the comparison files runs the corrector ahead of time
and hands each version's floating-point samples to `check_processed_output`
before writing them anywhere. The gate runs there because a file encoding with
integer samples would clip an overshoot and hide it; in floating point every
overshoot is still visible (R-19: no limiter after the corrector). The gate is
the playback pre-check itself (`precheck.precheck`, level-limits.md): the sample
peak and true peak against full scale, and the four sustained limits, on each
speaker's channel alone.

Only a passing version is eligible for playback: `ProcessedOutputCheck.for_playback`
gives its samples, unchanged, and raises `InvalidProcessedOutput` for a refused
one. A refused version keeps its original samples, overshoot and all, and its
failures say which limit failed, on which speaker, and by how much, so the caller
can regenerate every version of the excerpt at one lower input level (P-36).
Nothing is limited, scaled or clipped here.

Eligibility is not a pass to play: the playback program still runs the
pre-check on the signal before it plays, against the playback history at that
moment (P-27). Nothing here touches an audio device, plays or records.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy

from speaker_correction.precheck import Failure, SustainedLimits, Verdict, precheck
from speaker_correction.sustained import SustainedState


@dataclass(frozen=True)
class ProcessedOutputCheck:
    """A processed version's validity, judged on the samples destined for playback.

    `samples` are those samples exactly as given, a read-only copy: a refused
    version's overshoot is left in them. `verdict` is the playback pre-check's.
    """

    samples: numpy.ndarray
    sample_rate: float
    verdict: Verdict

    @property
    def valid(self) -> bool:
        """True when the version passes the pre-check, and so may be played."""
        return self.verdict.plays

    @property
    def failures(self) -> tuple[Failure, ...]:
        """Each limit the version fails: the speaker, the limit and its excess in dB."""
        return self.verdict.failures

    def for_playback(self) -> numpy.ndarray:
        """The samples of a valid version, unchanged. A refused version is not
        eligible for playback: `InvalidProcessedOutput`, carrying this check."""
        if not self.valid:
            raise InvalidProcessedOutput(self)
        return self.samples

    def __str__(self) -> str:
        return f"{'valid' if self.valid else 'invalid'}: {self.verdict}"


class InvalidProcessedOutput(Exception):
    """A processed version that failed the pre-check was asked for playback.
    `check` holds its original samples and its failures."""

    def __init__(self, check: ProcessedOutputCheck) -> None:
        super().__init__(f"the processed version is not eligible for playback: {check}")
        self.check = check


def check_processed_output(
    samples: numpy.ndarray,
    sample_rate: float,
    limits: SustainedLimits | None = None,
    state: Sequence[SustainedState] | None = None,
) -> ProcessedOutputCheck:
    """Run the playback pre-check on a processed version's floating-point samples.

    `samples` are the corrector's output as computed, shape (frames,) or (frames,
    speakers), full scale at 1.0, before any encoding to a file. Samples already in
    an integer encoding are a TypeError: whatever overshoot they had is clipped
    away. `limits` and `state` go to `precheck` as they are: the sustained limits
    (`rig/measured.toml` or the starting values when omitted) and the playback
    history to judge from (a cold start when omitted). The caller's array is only
    read; the check keeps its own read-only copy.
    """
    array = numpy.asarray(samples)
    if not numpy.issubdtype(array.dtype, numpy.floating):
        raise TypeError(
            "a processed version is checked on its floating-point samples, before an "
            f"encoding could clip an overshoot, not on {array.dtype} samples"
        )
    kept = array.copy()
    kept.flags.writeable = False
    return ProcessedOutputCheck(kept, sample_rate, precheck(kept, sample_rate, limits, state))
