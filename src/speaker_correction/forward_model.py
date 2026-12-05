"""The Route A forward model (P-03, Q-13): fitted to training takes, it predicts
the mic signal at each fitted position from the drive sent to the DAC, and a
corrector trains through it.

    u ──> driver model (per speaker, shared by all positions)
      ──> room impulse response (per speaker and position) ──> y

Each speaker's driver model is a memoryless polynomial, `u + a2·u² + a3·u³ + …`
(`DriverModel`), the same at every position: the speaker makes its distortion
before the sound reaches the mic (A-04). Each position then has one linear
impulse response per speaker, and the mic hears the speakers' contributions
summed. The model holds no room as a space: it predicts at the positions it was
fitted at and nowhere else (training.md, What the model does and does not learn).

This is the fitted model, kept apart from the simulator that supplies the
observations (`simulation.simulate_room`). `fit_forward_model` reads only the
takes' source `x` and mic samples `y`, never a simulated room or distortion, and
accepts training takes only (D-31): a `Split`'s training portion, or takes that
each declare the training portion. A corrector is scored at a withheld position
(a validation point, a point outside the volume) by the simulator, which holds
every position; `predict_mics` refuses a position with no fitted room response.

Plain regression fits it (R-07), by alternating least squares: with the driver
models fixed, each position's room responses are a linear least squares on the
drives the drivers give; with the room responses fixed, the drivers'
coefficients are a small linear least squares pooled over every position and
take. Each step lowers the same summed squared error over every take's samples.
Nothing here plays or records.
"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy
import scipy.fft
import scipy.sparse.linalg

from speaker_correction.loss import _torch_if
from speaker_correction.portions import TRAINING_POSITION, Portion, Split
from speaker_correction.simulation import _block_circulant_inverse, _toeplitz_inverse


@dataclass(frozen=True)
class DriverOptions:
    """The form of each speaker's fitted driver model.

    `order` is the highest power of the drive in its polynomial: 1 is a linear
    driver, 3 adds the square and the cube.
    """

    order: int = 3


@dataclass(frozen=True)
class DriverModel:
    """One speaker's fitted driver: the drive `u` leaves the speaker as

        u + coefficients[0]·u² + coefficients[1]·u³ + …

    Its linear gain is 1; the room responses carry the level. No coefficients is
    a linear driver.
    """

    coefficients: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        coefficients = tuple(float(c) for c in self.coefficients)
        if not all(numpy.isfinite(coefficients)):
            raise ValueError(f"the driver coefficients must be finite: {coefficients}")
        object.__setattr__(self, "coefficients", coefficients)

    def apply(self, u: Any) -> Any:
        """What leaves the speaker for the drive `u`: a NumPy array or a torch
        tensor, which keeps its gradient."""
        out = u
        for power, coefficient in enumerate(self.coefficients, start=2):
            out = out + coefficient * u**power
        return out


@dataclass(frozen=True)
class ForwardModel:
    """A fitted forward model: one driver model per speaker, and per fitted
    position its room responses (speakers, room taps), one causal impulse
    response per speaker from what leaves the speaker to the mic."""

    drivers: tuple[DriverModel, ...]
    room_responses: Mapping[str, numpy.ndarray]
    sample_rate: int

    def __post_init__(self) -> None:
        drivers = tuple(self.drivers)
        if not drivers:
            raise ValueError("the forward model needs a driver model per speaker")
        if not self.room_responses:
            raise ValueError("the forward model holds no fitted position")
        responses = {}
        for position, response in self.room_responses.items():
            response = numpy.asarray(response, dtype=numpy.float64)
            if response.ndim != 2 or response.shape[0] != len(drivers) or response.shape[1] == 0:
                raise ValueError(
                    f"position {position!r} needs one room response per speaker "
                    f"({len(drivers)}, taps), not shape {response.shape}"
                )
            if not numpy.all(numpy.isfinite(response)):
                raise ValueError(f"position {position!r} has a room response that is not finite")
            responses[position] = response
        object.__setattr__(self, "drivers", drivers)
        object.__setattr__(self, "room_responses", responses)

    @property
    def positions(self) -> tuple[str, ...]:
        """The fitted positions, in the order they were fitted."""
        return tuple(self.room_responses)

    @property
    def speakers(self) -> int:
        return len(self.drivers)


def predict_mics(
    forward_model: ForwardModel, u: Any, positions: Sequence[str] | None = None
) -> dict[str, Any]:
    """The predicted mic signal at each position in `positions` (every fitted
    position by default), by ID in the order requested, for the drives `u`
    (speakers, frames), each cut to the drive's length.

    Each speaker's drive passes through its driver model, then that position's
    room response for the speaker, and the mic signal is their sum. NumPy drives
    give arrays; a torch tensor gives tensors that keep the gradient to `u`, so a
    corrector trains through the model. A position with no fitted room response
    is refused: score a corrector there with the simulator.
    """
    chosen = forward_model.positions if positions is None else tuple(positions)
    if not chosen:
        raise ValueError("no position is requested")
    if len(set(chosen)) != len(chosen):
        raise ValueError(f"a position is requested twice: {list(chosen)}")
    for position in chosen:
        if position not in forward_model.room_responses:
            raise ValueError(
                f"the forward model has no fitted room response at {position!r} "
                f"(fitted: {list(forward_model.positions)}); a withheld position is "
                "scored with the simulator"
            )
    speakers = forward_model.speakers
    if len(u.shape) != 2 or u.shape[0] != speakers:
        raise ValueError(
            f"the drive must hold {_speakers(speakers)} (speakers, frames), not shape "
            f"{tuple(u.shape)}"
        )
    frames = u.shape[-1]
    torch = _torch_if(u)
    if torch is not None:
        out = torch.stack([d.apply(u[s]) for s, d in enumerate(forward_model.drivers)])
        predicted = {}
        for position in chosen:
            response = forward_model.room_responses[position]
            size = scipy.fft.next_fast_len(frames + response.shape[1], real=True)
            kernel = torch.as_tensor(response, dtype=out.dtype, device=out.device)
            spectra = torch.fft.rfft(out, size) * torch.fft.rfft(kernel, size)
            predicted[position] = torch.fft.irfft(spectra.sum(dim=0), size)[:frames]
        return predicted
    drive = numpy.asarray(u, dtype=numpy.float64)
    out = numpy.stack([d.apply(drive[s]) for s, d in enumerate(forward_model.drivers)])
    predicted = {}
    for position in chosen:
        response = forward_model.room_responses[position]
        size = scipy.fft.next_fast_len(frames + response.shape[1], real=True)
        spectra = scipy.fft.rfft(out, size) * scipy.fft.rfft(response, size)
        predicted[position] = scipy.fft.irfft(spectra.sum(axis=0), size)[:frames]
    return predicted


def _speakers(count: int) -> str:
    return {1: "one speaker", 2: "two speakers"}.get(count, f"{count} speakers")


def fit_forward_model(
    training_takes: "Split | Iterable[Any]",
    *,
    room_taps: int,
    driver_options: DriverOptions = DriverOptions(),
    regularisation: float = 1e-9,
    iterations: int = 100,
    tolerance: float = 1e-12,
) -> ForwardModel:
    """Fit the forward model to training takes (P-03).

    `training_takes` is a `Split`, of which only the training portion is read,
    or takes that each declare `portion` as training. Each take holds its source
    `x` (speakers, frames), its mic samples `y` (frames,) at its `position`, and
    its `sample_rate`, as `simulated_takes.SimulatedTake` holds them. Outside a
    `Split`, a take that declares no portion is refused, since a split can hold
    takes at training positions out by kind, source track or day; so is a take
    at a position that is not a training position (T0 to T8), or declared
    outside the training portion (D-31).

    It gives one driver model per speaker, polynomial up to
    `driver_options.order` and shared by every position, and one causal room
    response of `room_taps` taps per speaker and fitted position, minimising the
    squared error between each take's predicted and recorded mic samples summed
    over every take's samples (causal from rest, nothing counted past a take's
    end). `regularisation` damps each room response's least squares, relative to
    the energy of what leaves the speakers, so a frequency the takes never play
    is left at zero. The alternating least squares stops when an iteration lowers
    the error by less than `tolerance` of it, or after `iterations`.
    """
    from_split = isinstance(training_takes, Split)
    takes = list(training_takes.training if from_split else training_takes)
    if not takes:
        raise ValueError("no take to fit: give the training takes")
    for take in takes:
        portion = getattr(take, "portion", None)
        if not from_split and portion is None:
            raise ValueError(
                f"take {take.take_id!r} at {take.position} does not declare its portion, so "
                "it cannot be shown to be training data: the forward model is fitted on "
                "training takes only (D-31). Pass the Split, whose training portion is read"
            )
        if not TRAINING_POSITION.fullmatch(take.position) or (
            portion is not None and Portion(portion) is not Portion.TRAINING
        ):
            raise ValueError(
                f"take {take.take_id!r} at {take.position} is not training data: the "
                "forward model is fitted on training takes only (D-31)"
            )
    order = driver_options.order
    if not isinstance(order, int) or order < 1:
        raise ValueError(f"the driver's order must be a whole number from 1, not {order}")
    rates = {take.sample_rate for take in takes}
    if len(rates) > 1:
        raise ValueError(f"the takes' sample rates differ: {sorted(rates)} Hz")
    sources = [numpy.atleast_2d(numpy.asarray(take.x, dtype=numpy.float64)) for take in takes]
    mics = [numpy.asarray(take.y, dtype=numpy.float64) for take in takes]
    speakers = {x.shape[0] for x in sources}
    if len(speakers) > 1:
        raise ValueError(f"the takes play different numbers of speakers: {sorted(speakers)}")
    speaker_count = speakers.pop()
    for take, x, y in zip(takes, sources, mics, strict=True):
        if y.shape != (x.shape[1],):
            raise ValueError(
                f"take {take.take_id!r} has {x.shape[1]} source frames and mic samples "
                f"of shape {y.shape}"
            )
    shortest = min(x.shape[1] for x in sources)
    if not isinstance(room_taps, int) or not 1 <= room_taps <= shortest:
        raise ValueError(
            f"room_taps must be from 1 to the shortest take's {shortest} samples, not {room_taps}"
        )

    by_position: dict[str, list[int]] = {}
    for index, take in enumerate(takes):
        by_position.setdefault(take.position, []).append(index)
    # Each power of each take's drive, 1 to order: (order, speakers, frames).
    powers = [numpy.stack([x**k for k in range(1, order + 1)]) for x in sources]

    coefficients = numpy.zeros((speaker_count, order - 1))
    responses = {p: numpy.zeros((speaker_count, room_taps)) for p in by_position}
    previous = numpy.inf
    for _ in range(iterations):
        for position, indices in by_position.items():
            outs = [_driven(powers[i], coefficients) for i in indices]
            responses[position] = _fit_room_responses(
                outs, [mics[i] for i in indices], room_taps, regularisation, responses[position]
            )
        if order > 1:
            coefficients = _fit_drivers(powers, mics, takes, responses)
        error = sum(
            float(numpy.sum((mics[i] - _predict(powers[i], coefficients, responses[p])) ** 2))
            for p, indices in by_position.items()
            for i in indices
        )
        if previous - error <= tolerance * error:
            break
        previous = error
    return ForwardModel(
        drivers=tuple(DriverModel(tuple(row)) for row in coefficients),
        room_responses=responses,
        sample_rate=rates.pop(),
    )


def _driven(powers: numpy.ndarray, coefficients: numpy.ndarray) -> numpy.ndarray:
    """What leaves each speaker, (speakers, frames), from the drive's powers."""
    return powers[0] + numpy.einsum("sk,ksn->sn", coefficients, powers[1:])


def _convolve(signals: numpy.ndarray, responses: numpy.ndarray) -> numpy.ndarray:
    """Each row of `signals` through its own response, cut to the signals' length."""
    frames = signals.shape[-1]
    size = scipy.fft.next_fast_len(frames + responses.shape[-1], real=True)
    spectra = scipy.fft.rfft(signals, size) * scipy.fft.rfft(responses, size)
    return scipy.fft.irfft(spectra, size)[..., :frames]


def _predict(powers, coefficients, responses) -> numpy.ndarray:
    return _convolve(_driven(powers, coefficients), responses).sum(axis=0)


def _fit_drivers(powers, mics, takes, responses) -> numpy.ndarray:
    """The drivers' coefficients (speakers, order - 1) with the room responses
    fixed: each power from the square up, through its speaker's room response,
    is one column of a least squares on what the linear part leaves of every
    take's mic samples."""
    columns = []
    residuals = []
    for powers_t, y, take in zip(powers, mics, takes, strict=True):
        response = responses[take.position]
        residuals.append(y - _convolve(powers_t[0], response).sum(axis=0))
        heard = _convolve(powers_t[1:], response[None, :, :])  # (order - 1, speakers, frames)
        columns.append(heard.transpose(1, 0, 2).reshape(-1, y.size))
    matrix = numpy.concatenate(columns, axis=1).T
    solution = numpy.linalg.lstsq(matrix, numpy.concatenate(residuals), rcond=None)[0]
    speaker_count = powers[0].shape[1]
    return solution.reshape(speaker_count, -1)


def _fit_room_responses(
    outs: list[numpy.ndarray],
    mics: list[numpy.ndarray],
    taps: int,
    regularisation: float,
    start: numpy.ndarray,
) -> numpy.ndarray:
    """One position's room responses (speakers, taps): the damped least squares

        (sum_t Z_t^T Z_t + regularisation * E * I) h = sum_t Z_t^T y_t

    with Z_t = [Z_t1 … Z_tS] the convolution matrices of what leaves each speaker
    in take t, cut to the take's length, and E the mean over speakers of that
    energy. Solved by conjugate gradients with each product by FFT, preconditioned
    as `simulation.fit_linear` is: the Toeplitz normal equations of the full
    convolutions, exactly for one speaker and by T. Chan's block circulant
    approximation for several."""
    speakers = outs[0].shape[0]
    sizes = [scipy.fft.next_fast_len(out.shape[1] + taps, real=True) for out in outs]
    spectra = [scipy.fft.rfft(out, size) for out, size in zip(outs, sizes, strict=True)]
    energy = sum(float(numpy.sum(out**2)) for out in outs) / speakers
    damping = regularisation * energy
    if damping <= 0:
        damping = regularisation

    def correlate_back(signals: list[numpy.ndarray]) -> numpy.ndarray:
        """sum_t Z_t^T v_t for the cut signals v_t: lags 0 to taps - 1."""
        back = numpy.zeros((speakers, taps))
        for spectrum, size, v in zip(spectra, sizes, signals, strict=True):
            back += scipy.fft.irfft(
                numpy.conj(spectrum) * scipy.fft.rfft(v, size), size
            )[:, :taps]
        return back

    def normal(flat: numpy.ndarray) -> numpy.ndarray:
        h = flat.reshape(speakers, taps)
        heard = []
        for spectrum, size, out in zip(spectra, sizes, outs, strict=True):
            mixed = numpy.sum(spectrum * scipy.fft.rfft(h, size), axis=0)
            heard.append(scipy.fft.irfft(mixed, size)[: out.shape[1]])
        return (correlate_back(heard) + damping * h).ravel()

    right_hand_side = correlate_back(mics).ravel()
    # cross[p, q, k] = sum_t sum_n z_tp[n] z_tq[n + k], lags 0 to taps - 1 at the
    # front and -taps to -1 at the back, as the block circulant inverse reads it.
    cross = numpy.zeros((speakers, speakers, 2 * taps))
    for spectrum, size in zip(spectra, sizes, strict=True):
        full = scipy.fft.irfft(numpy.conj(spectrum)[:, None] * spectrum[None, :], size)
        cross[..., :taps] += full[..., :taps]
        cross[..., taps:] += full[..., size - taps :]
    if speakers == 1:
        column = cross[0, 0, :taps].copy()
        column[0] += damping
        precondition = _toeplitz_inverse(column)
    else:
        precondition = _block_circulant_inverse(cross, taps, damping)
    shape = (speakers * taps, speakers * taps)
    operator = scipy.sparse.linalg.LinearOperator(shape, matvec=normal, dtype=float)
    preconditioner = scipy.sparse.linalg.LinearOperator(shape, matvec=precondition, dtype=float)
    solution, info = scipy.sparse.linalg.cg(
        operator,
        right_hand_side,
        x0=start.ravel(),
        rtol=1e-12,
        atol=0.0,
        maxiter=10 * speakers * taps,
        M=preconditioner,
    )
    if info != 0:
        raise RuntimeError(f"the room responses' fit did not converge ({info} iterations)")
    return solution.reshape(speakers, taps)
