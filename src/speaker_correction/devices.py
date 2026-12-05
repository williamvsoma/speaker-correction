"""The device an experiment trains on: `cpu`, `cuda` (the desktop's GPU) or `mps`
(the MacBook's GPU).

The experiment command checks the device before the experiment starts, so a run
asked for a GPU this machine lacks stops with the reason instead of failing
inside the script, or quietly training on the CPU.
"""

from collections.abc import Callable

DEVICES = ("cpu", "cuda", "mps")

Probe = Callable[[str], str | None]
"""Says why a supported device is not available here, or None when it is."""


class DeviceUnavailable(RuntimeError):
    """The device asked for is unknown or not available on this machine."""


def torch_probe(device: str) -> str | None:
    """Ask PyTorch whether `device` is available. PyTorch is imported only for a GPU."""
    if device == "cpu":
        return None
    import torch

    if device == "cuda":
        if not torch.backends.cuda.is_built():
            return f"this PyTorch ({torch.__version__}) was built without CUDA"
        if not torch.cuda.is_available():
            return "PyTorch finds no CUDA GPU on this machine"
        return None
    if not torch.backends.mps.is_built():
        return (
            f"this PyTorch ({torch.__version__}) was built without MPS, "
            "which only Apple silicon Macs have"
        )
    if not torch.backends.mps.is_available():
        return "PyTorch finds no MPS GPU on this machine"
    return None


def require_device(device: str, *, probe: Probe | None = None) -> str:
    """Return `device` if this machine has it; raise `DeviceUnavailable` naming the reason."""
    if device not in DEVICES:
        raise DeviceUnavailable(f"unknown device {device!r}: choose cpu, cuda or mps")
    probe = probe if probe is not None else torch_probe
    reason = probe(device)
    if reason is not None:
        available = [d for d in DEVICES if probe(d) is None]
        raise DeviceUnavailable(
            f"device {device!r} is not available: {reason}. "
            f"Available here: {', '.join(available) or 'none'}"
        )
    return device
