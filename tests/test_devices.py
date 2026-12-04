"""`--device` selects cpu, cuda or mps, and a device this machine lacks is refused
with a clear error before anything runs. No GPU or macOS is needed: the probe
that asks PyTorch is replaced by a stand-in."""

import pytest

from speaker_correction.cli import main
from speaker_correction.devices import DEVICES, DeviceUnavailable, require_device, torch_probe


def only_cpu(device: str) -> str | None:
    return None if device == "cpu" else f"no {device} on this test machine"


def test_the_supported_devices_are_cpu_cuda_and_mps():
    assert DEVICES == ("cpu", "cuda", "mps")


@pytest.mark.parametrize("device", ["cpu", "cuda", "mps"])
def test_an_available_device_is_selected(device):
    assert require_device(device, probe=lambda _: None) == device


@pytest.mark.parametrize("device", ["cuda", "mps"])
def test_an_unavailable_device_is_refused_with_the_reason(device):
    with pytest.raises(DeviceUnavailable) as error:
        require_device(device, probe=only_cpu)

    message = str(error.value)
    assert f"device {device!r} is not available" in message
    assert f"no {device} on this test machine" in message
    assert "cpu" in message


def test_an_unknown_device_names_the_supported_ones():
    with pytest.raises(DeviceUnavailable, match="cpu, cuda or mps"):
        require_device("gpu", probe=lambda _: None)


def test_the_cpu_is_always_there():
    assert torch_probe("cpu") is None


def test_the_command_refuses_an_unavailable_device_before_running(checkout, monkeypatch, capsys):
    monkeypatch.setattr("speaker_correction.devices.torch_probe", only_cpu)
    monkeypatch.chdir(checkout)

    assert main(["experiment", "tiny", "--device", "mps"]) == 1

    assert "device 'mps' is not available" in capsys.readouterr().err
    assert not (checkout / ".runs/tiny").exists()
    assert not (checkout / "results/tiny").exists()
