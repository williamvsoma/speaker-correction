"""The offline system's package installs and imports on a machine with no
audio device and no GPU, as the Linux check and Sandcastle's sandboxes are."""

import importlib.metadata

import speaker_correction


def test_the_package_imports_with_its_version():
    assert speaker_correction.__version__ == importlib.metadata.version("speaker-correction")


def test_the_declared_dependencies_import_without_an_audio_device_or_gpu():
    import numpy
    import scipy.signal
    import soundfile
    import torch

    signal = numpy.sin(2 * numpy.pi * 1000 * numpy.arange(480) / 48000)
    filtered = scipy.signal.lfilter([0.5, 0.5], [1.0], signal)
    tensor = torch.from_numpy(filtered)

    assert tensor.device.type == "cpu"
    assert soundfile.__libsndfile_version__
