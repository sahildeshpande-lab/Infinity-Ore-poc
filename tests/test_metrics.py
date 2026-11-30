import numpy as np
from infinity.telemetry.metrics import peak_amplitude_drift, spectral_coherence


def test_coherence_same_signal():
    sr = 48000
    t = np.arange(sr) / sr
    x = np.sin(2 * np.pi * 100.0 * t)
    assert spectral_coherence(x, x, sr) > 0.95


def test_drift():
    assert peak_amplitude_drift([1.0, 1.02, 0.98]) < 0.05
    assert peak_amplitude_drift([]) == 0.0
