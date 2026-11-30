import numpy as np
from infinity.patterns.model import SafetyEnvelope
from infinity.signal.safety import clamp_drive


def test_peak_clamped():
    env = SafetyEnvelope(max_amp=0.5)
    samples = np.array([0.0, 1.0, -1.0, 0.5])
    out, reasons = clamp_drive(samples, env, sr=1000)
    assert np.max(np.abs(out)) <= 0.5 + 1e-9
    assert reasons


def test_duration_truncated():
    env = SafetyEnvelope(max_duration_ms=10.0)
    samples = np.zeros(1000)
    out, reasons = clamp_drive(samples, env, sr=1000)
    assert out.size == 10
    assert reasons
