import numpy as np
from infinity.orb.decode import classify_pattern, decode_orb_state
from infinity.patterns.model import OscillationParams, Pattern, SafetyEnvelope
from infinity.patterns.package import assemble


def test_decode_sine():
    sr = 48000
    t = np.arange(int(sr * 0.1)) / sr
    sig = 0.5 * np.sin(2 * np.pi * 100.0 * t)
    state = decode_orb_state(sig, sr)
    assert state.field_strength > 0
    closest = min(state.dominant_freqs.keys(), key=lambda f: abs(f - 100.0))
    assert abs(closest - 100.0) < 15.0
    assert state.phase_coherence > 0.9


def test_classify():
    sr = 48000
    t = np.arange(int(sr * 0.1)) / sr
    sig = 0.5 * np.sin(2 * np.pi * 100.0 * t)
    state = decode_orb_state(sig, sr)
    env = SafetyEnvelope()
    pkg1 = assemble(Pattern("p1", OscillationParams(freq_hz=100.0)), env)
    pkg2 = assemble(Pattern("p2", OscillationParams(freq_hz=200.0)), env)
    result = classify_pattern(state, [pkg1, pkg2])
    assert result == "p1"
