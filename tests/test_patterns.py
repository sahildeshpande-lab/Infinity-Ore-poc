import pytest

from infinity.patterns.model import OscillationParams, Pattern, SafetyEnvelope
from infinity.patterns.package import PatternPackage, assemble


def test_oscillation_valid():
    osc = OscillationParams(freq_hz=100.0)
    assert osc.freq_hz == 100.0


def test_oscillation_invalid_freq():
    with pytest.raises(ValueError):
        OscillationParams(freq_hz=0.0)


def test_oscillation_invalid_amp():
    with pytest.raises(ValueError):
        OscillationParams(freq_hz=100.0, amp=1.5)


def test_json_roundtrip():
    osc = OscillationParams(freq_hz=100.0, amp=0.3, duration_ms=25.0)
    pkg = assemble(Pattern("p1", osc), SafetyEnvelope(), label="valid")
    s = pkg.to_json()
    pkg2 = PatternPackage.from_json(s)
    assert pkg2.pattern.pattern_id == "p1"
    assert pkg2.pattern.oscillation.freq_hz == 100.0
    assert pkg2.pattern.oscillation.amp == 0.3
