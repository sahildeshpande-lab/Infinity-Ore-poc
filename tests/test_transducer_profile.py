import numpy as np
from infinity.patterns.model import OscillationParams, Pattern, SafetyEnvelope
from infinity.patterns.package import assemble
from infinity.signal.transducer import Calibration, Regime, TransducerProfile


def make_profile():
    return TransducerProfile(
        name="test",
        kind="coil",
        freq_min_hz=20.0,
        freq_max_hz=2000.0,
        regime=Regime.RESONANT,
        resonance_hz=(120.0,),
        max_current_a=2.0,
        max_field_t=0.05,
        max_temp_c=60.0,
        max_amp=0.8,
        max_duty=0.5,
        max_duration_ms=200.0,
    )


def test_in_band():
    p = make_profile()
    assert p.in_band(50.0)
    assert not p.in_band(10.0)


def test_near_resonance():
    p = make_profile()
    assert p.near_resonance(122.0, tol_hz=5.0)
    assert not p.near_resonance(300.0, tol_hz=5.0)


def test_calibration_gain():
    p = make_profile()
    c = Calibration(profile=p, measured_current_gain=2.0)
    out = c.apply_drive_gain(np.array([0.1, -0.1]))
    assert np.allclose(out, np.array([0.2, -0.2]))
