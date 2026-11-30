import numpy as np
import pytest
from infinity.signal.bridge import DriveSignal
from infinity.signal.output import CalibratedEMDriver, EMDriver, SimEMDriver, SimEMField
from infinity.signal.transducer import Calibration, Regime, TransducerProfile


class _Recorder:
    def __init__(self):
        self.written = []
        self.closed = False

    def write(self, signal):
        self.written.append(signal)

    def close(self):
        self.closed = True


def make_profile():
    return TransducerProfile(
        name="t",
        kind="coil",
        freq_min_hz=20.0,
        freq_max_hz=2000.0,
        regime=Regime.RESONANT,
        max_amp=0.5,
        max_duration_ms=200.0,
    )


def test_calibrated_driver_rejects_oversized():
    profile = make_profile()
    cal = Calibration(profile=profile)
    inner = _Recorder()
    driver = CalibratedEMDriver(inner, profile, cal)
    bad = DriveSignal(
        samples=np.array([0.9, -0.9]), sample_rate=1000, unit="A", duration_ms=2.0
    )
    with pytest.raises(ValueError):
        driver.write(bad)


def test_calibrated_driver_accepts_valid():
    profile = make_profile()
    cal = Calibration(profile=profile)
    inner = _Recorder()
    driver = CalibratedEMDriver(inner, profile, cal)
    good = DriveSignal(
        samples=np.array([0.1, -0.1]), sample_rate=1000, unit="A", duration_ms=2.0
    )
    driver.write(good)
    assert len(inner.written) == 1
