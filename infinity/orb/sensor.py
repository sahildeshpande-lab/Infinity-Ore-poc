"""EM sensor protocol and simulated + calibrated implementations."""
from __future__ import annotations

from typing import Protocol, runtime_checkable
import numpy as np

from ..signal.output import SimEMField
from ..signal.transducer import Calibration


@runtime_checkable
class EMSensor(Protocol):
    def capture(self, duration_ms: float, sr: int | None = None) -> np.ndarray: ...


class SimEMSensor:
    def __init__(
        self,
        field: SimEMField,
        noise_level: float = 0.01,
        gain: float = 1.0,
        seed: int = 0,
    ):
        self.field = field
        self.noise_level = noise_level
        self.gain = gain
        self.rng = np.random.default_rng(seed)

    def capture(self, duration_ms: float, sr: int | None = None) -> np.ndarray:
        sig = self.field.read(duration_ms, sr=sr)
        noise = self.rng.standard_normal(sig.size) * self.noise_level
        return sig * self.gain + noise


class CalibratedEMSensor:
    """Wraps a real sensor; applies measured sensor gain."""

    def __init__(self, inner: EMSensor, calibration: Calibration):
        self.inner = inner
        self.calibration = calibration

    def capture(self, duration_ms: float, sr: int | None = None) -> np.ndarray:
        recording = self.inner.capture(duration_ms, sr=sr)
        return self.calibration.apply_sensor_gain(recording)
