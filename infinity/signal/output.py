"""EM driver protocol and simulated + calibrated implementations."""
from __future__ import annotations

from typing import Protocol, runtime_checkable
import numpy as np

from .bridge import DriveSignal
from .transducer import Calibration, TransducerProfile


@runtime_checkable
class EMDriver(Protocol):
    def write(self, signal: DriveSignal) -> None: ...
    def close(self) -> None: ...


class SimEMField:
    """Shared simulated field state; lets sensor read what driver wrote."""

    def __init__(self, sr: int = 48000):
        self.signal: np.ndarray | None = None
        self.sr = sr

    def set_drive(self, drive: DriveSignal) -> None:
        self.signal = drive.samples.copy()
        self.sr = drive.sample_rate

    def read(self, duration_ms: float, sr: int | None = None) -> np.ndarray:
        sr = sr or self.sr
        n = max(1, int(sr * duration_ms / 1000.0))
        if self.signal is None:
            return np.zeros(n, dtype=np.float64)
        if self.signal.size >= n:
            return self.signal[:n].copy()
        return np.pad(self.signal, (0, n - self.signal.size))


class SimEMDriver:
    def __init__(self, field: SimEMField):
        self.field = field

    def write(self, signal: DriveSignal) -> None:
        self.field.set_drive(signal)

    def close(self) -> None:
        pass


class CalibratedEMDriver:
    """Wraps a real driver; enforces profile at the boundary."""

    def __init__(
        self,
        inner: EMDriver,
        profile: TransducerProfile,
        calibration: Calibration,
    ):
        self.inner = inner
        self.profile = profile
        self.calibration = calibration

    def write(self, signal: DriveSignal) -> None:
        ok, reason = self.profile.validate_drive(signal)
        if not ok:
            raise ValueError(f"drive rejected by transducer profile: {reason}")
        self.inner.write(signal)

    def close(self) -> None:
        self.inner.close()
