"""Transducer profile, operating regime, and calibration."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from typing import Literal
import numpy as np

from ..patterns.package import PatternPackage


class Regime(Enum):
    QUASI_STATIC = auto()
    RESONANT = auto()
    WAVE_FAR_FIELD = auto()


TransducerKind = Literal["coil", "electromagnet", "emitter", "other"]


@dataclass(frozen=True)
class TransducerProfile:
    name: str
    kind: TransducerKind
    freq_min_hz: float
    freq_max_hz: float
    regime: Regime = Regime.RESONANT
    resonance_hz: tuple[float, ...] = ()
    anti_resonance_hz: tuple[float, ...] = ()
    max_current_a: float = 2.0
    max_field_t: float = 0.05
    max_temp_c: float = 60.0
    max_amp: float = 0.8
    max_duty: float = 1.0
    max_duration_ms: float = 1000.0
    drive_gain_v_per_a: float = 1.0
    phase_offset_rad: float = 0.0
    notes: str = ""

    def __post_init__(self) -> None:
        if self.freq_min_hz <= 0 or self.freq_max_hz <= self.freq_min_hz:
            raise ValueError("invalid frequency range")
        if self.max_current_a <= 0:
            raise ValueError("max_current_a must be > 0")
        if self.max_field_t <= 0:
            raise ValueError("max_field_t must be > 0")
        if self.max_temp_c <= 0:
            raise ValueError("max_temp_c must be > 0")
        if not 0.0 < self.max_amp <= 1.0:
            raise ValueError("max_amp must be within (0, 1]")
        if not 0.0 < self.max_duty <= 1.0:
            raise ValueError("max_duty must be within (0, 1]")
        if self.max_duration_ms <= 0:
            raise ValueError("max_duration_ms must be > 0")

    def in_band(self, freq_hz: float) -> bool:
        return self.freq_min_hz <= freq_hz <= self.freq_max_hz

    def near_resonance(self, freq_hz: float, tol_hz: float = 5.0) -> bool:
        return any(abs(freq_hz - r) <= tol_hz for r in self.resonance_hz)

    def validate_package(self, pkg: PatternPackage) -> tuple[bool, str]:
        osc = pkg.pattern.oscillation
        if not self.in_band(osc.freq_hz):
            return False, (
                f"freq_hz {osc.freq_hz} outside "
                f"[{self.freq_min_hz}, {self.freq_max_hz}]"
            )
        if osc.amp > self.max_amp:
            return False, f"amp {osc.amp} exceeds max_amp {self.max_amp}"
        if osc.duty > self.max_duty:
            return False, f"duty {osc.duty} exceeds max_duty {self.max_duty}"
        if osc.duration_ms > self.max_duration_ms:
            return False, (
                f"duration_ms {osc.duration_ms} exceeds max_duration_ms "
                f"{self.max_duration_ms}"
            )
        if self.near_resonance(osc.freq_hz):
            return False, (
                f"freq_hz {osc.freq_hz} too close to unmodelled resonance"
            )
        if osc.waveform == "sweep" and osc.freq_end_hz is not None:
            if not self.in_band(osc.freq_end_hz):
                return False, f"sweep end {osc.freq_end_hz} outside band"
        return True, "ok"

    def validate_drive(self, drive) -> tuple[bool, str]:
        if drive.samples.size == 0:
            return False, "empty drive signal"
        peak = float(np.max(np.abs(drive.samples)))
        if peak > self.max_amp + 1e-9:
            return False, f"peak {peak} exceeds max_amp {self.max_amp}"
        if drive.duration_ms > self.max_duration_ms:
            return False, (
                f"duration_ms {drive.duration_ms} exceeds max_duration_ms "
                f"{self.max_duration_ms}"
            )
        return True, "ok"


@dataclass(frozen=True)
class Calibration:
    profile: TransducerProfile
    measured_current_gain: float = 1.0
    measured_field_gain: float = 1.0
    measured_sensor_gain: float = 1.0
    measured_phase_offset_rad: float = 0.0
    calibrated_at: str = "uncalibrated"
    status: Literal["simulated", "provisional", "bench_validated"] = "simulated"
    notes: str = ""

    def apply_drive_gain(self, samples: np.ndarray) -> np.ndarray:
        return samples * self.measured_current_gain * self.profile.drive_gain_v_per_a

    def apply_sensor_gain(self, samples: np.ndarray) -> np.ndarray:
        return samples / max(self.measured_sensor_gain, 1e-12)
