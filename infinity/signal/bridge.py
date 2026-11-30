"""Signal bridge: pattern package -> sampled drive signal.
Includes the transducer-aware wrapper for optimal transducer use.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from ..patterns.model import SafetyEnvelope
from ..patterns.package import PatternPackage
from .feedback import BoundedFeedbackController
from .safety import clamp_drive
from .transducer import Calibration, TransducerProfile
from .waveforms import render_oscillation


@dataclass
class DriveSignal:
    samples: np.ndarray
    sample_rate: int
    unit: str
    duration_ms: float


class SignalBridge:
    def __init__(self, envelope: SafetyEnvelope):
        self.envelope = envelope
        self.last_violations: list[str] = []

    def package_to_drive(
        self, pkg: PatternPackage, sr: int = 48000
    ) -> tuple[DriveSignal, bool]:
        osc = pkg.pattern.oscillation
        samples = render_oscillation(osc, sr)

        reasons: list[str] = []
        if osc.amp > pkg.safety.max_amp:
            reasons.append(f"amp_exceeds_envelope:{osc.amp}->{pkg.safety.max_amp}")
        if osc.duty > pkg.safety.max_duty:
            reasons.append(f"duty_exceeds_envelope:{osc.duty}->{pkg.safety.max_duty}")
        if osc.duration_ms > pkg.safety.max_duration_ms:
            reasons.append("duration_exceeds_envelope")

        clamped, clamp_reasons = clamp_drive(samples, pkg.safety, sr)
        reasons.extend(clamp_reasons)

        duration_ms = clamped.size / sr * 1000.0
        drive = DriveSignal(
            samples=clamped, sample_rate=sr, unit="A", duration_ms=duration_ms
        )
        self.last_violations = reasons
        return drive, len(reasons) == 0


class TransducerAwareBridge:
    """Wraps SignalBridge with profile validation, calibration, and bounded feedback.

    Guarantees:
    - Out-of-band or near-resonance packages are rejected (ok=False).
    - Calibration is applied after base safety clamp.
    - After calibration, the signal is re-clamped to the profile hard limit.
    - Bounded feedback is applied before calibration.
    """

    def __init__(
        self,
        base_bridge: SignalBridge,
        profile: TransducerProfile,
        calibration: Calibration,
        feedback: BoundedFeedbackController | None = None,
    ):
        self.base_bridge = base_bridge
        self.profile = profile
        self.calibration = calibration
        self.feedback = feedback
        self.last_violations: list[str] = []

    def package_to_drive(
        self, pkg: PatternPackage, sr: int = 48000
    ) -> tuple[DriveSignal, bool]:
        self.last_violations = []
        ok_pkg, pkg_reason = self.profile.validate_package(pkg)
        if not ok_pkg:
            self.last_violations.append(pkg_reason)

        drive, ok_base = self.base_bridge.package_to_drive(pkg, sr=sr)
        if not ok_base:
            self.last_violations.extend(self.base_bridge.last_violations)
            return drive, False

        if self.feedback is not None:
            drive.samples = self.feedback.correct_drive(drive.samples)

        drive.samples = self.calibration.apply_drive_gain(drive.samples)

        peak = float(np.max(np.abs(drive.samples))) if drive.samples.size else 0.0
        if peak > self.profile.max_amp:
            drive.samples = drive.samples * (self.profile.max_amp / peak)
            self.last_violations.append(
                f"profile_clamp:{peak:.3f}->{self.profile.max_amp:.3f}"
            )
            return drive, False

        return drive, ok_pkg
