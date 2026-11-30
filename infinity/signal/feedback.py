"""Bounded feedback hooks for transducer self-sensing."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .transducer import Calibration, TransducerProfile


@dataclass
class FeedbackLimits:
    max_gain_correction: float = 0.2
    max_phase_correction_rad: float = 0.1
    max_freq_correction_hz: float = 2.0


class BoundedFeedbackController:
    """Small, bounded correction layer.

    This is a hook for bench calibration, not an autonomous field optimizer.
    """

    def __init__(
        self,
        profile: TransducerProfile,
        calibration: Calibration,
        limits: FeedbackLimits | None = None,
    ) -> None:
        self.profile = profile
        self.calibration = calibration
        self.limits = limits or FeedbackLimits()

    def correct_drive(
        self,
        samples: np.ndarray,
        measured_peak: float | None = None,
        target_peak: float | None = None,
    ) -> np.ndarray:
        if measured_peak is None or target_peak is None or measured_peak <= 0:
            return samples
        error = (target_peak - measured_peak) / max(target_peak, 1e-12)
        gain = 1.0 + float(
            np.clip(
                error,
                -self.limits.max_gain_correction,
                self.limits.max_gain_correction,
            )
        )
        corrected = samples * gain
        peak = float(np.max(np.abs(corrected))) if corrected.size else 0.0
        if peak > self.profile.max_amp:
            corrected = corrected * (self.profile.max_amp / max(peak, 1e-12))
        return corrected
