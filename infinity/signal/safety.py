"""Safety clamp at sample level."""
from __future__ import annotations

import numpy as np

from ..patterns.model import SafetyEnvelope


def clamp_drive(
    samples: np.ndarray, envelope: SafetyEnvelope, sr: int
) -> tuple[np.ndarray, list[str]]:
    """Return (clamped_samples, reasons).

    Clamping is the safe path: reasons non-empty means a violation occurred
    and was clamped, never silently dropped.
    """
    reasons: list[str] = []
    out = samples.astype(np.float64).copy()
    peak = float(np.max(np.abs(out))) if out.size else 0.0
    max_amp = min(envelope.max_amp, 1.0)
    if peak > max_amp:
        out *= max_amp / peak
        reasons.append(f"peak_clamped:{peak:.3f}->{max_amp:.3f}")
    duration_ms = out.size / sr * 1000.0
    if duration_ms > envelope.max_duration_ms:
        n_max = max(1, int(sr * envelope.max_duration_ms / 1000.0))
        out = out[:n_max]
        reasons.append(
            f"duration_truncated:{duration_ms:.1f}->{envelope.max_duration_ms:.1f}"
        )
    return out, reasons
