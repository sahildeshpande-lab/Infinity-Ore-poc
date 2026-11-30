"""OrbState data model."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class OrbState:
    timestamp_ms: float
    field_strength: float
    dominant_freqs: dict[float, float] = field(default_factory=dict)
    phase_coherence: float = 0.0
    stability: float = 0.0
    decay_rate: float = 0.0
