"""Pattern data model, oscillation parameters, safety envelope."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

Waveform = Literal["sine", "pulse", "sweep", "am", "fm"]
Label = Literal["valid", "deviating", "bad_scenario", "edge_case"]

VALID_WAVEFORMS: set[str] = {"sine", "pulse", "sweep", "am", "fm"}
VALID_LABELS: set[str] = {"valid", "deviating", "bad_scenario", "edge_case"}


@dataclass(frozen=True)
class OscillationParams:
    freq_hz: float
    amp: float = 0.5
    phase_rad: float = 0.0
    duration_ms: float = 50.0
    waveform: Waveform = "sine"
    duty: float = 1.0
    freq_end_hz: float | None = None
    mod_freq_hz: float | None = None
    mod_depth: float = 0.0

    def __post_init__(self) -> None:
        if self.waveform not in VALID_WAVEFORMS:
            raise ValueError(f"unknown waveform: {self.waveform}")
        if self.freq_hz <= 0:
            raise ValueError("freq_hz must be > 0")
        if not 0.0 <= self.amp <= 1.0:
            raise ValueError("amp must be within [0, 1]")
        if self.duration_ms <= 0:
            raise ValueError("duration_ms must be > 0")
        if not 0.0 < self.duty <= 1.0:
            raise ValueError("duty must be within (0, 1]")
        if self.waveform == "sweep" and (
            self.freq_end_hz is None or self.freq_end_hz <= 0
        ):
            raise ValueError("sweep requires freq_end_hz > 0")
        if self.waveform in ("am", "fm") and (
            self.mod_freq_hz is None or self.mod_freq_hz <= 0
        ):
            raise ValueError(f"{self.waveform} requires mod_freq_hz > 0")
        if not 0.0 <= self.mod_depth <= 1.0:
            raise ValueError("mod_depth must be within [0, 1]")


@dataclass(frozen=True)
class SafetyEnvelope:
    max_current_a: float = 2.0
    max_field_t: float = 0.05
    max_temp_c: float = 60.0
    max_amp: float = 0.8
    max_duty: float = 1.0
    max_duration_ms: float = 1000.0

    def __post_init__(self) -> None:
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


@dataclass(frozen=True)
class Pattern:
    pattern_id: str
    oscillation: OscillationParams
    tags: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not self.pattern_id:
            raise ValueError("pattern_id must be non-empty")
