"""Pattern-on-pattern pipeline: ordered pure transforms."""
from __future__ import annotations

from typing import Callable
from .model import Pattern

Transform = Callable[[Pattern], Pattern]


def apply_pipeline(patterns: list[Pattern], steps: list[Transform]) -> list[Pattern]:
    out = list(patterns)
    for step in steps:
        out = [step(p) for p in out]
    return out


# Example transforms (kept simple; extend as needed).


def scale_amp(factor: float) -> Transform:
    def _t(p: Pattern) -> Pattern:
        osc = p.oscillation
        return Pattern(
            pattern_id=p.pattern_id,
            oscillation=type(osc)(
                freq_hz=osc.freq_hz,
                amp=max(0.0, min(1.0, osc.amp * factor)),
                phase_rad=osc.phase_rad,
                duration_ms=osc.duration_ms,
                waveform=osc.waveform,
                duty=osc.duty,
                freq_end_hz=osc.freq_end_hz,
                mod_freq_hz=osc.mod_freq_hz,
                mod_depth=osc.mod_depth,
            ),
            tags=p.tags,
        )

    return _t


def shift_freq(delta_hz: float) -> Transform:
    def _t(p: Pattern) -> Pattern:
        osc = p.oscillation
        return Pattern(
            pattern_id=p.pattern_id,
            oscillation=type(osc)(
                freq_hz=osc.freq_hz + delta_hz,
                amp=osc.amp,
                phase_rad=osc.phase_rad,
                duration_ms=osc.duration_ms,
                waveform=osc.waveform,
                duty=osc.duty,
                freq_end_hz=osc.freq_end_hz,
                mod_freq_hz=osc.mod_freq_hz,
                mod_depth=osc.mod_depth,
            ),
            tags=p.tags,
        )

    return _t
