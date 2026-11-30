"""Waveform generators."""
from __future__ import annotations

import numpy as np

from ..patterns.model import OscillationParams


def render_oscillation(osc: OscillationParams, sr: int = 48000) -> np.ndarray:
    n = max(1, int(sr * osc.duration_ms / 1000.0))
    t = np.arange(n, dtype=np.float64) / sr
    if osc.waveform == "sine":
        samples = np.sin(2 * np.pi * osc.freq_hz * t + osc.phase_rad)
    elif osc.waveform == "pulse":
        period = 1.0 / osc.freq_hz
        samples = np.where(np.mod(t, period) < osc.duty * period, 1.0, -1.0)
    elif osc.waveform == "sweep":
        f1 = osc.freq_end_hz or osc.freq_hz
        inst_freq = osc.freq_hz + (f1 - osc.freq_hz) * (t / max(t[-1], 1e-12))
        phase = 2 * np.pi * np.cumsum(inst_freq) / sr
        samples = np.sin(phase + osc.phase_rad)
    elif osc.waveform == "am":
        mod = (1.0 + osc.mod_depth * np.sin(
            2 * np.pi * (osc.mod_freq_hz or 1.0) * t
        )) / (1.0 + osc.mod_depth)
        samples = mod * np.sin(2 * np.pi * osc.freq_hz * t + osc.phase_rad)
    elif osc.waveform == "fm":
        fm = osc.mod_freq_hz or 1.0
        beta = osc.mod_depth * (osc.freq_hz / max(fm, 1e-12))
        phase = (
            2 * np.pi * osc.freq_hz * t
            + beta * np.sin(2 * np.pi * fm * t)
        )
        samples = np.sin(phase + osc.phase_rad)
    else:
        raise ValueError(f"unknown waveform: {osc.waveform}")
    return (osc.amp * samples).astype(np.float64)
