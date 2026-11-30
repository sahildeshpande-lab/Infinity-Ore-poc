"""Orb-state decoder and pattern classifier."""
from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks, hilbert

from ..patterns.package import PatternPackage
from .state import OrbState


def decode_orb_state(
    recording: np.ndarray, sr: int, timestamp_ms: float = 0.0
) -> OrbState:
    x = np.asarray(recording, dtype=np.float64)
    n = x.size
    if n < 4:
        return OrbState(
            timestamp_ms=timestamp_ms,
            field_strength=0.0,
            dominant_freqs={},
            phase_coherence=0.0,
            stability=0.0,
            decay_rate=0.0,
        )

    field_strength = float(np.sqrt(np.mean(x ** 2)))

    window = np.hanning(n)
    spectrum = np.abs(np.fft.rfft(x * window))
    freqs = np.fft.rfftfreq(n, 1.0 / sr)

    if spectrum.size and spectrum.max() > 0:
        peaks, props = find_peaks(spectrum, height=0.1 * spectrum.max())
        if peaks.size:
            order = np.argsort(props["peak_heights"])[::-1][:3]
            dominant_freqs = {
                float(freqs[peaks[i]]): float(props["peak_heights"][i])
                for i in order
            }
        else:
            dominant_freqs = {
                float(freqs[int(np.argmax(spectrum))]): float(spectrum.max())
            }
    else:
        dominant_freqs = {}

    analytic = hilbert(x)
    phase = np.unwrap(np.angle(analytic))
    if n > 1:
        phase_detrend = phase - np.linspace(phase[0], phase[-1], n)
    else:
        phase_detrend = phase
    phase_coherence = float(np.abs(np.mean(np.exp(1j * phase_detrend))))

    envelope = np.abs(analytic)
    mean_env = float(envelope.mean())
    if mean_env > 0:
        stability = float(1.0 - envelope.std() / mean_env)
    else:
        stability = 0.0
    stability = max(0.0, min(1.0, stability))

    if n > 10 and mean_env > 0:
        t = np.arange(n, dtype=np.float64) / sr
        log_env = np.log(envelope + 1e-12)
        slope = np.polyfit(t, log_env, 1)[0]
        decay_rate = float(-slope)
    else:
        decay_rate = 0.0

    return OrbState(
        timestamp_ms=timestamp_ms,
        field_strength=field_strength,
        dominant_freqs=dominant_freqs,
        phase_coherence=phase_coherence,
        stability=stability,
        decay_rate=decay_rate,
    )


def classify_pattern(
    state: OrbState,
    candidates: list[PatternPackage],
    tol_hz: float = 10.0,
) -> str:
    if not state.dominant_freqs:
        return "unknown"
    best_id = "unknown"
    best_score = -1.0
    for pkg in candidates:
        target = pkg.pattern.oscillation.freq_hz
        closest = min(state.dominant_freqs.keys(), key=lambda f: abs(f - target))
        dist = abs(closest - target)
        if dist <= tol_hz:
            score = 1.0 - dist / tol_hz
            if score > best_score:
                best_score = score
                best_id = pkg.pattern.pattern_id
    return best_id
