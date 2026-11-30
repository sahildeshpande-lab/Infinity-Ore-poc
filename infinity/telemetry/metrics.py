"""Coherence and drift metrics."""
from __future__ import annotations

import numpy as np
from scipy.signal import coherence


def spectral_coherence(
    x: np.ndarray, y: np.ndarray, sr: int, nperseg: int = 1024
) -> float:
    n = min(nperseg, len(x), len(y))
    if n < 8:
        return 0.0
    _, cxy = coherence(x, y, fs=sr, nperseg=n)
    return float(np.mean(cxy))


def peak_amplitude_drift(peaks: list[float]) -> float:
    arr = np.asarray(peaks, dtype=np.float64)
    if arr.size < 2:
        return 0.0
    return float((arr.max() - arr.min()) / max(np.mean(arr), 1e-12))
