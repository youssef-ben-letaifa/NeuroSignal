"""Time-frequency transforms used by analysis tools and the local viewer."""

from __future__ import annotations

import numpy as np
from scipy.signal import spectrogram, welch


def power_spectral_density(signal_uv: np.ndarray, sfreq: float, *, segment_sec: float = 4.0):
    values = np.asarray(signal_uv, dtype=np.float64)
    if values.ndim != 1 or values.size < 8 or sfreq <= 0 or segment_sec <= 0:
        raise ValueError("signal_uv must be a 1D signal with at least 8 samples and positive rates")
    freqs, power = welch(values, fs=sfreq, nperseg=min(values.size, max(8, round(sfreq * segment_sec))))
    return freqs, power


def short_time_spectrum(
    signal_uv: np.ndarray,
    sfreq: float,
    *,
    segment_sec: float = 2.0,
    overlap_fraction: float = 0.5,
):
    values = np.asarray(signal_uv, dtype=np.float64)
    if values.ndim != 1 or values.size < 8 or sfreq <= 0 or segment_sec <= 0:
        raise ValueError("signal_uv must be a 1D signal with at least 8 samples and positive rates")
    if not 0 <= overlap_fraction < 1:
        raise ValueError("overlap_fraction must be in [0, 1)")
    nperseg = min(values.size, max(8, round(sfreq * segment_sec)))
    noverlap = min(nperseg - 1, round(nperseg * overlap_fraction))
    freqs, times, power = spectrogram(values, fs=sfreq, nperseg=nperseg, noverlap=noverlap)
    return freqs, times, power
