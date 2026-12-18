"""Channel-agnostic signal features for the classical reference model."""

from __future__ import annotations

import numpy as np
from scipy.signal import welch
from scipy.stats import kurtosis, skew

BANDS_HZ = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 40.0),
}


def per_channel_features(window_uv: np.ndarray, sfreq: float) -> tuple[np.ndarray, list[str]]:
    data = np.asarray(window_uv, dtype=np.float64)
    if data.ndim != 2 or data.shape[1] < 16 or sfreq <= 0:
        raise ValueError("window_uv must be (channels, samples) and have at least 16 samples")
    if not np.isfinite(data).all():
        raise ValueError("Signal features require finite samples")
    nyquist = sfreq / 2
    names = ["log_rms", "log_ptp", "line_length", "skew", "kurtosis"]
    values = []
    for name, (low, high) in BANDS_HZ.items():
        names.append(f"log_power_{name}")
    for channel in data:
        rms = float(np.sqrt(np.mean(channel**2)))
        ptp = float(np.percentile(channel, 99) - np.percentile(channel, 1))
        base = [
            np.log(max(rms, 1e-12)),
            np.log(max(ptp, 1e-12)),
            float(np.mean(np.abs(np.diff(channel)))),
            float(skew(channel, bias=False)) if np.std(channel) > 0 else 0.0,
            float(kurtosis(channel, bias=False)) if np.std(channel) > 0 else 0.0,
        ]
        freqs, power = welch(channel, fs=sfreq, nperseg=min(len(channel), int(sfreq * 4)))
        for low, high in BANDS_HZ.values():
            selected = (freqs >= low) & (freqs < min(high, nyquist))
            band_power = float(np.trapezoid(power[selected], freqs[selected])) if selected.sum() >= 2 else 0.0
            base.append(np.log(max(band_power, 1e-18)))
        values.append(base)
    return np.asarray(values, dtype=np.float64), names


def aggregate_features(window_uv: np.ndarray, sfreq: float) -> tuple[np.ndarray, list[str]]:
    """Aggregate per-channel features so different montages share one input width."""
    channels, base_names = per_channel_features(window_uv, sfreq)
    summary = np.concatenate([channels.mean(axis=0), channels.std(axis=0), np.median(channels, axis=0)])
    names = [f"{stat}_{name}" for stat in ("mean", "std", "median") for name in base_names]
    return summary.astype(np.float32), names
