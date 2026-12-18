"""Configurable filtering and signal-quality checks for continuous EEG."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class PreprocessingConfig:
    highpass_hz: float | None = 0.5
    lowpass_hz: float | None = 40.0
    notch_hz: float | None = 60.0
    filter_method: str = "fir"

    def validate(self, sfreq: float) -> None:
        nyquist = sfreq / 2
        if self.highpass_hz is not None and not 0 <= self.highpass_hz < nyquist:
            raise ValueError("highpass_hz must be below Nyquist")
        if self.lowpass_hz is not None and not 0 < self.lowpass_hz < nyquist:
            raise ValueError("lowpass_hz must be below Nyquist")
        if self.highpass_hz and self.lowpass_hz and self.highpass_hz >= self.lowpass_hz:
            raise ValueError("highpass_hz must be lower than lowpass_hz")
        if self.notch_hz is not None and not 0 < self.notch_hz < nyquist:
            raise ValueError("notch_hz must be below Nyquist")


def preprocess_raw(raw: Any, picks: list[int], config: PreprocessingConfig | None = None):
    """Return a filtered copy, leaving the source Raw unchanged."""

    config = config or PreprocessingConfig()
    config.validate(float(raw.info["sfreq"]))
    filtered = raw.copy()
    if config.highpass_hz is not None or config.lowpass_hz is not None:
        filtered.filter(
            l_freq=config.highpass_hz,
            h_freq=config.lowpass_hz,
            picks=picks,
            method=config.filter_method,
            phase="zero",
            verbose="ERROR",
        )
    if config.notch_hz is not None:
        filtered.notch_filter(freqs=[config.notch_hz], picks=picks, verbose="ERROR")
    return filtered


def signal_quality(data: np.ndarray, flat_peak_to_peak_uv: float = 0.5) -> dict[str, Any]:
    """Summarize finite samples, flat channels, and robust amplitude by channel."""
    values = np.asarray(data, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("data must have shape (channels, samples)")
    finite = np.isfinite(values)
    peak_to_peak = np.zeros(values.shape[0], dtype=np.float64)
    for channel_index, channel in enumerate(values):
        channel_values = channel[np.isfinite(channel)]
        if channel_values.size:
            peak_to_peak[channel_index] = np.percentile(channel_values, 99) - np.percentile(channel_values, 1)
    flat = peak_to_peak < flat_peak_to_peak_uv
    return {
        "finite_fraction": float(finite.mean()) if finite.size else 1.0,
        "flat_channel_indices": np.flatnonzero(flat).tolist(),
        "peak_to_peak_uv_p01_p99": peak_to_peak.tolist(),
        "clipped_fraction_per_channel": (
            np.mean(np.abs(np.nan_to_num(values)) >= 5000.0, axis=1).tolist()
        ),
    }
