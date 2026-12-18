import numpy as np
import pytest

from neurosignal.data.edf import resample_raw
from neurosignal.preprocessing import PreprocessingConfig, preprocess_raw, signal_quality
from neurosignal.transforms import power_spectral_density, short_time_spectrum


def test_resample_raw_returns_copy_and_preserves_duration():
    mne = pytest.importorskip("mne")
    sfreq = 256.0
    times = np.arange(10 * int(sfreq)) / sfreq
    data = np.sin(2 * np.pi * 10 * times)[None, :]
    raw = mne.io.RawArray(data, mne.create_info(["FP1-F7"], sfreq, ch_types=["eeg"]), verbose="ERROR")
    resampled = resample_raw(raw, 128.0)
    assert raw.info["sfreq"] == 256.0
    assert resampled.info["sfreq"] == 128.0
    assert abs(resampled.times[-1] - raw.times[-1]) < 1 / 128


def test_preprocessing_reduces_line_noise_and_checks_config():
    mne = pytest.importorskip("mne")
    sfreq = 256.0
    times = np.arange(12 * int(sfreq)) / sfreq
    data = (10e-6 * np.sin(2 * np.pi * 10 * times) + 5e-6 * np.sin(2 * np.pi * 60 * times))[None, :]
    raw = mne.io.RawArray(data, mne.create_info(["FP1-F7"], sfreq, ch_types=["eeg"]), verbose="ERROR")
    filtered = preprocess_raw(raw, [0], PreprocessingConfig())
    before = np.std(data)
    after = np.std(filtered.get_data())
    assert after < before
    with pytest.raises(ValueError):
        PreprocessingConfig(lowpass_hz=140).validate(sfreq)


def test_psd_and_spectrogram_identify_a_sinusoid():
    sfreq = 256.0
    times = np.arange(12 * int(sfreq)) / sfreq
    signal = 20 * np.sin(2 * np.pi * 10 * times)
    freqs, power = power_spectral_density(signal, sfreq)
    spec_freqs, spec_times, spec = short_time_spectrum(signal, sfreq)
    assert abs(freqs[np.argmax(power)] - 10) <= 0.5
    assert abs(spec_freqs[np.argmax(spec.mean(axis=1))] - 10) <= 1
    assert len(spec_times) > 1


def test_signal_quality_flags_flat_and_nonfinite_channels():
    values = np.stack([np.ones(100), np.sin(np.arange(100)), np.full(100, np.nan)])
    report = signal_quality(values)
    assert report["finite_fraction"] < 1
    assert 0 in report["flat_channel_indices"]
    assert 2 in report["flat_channel_indices"]
