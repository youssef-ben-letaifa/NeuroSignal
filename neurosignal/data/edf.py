"""EDF signal access with explicit channel and physical-unit handling."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class EDFChannel:
    name: str
    physical_unit: str
    samples_per_record: int
    sample_rate_hz: float


@dataclass(frozen=True)
class EDFMetadata:
    path: str
    file_size_bytes: int
    header_bytes: int
    data_records: int
    record_duration_sec: float
    duration_sec: float
    channels: tuple[EDFChannel, ...]

    @property
    def channel_names(self) -> list[str]:
        return [channel.name for channel in self.channels]

    @property
    def sample_rates_hz(self) -> list[float]:
        return sorted({channel.sample_rate_hz for channel in self.channels})


def _ascii(value: bytes) -> str:
    return value.decode("ascii", errors="replace").strip()


def read_edf_metadata(path: Path) -> EDFMetadata:
    """Read and validate the EDF fixed and per-signal headers without loading data."""
    with path.open("rb") as f:
        fixed = f.read(256)
        if len(fixed) != 256:
            raise ValueError(f"EDF fixed header is truncated: {path}")
        header_bytes = int(_ascii(fixed[184:192]))
        record_count = int(_ascii(fixed[236:244]))
        record_duration = float(_ascii(fixed[244:252]))
        channel_count = int(_ascii(fixed[252:256]))
        if channel_count < 1 or header_bytes != 256 * (channel_count + 1):
            raise ValueError(f"Invalid EDF header size/channel count in {path}")
        header = fixed + f.read(header_bytes - len(fixed))
        if len(header) != header_bytes:
            raise ValueError(f"EDF signal header is truncated: {path}")

    def field(offset: int, width: int) -> list[str]:
        raw = header[offset:offset + width * channel_count]
        if len(raw) != width * channel_count:
            raise ValueError(f"Truncated EDF signal field at offset {offset}: {path}")
        return [_ascii(raw[i * width:(i + 1) * width]) for i in range(channel_count)]

    labels = field(256, 16)
    unit_offset = 256 + 16 * channel_count + 80 * channel_count
    units = field(unit_offset, 8)
    sample_offset = 256 + 216 * channel_count
    sample_counts = [int(value) for value in field(sample_offset, 8)]
    if record_duration <= 0:
        raise ValueError(f"EDF record duration must be positive: {path}")
    stat = path.stat()
    bytes_per_record = sum(sample_counts) * 2
    if bytes_per_record <= 0:
        raise ValueError(f"EDF channels must contain samples: {path}")
    if record_count == -1:
        data_bytes = stat.st_size - header_bytes
        if data_bytes < 0 or data_bytes % bytes_per_record:
            raise ValueError(f"Cannot infer EDF record count from file length: {path}")
        record_count = data_bytes // bytes_per_record
    elif record_count < 0:
        raise ValueError(f"Invalid EDF record count {record_count}: {path}")
    channels = tuple(
        EDFChannel(name, unit, samples, samples / record_duration)
        for name, unit, samples in zip(labels, units, sample_counts, strict=True)
    )
    expected_bytes = header_bytes + record_count * bytes_per_record
    if expected_bytes != stat.st_size:
        raise ValueError(f"EDF header predicts {expected_bytes} bytes but {path} has {stat.st_size}")
    return EDFMetadata(
        str(path), stat.st_size, header_bytes, record_count, record_duration,
        record_count * record_duration, channels,
    )


_NON_EEG_TOKENS = (
    "ECG", "EKG", "VNS", "EMG", "EOG", "LOC", "ROC", "EDF ANNOTATIONS",
    "IBI", "SAO2", "RESP", "PULSE", "PHOTIC",
)


def is_scalp_eeg_channel(name: str) -> bool:
    normalized = name.strip().upper()
    if not normalized or not any(ch.isalnum() for ch in normalized):
        return False
    return not any(token in normalized for token in _NON_EEG_TOKENS)


def eeg_channel_indices(metadata: EDFMetadata) -> list[int]:
    return [i for i, channel in enumerate(metadata.channels) if is_scalp_eeg_channel(channel.name)]


def open_mne_raw(path: Path, *, preload: bool = False):
    """Open an EDF with MNE; callers decide whether to preload the full record."""
    import mne

    return mne.io.read_raw_edf(
        str(path), preload=preload, stim_channel=None, infer_types=False,
        verbose="ERROR",
    )


def resample_raw(raw: Any, target_sfreq: float):
    """Resample an MNE Raw copy while preserving the source object and annotations."""
    if not np.isfinite(target_sfreq) or target_sfreq <= 0:
        raise ValueError("target_sfreq must be a finite positive number")
    if raw.n_times < 2:
        raise ValueError("At least two samples are required for resampling")
    return raw.copy().resample(sfreq=float(target_sfreq), npad="auto", verbose="ERROR")


def read_segment_microvolts(
    raw: Any,
    start_sec: float,
    duration_sec: float,
    picks: list[int] | None = None,
) -> np.ndarray:
    """Read a time slice from MNE Raw and return (channels, samples) in µV."""
    if start_sec < 0 or duration_sec <= 0:
        raise ValueError("start_sec must be nonnegative and duration_sec must be positive")
    sfreq = float(raw.info["sfreq"])
    first = round(start_sec * sfreq)
    stop = round((start_sec + duration_sec) * sfreq)
    n_times = int(raw.n_times)
    if stop > n_times or first >= stop:
        raise ValueError(f"Requested segment [{start_sec}, {start_sec + duration_sec}] is outside this EDF")
    return raw.get_data(picks=picks, start=first, stop=stop) * 1e6
