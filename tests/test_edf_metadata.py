from pathlib import Path

import numpy as np

from neurosignal.data.edf import eeg_channel_indices, read_edf_metadata


def _ascii_field(value: str, width: int) -> bytes:
    encoded = value.encode("ascii")
    if len(encoded) > width:
        raise ValueError(value)
    return encoded + b" " * (width - len(encoded))


def _make_edf(path: Path, labels: list[str], samples_per_record: list[int], record_count: str = "2") -> None:
    n_channels = len(labels)
    fixed = b"".join([
        _ascii_field("0", 8),
        _ascii_field("patient", 80),
        _ascii_field("recording", 80),
        _ascii_field("01.01.01", 8),
        _ascii_field("01.01.01", 8),
        _ascii_field(str(256 * (n_channels + 1)), 8),
        _ascii_field("", 44),
        _ascii_field(record_count, 8),
        _ascii_field("1", 8),
        _ascii_field(str(n_channels), 4),
    ])
    signal_header = b"".join([
        b"".join(_ascii_field(label, 16) for label in labels),
        b"".join(_ascii_field("", 80) for _ in labels),
        b"".join(_ascii_field("uV", 8) for _ in labels),
        b"".join(_ascii_field("-100", 8) for _ in labels),
        b"".join(_ascii_field("100", 8) for _ in labels),
        b"".join(_ascii_field("-32768", 8) for _ in labels),
        b"".join(_ascii_field("32767", 8) for _ in labels),
        b"".join(_ascii_field("", 80) for _ in labels),
        b"".join(_ascii_field(str(count), 8) for count in samples_per_record),
        b"".join(_ascii_field("", 32) for _ in labels),
    ])
    payload = b"".join(
        np.arange(sum(samples_per_record), dtype="<i2").tobytes()
        for _ in range(2)
    )
    path.write_bytes(fixed + signal_header + payload)


def test_read_edf_header_and_ignore_dummy_signal(tmp_path: Path):
    path = tmp_path / "toy.edf"
    _make_edf(path, ["FP1-F7", "-", ".", "ECG"], [256, 256, 256, 256])
    metadata = read_edf_metadata(path)
    assert metadata.duration_sec == 2
    assert metadata.file_size_bytes == 256 * 5 + 2 * (4 * 256) * 2
    assert metadata.sample_rates_hz == [256.0]
    assert metadata.channel_names == ["FP1-F7", "-", ".", "ECG"]
    assert eeg_channel_indices(metadata) == [0]


def test_unknown_edf_record_count_is_inferred_from_file_length(tmp_path: Path):
    path = tmp_path / "unknown-record-count.edf"
    _make_edf(path, ["FP1-F7"], [256], record_count="-1")
    metadata = read_edf_metadata(path)
    assert metadata.data_records == 2
    assert metadata.duration_sec == 2
