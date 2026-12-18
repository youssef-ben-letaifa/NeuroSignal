from pathlib import Path

from neurosignal.data.chbmit import (
    SeizureInterval,
    decode_mit_seizures,
    parse_case_summary,
)


def _annotation_block(delta: int, marker: int) -> bytes:
    high, low = divmod(delta, 256)
    return bytes((0xEC, high & 0xFF, (high >> 8) & 0xFF, 0,
                  low & 0xFF, (low >> 8) & 0xFF, marker, 0))


def test_parse_summary_supports_numbered_and_unnumbered_events():
    summary = """File Name: chb99_01.edf
Number of Seizures in File: 2
Seizure Start Time: 130 seconds
Seizure End Time: 212 seconds
Seizure Start Time: 152 seconds
Seizure End Time: 175 seconds
File Name: chb99_02.edf
Number of Seizures in File: 1
Seizure 1 Start Time: 10 seconds
Seizure 1 End Time: 20 seconds
"""
    parsed = parse_case_summary(summary, "chb99")
    assert parsed["chb99/chb99_01.edf"] == [
        SeizureInterval(130, 212), SeizureInterval(152, 175)
    ]
    assert parsed["chb99/chb99_02.edf"] == [SeizureInterval(10, 20)]


def test_decode_mit_sidecar_accumulates_onset_and_duration_deltas(tmp_path: Path):
    path = tmp_path / "toy.edf.seizures"
    path.write_bytes(
        bytes.fromhex("00 58 17 fc")
        + b"## time resolution: 256\x00\x00"
        + bytes.fromhex("ec ff ff ff ff 01 00 00")
        + _annotation_block(130, 0x80)
        + _annotation_block(82, 0x84)
        + _annotation_block(152, 0x80)
        + _annotation_block(23, 0x84)
        + b"\x00"
    )
    events, resolution = decode_mit_seizures(path)
    assert resolution == 256
    assert events == [SeizureInterval(130, 212), SeizureInterval(364, 387)]


def test_sidecar_rejects_unknown_layout(tmp_path: Path):
    path = tmp_path / "bad.seizures"
    path.write_bytes(b"not a seizure sidecar")
    try:
        decode_mit_seizures(path)
    except ValueError as exc:
        assert "signature" in str(exc).lower()
    else:
        raise AssertionError("unknown sidecar should be rejected")
