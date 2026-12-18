from pathlib import Path

import pytest

from neurosignal.data.chbmit import validate_case_splits
from scripts.download_chbmit_subset import enforce_byte_cap, safe_relative_path, tree_bytes


def test_manifest_patient_splits_have_no_case_overlap():
    manifest = {
        "files": [
            {"kind": "edf", "case": "chb01", "split": "train"},
            {"kind": "edf", "case": "chb01", "split": "validation"},
        ]
    }
    with pytest.raises(ValueError, match="leaks across"):
        validate_case_splits(manifest)


def test_chb01_chb21_alias_cannot_cross_patient_splits():
    manifest = {
        "files": [
            {"kind": "edf", "case": "chb01", "split": "train"},
            {"kind": "edf", "case": "chb21", "split": "test"},
        ]
    }
    with pytest.raises(ValueError, match="Patient group chb01_chb21"):
        validate_case_splits(manifest)


def test_downloader_path_and_byte_cap_guards(tmp_path: Path):
    assert safe_relative_path("chb01/chb01_01.edf") == Path("chb01/chb01_01.edf")
    with pytest.raises(ValueError, match="Unsafe"):
        safe_relative_path("../outside.edf")
    assert enforce_byte_cap(9, 1, 10) == 10
    with pytest.raises(RuntimeError, match="Hard cap"):
        enforce_byte_cap(9, 2, 10)
    sample = tmp_path / "sample.bin"
    sample.write_bytes(b"12345")
    assert tree_bytes(tmp_path) == 5
