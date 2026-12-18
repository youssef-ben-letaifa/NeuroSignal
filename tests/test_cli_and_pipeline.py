import csv
import json
from pathlib import Path

import numpy as np
import pytest

from neurosignal import app, cli
from neurosignal.data.chbmit import SeizureInterval
from neurosignal.experiment import run_classical_experiment


def _ascii_field(value: str, width: int) -> bytes:
    encoded = value.encode("ascii")
    return encoded + b" " * (width - len(encoded))


def _write_synthetic_edf(path: Path, *, duration_sec: int = 48, seizure_range: tuple[int, int] | None = None) -> None:
    sfreq = 256
    labels = ["FP1-F7", "F7-T7"]
    n_channels = len(labels)
    times = np.arange(duration_sec * sfreq) / sfreq
    rng = np.random.default_rng(123)
    signals_uv = 10.0 * rng.normal(size=(n_channels, times.size))
    if seizure_range is not None:
        mask = (times >= seizure_range[0]) & (times < seizure_range[1])
        signals_uv[:, mask] += 80.0 * np.sin(2 * np.pi * 6 * times[mask])
    # Map [-500, 500] uV to [-32768, 32767] int16
    digital = np.clip(np.round(signals_uv * 32767.0 / 500.0), -32768, 32767).astype("<i2")
    fixed = b"".join([
        _ascii_field("0", 8),
        _ascii_field("patient", 80),
        _ascii_field("recording", 80),
        _ascii_field("01.01.01", 8),
        _ascii_field("01.01.01", 8),
        _ascii_field(str(256 * (n_channels + 1)), 8),
        _ascii_field("", 44),
        _ascii_field(str(duration_sec), 8),
        _ascii_field("1", 8),
        _ascii_field(str(n_channels), 4),
    ])
    signal_header = b"".join([
        b"".join(_ascii_field(label, 16) for label in labels),
        b"".join(_ascii_field("", 80) for _ in labels),
        b"".join(_ascii_field("uV", 8) for _ in labels),
        b"".join(_ascii_field("-500", 8) for _ in labels),
        b"".join(_ascii_field("500", 8) for _ in labels),
        b"".join(_ascii_field("-32768", 8) for _ in labels),
        b"".join(_ascii_field("32767", 8) for _ in labels),
        b"".join(_ascii_field("", 80) for _ in labels),
        b"".join(_ascii_field(str(sfreq), 8) for _ in labels),
        b"".join(_ascii_field("", 32) for _ in labels),
    ])
    records = b"".join(
        b"".join(digital[ch, sec * sfreq : (sec + 1) * sfreq].tobytes() for ch in range(n_channels))
        for sec in range(duration_sec)
    )
    path.write_bytes(fixed + signal_header + records)


def test_cli_inspect_writes_json_and_png(tmp_path: Path):
    edf_path = tmp_path / "sample.edf"
    _write_synthetic_edf(edf_path, duration_sec=24)
    out_dir = tmp_path / "out"
    parser = cli.build_parser()
    args = parser.parse_args([
        "inspect", str(edf_path), "--start-sec", "0", "--duration-sec", "12", "--output-dir", str(out_dir),
    ])
    assert args.func(args) == 0
    report = json.loads((out_dir / "sample_inspection.json").read_text(encoding="utf-8"))
    assert report["recording_sample_rate_hz"] == 256.0
    assert report["selected_eeg_channels"] == ["FP1-F7", "F7-T7"]
    assert (out_dir / "sample_trace.png").is_file()


def test_run_epint_cli_requires_passed_audit_gate(tmp_path: Path):
    parser = cli.build_parser()
    args = parser.parse_args([
        "run-epint",
        "--audit", str(tmp_path / "missing_audit.json"),
        "--checkpoint", str(tmp_path / "missing_ckpt"),
    ])
    with pytest.raises(SystemExit, match="audit-epint"):
        args.func(args)


def test_classical_experiment_end_to_end_on_synthetic_cohort(tmp_path: Path, monkeypatch):
    data_root = tmp_path / "data" / "raw" / "chbmit_subset"
    data_root.mkdir(parents=True)
    files = []
    specs = [
        ("c01", "train", "seizure", "c01_01.edf", (12, 24)),
        ("c01", "train", "comparison", "c01_02.edf", None),
        ("c02", "validation", "seizure", "c02_01.edf", (12, 24)),
        ("c02", "validation", "comparison", "c02_02.edf", None),
        ("c03", "test", "seizure", "c03_01.edf", (12, 24)),
        ("c03", "test", "comparison", "c03_02.edf", None),
    ]
    for case, split, role, fname, sz in specs:
        rel = f"{case}/{fname}"
        edf_path = data_root / rel
        edf_path.parent.mkdir(parents=True, exist_ok=True)
        _write_synthetic_edf(edf_path, duration_sec=48, seizure_range=sz)
        files.append({
            "kind": "edf",
            "path": rel,
            "case": case,
            "split": split,
            "role": role,
            "annotated_seizures_sec": [{"start": float(sz[0]), "end": float(sz[1])}] if sz else [],
        })
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps({
        "dataset": "CHB-MIT Scalp EEG Database",
        "dataset_version": "1.0.0",
        "local_root": "data/raw/chbmit_subset",
        "files": files,
    }), encoding="utf-8")

    monkeypatch.setattr("neurosignal.experiment.PROJECT_ROOT", tmp_path)
    run_dir = run_classical_experiment(manifest_path, output_root=tmp_path / "experiments", random_state=42)
    report = json.loads((run_dir / "experiment.json").read_text(encoding="utf-8"))
    assert report["case_split"] == {"train": ["c01"], "validation": ["c02"], "test": ["c03"]}
    assert report["test_metrics"]["true_events"] == 1
    assert (run_dir / "window_features.csv").is_file()
    assert (run_dir / "test_predictions.csv").is_file()
    assert (run_dir / "classical_model.joblib").is_file()


def test_app_load_record_predictions_merges_adjacent_windows(tmp_path: Path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "experiment.json").write_text(json.dumps({
        "threshold_selection": {"threshold": 0.5},
        "validation_metrics": {"per_record": []},
        "test_metrics": {"per_record": [{"record_id": "chb16/chb16_17.edf"}]},
    }), encoding="utf-8")
    with (run_dir / "test_predictions.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["record_id", "start_sec", "stop_sec", "score", "prediction"])
        writer.writeheader()
        writer.writerow({"record_id": "chb16/chb16_17.edf", "start_sec": 0.0, "stop_sec": 12.0, "score": 0.8, "prediction": 1})
        writer.writerow({"record_id": "chb16/chb16_17.edf", "start_sec": 12.0, "stop_sec": 24.0, "score": 0.7, "prediction": 1})
        writer.writerow({"record_id": "chb16/chb16_17.edf", "start_sec": 48.0, "stop_sec": 60.0, "score": 0.2, "prediction": 0})
    _report, selected, intervals = app._load_record_predictions(run_dir, "chb16/chb16_17.edf")
    assert len(selected) == 3
    assert intervals == [SeizureInterval(0.0, 24.0)]
