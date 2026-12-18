import json
from pathlib import Path

from scripts import generate_result_artifacts as reporting


def _write_run(folder: Path, name: str, sensitivity: float, case: str) -> None:
    folder.mkdir(parents=True)
    report = {
        "run_id": folder.name,
        "threshold_selection": {"threshold": 0.25},
        "test_metrics": {
            "true_events": 2,
            "matched_events": 1,
            "event_sensitivity": sensitivity,
            "event_precision": 0.5,
            "event_f1": 0.5,
            "false_alarms_per_hour": 1.0,
            "mean_latency_sec": 12.0,
            "window_average_precision": 0.6,
            "window_roc_auc": 0.7,
            "per_record": [{
                "case": case,
                "record_id": f"{case}/{case}_01.edf",
                "true_events": 2,
                "matched_events": 1,
                "event_sensitivity": sensitivity,
                "event_precision": 0.5,
                "event_f1": 0.5,
                "false_alarms_per_hour": 1.0,
                "mean_latency_sec": 12.0,
                "window_average_precision": 0.6,
                "window_roc_auc": 0.7,
            }],
        },
    }
    (folder / "experiment.json").write_text(json.dumps(report), encoding="utf-8")


def test_result_artifacts_are_derived_from_saved_runs(tmp_path, monkeypatch):
    experiments = tmp_path / "data" / "experiments"
    paper_dir = tmp_path / "paper"
    paper_dir.mkdir()
    _write_run(experiments / "classical_20261217T220000Z", "classical", 0.5, "case-a")
    _write_run(experiments / "compact_20261217T221000Z", "compact", 1.0, "case-a")
    monkeypatch.setattr(reporting, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(reporting, "EXPERIMENTS_DIR", experiments)
    monkeypatch.setattr(reporting, "OUTPUT_DIR", tmp_path / "reports" / "generated" / "results")

    outputs = reporting.generate()

    assert all(path.is_file() for path in outputs.values())
    table = outputs["table"].read_text(encoding="utf-8")
    assert "classical_20261217T220000Z" in table
    assert "compact_20261217T221000Z" in table
    assert "two held-out cases" in table
    assert len(outputs["figure"].read_bytes()) > 1000
