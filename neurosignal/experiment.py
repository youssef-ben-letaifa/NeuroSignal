"""Reproducible patient-grouped classical seizure-event pilot."""

from __future__ import annotations

import csv
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from .data.chbmit import SeizureInterval, intervals_for_record, load_manifest, validate_case_splits
from .data.edf import eeg_channel_indices, open_mne_raw, read_edf_metadata
from .features import aggregate_features
from .metrics import score_events, scores_to_events_with_alarm_times
from .modeling import make_classical_model
from .preprocessing import PreprocessingConfig, preprocess_raw, signal_quality
from .windowing import EEGWindow, build_windows

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _background_hours(windows: list[EEGWindow]) -> float:
    """Use only complete, labeled unannotated windows in the FA/hour denominator."""
    return sum(window.stop_sec - window.start_sec for window in windows
               if window.label_name == "background_unannotated") / 3600.0


def _dataset_from_manifest(
    manifest_path: Path,
    *,
    data_root: Path | None = None,
    window_sec: float = 12.0,
    config: PreprocessingConfig | None = None,
    representation: str = "features",
) -> tuple[np.ndarray, list[dict[str, Any]], list[str], dict[str, dict[str, Any]]]:
    manifest = load_manifest(manifest_path)
    validate_case_splits(manifest)
    root = data_root or PROJECT_ROOT / manifest["local_root"]
    config = config or PreprocessingConfig()
    feature_rows: list[np.ndarray] = []
    metadata_rows: list[dict[str, Any]] = []
    feature_names: list[str] | None = None
    record_data: dict[str, dict[str, Any]] = {}

    for item in manifest["files"]:
        if item.get("kind") != "edf":
            continue
        path = root / item["path"]
        if not path.is_file():
            raise FileNotFoundError(f"Missing selected EDF: {path}")
        metadata = read_edf_metadata(path)
        picks = eeg_channel_indices(metadata)
        if not picks:
            raise ValueError(f"No usable scalp EEG channels in {item['path']}")
        eeg_rates = sorted({metadata.channels[index].sample_rate_hz for index in picks})
        if eeg_rates != [256.0]:
            raise ValueError(f"EpiNT and this pilot require 256 Hz EEG; {item['path']} has {eeg_rates}")
        raw = open_mne_raw(path, preload=True)
        if round(float(raw.info["sfreq"])) != 256:
            raise ValueError(f"MNE sample rate disagrees for {item['path']}: {raw.info['sfreq']}")
        # Preserve the original metadata channel order and only pass scalp EEG
        # channels to filtering and model input.
        filtered = preprocess_raw(raw, picks, config)
        events = intervals_for_record(manifest, item["path"])
        windows = build_windows(
            filtered.n_times, float(filtered.info["sfreq"]), events,
            window_sec=window_sec,
        )
        record_id = item["path"]
        record_data[record_id] = {
            "case": item["case"],
            "split": item["split"],
            "role": item["role"],
            "duration_sec": metadata.duration_sec,
            "events": events,
            "windows": [],
            "background_hours": 0.0,
            "background_intervals": [],
            "quality_excluded_windows": 0,
            "uncovered_tail_sec": (
                metadata.duration_sec - windows[-1].stop_sec if windows else metadata.duration_sec
            ),
            "edf_metadata": metadata,
        }
        for window in windows:
            record_data[record_id]["windows"].append(window)
            data_uv = filtered.get_data(
                picks=picks, start=window.start_sample, stop=window.stop_sample,
            ) * 1e6
            quality = signal_quality(data_uv)
            if quality["finite_fraction"] < 1.0 or len(quality["flat_channel_indices"]) == len(picks):
                record_data[record_id]["quality_excluded_windows"] += 1
                continue
            if window.label == 0:
                record_data[record_id]["background_hours"] += (window.stop_sec - window.start_sec) / 3600.0
                record_data[record_id]["background_intervals"].append(
                    SeizureInterval(window.start_sec, window.stop_sec)
                )
            if representation == "features":
                vector, names = aggregate_features(data_uv, float(filtered.info["sfreq"]))
                if feature_names is None:
                    feature_names = names
                elif names != feature_names:
                    raise RuntimeError("Feature schema changed between windows")
            elif representation in {"signals", "epint"}:
                # The compact CNN uses a fixed 100 uV scale; EpiNT's published
                # input contract is microvolts, so retain calibrated uV here.
                scale = 100.0 if representation == "signals" else 1.0
                vector = data_uv.astype(np.float32, copy=False) / scale
                names = []
            else:
                raise ValueError(f"Unsupported representation: {representation}")
            feature_rows.append(vector)
            metadata_rows.append({
                "record_id": record_id,
                "case": item["case"],
                "role": item["role"],
                "split": item["split"],
                "start_sec": window.start_sec,
                "stop_sec": window.stop_sec,
                "label": int(window.label) if window.label is not None else None,
                "label_name": window.label_name,
                "n_channels": len(picks),
            })
        del filtered, raw

    if not feature_rows:
        raise RuntimeError("No labeled windows could be extracted from the selected manifest")
    if representation == "features":
        if feature_names is None:
            raise RuntimeError("Feature schema was not created")
        return np.stack(feature_rows), metadata_rows, feature_names, record_data
    max_channels = max(vector.shape[0] for vector in feature_rows)
    n_samples = max(vector.shape[1] for vector in feature_rows)
    padded = np.zeros((len(feature_rows), max_channels, n_samples), dtype=np.float32)
    for index, vector in enumerate(feature_rows):
        padded[index, : vector.shape[0], : vector.shape[1]] = vector
        metadata_rows[index]["n_channels"] = int(vector.shape[0])
    return padded, metadata_rows, [], record_data


def _probabilities(model: Any, x: np.ndarray) -> np.ndarray:
    classes = list(model.named_steps["classifier"].classes_)
    if 1 not in classes:
        raise RuntimeError("Training set did not contain positive seizure windows")
    return model.predict_proba(x)[:, classes.index(1)]


def _rows_for_split(
    rows: list[dict[str, Any]], split: str, *, labeled_only: bool = False,
) -> list[int]:
    return [index for index, row in enumerate(rows)
            if row["split"] == split and (not labeled_only or row["label"] is not None)]


def _score_split(
    model: Any,
    x: np.ndarray,
    rows: list[dict[str, Any]],
    record_data: dict[str, dict[str, Any]],
    split: str,
    threshold: float,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    indices = _rows_for_split(rows, split)
    scores = _probabilities(model, x[indices])
    score_by_record: dict[str, list[tuple[dict[str, Any], float]]] = {}
    for index, score in zip(indices, scores, strict=True):
        row = rows[index]
        score_by_record.setdefault(row["record_id"], []).append((row, float(score)))

    total_true = 0
    total_predicted = 0
    total_raw_predicted = 0
    total_excluded_predictions = 0
    total_matched = 0
    total_false_alarms = 0
    background_hours = 0.0
    all_latencies: list[float] = []
    details: list[dict[str, Any]] = []
    per_record: list[dict[str, Any]] = []
    for record_id, data in record_data.items():
        if data["split"] != split:
            continue
        background_hours += data["background_hours"]
        truth = data["events"]
        pairs = score_by_record.get(record_id, [])
        detected: list[SeizureInterval] = []
        if pairs:
            ordered_rows = [pair[0] for pair in pairs]
            local_scores = np.asarray([pair[1] for pair in pairs])
            by_start = sorted(zip(ordered_rows, local_scores, strict=True), key=lambda pair: pair[0]["start_sec"])
            eval_windows = [EEGWindow(
                0, 1, row["start_sec"], row["stop_sec"], row["label"], row["label_name"]
            ) for row, _score in by_start]
            local_scores = np.asarray([score for _row, score in by_start])
            detected, alarm_times = scores_to_events_with_alarm_times(
                eval_windows, local_scores, threshold=threshold,
            )
            for row, score in by_start:
                details.append({**row, "score": float(score), "threshold": threshold,
                                "prediction": int(score >= threshold)})
        else:
            alarm_times = []
            details.append({"record_id": record_id, "case": data["case"], "split": split,
                            "note": "no quality-valid complete windows survived"})
        local_metrics = score_events(
            truth, detected, background_hours=data["background_hours"],
            prediction_alarm_times_sec=alarm_times,
            background_intervals_sec=data["background_intervals"],
        )
        local_metrics.update({"record_id": record_id, "case": data["case"]})
        per_record.append(local_metrics)
        total_true += local_metrics["true_events"]
        total_predicted += local_metrics["predicted_events"]
        total_raw_predicted += local_metrics["raw_predicted_events"]
        total_excluded_predictions += local_metrics["excluded_prediction_events"]
        total_matched += local_metrics["matched_events"]
        total_false_alarms += local_metrics["false_alarm_events"]
        all_latencies.extend(local_metrics["latency_sec"])

    sensitivity = total_matched / total_true if total_true else None
    precision = total_matched / total_predicted if total_predicted else (1.0 if total_true == 0 else 0.0)
    f1 = (2 * precision * sensitivity / (precision + sensitivity)
          if sensitivity is not None and precision + sensitivity else (0.0 if total_true else None))
    metrics = {
        "true_events": total_true,
        "predicted_events": total_predicted,
        "raw_predicted_events": total_raw_predicted,
        "excluded_prediction_events": total_excluded_predictions,
        "matched_events": total_matched,
        "false_alarm_events": total_false_alarms,
        "event_sensitivity": sensitivity,
        "event_precision": precision,
        "event_f1": f1,
        "false_alarms_per_hour": total_false_alarms / background_hours if background_hours > 0 else None,
        "latency_sec": all_latencies,
        "mean_latency_sec": float(np.mean(all_latencies)) if all_latencies else None,
        "background_hours": background_hours,
        "per_record": per_record,
    }
    labeled_pairs = [(index, score) for index, score in zip(indices, scores, strict=True)
                     if rows[index]["label"] is not None]
    labels = np.asarray([rows[index]["label"] for index, _score in labeled_pairs], dtype=np.int64)
    labeled_scores = np.asarray([score for _index, score in labeled_pairs], dtype=np.float64)
    metrics["window_average_precision"] = (
        float(average_precision_score(labels, labeled_scores)) if len(np.unique(labels)) == 2 else None
    )
    metrics["window_roc_auc"] = (
        float(roc_auc_score(labels, labeled_scores)) if len(np.unique(labels)) == 2 else None
    )
    metrics["window_brier_score"] = (
        float(brier_score_loss(labels, labeled_scores)) if len(labels) else None
    )
    metrics["split"] = split
    metrics["cases"] = sorted({data["case"] for data in record_data.values() if data["split"] == split})
    return metrics, details


def _select_validation_threshold(
    model: Any, x: np.ndarray, rows: list[dict[str, Any]],
    record_data: dict[str, dict[str, Any]],
) -> tuple[float, list[dict[str, Any]]]:
    candidates = [round(value, 2) for value in np.linspace(0.1, 0.9, 17)]
    scored = []
    for threshold in candidates:
        metrics, _ = _score_split(model, x, rows, record_data, "validation", threshold)
        f1 = metrics["event_f1"] if metrics["event_f1"] is not None else 0.0
        fa = metrics["false_alarms_per_hour"]
        fa = fa if fa is not None else float("inf")
        scored.append({"threshold": threshold, "event_f1": f1,
                       "event_sensitivity": metrics["event_sensitivity"],
                       "false_alarms_per_hour": fa})
    # Validation-only criterion: maximize event F1, then minimize FA/h, then
    # prefer the higher threshold. Test data never influences this choice.
    best = max(scored, key=lambda row: (
        row["event_f1"],
        -row["false_alarms_per_hour"],
        row["event_sensitivity"] if row["event_sensitivity"] is not None else -1.0,
        row["threshold"],
    ))
    return float(best["threshold"]), scored


def run_classical_experiment(
    manifest_path: Path,
    *,
    output_root: Path | None = None,
    random_state: int = 42,
    window_sec: float = 12.0,
) -> Path:
    manifest = load_manifest(manifest_path)
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_dir = (output_root or PROJECT_ROOT / "data" / "experiments") / f"classical_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    x, rows, feature_names, record_data = _dataset_from_manifest(
        manifest_path, window_sec=window_sec,
    )
    splits = {row["case"]: row["split"] for row in manifest["files"] if row.get("kind") == "edf"}
    train_cases = sorted(case for case, split in splits.items() if split == "train")
    val_cases = sorted(case for case, split in splits.items() if split == "validation")
    test_cases = sorted(case for case, split in splits.items() if split == "test")
    train_idx = _rows_for_split(rows, "train", labeled_only=True)
    train_y = np.asarray([rows[index]["label"] for index in train_idx], dtype=np.int64)
    if len(np.unique(train_y)) != 2:
        raise RuntimeError(f"Training split needs both labels; saw {np.unique(train_y).tolist()}")

    model = make_classical_model(random_state)
    model.fit(x[train_idx], train_y)
    threshold, validation_grid = _select_validation_threshold(model, x, rows, record_data)
    val_metrics, val_predictions = _score_split(model, x, rows, record_data, "validation", threshold)
    test_metrics, test_predictions = _score_split(model, x, rows, record_data, "test", threshold)

    feature_path = run_dir / "window_features.csv"
    with feature_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[*rows[0].keys(), *feature_names])
        writer.writeheader()
        for vector, row in zip(x, rows, strict=True):
            writer.writerow({**row, **dict(zip(feature_names, vector, strict=True))})
    prediction_path = run_dir / "validation_predictions.csv"
    _write_prediction_csv(prediction_path, val_predictions)
    _write_prediction_csv(run_dir / "test_predictions.csv", test_predictions)

    import joblib

    joblib.dump(model, run_dir / "classical_model.joblib")
    report = {
        "run_id": run_dir.name,
        "dataset_version": manifest["dataset_version"],
        "method": "12-second non-overlapping windows; channel-aggregated time/spectral features; class-weighted logistic regression",
        "label_policy": "positive at >=50% seizure overlap; boundary/guard windows unlabeled for fitting but scored during inference; unannotated time labeled background",
        "event_postprocessing": {
            "merge_gap_sec": 12.0,
            "minimum_event_duration_sec": window_sec,
            "additional_minimum_duration_filter": False,
            "matching": "one-to-one maximum-overlap; any positive temporal overlap",
            "alarm_availability": "stop time of first threshold-positive window",
            "false_alarm_eligibility": "unmatched predictions must overlap analyzable background or a reference event; alarms wholly in excluded time are not counted",
        },
        "preprocessing": {
            "highpass_hz": 0.5,
            "lowpass_hz": 40.0,
            "notch_hz": 60.0,
            "sampling_rate_hz": 256,
            "input_units_for_features": "microvolts",
        },
        "case_split": {"train": train_cases, "validation": val_cases, "test": test_cases},
        "window_sec": window_sec,
        "feature_count": len(feature_names),
        "window_count": len(rows),
        "window_counts_by_split_label": _count_by_split_label(rows),
        "uncovered_tail_sec_by_record": {
            record_id: data["uncovered_tail_sec"] for record_id, data in record_data.items()
        },
        "analyzable_background_hours_by_record": {
            record_id: data["background_hours"] for record_id, data in record_data.items()
        },
        "threshold_selection": {
            "rule": "maximize validation event F1; tie-break by fewer false alarms/hour, then higher event sensitivity, then higher threshold",
            "threshold": threshold,
            "validation_grid": validation_grid,
        },
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
        "limitations": [
            "Only ten CHB-MIT cases were selected; test contains two cases.",
            "The comparison recordings are unannotated for seizure, not proven seizure-free.",
            "Results are a development pilot and are not clinical or broadly generalizable evidence.",
        ],
        "artifacts": {
            "features_csv": feature_path.name,
            "validation_predictions_csv": prediction_path.name,
            "test_predictions_csv": "test_predictions.csv",
            "model": "classical_model.joblib",
        },
    }
    (run_dir / "experiment.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return run_dir


def _write_prediction_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = sorted({key for row in rows for key in row}) or ["record_id", "note"]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _count_by_split_label(rows: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    result: dict[str, dict[str, int]] = {}
    for row in rows:
        split = row["split"]
        key = f"{row['label']}:{row['label_name']}"
        result.setdefault(split, {})[key] = result.setdefault(split, {}).get(key, 0) + 1
    return result
