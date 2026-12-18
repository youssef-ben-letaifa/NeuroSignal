"""Reproducible compact neural and frozen-EpiNT feature experiments."""

from __future__ import annotations

import csv
import json
import os
import platform
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score

from .deep_learning import CompactEEGCNN
from .experiment import (
    PROJECT_ROOT,
    _count_by_split_label,
    _dataset_from_manifest,
    _score_split,
    _select_validation_threshold,
    _write_prediction_csv,
)
from .modeling import make_classical_model


def _make_run_dir(kind: str, output_root: Path | None) -> Path:
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_dir = (output_root or PROJECT_ROOT / "data" / "experiments") / f"{kind}_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def _write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = sorted({key for row in rows for key in row}) or ["note"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


class _TorchProbabilityAdapter:
    """Expose a frozen or trained torch model through the experiment scorer API."""

    def __init__(self, model: Any, torch: Any, device: str = "cpu") -> None:
        self.model = model
        self.torch = torch
        self.device = device
        self.named_steps = {"classifier": SimpleNamespace(classes_=np.asarray([0, 1]))}

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        values = np.asarray(x, dtype=np.float32)
        predictions: list[np.ndarray] = []
        self.model.eval()
        with self.torch.inference_mode():
            for offset in range(0, len(values), 32):
                batch = self.torch.from_numpy(values[offset : offset + 32]).to(self.device)
                logits = self.model(batch)
                predictions.append(self.torch.sigmoid(logits).cpu().numpy())
        positive = np.concatenate(predictions) if predictions else np.empty(0, dtype=np.float32)
        return np.column_stack([1.0 - positive, positive])


def run_compact_experiment(
    manifest_path: Path,
    *,
    output_root: Path | None = None,
    random_state: int = 42,
    epochs: int = 10,
    batch_size: int = 32,
    patience: int = 3,
) -> Path:
    """Train a compact temporal CNN using training cases and validation-only stopping."""
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    if epochs < 1 or batch_size < 1 or patience < 1:
        raise ValueError("epochs, batch_size, and patience must be positive")
    torch.manual_seed(random_state)
    np.random.seed(random_state)
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    if torch.cuda.is_available():
        raise RuntimeError("This project run is configured for CPU-only reproducibility")

    x, rows, _, record_data = _dataset_from_manifest(
        manifest_path, representation="signals", window_sec=12.0,
    )
    labels = np.asarray([float(row["label"]) if row["label"] is not None else np.nan
                         for row in rows], dtype=np.float32)
    split_indices = {
        split: np.asarray([i for i, row in enumerate(rows)
                           if row["split"] == split and row["label"] is not None], dtype=np.int64)
        for split in ("train", "validation", "test")
    }
    train_idx = split_indices["train"]
    val_idx = split_indices["validation"]
    if not len(train_idx) or not len(val_idx) or len(np.unique(labels[train_idx])) != 2:
        raise ValueError("Train needs both classes and validation must contain labeled windows")

    model = CompactEEGCNN().cpu()
    y_train = torch.from_numpy(labels[train_idx])
    train_ds = TensorDataset(torch.from_numpy(x[train_idx]), y_train)
    generator = torch.Generator().manual_seed(random_state)
    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=generator)
    positives = max(1.0, float((labels[train_idx] == 1).sum()))
    negatives = max(1.0, float((labels[train_idx] == 0).sum()))
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(negatives / positives))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    history: list[dict[str, Any]] = []
    best_metric = -float("inf")
    best_state = deepcopy(model.state_dict())
    best_epoch = 0
    stale_epochs = 0

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        seen = 0
        for batch_x, batch_y in loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_x)
            loss = loss_fn(logits, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            total_loss += float(loss.detach()) * len(batch_y)
            seen += len(batch_y)

        val_adapter = _TorchProbabilityAdapter(model, torch)
        val_prob = val_adapter.predict_proba(x[val_idx])[:, 1]
        val_labels = labels[val_idx].astype(np.int64)
        val_ap = (
            float(average_precision_score(val_labels, val_prob))
            if len(np.unique(val_labels)) == 2 else None
        )
        # Validation AP is the fixed early-stopping monitor; the event threshold
        # is independently chosen later with the frozen event-F1 rule.
        monitor = val_ap if val_ap is not None else -float(np.mean((val_prob - val_labels) ** 2))
        history.append({"epoch": epoch, "training_weighted_bce": total_loss / max(seen, 1),
                        "validation_average_precision": val_ap})
        if monitor > best_metric + 1e-6:
            best_metric = monitor
            best_state = deepcopy(model.state_dict())
            best_epoch = epoch
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break

    model.load_state_dict(best_state)
    adapter = _TorchProbabilityAdapter(model, torch)
    threshold, validation_grid = _select_validation_threshold(adapter, x, rows, record_data)
    validation_metrics, validation_predictions = _score_split(
        adapter, x, rows, record_data, "validation", threshold,
    )
    test_metrics, test_predictions = _score_split(adapter, x, rows, record_data, "test", threshold)

    run_dir = _make_run_dir("compact_cnn", output_root)
    _write_rows(run_dir / "window_metadata.csv", rows)
    _write_rows(run_dir / "training_history.csv", history)
    _write_prediction_csv(run_dir / "validation_predictions.csv", validation_predictions)
    _write_prediction_csv(run_dir / "test_predictions.csv", test_predictions)
    torch.save(model.state_dict(), run_dir / "compact_cnn_state.pt")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    case_split = {
        split: sorted({row["case"] for row in rows if row["split"] == split})
        for split in ("train", "validation", "test")
    }
    report = {
        "run_id": run_dir.name,
        "model": "CompactEEGCNN: shared temporal convolution per channel, masked mean/max channel pooling",
        "dataset_version": manifest["dataset_version"],
        "case_split": case_split,
        "window_sec": 12,
        "sampling_rate_hz": 256,
        "input_units": "microvolts divided by fixed 100-uV scale",
        "input_shape": list(x.shape[1:]),
        "label_policy": "positive at >=50% seizure overlap; boundary/guard excluded from fitting but scored during continuous inference",
        "preprocessing": {"highpass_hz": 0.5, "lowpass_hz": 40.0, "notch_hz": 60.0,
                          "filter_method": "zero-phase FIR", "quality_excluded_windows":
                          {key: value["quality_excluded_windows"] for key, value in record_data.items()}},
        "event_postprocessing": {"merge_gap_sec": 12.0, "minimum_event_duration_sec": 12.0,
                                 "additional_minimum_duration_filter": False,
                                 "matching": "one-to-one maximum-overlap; any positive temporal overlap",
                                 "alarm_availability": "stop time of first threshold-positive window",
                                 "false_alarm_eligibility": "unmatched predictions must overlap analyzable background or a reference event; alarms wholly in excluded time are not counted"},
        "training": {"seed": random_state, "optimizer": "AdamW", "learning_rate": 0.001,
                     "weight_decay": 0.0001, "loss": "BCEWithLogitsLoss with training positive weight",
                     "batch_size": batch_size, "max_epochs": epochs, "best_epoch": best_epoch,
                     "early_stopping": "validation average precision, fixed patience",
                     "history_file": "training_history.csv"},
        "window_count": len(rows),
        "window_counts_by_split_label": _count_by_split_label(rows),
        "threshold_selection": {"rule": "maximize validation event F1; tie-break by fewer false alarms/hour, then higher event sensitivity, then higher threshold",
                                "threshold": threshold, "validation_grid": validation_grid},
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
        "runtime": {"python": platform.python_version(), "torch": torch.__version__,
                    "device": "cpu", "torch_threads": torch.get_num_threads()},
        "artifacts": {"checkpoint": "compact_cnn_state.pt", "window_metadata": "window_metadata.csv",
                      "validation_predictions": "validation_predictions.csv",
                      "test_predictions": "test_predictions.csv"},
        "limitations": ["Only ten selected cases and two held-out test cases.",
                        "Comparison recordings are unannotated, not confirmed seizure-free.",
                        "Research pilot only; not clinical evidence."],
    }
    (run_dir / "experiment.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return run_dir


def run_epint_experiment(
    manifest_path: Path,
    checkpoint_dir: Path,
    *,
    output_root: Path | None = None,
    random_state: int = 42,
    inference_batch_size: int = 2,
) -> Path:
    """Extract frozen EpiNT features locally and fit a train-only classifier."""
    import torch

    from .pretrained import EPINT_REPO_ID, extract_epint_features, load_epint, sha256_file

    if inference_batch_size < 1:
        raise ValueError("inference_batch_size must be positive")
    x, rows, _, record_data = _dataset_from_manifest(
        manifest_path, representation="epint", window_sec=12.0,
    )
    model = load_epint(checkpoint_dir, x.shape[1], device="cpu")
    embeddings, infer_seconds = extract_epint_features(model, x, batch_size=inference_batch_size)
    if embeddings.shape[1] != 512:
        raise ValueError(f"The approved EpiNT pooled feature is expected to have width 512; got {embeddings.shape}")
    labels = np.asarray([int(row["label"]) if row["label"] is not None else 0 for row in rows], dtype=np.int64)
    train_idx = np.asarray([i for i, row in enumerate(rows)
                            if row["split"] == "train" and row["label"] is not None], dtype=np.int64)
    if len(np.unique(labels[train_idx])) != 2:
        raise ValueError("Training split needs positive and negative labels")
    classifier = make_classical_model(random_state)
    classifier.fit(embeddings[train_idx], labels[train_idx])
    threshold, validation_grid = _select_validation_threshold(classifier, embeddings, rows, record_data)
    validation_metrics, validation_predictions = _score_split(
        classifier, embeddings, rows, record_data, "validation", threshold,
    )
    test_metrics, test_predictions = _score_split(
        classifier, embeddings, rows, record_data, "test", threshold,
    )

    run_dir = _make_run_dir("epint", output_root)
    _write_rows(run_dir / "window_metadata.csv", rows)
    _write_prediction_csv(run_dir / "validation_predictions.csv", validation_predictions)
    _write_prediction_csv(run_dir / "test_predictions.csv", test_predictions)
    np.save(run_dir / "pooled_features.npy", embeddings, allow_pickle=False)
    import joblib
    joblib.dump(classifier, run_dir / "task_classifier.joblib")
    weights = sorted(path for path in checkpoint_dir.rglob("*")
                     if path.is_file() and path.suffix in {".safetensors", ".bin", ".pt"})
    try:
        checkpoint_location = checkpoint_dir.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        checkpoint_location = checkpoint_dir.name
    report = {
        "run_id": run_dir.name,
        "model": EPINT_REPO_ID,
        "checkpoint_dir": checkpoint_location,
        "checkpoint_files": [{"name": path.name, "size_bytes": path.stat().st_size,
                               "sha256": sha256_file(path)} for path in weights],
        "encoder": "frozen; no pretrained classification head used",
        "task_head": "training-case StandardScaler + class-weighted LogisticRegression",
        "dataset_version": json.loads(manifest_path.read_text(encoding="utf-8"))["dataset_version"],
        "case_split": {split: sorted({row["case"] for row in rows if row["split"] == split})
                       for split in ("train", "validation", "test")},
        "window_sec": 12,
        "sampling_rate_hz": 256,
        "input_units": "microvolts",
        "input_shape": list(x.shape[1:]),
        "feature_shape": list(embeddings.shape),
        "inference_batch_size": inference_batch_size,
        "inference_seconds": infer_seconds,
        "label_policy": "positive at >=50% seizure overlap; boundary/guard excluded from fitting but scored during continuous inference",
        "preprocessing": {"highpass_hz": 0.5, "lowpass_hz": 40.0, "notch_hz": 60.0,
                          "filter_method": "zero-phase FIR", "quality_excluded_windows":
                          {key: value["quality_excluded_windows"] for key, value in record_data.items()}},
        "event_postprocessing": {"merge_gap_sec": 12.0, "minimum_event_duration_sec": 12.0,
                                 "additional_minimum_duration_filter": False,
                                 "matching": "one-to-one maximum-overlap; any positive temporal overlap",
                                 "alarm_availability": "stop time of first threshold-positive window",
                                 "false_alarm_eligibility": "unmatched predictions must overlap analyzable background or a reference event; alarms wholly in excluded time are not counted"},
        "threshold_selection": {"rule": "maximize validation event F1; tie-break by fewer false alarms/hour, then higher event sensitivity, then higher threshold",
                                "threshold": threshold, "validation_grid": validation_grid},
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
        "runtime": {"python": platform.python_version(), "torch": torch.__version__,
                    "braindecode": __import__("braindecode").__version__, "device": "cpu"},
        "artifacts": {"features": "pooled_features.npy", "task_classifier": "task_classifier.joblib",
                      "window_metadata": "window_metadata.csv",
                      "validation_predictions": "validation_predictions.csv",
                      "test_predictions": "test_predictions.csv"},
        "limitations": ["Only ten selected cases and two held-out test cases.",
                        "EpiNT pretraining overlap with CHB-MIT cannot be ruled out because private sources are not enumerated.",
                        "Comparison recordings are unannotated, not confirmed seizure-free.",
                        "Research pilot only; not clinical evidence."],
    }
    (run_dir / "experiment.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return run_dir
