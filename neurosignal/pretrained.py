"""Local EpiNT loading and frozen-feature inference helpers."""

from __future__ import annotations

import hashlib
import time
from pathlib import Path
from typing import Any

import numpy as np

EPINT_REPO_ID = "braindecode/epint-pretrained"
EPINT_N_TIMES = 3072


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_epint(checkpoint_dir: Path, n_chans: int, *, device: str = "cpu"):
    """Load a local, already downloaded EpiNT checkpoint and freeze all weights."""
    if not checkpoint_dir.is_dir():
        raise FileNotFoundError(f"EpiNT checkpoint directory not found: {checkpoint_dir}")
    from braindecode.models import EpiNT

    model = EpiNT.from_pretrained(
        str(checkpoint_dir), n_chans=n_chans, n_times=EPINT_N_TIMES, n_outputs=2,
    )
    model.to(device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def extract_epint_features(model: Any, windows_uv: np.ndarray, *, batch_size: int = 2) -> tuple[np.ndarray, float]:
    """Return frozen pooled EpiNT features and elapsed inference seconds.

    ``windows_uv`` has shape ``(windows, channels, 3072)``; channels padded with
    zeros are excluded with Braindecode's channel mask.
    """
    import torch

    values = np.asarray(windows_uv, dtype=np.float32)
    if values.ndim != 3 or values.shape[2] != EPINT_N_TIMES:
        raise ValueError(f"Expected (windows, channels, {EPINT_N_TIMES}) microvolt inputs")
    outputs: list[np.ndarray] = []
    started = time.perf_counter()
    with torch.inference_mode():
        for offset in range(0, len(values), batch_size):
            batch = torch.from_numpy(values[offset : offset + batch_size])
            channel_mask = torch.any(batch != 0, dim=-1)
            result = model(batch, return_features=True, ch_mask=channel_mask)
            if isinstance(result, dict):
                feature = result.get("embedding", result.get("features"))
                if feature is None:
                    feature = result.get("cls_token")
            else:
                feature = result
            if not torch.is_tensor(feature):
                raise TypeError("EpiNT return_features did not return a tensor feature")
            if feature.ndim == 3:
                mask = channel_mask.to(feature.dtype).unsqueeze(-1)
                feature = (feature * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
            if feature.ndim != 2 or feature.shape[0] != len(batch):
                raise ValueError(f"Unexpected EpiNT pooled feature shape: {tuple(feature.shape)}")
            outputs.append(feature.detach().cpu().numpy().astype(np.float32, copy=False))
    elapsed = time.perf_counter() - started
    if not outputs:
        return np.empty((0, 0), dtype=np.float32), elapsed
    return np.concatenate(outputs, axis=0), elapsed


def audit_epint_sample(
    edf_path: Path,
    checkpoint_dir: Path,
    *,
    start_sec: float = 0.0,
    device: str = "cpu",
) -> dict[str, Any]:
    """Run a real calibrated EDF window through the local pretrained encoder."""
    import mne
    import torch

    from .data.edf import eeg_channel_indices, open_mne_raw, read_edf_metadata
    from .preprocessing import PreprocessingConfig, preprocess_raw

    metadata = read_edf_metadata(edf_path)
    picks = eeg_channel_indices(metadata)
    if not picks:
        raise ValueError(f"No scalp EEG channels found in {edf_path}")
    rates = sorted({metadata.channels[index].sample_rate_hz for index in picks})
    if rates != [256.0]:
        raise ValueError(f"EpiNT sample must be 256 Hz; found {rates}")
    if start_sec < 0 or start_sec + 12.0 > metadata.duration_sec:
        raise ValueError("The requested 12-second EpiNT window is outside the EDF")
    raw = open_mne_raw(edf_path, preload=True)
    filtered = preprocess_raw(raw, picks, PreprocessingConfig())
    first = round(start_sec * float(filtered.info["sfreq"]))
    signal_uv = filtered.get_data(picks=picks, start=first, stop=first + EPINT_N_TIMES) * 1e6
    if signal_uv.shape != (len(picks), EPINT_N_TIMES) or not np.isfinite(signal_uv).all():
        raise ValueError(f"Real EDF sample has invalid model input shape/values: {signal_uv.shape}")

    model = load_epint(checkpoint_dir, len(picks), device=device)
    features, elapsed = extract_epint_features(model, signal_uv[None, ...], batch_size=1)
    if features.shape[0] != 1 or not np.isfinite(features).all():
        raise ValueError("EpiNT sample inference produced invalid features")
    model_files = sorted(
        path for path in checkpoint_dir.rglob("*")
        if path.is_file() and path.suffix in {".safetensors", ".bin", ".pt"}
    )
    project_root = Path(__file__).resolve().parents[1]

    def report_path(path: Path) -> str:
        try:
            return path.resolve().relative_to(project_root).as_posix()
        except ValueError:
            return path.name

    return {
        "status": "passed",
        "model_id": EPINT_REPO_ID,
        "checkpoint_dir": report_path(checkpoint_dir),
        "weight_files": [{"path": path.name, "size_bytes": path.stat().st_size,
                           "sha256": sha256_file(path)} for path in model_files],
        "edf_path": report_path(edf_path),
        "edf_sha256": sha256_file(edf_path),
        "sample_start_sec": start_sec,
        "sample_rate_hz": float(raw.info["sfreq"]),
        "input_shape": [1, len(picks), EPINT_N_TIMES],
        "input_units": "microvolts",
        "feature_shape": list(features.shape),
        "finite_features": bool(np.isfinite(features).all()),
        "inference_seconds": elapsed,
        "device": device,
        "python": __import__("platform").python_version(),
        "torch": torch.__version__,
        "mne": mne.__version__,
        "braindecode": __import__("braindecode").__version__,
    }
