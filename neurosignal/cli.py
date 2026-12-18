"""Command-line entry point for NeuroSignal."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from .data.chbmit import intervals_for_record, load_manifest
from .data.edf import eeg_channel_indices, open_mne_raw, read_edf_metadata
from .experiment import run_classical_experiment
from .experiment_deep import run_compact_experiment, run_epint_experiment
from .preprocessing import PreprocessingConfig, preprocess_raw, signal_quality
from .pretrained import audit_epint_sample, sha256_file

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _inspect(args: argparse.Namespace) -> int:
    path = args.edf.resolve()
    metadata = read_edf_metadata(path)
    eeg_indices = eeg_channel_indices(metadata)
    raw = open_mne_raw(path, preload=True)
    filtered = preprocess_raw(raw, eeg_indices, PreprocessingConfig())
    sfreq = float(filtered.info["sfreq"])
    start = round(args.start_sec * sfreq)
    stop = round((args.start_sec + args.duration_sec) * sfreq)
    if start < 0 or stop > filtered.n_times or start >= stop:
        raise SystemExit("Requested interval is outside the recording")
    samples = filtered.get_data(picks=eeg_indices, start=start, stop=stop) * 1e6
    quality = signal_quality(samples)
    report = {
        "file": path.name,
        "file_size_bytes": metadata.file_size_bytes,
        "duration_sec": metadata.duration_sec,
        "recording_sample_rate_hz": float(raw.info["sfreq"]),
        "channel_names": metadata.channel_names,
        "physical_units": [channel.physical_unit for channel in metadata.channels],
        "selected_eeg_channels": [metadata.channels[index].name for index in eeg_indices],
        "annotated_seizures_sec": [],
        "window_start_sec": args.start_sec,
        "window_duration_sec": (stop - start) / sfreq,
        "quality": quality,
        "research_only": True,
    }
    manifest_path = PROJECT_ROOT / "data" / "manifests" / "chbmit_subset_manifest.json"
    if manifest_path.is_file():
        manifest = load_manifest(manifest_path)
        data_root = (PROJECT_ROOT / manifest["local_root"]).resolve()
        try:
            relative_path = path.relative_to(data_root).as_posix()
            report["annotated_seizures_sec"] = [
                {"start": event.start_sec, "end": event.end_sec}
                for event in intervals_for_record(manifest, relative_path)
            ]
        except (ValueError, KeyError):
            pass
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / f"{path.stem}_inspection.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    fig, axis = plt.subplots(figsize=(12, 6), constrained_layout=True)
    count = min(args.plot_channels, len(eeg_indices))
    offset = 0.0
    for index in eeg_indices[:count]:
        channel = raw.ch_names[index]
        signal = samples[eeg_indices.index(index)]
        scale = np.nanpercentile(np.abs(signal), 95)
        scale = max(float(scale), 1.0)
        axis.plot(np.arange(signal.size) / sfreq + args.start_sec,
                  signal / scale + offset, linewidth=0.45)
        axis.text(args.start_sec, offset, channel, fontsize=7, va="bottom")
        offset += 3.0
    for event in report["annotated_seizures_sec"]:
        left = max(args.start_sec, float(event["start"]))
        right = min(args.start_sec + args.duration_sec, float(event["end"]))
        if right > left:
            axis.axvspan(left, right, color="#d94841", alpha=0.22)
    if report["annotated_seizures_sec"]:
        axis.text(0.99, 0.98, "red shading: official summary seizure interval",
                  transform=axis.transAxes, ha="right", va="top", fontsize=8,
                  bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none"})
    axis.set_xlabel("Time from EDF start (s)")
    axis.set_ylabel("Channel (normalized display units)")
    axis.set_title(f"{path.name} — filtered EEG excerpt ({args.duration_sec:g} s)")
    axis.grid(True, alpha=0.2)
    figure_path = out_dir / f"{path.stem}_trace.png"
    fig.savefig(figure_path, dpi=150)
    plt.close(fig)
    print(json.dumps(report, indent=2))
    print(f"Saved {report_path}")
    print(f"Saved {figure_path}")
    return 0


def _run_classical(args: argparse.Namespace) -> int:
    run_dir = run_classical_experiment(
        args.manifest.resolve(),
        output_root=args.output_root.resolve() if args.output_root else None,
        random_state=args.seed,
        window_sec=args.window_sec,
    )
    result = json.loads((run_dir / "experiment.json").read_text(encoding="utf-8"))
    print(f"Experiment output: {run_dir}")
    print(json.dumps({"validation": result["validation_metrics"], "test": result["test_metrics"]}, indent=2))
    return 0


def _run_compact(args: argparse.Namespace) -> int:
    run_dir = run_compact_experiment(
        args.manifest.resolve(), output_root=args.output_root.resolve() if args.output_root else None,
        random_state=args.seed, epochs=args.epochs, batch_size=args.batch_size, patience=args.patience,
    )
    result = json.loads((run_dir / "experiment.json").read_text(encoding="utf-8"))
    print(f"Experiment output: {run_dir}")
    print(json.dumps({"validation": result["validation_metrics"], "test": result["test_metrics"]}, indent=2))
    return 0


def _audit_epint(args: argparse.Namespace) -> int:
    audit = audit_epint_sample(args.edf.resolve(), args.checkpoint.resolve(), start_sec=args.start_sec)
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2))
    print(f"Saved model audit: {output}")
    return 0


def _run_epint(args: argparse.Namespace) -> int:
    gate_path = args.audit.resolve()
    if not gate_path.is_file():
        raise SystemExit(f"Run `neurosignal audit-epint` on a real EDF first: {gate_path}")
    gate = json.loads(gate_path.read_text(encoding="utf-8"))
    audited_hashes = {item["sha256"] for item in gate.get("weight_files", [])}
    local_weights = [path for path in args.checkpoint.resolve().rglob("*")
                     if path.is_file() and path.suffix in {".safetensors", ".bin", ".pt"}]
    same_weights = any(sha256_file(path) in audited_hashes for path in local_weights)
    if gate.get("status") != "passed" or not same_weights:
        raise SystemExit("EpiNT real-sample model gate is missing or references another checkpoint")
    run_dir = run_epint_experiment(
        args.manifest.resolve(), args.checkpoint.resolve(),
        output_root=args.output_root.resolve() if args.output_root else None,
        random_state=args.seed, inference_batch_size=args.batch_size,
    )
    result = json.loads((run_dir / "experiment.json").read_text(encoding="utf-8"))
    print(f"Experiment output: {run_dir}")
    print(json.dumps({"validation": result["validation_metrics"], "test": result["test_metrics"]}, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="neurosignal", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("inspect", help="inspect and plot an EDF excerpt")
    inspect.add_argument("edf", type=Path)
    inspect.add_argument("--start-sec", type=float, default=0.0)
    inspect.add_argument("--duration-sec", type=float, default=30.0)
    inspect.add_argument("--plot-channels", type=int, default=12)
    inspect.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "reports" / "generated" / "edf")
    inspect.set_defaults(func=_inspect)

    classical = commands.add_parser("run-classical", help="run the patient-grouped reference experiment")
    classical.add_argument("--manifest", type=Path,
                           default=PROJECT_ROOT / "data" / "manifests" / "chbmit_subset_manifest.json")
    classical.add_argument("--output-root", type=Path)
    classical.add_argument("--window-sec", type=float, default=12.0)
    classical.add_argument("--seed", type=int, default=42)
    classical.set_defaults(func=_run_classical)

    compact = commands.add_parser("run-compact", help="train the compact patient-grouped EEG CNN baseline")
    compact.add_argument("--manifest", type=Path,
                         default=PROJECT_ROOT / "data" / "manifests" / "chbmit_subset_manifest.json")
    compact.add_argument("--output-root", type=Path)
    compact.add_argument("--seed", type=int, default=42)
    compact.add_argument("--epochs", type=int, default=10)
    compact.add_argument("--batch-size", type=int, default=32)
    compact.add_argument("--patience", type=int, default=3)
    compact.set_defaults(func=_run_compact)

    audit_epint = commands.add_parser("audit-epint", help="verify frozen EpiNT inference on one real EDF window")
    audit_epint.add_argument("--edf", type=Path, default=PROJECT_ROOT / "data" / "raw" / "chbmit_subset" / "chb02" / "chb02_16.edf")
    audit_epint.add_argument("--checkpoint", type=Path, default=PROJECT_ROOT / "data" / "checkpoints" / "epint-pretrained")
    audit_epint.add_argument("--start-sec", type=float, default=130.0)
    audit_epint.add_argument("--output", type=Path, default=PROJECT_ROOT / "data" / "reports" / "epint_sample_audit.json")
    audit_epint.set_defaults(func=_audit_epint)

    epint = commands.add_parser("run-epint", help="run the gated frozen-EpiNT feature experiment")
    epint.add_argument("--manifest", type=Path,
                       default=PROJECT_ROOT / "data" / "manifests" / "chbmit_subset_manifest.json")
    epint.add_argument("--checkpoint", type=Path, default=PROJECT_ROOT / "data" / "checkpoints" / "epint-pretrained")
    epint.add_argument("--audit", type=Path, default=PROJECT_ROOT / "data" / "reports" / "epint_sample_audit.json")
    epint.add_argument("--output-root", type=Path)
    epint.add_argument("--seed", type=int, default=42)
    epint.add_argument("--batch-size", type=int, default=2)
    epint.set_defaults(func=_run_epint)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    raise SystemExit(args.func(args))
