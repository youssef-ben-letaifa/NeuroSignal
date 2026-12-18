"""Build aggregate paper tables and figures from saved experiment JSON files."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS_DIR = PROJECT_ROOT / "data" / "experiments"
OUTPUT_DIR = PROJECT_ROOT / "reports" / "generated" / "results"
SUMMARY_FIELDS = (
    "true_events",
    "matched_events",
    "event_sensitivity",
    "event_precision",
    "event_f1",
    "false_alarms_per_hour",
    "mean_latency_sec",
    "window_average_precision",
    "window_roc_auc",
)


def _metric(row: dict[str, Any], key: str) -> float | int | None:
    value = row.get(key)
    return value if isinstance(value, (float, int)) else None


def _latest_runs() -> dict[str, tuple[Path, dict[str, Any]]]:
    latest: dict[str, tuple[Path, dict[str, Any]]] = {}
    if not EXPERIMENTS_DIR.is_dir():
        return latest
    for report_path in EXPERIMENTS_DIR.glob("*/experiment.json"):
        report = json.loads(report_path.read_text(encoding="utf-8"))
        category = report_path.parent.name.split("_", maxsplit=1)[0]
        current = latest.get(category)
        if current is None or report_path.parent.name > current[0].name:
            latest[category] = (report_path.parent, report)
    return latest


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _format(value: float | None, digits: int = 3) -> str:
    return "NA" if value is None else f"{value:.{digits}f}"


def _plot_cohort_split_summary(report: dict[str, Any], target_path: Path) -> Path | None:
    counts = report.get("window_counts_by_split_label")
    splits_meta = report.get("case_split")
    if not isinstance(counts, dict) or not isinstance(splits_meta, dict):
        return None
    splits = ["train", "validation", "test"]
    keys = ["0:background_unannotated", "None:guard", "None:boundary", "1:seizure"]
    labels = ["Unannotated background", "Guard (unlabeled)", "Boundary (unlabeled)", "Seizure (>=50% overlap)"]
    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(11.5, 4.2), constrained_layout=True)

    case_counts = [len(splits_meta.get(s, [])) for s in splits]
    ax_left.bar(splits, case_counts, color=["#4c78a8", "#f58518", "#e45756"], width=0.55)
    for idx, count in enumerate(case_counts):
        ax_left.text(idx, count + 0.12, f"{count} cases\n({count * 2} EDFs)", ha="center", va="bottom", fontsize=8.5)
    ax_left.set_ylim(0, max(case_counts, default=1) + 1.5)
    ax_left.set_ylabel("Cases")
    ax_left.set_title("Patient-disjoint cohort split")
    ax_left.grid(axis="y", alpha=0.25)

    x = np.arange(len(splits))
    total_vals = [sum(counts.get(s, {}).values()) for s in splits]
    seizure_vals = [counts.get(s, {}).get("1:seizure", 0) for s in splits]
    guard_vals = [counts.get(s, {}).get("None:guard", 0) + counts.get(s, {}).get("None:boundary", 0) for s in splits]
    bg_vals = [counts.get(s, {}).get("0:background_unannotated", 0) for s in splits]
    ax_right.bar(x, bg_vals, label=labels[0], color="#72b7b2")
    ax_right.bar(x, guard_vals, bottom=bg_vals, label="Guard + boundary (unlabeled)", color="#f58518")
    ax_right.bar(x, seizure_vals, bottom=np.array(bg_vals) + np.array(guard_vals), label=labels[3], color="#e45756")
    for idx, (tot, sz) in enumerate(zip(total_vals, seizure_vals, strict=True)):
        ax_right.text(idx, tot + 60, f"{tot} win\n({sz} pos)", ha="center", va="bottom", fontsize=8)
    ax_right.set_xticks(x, splits)
    ax_right.set_ylim(0, max(total_vals, default=1) * 1.18)
    ax_right.set_ylabel("12-second windows")
    ax_right.set_title("Window counts and seizure imbalance by split")
    ax_right.legend(fontsize=8, loc="upper right")
    ax_right.grid(axis="y", alpha=0.25)
    for _k in keys:
        pass
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target_path, dpi=180)
    plt.close(fig)
    return target_path


def _plot_test_score_timelines(
    runs: dict[str, tuple[Path, dict[str, Any]]],
    manifest_path: Path,
    target_path: Path,
) -> Path | None:
    if not manifest_path.is_file():
        return None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    target_records = [
        item["path"] for item in manifest.get("files", [])
        if item.get("kind") == "edf" and item.get("split") == "test" and item.get("annotated_seizures_sec")
    ]
    if not target_records:
        return None
    available_models = [
        (cat, run_dir, report)
        for cat, (run_dir, report) in sorted(runs.items())
        if (run_dir / "test_predictions.csv").is_file()
    ]
    if not available_models:
        return None

    fig, axes = plt.subplots(
        len(available_models), len(target_records),
        figsize=(12.5, 2.8 * len(available_models)),
        constrained_layout=True,
        squeeze=False,
    )
    events_by_rec = {
        item["path"]: item.get("annotated_seizures_sec", [])
        for item in manifest.get("files", [])
        if item.get("kind") == "edf"
    }
    for row_idx, (cat, run_dir, report) in enumerate(available_models):
        threshold = float(report.get("threshold_selection", {}).get("threshold", 0.5))
        with (run_dir / "test_predictions.csv").open("r", encoding="utf-8", newline="") as handle:
            pred_rows = list(csv.DictReader(handle))
        for col_idx, rec_id in enumerate(target_records):
            ax = axes[row_idx, col_idx]
            rec_rows = sorted(
                (r for r in pred_rows if r.get("record_id") == rec_id and r.get("score") not in (None, "")),
                key=lambda r: float(r["stop_sec"]),
            )
            times = [float(r["stop_sec"]) / 60.0 for r in rec_rows]
            scores = [float(r["score"]) for r in rec_rows]
            ax.plot(times, scores, linewidth=0.9, color="#1f77b4")
            ax.axhline(threshold, color="#d94841", linestyle="--", linewidth=0.9, label=f"thr={threshold:g}")
            for ev in events_by_rec.get(rec_id, []):
                ax.axvspan(float(ev["start"]) / 60.0, float(ev["end"]) / 60.0, color="#d94841", alpha=0.25)
            ax.set_ylim(-0.03, 1.03)
            ax.grid(alpha=0.2)
            if row_idx == 0:
                ax.set_title(rec_id)
            if col_idx == 0:
                ax.set_ylabel(f"{cat}\nP(seizure)")
            if row_idx == len(available_models) - 1:
                ax.set_xlabel("Time from EDF start (min)")
            ax.legend(fontsize=7, loc="upper left")
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target_path, dpi=180)
    plt.close(fig)
    return target_path


def _plot_sample_trace_and_spectrogram(target_path: Path) -> Path | None:
    edf_path = PROJECT_ROOT / "data" / "raw" / "chbmit_subset" / "chb02" / "chb02_16.edf"
    if not edf_path.is_file():
        return None
    from neurosignal.data.edf import eeg_channel_indices, open_mne_raw, read_edf_metadata
    from neurosignal.preprocessing import PreprocessingConfig, preprocess_raw
    from neurosignal.transforms import power_spectral_density, short_time_spectrum

    metadata = read_edf_metadata(edf_path)
    picks = eeg_channel_indices(metadata)
    raw = open_mne_raw(edf_path, preload=True)
    filtered = preprocess_raw(raw, picks, PreprocessingConfig())
    sfreq = float(filtered.info["sfreq"])
    start_sec, duration_sec = 115.0, 35.0
    start = round(start_sec * sfreq)
    stop = round((start_sec + duration_sec) * sfreq)
    samples_uv = filtered.get_data(picks=picks, start=start, stop=stop) * 1e6
    ch_names = [metadata.channels[idx].name for idx in picks]

    fig, (ax_trace, ax_psd, ax_spec) = plt.subplots(3, 1, figsize=(11.5, 9.0), constrained_layout=True)
    times = np.arange(samples_uv.shape[1]) / sfreq + start_sec
    for idx in range(min(8, len(picks))):
        sig = samples_uv[idx]
        scale = max(float(np.nanpercentile(np.abs(sig), 95)), 1.0)
        ax_trace.plot(times, sig / scale + idx * 3.0, linewidth=0.5)
        ax_trace.text(
            start_sec + 0.3, idx * 3.0 + 0.4, ch_names[idx], fontsize=7.5, va="bottom",
            bbox={"facecolor": "white", "alpha": 0.75, "edgecolor": "none", "pad": 1.0},
        )
    ax_trace.axvspan(130.0, 150.0, color="#d94841", alpha=0.22, label="Annotated seizure (from 130 s)")
    ax_trace.set_xlim(start_sec, start_sec + duration_sec)
    ax_trace.set_xlabel("Time from EDF start (s)")
    ax_trace.set_ylabel("Normalized EEG")
    ax_trace.set_title("chb02/chb02_16.edf filtered excerpt (0.5-40 Hz FIR, 60 Hz notch, 256 Hz)")
    ax_trace.legend(fontsize=8, loc="upper right")
    ax_trace.grid(alpha=0.2)

    pre_sig = samples_uv[0, : round(15.0 * sfreq)]
    ictal_sig = samples_uv[0, round(15.0 * sfreq) :]
    f_pre, p_pre = power_spectral_density(pre_sig, sfreq)
    f_ict, p_ict = power_spectral_density(ictal_sig, sfreq)
    ax_psd.semilogy(f_pre, p_pre + np.finfo(float).tiny, label="Pre-onset (115-130 s)")
    ax_psd.semilogy(f_ict, p_ict + np.finfo(float).tiny, label="Ictal (130-150 s)")
    ax_psd.set_xlim(0, 65)
    ax_psd.set_xlabel("Frequency (Hz)")
    ax_psd.set_ylabel("PSD (uV^2/Hz)")
    ax_psd.set_title(f"Welch PSD on {ch_names[0]} (0.5-40 Hz band-pass, 60 Hz notch)")
    ax_psd.legend(fontsize=8)
    ax_psd.grid(alpha=0.25)

    spec_f, spec_t, spec_p = short_time_spectrum(samples_uv[0], sfreq)
    mesh = ax_spec.pcolormesh(spec_t + start_sec, spec_f, 10 * np.log10(spec_p + 1e-12), shading="auto", cmap="magma")
    ax_spec.axvline(130.0, color="#ffffff", linestyle="--", linewidth=1.2, label="Seizure onset (130 s)")
    ax_spec.set_ylim(0, 45)
    ax_spec.set_xlabel("Time from EDF start (s)")
    ax_spec.set_ylabel("Frequency (Hz)")
    ax_spec.set_title(f"{ch_names[0]} STFT spectrogram (dB re uV^2/Hz)")
    ax_spec.legend(fontsize=8, loc="upper right")
    fig.colorbar(mesh, ax=ax_spec, label="dB")

    target_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target_path, dpi=180)
    plt.close(fig)
    return target_path


def _alarm_fractions(run_dir: Path) -> tuple[float | None, dict[str, float]]:
    pred_path = run_dir / "test_predictions.csv"
    if not pred_path.is_file():
        return None, {}
    with pred_path.open("r", encoding="utf-8", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row.get("prediction") not in (None, "")]
    if not rows:
        return None, {}
    by_rec: dict[str, list[int]] = {}
    all_preds: list[int] = []
    for row in rows:
        pred = int(float(row["prediction"]))
        all_preds.append(pred)
        by_rec.setdefault(str(row.get("record_id", "")), []).append(pred)
    overall = sum(all_preds) / len(all_preds)
    per_rec = {rec: sum(vals) / len(vals) for rec, vals in by_rec.items()}
    return overall, per_rec


def generate() -> dict[str, Path]:
    runs = _latest_runs()
    if not runs:
        raise FileNotFoundError(f"No saved experiments found under {EXPERIMENTS_DIR}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    paper_figures_dir = PROJECT_ROOT / "paper" / "figures"
    paper_figures_dir.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict[str, Any]] = []
    patient_rows: list[dict[str, Any]] = []
    for category, (run_dir, report) in sorted(runs.items()):
        metrics = report["test_metrics"]
        overall_alarm_frac, rec_alarm_frac = _alarm_fractions(run_dir)
        row = {
            "model": category,
            "run_id": report.get("run_id", run_dir.name),
            "threshold": report.get("threshold_selection", {}).get("threshold"),
            "alarm_window_fraction": overall_alarm_frac,
        }
        row.update({key: _metric(metrics, key) for key in SUMMARY_FIELDS})
        summary_rows.append(row)
        for record in metrics.get("per_record", []):
            rec_id = str(record.get("record_id", ""))
            patient_row = {"model": category, "run_id": row["run_id"]}
            patient_row.update({
                "case": record.get("case"),
                "record_id": record.get("record_id"),
                "alarm_window_fraction": rec_alarm_frac.get(rec_id),
                **{key: _metric(record, key) for key in SUMMARY_FIELDS},
            })
            patient_rows.append(patient_row)

    summary_path = OUTPUT_DIR / "test_summary.csv"
    patient_path = OUTPUT_DIR / "test_case_metrics.csv"
    _write_csv(summary_path, list(summary_rows[0]), summary_rows)
    _write_csv(patient_path, list(patient_rows[0]) if patient_rows else ["model"], patient_rows)

    table_path = PROJECT_ROOT / "paper" / "RESULTS_TABLE.md"
    headers = ["Model", "Run", "Thr", "Events", "Matched", "Sens", "Prec", "F1",
               "FA/h", "Alarm win %", "Mean lat (s)", "Win AP", "Win AUROC"]
    lines = ["# Aggregate held-out pilot results", "",
             ("Generated by `python scripts/generate_result_artifacts.py` from the latest saved "
              "`data/experiments/*/experiment.json` and `test_predictions.csv` for each model family. "
              "Thresholds were chosen on validation data only."), "",
             "| " + " | ".join(headers) + " |",
             "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in summary_rows:
        alarm_pct = "NA" if row["alarm_window_fraction"] is None else f"{100.0 * row['alarm_window_fraction']:.1f}%"
        lines.append("| " + " | ".join((
            str(row["model"]), str(row["run_id"]), _format(row["threshold"], 2),
            str(row["true_events"] or 0), str(row["matched_events"] or 0),
            _format(row["event_sensitivity"]), _format(row["event_precision"]),
            _format(row["event_f1"]), _format(row["false_alarms_per_hour"]),
            alarm_pct, _format(row["mean_latency_sec"], 1),
            _format(row["window_average_precision"]), _format(row["window_roc_auc"]),
        )) + " |")
    lines.extend(("", ("This ten-case cohort has only two held-out cases; these estimates are "
                       "descriptive pilot results, not a clinical or population-level comparison."), ""))
    table_path.write_text("\n".join(lines), encoding="utf-8")

    figure_path = OUTPUT_DIR / "held_out_model_comparison.png"
    paper_figure_path = paper_figures_dir / "held_out_model_comparison.png"
    figure, (left, right) = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)
    colors = plt.get_cmap("tab10")
    for index, row in enumerate(summary_rows):
        x, y = row["false_alarms_per_hour"], row["event_sensitivity"]
        if x is not None and y is not None:
            left.scatter(x, y, s=65, color=colors(index), label=row["model"])
            left.annotate(row["model"], (x, y), xytext=(5, 4), textcoords="offset points", fontsize=8)
    left.set_xlabel("False alarms per analyzable background hour")
    left.set_ylabel("Event sensitivity")
    left.set_ylim(-0.05, 1.05)
    left.grid(alpha=0.25)
    left.set_title("Pooled held-out events")

    cases = sorted({str(row["case"]) for row in patient_rows if row.get("case")})
    model_names = [row["model"] for row in summary_rows]
    width = 0.8 / max(len(model_names), 1)
    positions = np.arange(len(cases), dtype=float)
    case_totals: dict[tuple[str, str], list[int]] = {}
    for row in patient_rows:
        if not row.get("case"):
            continue
        key = (str(row["model"]), str(row["case"]))
        bucket = case_totals.setdefault(key, [0, 0])
        bucket[0] += int(row.get("matched_events") or 0)
        bucket[1] += int(row.get("true_events") or 0)
    for model_index, model in enumerate(model_names):
        values = [
            (case_totals[(model, case)][0] / case_totals[(model, case)][1])
            if (model, case) in case_totals and case_totals[(model, case)][1] > 0
            else None
            for case in cases
        ]
        left_positions = positions - 0.4 + width / 2 + model_index * width
        right.bar(left_positions, [np.nan if value is None else value for value in values],
                  width=width, color=colors(model_index), label=model)
    right.set_xticks(positions, cases)
    right.set_ylim(0, 1.05)
    right.set_xlabel("Held-out case")
    right.set_ylabel("Event sensitivity")
    right.set_title("Case-wise sensitivity")
    right.grid(axis="y", alpha=0.25)
    right.legend(fontsize=8)
    figure.savefig(figure_path, dpi=180)
    figure.savefig(paper_figure_path, dpi=180)
    plt.close(figure)

    outputs: dict[str, Path] = {
        "summary": summary_path,
        "case_metrics": patient_path,
        "table": table_path,
        "figure": figure_path,
        "paper_figure": paper_figure_path,
    }
    first_report = next(iter(runs.values()))[1]
    cohort_fig = _plot_cohort_split_summary(first_report, paper_figures_dir / "cohort_split_summary.png")
    if cohort_fig is not None:
        outputs["cohort_figure"] = cohort_fig
    timeline_fig = _plot_test_score_timelines(
        runs,
        PROJECT_ROOT / "data" / "manifests" / "chbmit_subset_manifest.json",
        paper_figures_dir / "test_score_timelines.png",
    )
    if timeline_fig is not None:
        outputs["timeline_figure"] = timeline_fig
    sample_fig = _plot_sample_trace_and_spectrogram(paper_figures_dir / "sample_trace_and_spectrogram.png")
    if sample_fig is not None:
        outputs["sample_figure"] = sample_fig
    return outputs


if __name__ == "__main__":
    for name, path in generate().items():
        print(f"{name}: {path.relative_to(PROJECT_ROOT).as_posix()}")
