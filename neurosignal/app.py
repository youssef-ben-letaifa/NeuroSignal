"""Local-only Streamlit EEG exploration and experiment-results viewer."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from neurosignal.data.chbmit import SeizureInterval, intervals_for_record, load_manifest
from neurosignal.data.edf import eeg_channel_indices, open_mne_raw, read_edf_metadata
from neurosignal.preprocessing import PreprocessingConfig, preprocess_raw, signal_quality
from neurosignal.transforms import power_spectral_density, short_time_spectrum

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = PROJECT_ROOT / "data" / "manifests" / "chbmit_subset_manifest.json"


@st.cache_data(show_spinner="Reading the selected EEG excerpt", max_entries=4)
def read_excerpt(path_text: str, start_sec: float, duration_sec: float):
    path = Path(path_text)
    metadata = read_edf_metadata(path)
    picks = eeg_channel_indices(metadata)
    raw = open_mne_raw(path, preload=True)
    filtered = preprocess_raw(raw, picks, PreprocessingConfig())
    sfreq = float(filtered.info["sfreq"])
    start = round(start_sec * sfreq)
    stop = min(filtered.n_times, round((start_sec + duration_sec) * sfreq))
    if start < 0 or stop <= start:
        raise ValueError("Selected excerpt is outside this recording")
    signal_uv = filtered.get_data(picks=picks, start=start, stop=stop) * 1e6
    names = [raw.ch_names[index] for index in picks]
    return signal_uv, names, sfreq, metadata.duration_sec


def _plot_excerpt(signal_uv: np.ndarray, channels: list[str], sfreq: float,
                  start_sec: float, events: list[SeizureInterval],
                  predicted: list[SeizureInterval], visible_channels: list[str]):
    fig, axis = plt.subplots(figsize=(13, max(5, 0.38 * len(visible_channels))), constrained_layout=True)
    times = np.arange(signal_uv.shape[1]) / sfreq + start_sec
    spacing = 3.0
    for index, name in enumerate(visible_channels):
        source_index = channels.index(name)
        signal = signal_uv[source_index]
        scale = max(float(np.nanpercentile(np.abs(signal), 95)), 1.0)
        axis.plot(times, signal / scale + index * spacing, linewidth=0.45)
        axis.text(times[0], index * spacing, name, fontsize=7, va="bottom")
    for event in events:
        left = max(start_sec, event.start_sec)
        right = min(start_sec + signal_uv.shape[1] / sfreq, event.end_sec)
        if right > left:
            axis.axvspan(left, right, color="#d94841", alpha=0.24)
    for event in predicted:
        left = max(start_sec, event.start_sec)
        right = min(start_sec + signal_uv.shape[1] / sfreq, event.end_sec)
        if right > left:
            axis.axvspan(left, right, color="#2b8a3e", alpha=0.18)
    axis.set_xlabel("Time from EDF start (s)")
    axis.set_ylabel("Channels (normalized display units)")
    axis.grid(True, alpha=0.2)
    return fig


def _load_record_predictions(run_dir: Path, relative_path: str):
    report_path = run_dir / "experiment.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    split = None
    for candidate in ("validation", "test"):
        split_rows = report.get(f"{candidate}_metrics", {}).get("per_record", [])
        if any(row.get("record_id") == relative_path for row in split_rows):
            split = candidate
            break
    if split is None:
        return report, [], []
    path = run_dir / f"{split}_predictions.csv"
    if not path.is_file():
        return report, [], []
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row.get("record_id") == relative_path]
    rows.sort(key=lambda row: float(row.get("start_sec", 0)))
    selected = [row for row in rows if row.get("score") not in (None, "")]
    intervals: list[SeizureInterval] = []
    for row in selected:
        if int(float(row.get("prediction", 0))) != 1:
            continue
        start, stop = float(row["start_sec"]), float(row["stop_sec"])
        if intervals and start - intervals[-1].end_sec <= 12.0:
            intervals[-1] = SeizureInterval(intervals[-1].start_sec, max(intervals[-1].end_sec, stop))
        else:
            intervals.append(SeizureInterval(start, stop))
    return report, selected, intervals


def main() -> None:
    st.set_page_config(page_title="NeuroSignal Studio", layout="wide")
    st.title("NeuroSignal Studio")
    st.caption("Local research viewer for CHB-MIT scalp EEG. Not a clinical alarm or diagnosis.")
    if not MANIFEST_PATH.is_file():
        st.error("The CHB-MIT manifest is missing. Run the subset selection workflow first.")
        return
    manifest = load_manifest(MANIFEST_PATH)
    data_root = PROJECT_ROOT / manifest["local_root"]
    records = [item for item in manifest["files"] if item.get("kind") == "edf"]
    available = [item for item in records if (data_root / item["path"]).is_file()]
    if not available:
        st.info("No selected EDF files have been downloaded yet.")
        return
    experiment_paths = sorted(
        (PROJECT_ROOT / "data" / "experiments").glob("*/experiment.json"),
        key=lambda item: item.stat().st_mtime,
        reverse=True,
    )

    with st.sidebar:
        st.header("Recording")
        selected = st.selectbox("EDF", available, format_func=lambda item: f"{item['case']} · {Path(item['path']).name}")
        path = data_root / selected["path"]
        metadata = read_edf_metadata(path)
        max_start = max(0.0, metadata.duration_sec - 12.0)
        start_sec = st.slider("Start time (s)", 0.0, max_start, 0.0, step=1.0)
        duration_sec = st.select_slider("Excerpt duration (s)", options=[12, 30, 60], value=30)
        eeg_indices = eeg_channel_indices(metadata)
        eeg_names = [metadata.channels[index].name for index in eeg_indices]
        visible_channels = st.multiselect("Displayed channels", eeg_names,
                                          default=eeg_names[:min(12, len(eeg_names))])
        show_events = st.checkbox("Show annotated seizure intervals", value=True)
        st.caption("Preprocessing: 0.5–40 Hz zero-phase FIR; 60 Hz notch; display in μV.")
        selected_experiment = st.selectbox(
            "Saved model run", [None, *experiment_paths],
            format_func=lambda item: "No saved run" if item is None else item.parent.name,
        )

    events = intervals_for_record(manifest, selected["path"])
    try:
        signal_uv, channel_names, sfreq, duration = read_excerpt(
            str(path), start_sec, float(duration_sec),
        )
    except Exception as exc:  # noqa: BLE001 - surface malformed EDF and MNE read errors in the UI
        st.error(f"Could not read this EDF excerpt: {exc}")
        return

    left, right = st.columns([2, 1])
    prediction_rows = []
    predicted_events = []
    latest_report = None
    if selected_experiment is not None:
        latest_report, prediction_rows, predicted_events = _load_record_predictions(
            selected_experiment.parent, selected["path"],
        )
    if not visible_channels:
        visible_channels = channel_names[:min(12, len(channel_names))]
    with left:
        trace_tab, spectrum_tab, score_tab = st.tabs(["Waveform", "PSD / spectrogram", "Event scores"])
        with trace_tab:
            fig = _plot_excerpt(signal_uv, channel_names, sfreq, start_sec,
                                events if show_events else [], predicted_events, visible_channels)
            st.pyplot(fig, clear_figure=True)
            plt.close(fig)
            st.caption("Reference intervals are red; thresholded saved model events are green.")
        with spectrum_tab:
            chosen = channel_names.index(visible_channels[0])
            channel_signal = signal_uv[chosen]
            frequencies, psd = power_spectral_density(channel_signal, sfreq)
            spec_f, spec_t, spec_power = short_time_spectrum(channel_signal, sfreq)
            psd_fig, (psd_ax, spec_ax) = plt.subplots(2, 1, figsize=(12, 8), constrained_layout=True)
            psd_ax.semilogy(frequencies, psd + np.finfo(float).tiny)
            psd_ax.set_xlim(0, min(80, sfreq / 2))
            psd_ax.set_xlabel("Frequency (Hz)")
            psd_ax.set_ylabel("PSD (μV²/Hz)")
            spec_ax.pcolormesh(spec_t + start_sec, spec_f, 10 * np.log10(spec_power + 1e-12),
                               shading="auto", cmap="magma")
            spec_ax.set_ylim(0, min(80, sfreq / 2))
            spec_ax.set_xlabel("Time from EDF start (s)")
            spec_ax.set_ylabel("Frequency (Hz)")
            spec_ax.set_title(f"{visible_channels[0]} spectrogram (dB re μV²/Hz)")
            st.pyplot(psd_fig, clear_figure=True)
            plt.close(psd_fig)
        with score_tab:
            if prediction_rows:
                score_fig, score_ax = plt.subplots(figsize=(12, 4), constrained_layout=True)
                times = [float(row["stop_sec"]) for row in prediction_rows]
                scores = [float(row["score"]) for row in prediction_rows]
                threshold = float(latest_report["threshold_selection"]["threshold"])
                score_ax.plot(times, scores, linewidth=1)
                score_ax.axhline(threshold, color="#d94841", linestyle="--", label=f"threshold={threshold:g}")
                score_ax.axvspan(start_sec, start_sec + duration_sec, color="#777", alpha=0.08, label="displayed excerpt")
                score_ax.set_xlabel("Time from EDF start (s)")
                score_ax.set_ylabel("Seizure window score")
                score_ax.set_ylim(0, 1)
                score_ax.legend()
                st.pyplot(score_fig, clear_figure=True)
                plt.close(score_fig)
                prediction_csv = io.StringIO()
                writer = csv.DictWriter(prediction_csv, fieldnames=sorted(prediction_rows[0]))
                writer.writeheader()
                writer.writerows(prediction_rows)
                st.download_button("Export window scores (CSV)", prediction_csv.getvalue(),
                                   file_name=f"{Path(selected['path']).stem}_scores.csv", mime="text/csv")
            else:
                st.info("No saved prediction rows are available for this recording.")
            event_payload = [{"kind": kind, "start_sec": interval.start_sec,
                              "end_sec": interval.end_sec,
                              "duration_sec": interval.end_sec - interval.start_sec}
                             for kind, items in (("reference", events), ("predicted", predicted_events))
                             for interval in items]
            st.download_button("Export reference and predicted events (JSON)",
                               json.dumps(event_payload, indent=2),
                               file_name=f"{Path(selected['path']).stem}_events.json",
                               mime="application/json")
    with right:
        st.subheader("Recording metadata")
        st.write({
            "case": selected["case"],
            "role": selected["role"],
            "split": selected["split"],
            "duration_hours": round(duration / 3600, 3),
            "sampling_rate_hz": sfreq,
            "all_channels": len(metadata.channels),
            "scalp_eeg_channels": len(channel_names),
            "physical_units_in_file": sorted({c.physical_unit for c in metadata.channels}),
            "file_bytes": metadata.file_size_bytes,
        })
        st.subheader("Signal quality")
        st.write(signal_quality(signal_uv))
        st.subheader("Summary annotations")
        if events:
            st.dataframe([{"start_sec": e.start_sec, "end_sec": e.end_sec,
                           "duration_sec": e.end_sec - e.start_sec} for e in events],
                         use_container_width=True, hide_index=True)
            st.download_button(
                "Export reference annotations (CSV)",
                "start_sec,end_sec\n" + "\n".join(f"{event.start_sec},{event.end_sec}" for event in events),
                file_name=f"{Path(selected['path']).stem}_annotations.csv", mime="text/csv",
            )
        else:
            st.info("The official summary reports no seizure annotation in this EDF.")

    st.divider()
    st.subheader("Selected experiment")
    if selected_experiment is not None:
        report = json.loads(selected_experiment.read_text(encoding="utf-8"))
        a, b = st.columns(2)
        with a:
            st.markdown("**Validation**")
            st.json(report["validation_metrics"])
        with b:
            st.markdown("**Held-out test**")
            st.json(report["test_metrics"])
        st.caption(f"Run: `{selected_experiment.parent.name}`; saved inference only; threshold selected on validation.")
        test_records = report.get("test_metrics", {}).get("per_record", [])
        if test_records:
            st.markdown("**Held-out patient-wise results**")
            st.dataframe(test_records, use_container_width=True, hide_index=True)
    else:
        st.info("No experiment output exists yet. Run a local CLI experiment after validating the cohort.")


if __name__ == "__main__":
    main()
