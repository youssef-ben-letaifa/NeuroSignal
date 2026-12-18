"""Generate scientific, mathematical, and diagnostic figures for NeuroSignal."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mne
import numpy as np
from matplotlib import patches
from PIL import Image
from sklearn.metrics import auc, precision_recall_curve, roc_curve

from neurosignal.data.edf import (
    eeg_channel_indices,
    is_scalp_eeg_channel,
    open_mne_raw,
    read_edf_metadata,
)
from neurosignal.preprocessing import PreprocessingConfig, preprocess_raw
from neurosignal.transforms import power_spectral_density

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_ROOT = PROJECT_ROOT / "data" / "raw" / "chbmit_subset"
EXPERIMENTS_DIR = PROJECT_ROOT / "data" / "experiments"
FIGURES_DIR = PROJECT_ROOT / "paper" / "figures"
ASSETS_DIR = FIGURES_DIR / "assets"

# Approximate 2D normalized 10-20 scalp coordinates (x, y) inside unit circle
ELECTRODES_2D: dict[str, tuple[float, float]] = {
    "FP1": (-0.31, 0.86),
    "FP2": (0.31, 0.86),
    "F7": (-0.72, 0.50),
    "F3": (-0.36, 0.48),
    "FZ": (0.0, 0.48),
    "F4": (0.36, 0.48),
    "F8": (0.72, 0.50),
    "FT9": (-0.90, 0.18),
    "T7": (-0.88, 0.0),
    "C3": (-0.42, 0.0),
    "CZ": (0.0, 0.0),
    "C4": (0.42, 0.0),
    "T8": (0.88, 0.0),
    "FT10": (0.90, 0.18),
    "P7": (-0.72, -0.50),
    "P3": (-0.36, -0.48),
    "PZ": (0.0, -0.48),
    "P4": (0.36, -0.48),
    "P8": (0.72, -0.50),
    "O1": (-0.31, -0.86),
    "O2": (0.31, -0.86),
}

BIPOLAR_CHAINS: list[tuple[str, str, str]] = [
    ("FP1", "F7", "#1f77b4"),
    ("F7", "T7", "#1f77b4"),
    ("T7", "P7", "#1f77b4"),
    ("P7", "O1", "#1f77b4"),
    ("FP1", "F3", "#2ca02c"),
    ("F3", "C3", "#2ca02c"),
    ("C3", "P3", "#2ca02c"),
    ("P3", "O1", "#2ca02c"),
    ("FZ", "CZ", "#9467bd"),
    ("CZ", "PZ", "#9467bd"),
    ("FP2", "F4", "#d62728"),
    ("F4", "C4", "#d62728"),
    ("C4", "P4", "#d62728"),
    ("P4", "O2", "#d62728"),
    ("FP2", "F8", "#ff7f0e"),
    ("F8", "T8", "#ff7f0e"),
    ("T8", "P8", "#ff7f0e"),
    ("P8", "O2", "#ff7f0e"),
    ("T7", "FT9", "#8c564b"),
    ("FT9", "FT10", "#8c564b"),
    ("FT10", "T8", "#8c564b"),
]


def _latest_runs() -> dict[str, tuple[Path, dict[str, Any]]]:
    latest: dict[str, tuple[Path, dict[str, Any]]] = {}
    for report_path in EXPERIMENTS_DIR.glob("*/experiment.json"):
        report = json.loads(report_path.read_text(encoding="utf-8"))
        category = report_path.parent.name.split("_", maxsplit=1)[0]
        cur = latest.get(category)
        if cur is None or report_path.parent.name > cur[0].name:
            latest[category] = (report_path.parent, report)
    return latest


def plot_montage_and_signal_phenomena(out_path: Path) -> Path:
    fig = plt.figure(figsize=(13.5, 6.8), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.05, 1.35], height_ratios=[1.25, 1.0])
    ax_head = fig.add_subplot(gs[:, 0])
    ax_wave = fig.add_subplot(gs[0, 1])
    ax_chan = fig.add_subplot(gs[1, 1])

    # Panel A: Realistic anatomical top-down head with 10-20 bipolar montage overlay
    head_asset = ASSETS_DIR / "anatomical_head_topdown.png"
    if head_asset.is_file():
        head_img = np.asarray(Image.open(head_asset).convert("RGB"))
        ax_head.imshow(head_img, extent=[-1.0, 1.0, -1.0, 1.0], zorder=0)
        sx, sy, y_off = 0.50, 0.59, -0.09
    else:
        head = patches.Circle((0, 0), 1.0, fill=False, edgecolor="#222222", linewidth=1.8)
        ax_head.add_patch(head)
        ax_head.plot([-0.10, 0.0, 0.10], [1.0, 1.12, 1.0], color="#222222", linewidth=1.6)
        ax_head.plot([-1.0, -1.07, -1.0], [0.12, 0.0, -0.12], color="#222222", linewidth=1.4)
        ax_head.plot([1.0, 1.07, 1.0], [0.12, 0.0, -0.12], color="#222222", linewidth=1.4)
        sx, sy, y_off = 1.0, 1.0, 0.0

    def _map_xy(pt: tuple[float, float]) -> tuple[float, float]:
        return pt[0] * sx, y_off + pt[1] * sy

    for a, b, color in BIPOLAR_CHAINS:
        xa, ya = _map_xy(ELECTRODES_2D[a])
        xb, yb = _map_xy(ELECTRODES_2D[b])
        ax_head.annotate(
            "",
            xy=(xb, yb),
            xytext=(xa, ya),
            arrowprops={"arrowstyle": "->", "color": color, "lw": 1.6, "shrinkA": 8, "shrinkB": 8, "alpha": 0.92},
            zorder=4,
        )
    for name, raw_pt in ELECTRODES_2D.items():
        x, y = _map_xy(raw_pt)
        ax_head.scatter(x, y, s=165, color="#ffffff", edgecolor="#1a1a1a", zorder=5, linewidth=1.2, alpha=0.95)
        ax_head.text(x, y, name, ha="center", va="center", fontsize=6.0, fontweight="bold", zorder=6)

    if head_asset.is_file():
        ax_head.set_xlim(-0.72, 0.72)
        ax_head.set_ylim(-0.82, 0.80)
        caption_y = -0.78
    else:
        ax_head.set_xlim(-1.18, 1.18)
        ax_head.set_ylim(-1.12, 1.22)
        caption_y = -1.08
    ax_head.set_aspect("equal")
    ax_head.axis("off")
    ax_head.set_title("A. CHB-MIT 10-20 longitudinal bipolar montage ($V_{A-B}=V_A-V_B$)", fontsize=10.5)
    ax_head.text(
        0.0, caption_y,
        "Blue/orange: temporal chains | Green/red: parasagittal | Purple: midline | Brown: basal",
        ha="center", va="center", fontsize=7.6, color="#222222",
        bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none", "pad": 1.5},
    )

    # Panel B: Real CHB-MIT signal morphology comparison + '.' dummy artifact
    segments = [
        ("chb02/chb02_16.edf", 132.0, 8.0, 0, "chb02_16 ictal (FP1-F7)", "#d62728"),
        ("chb16/chb16_17.edf", 1692.0, 8.0, 0, "chb16_17 brief 6s seizure", "#ff7f0e"),
        ("chb18/chb18_01.edf", 100.0, 8.0, 0, "chb18_01 unannotated bg", "#1f77b4"),
        ("chb18/chb18_29.edf", 3477.0, 8.0, 4, "chb18_29 '.' dummy ch (flat 0.195 uV)", "#7f7f7f"),
    ]
    spacing = 240.0
    for idx, (rel, t0, dur, ch_idx, label, color) in enumerate(segments):
        raw = open_mne_raw(RAW_ROOT / rel, preload=True)
        sfreq = float(raw.info["sfreq"])
        s0, s1 = round(t0 * sfreq), round((t0 + dur) * sfreq)
        if idx < 3:
            picks = eeg_channel_indices(read_edf_metadata(RAW_ROOT / rel))
            filt = preprocess_raw(raw, picks, PreprocessingConfig())
            sig = filt.get_data(picks=[picks[ch_idx]], start=s0, stop=s1)[0] * 1e6
        else:
            sig = raw.get_data(picks=[ch_idx], start=s0, stop=s1)[0] * 1e6
        sig_plot = np.clip(sig - np.mean(sig), -110, 110) + idx * spacing
        times = np.arange(sig.size) / sfreq
        ax_wave.plot(times, sig_plot, linewidth=0.75, color=color)
        ax_wave.text(0.08, idx * spacing + 50, label, fontsize=8, color=color, fontweight="bold",
                     bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none", "pad": 1.0})
    ax_wave.set_xlim(0, 8.0)
    ax_wave.set_ylim(-140, 3 * spacing + 145)
    ax_wave.set_yticks([0, spacing, 2 * spacing, 3 * spacing])
    ax_wave.set_yticklabels(["Ictal (chb02)", "Brief (chb16)", "Bg (chb18)", "Dummy '.'"])
    ax_wave.set_xlabel("Relative excerpt time (s)")
    ax_wave.set_title("B. Real CHB-MIT morphologies and dummy-channel artifact (256 Hz, uV)", fontsize=10.5)
    ax_wave.grid(alpha=0.25)

    # Panel C: Channel audit across all 20 EDFs
    val_report = json.loads((PROJECT_ROOT / "data" / "reports" / "chbmit_subset_validation.json").read_text(encoding="utf-8"))
    rec_names, active_counts, dummy_dash, dummy_dot = [], [], [], []
    for rec, meta in val_report["edf_metadata"].items():
        chans = meta["channel_names"]
        rec_names.append(Path(rec).stem)
        active_counts.append(sum(1 for c in chans if is_scalp_eeg_channel(c)))
        dummy_dash.append(sum(1 for c in chans if c.strip() == "-"))
        dummy_dot.append(sum(1 for c in chans if c.strip() == "."))
    x = np.arange(len(rec_names))
    ax_chan.bar(x, active_counts, label="Active scalp EEG (18 or 23)", color="#4c78a8")
    ax_chan.bar(x, dummy_dash, bottom=active_counts, label="Dummy '-' placeholders", color="#f58518")
    ax_chan.bar(x, dummy_dot, bottom=np.array(active_counts) + np.array(dummy_dash),
                label="Dummy '.' placeholders (chb18_29)", color="#e45756")
    ax_chan.set_xticks(x, rec_names, rotation=50, ha="right", fontsize=7.2)
    ax_chan.set_ylabel("Stored EDF channels")
    ax_chan.set_ylim(0, 32)
    ax_chan.set_title("C. Per-recording channel inventory across the 20-EDF pilot", fontsize=10.5)
    ax_chan.legend(fontsize=7.5, loc="upper left", ncol=2)
    ax_chan.grid(axis="y", alpha=0.25)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_filtering_and_spectral_physics(out_path: Path) -> Path:
    fig, ((ax_resp, ax_rawfilt), (ax_psd, ax_bands)) = plt.subplots(2, 2, figsize=(13.5, 8.2), constrained_layout=True)

    # Panel A: Exact FIR bandpass + notch frequency response via preprocess_raw on unit impulse
    sfreq = 256.0
    n_imp = int(sfreq * 16)
    impulse = np.zeros((1, n_imp), dtype=np.float64)
    impulse[0, n_imp // 2] = 1.0
    imp_raw = mne.io.RawArray(impulse, mne.create_info(["IMP"], sfreq, ch_types=["eeg"]), verbose="ERROR")
    imp_filt = preprocess_raw(imp_raw, [0], PreprocessingConfig()).get_data()[0]
    w = np.fft.rfftfreq(n_imp, d=1.0 / sfreq)
    h_tot = np.fft.rfft(imp_filt)
    mag_db = 20 * np.log10(np.maximum(np.abs(h_tot), 1e-8))
    ax_resp.plot(w, mag_db, color="#1f77b4", linewidth=1.6, label="Combined 0.5-40 Hz + 60 Hz notch")
    ax_resp.axvline(0.5, color="#2ca02c", linestyle="--", linewidth=0.9, label="HP = 0.5 Hz")
    ax_resp.axvline(40.0, color="#ff7f0e", linestyle="--", linewidth=0.9, label="LP = 40 Hz")
    ax_resp.axvline(60.0, color="#d62728", linestyle=":", linewidth=1.1, label="Notch = 60 Hz")
    ax_resp.set_xlim(0, 80)
    ax_resp.set_ylim(-90, 5)
    ax_resp.set_xlabel("Frequency (Hz)")
    ax_resp.set_ylabel("Magnitude $|H(f)|$ (dB)")
    ax_resp.set_title("A. Zero-phase FIR filter frequency response ($f_s = 256$ Hz)")
    ax_resp.legend(fontsize=7.5, loc="lower left")
    ax_resp.grid(alpha=0.25)

    # Panel B: Raw vs filtered chb02_16 onset excerpt
    edf_path = RAW_ROOT / "chb02" / "chb02_16.edf"
    raw = open_mne_raw(edf_path, preload=True)
    picks = eeg_channel_indices(read_edf_metadata(edf_path))
    filt = preprocess_raw(raw, picks, PreprocessingConfig())
    s0, s1 = round(122.0 * sfreq), round(142.0 * sfreq)
    raw_seg = raw.get_data(picks=[picks[0]], start=s0, stop=s1)[0] * 1e6
    filt_seg = filt.get_data(picks=[picks[0]], start=s0, stop=s1)[0] * 1e6
    t = np.arange(raw_seg.size) / sfreq + 122.0
    ax_rawfilt.plot(t, raw_seg - np.median(raw_seg), color="#999999", linewidth=0.75, alpha=0.85, label="Raw (mean-centered)")
    ax_rawfilt.plot(t, filt_seg, color="#1f77b4", linewidth=0.9, label="Filtered (0.5-40 Hz + 60 Hz notch)")
    ax_rawfilt.axvspan(130.0, 142.0, color="#d62728", alpha=0.18, label="Annotated seizure (>=130 s)")
    ax_rawfilt.set_xlim(122.0, 142.0)
    ax_rawfilt.set_xlabel("Time from EDF start (s)")
    ax_rawfilt.set_ylabel("Amplitude (uV)")
    ax_rawfilt.set_title("B. Raw vs filtered FP1-F7 at seizure onset (chb02/chb02_16.edf)")
    ax_rawfilt.legend(fontsize=7.5, loc="upper left")
    ax_rawfilt.grid(alpha=0.25)

    # Panel C: Welch PSD with canonical EEG bands shaded
    bg_sig = filt.get_data(picks=[picks[0]], start=round(20.0 * sfreq), stop=round(110.0 * sfreq))[0] * 1e6
    sz_sig = filt.get_data(picks=[picks[0]], start=round(130.0 * sfreq), stop=round(212.0 * sfreq))[0] * 1e6
    f_bg, p_bg = power_spectral_density(bg_sig, sfreq)
    f_sz, p_sz = power_spectral_density(sz_sig, sfreq)
    band_colors = [("delta", 0.5, 4.0, "#4c78a8"), ("theta", 4.0, 8.0, "#72b7b2"),
                   ("alpha", 8.0, 13.0, "#54a24b"), ("beta", 13.0, 30.0, "#eeca3b"),
                   ("gamma", 30.0, 40.0, "#f58518")]
    for bname, blo, bhi, col in band_colors:
        ax_psd.axvspan(blo, bhi, color=col, alpha=0.16, label=f"{bname} ({blo:g}-{bhi:g} Hz)")
    ax_psd.semilogy(f_bg, p_bg + 1e-12, color="#333333", linewidth=1.2, label="Background (20-110 s)")
    ax_psd.semilogy(f_sz, p_sz + 1e-12, color="#d62728", linewidth=1.4, label="Ictal (130-212 s)")
    ax_psd.set_xlim(0, 45)
    ax_psd.set_xlabel("Frequency (Hz)")
    ax_psd.set_ylabel("Welch PSD ($\\mu\\mathrm{V}^2/\\mathrm{Hz}$)")
    ax_psd.set_title("C. Spectral density shift across canonical EEG bands (FP1-F7)")
    ax_psd.legend(fontsize=7.0, loc="upper right", ncol=2)
    ax_psd.grid(alpha=0.25)

    # Panel D: Band-power distributions across all 6,380 windows from classical run
    classical_dir = _latest_runs()["classical"][0]
    with (classical_dir / "window_features.csv").open("r", encoding="utf-8", newline="") as handle:
        feat_rows = list(csv.DictReader(handle))
    bands = ["delta", "theta", "alpha", "beta", "gamma"]
    pos_means, neg_means, pos_iqr, neg_iqr = [], [], [], []
    for band in bands:
        col = f"mean_log_power_{band}"
        pos_vals = [float(r[col]) for r in feat_rows if r["label_name"] == "seizure"]
        neg_vals = [float(r[col]) for r in feat_rows if r["label_name"] == "background_unannotated"]
        pos_means.append(np.median(pos_vals))
        neg_means.append(np.median(neg_vals))
        pos_iqr.append((np.percentile(pos_vals, 75) - np.percentile(pos_vals, 25)) / 2)
        neg_iqr.append((np.percentile(neg_vals, 75) - np.percentile(neg_vals, 25)) / 2)
    xb = np.arange(len(bands))
    ax_bands.errorbar(xb - 0.14, neg_means, yerr=neg_iqr, fmt="o", capsize=4, color="#4c78a8",
                      label="Unannotated bg (n=6,282)")
    ax_bands.errorbar(xb + 0.14, pos_means, yerr=pos_iqr, fmt="s", capsize=4, color="#e45756",
                      label="Seizure windows (n=66)")
    ax_bands.set_xticks(xb, [f"{b}" for b in bands])
    ax_bands.set_xlabel("EEG frequency band")
    ax_bands.set_ylabel("Channel-mean $\\log P_{\\mathrm{band}}$ (median +/- IQR/2)")
    ax_bands.set_title("D. Cohort-wide band power separation across 20 CHB-MIT EDFs")
    ax_bands.legend(fontsize=8)
    ax_bands.grid(alpha=0.25)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_windowing_and_event_matching(out_path: Path) -> Path:
    fig, (ax_win, ax_ev) = plt.subplots(2, 1, figsize=(13.2, 6.4), constrained_layout=True)

    # Panel A: 12-second windowing, 50% overlap, 5s guard, uncovered tail
    ax_win.axvspan(27.0, 41.0, color="#e45756", alpha=0.25, label="Annotated seizure [27 s, 41 s]")
    ax_win.axvspan(22.0, 27.0, color="#f58518", alpha=0.14, label="5 s pre/post guard zone")
    ax_win.axvspan(41.0, 46.0, color="#f58518", alpha=0.14)
    windows = [
        (0, 12, "background\n(y=0)", "#72b7b2"),
        (12, 24, "guard\n(y=None)", "#f58518"),
        (24, 36, "seizure\n(75% >= 50%, y=1)", "#e45756"),
        (36, 48, "boundary\n(42% < 50%, y=None)", "#b279a2"),
        (48, 60, "background\n(y=0)", "#72b7b2"),
        (60, 67, "tail\n(excluded)", "#bab0ac"),
    ]
    for s, e, txt, col in windows:
        rect = patches.FancyBboxPatch((s + 0.15, 0.25), (e - s) - 0.3, 0.5,
                                      boxstyle="round,pad=0.05", facecolor=col, alpha=0.72, edgecolor="#222222", lw=1.0)
        ax_win.add_patch(rect)
        ax_win.text((s + e) / 2, 0.5, txt, ha="center", va="center", fontsize=8.0, color="#111111", fontweight="bold")
    ax_win.set_xlim(-1, 68)
    ax_win.set_ylim(0, 1.05)
    ax_win.set_yticks([])
    ax_win.set_xticks([0, 12, 22, 24, 27, 36, 41, 46, 48, 60, 67])
    ax_win.set_xlabel("Recording time (s)")
    ax_win.set_title("A. Non-overlapping 12 s (3,072-sample) window labeling and guard-zone policy")
    ax_win.legend(fontsize=8, loc="upper right", ncol=2)

    # Panel B: Event merging, alarm availability latency, Hungarian matching, guard-only exclusion
    ax_ev.axvspan(100, 130, color="#e45756", alpha=0.22, label="Reference seizure $e_1$ [100, 130]")
    ax_ev.axvspan(195, 220, color="#bab0ac", alpha=0.25, label="Unlabeled guard/tail (outside FA denom.)")
    pred_blocks = [
        (36, 48, "#1f77b4", "False alarm\n(bg overlap)"),
        (96, 108, "#2ca02c", "Win $p\\geq\\tau$"),
        (120, 132, "#2ca02c", "Merged across\n12 s gap"),
        (200, 212, "#999999", "Guard-only\n(excluded)"),
    ]
    for s, e, col, lbl in pred_blocks:
        ax_ev.add_patch(patches.Rectangle((s, 0.48), e - s, 0.25, facecolor=col, alpha=0.78, edgecolor="#222"))
        ax_ev.text((s + e) / 2, 0.605, lbl, ha="center", va="center", fontsize=7.5, color="white", fontweight="bold")
    # Merged bracket for [96, 132]
    ax_ev.plot([96, 132], [0.80, 0.80], color="#2ca02c", lw=2.2)
    ax_ev.text(114, 0.86, "Merged candidate event $\\hat{e}_1=[96,132]$ (matches $e_1$ via max-overlap)",
               ha="center", va="bottom", fontsize=8.3, color="#1f6f1f", fontweight="bold")
    ax_ev.annotate(
        "Alarm available at $t_{\\mathrm{stop}}=108$ s\nLatency $\\Delta t = 108 - 100 = +8$ s",
        xy=(108, 0.48), xytext=(126, 0.16),
        arrowprops={"arrowstyle": "->", "color": "#111", "lw": 1.2},
        fontsize=8.2, bbox={"boxstyle": "round,pad=0.25", "facecolor": "#fffbe6", "edgecolor": "#d4b106"},
    )
    ax_ev.set_xlim(20, 230)
    ax_ev.set_ylim(0, 1.05)
    ax_ev.set_yticks([])
    ax_ev.set_xlabel("Continuous inference timeline (s)")
    ax_ev.set_title("B. Continuous window-to-event merging (gap <= 12 s), alarm latency, and false-alarm eligibility")
    ax_ev.legend(fontsize=8, loc="upper left")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_model_architectures_diagram(out_path: Path) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 6.2), constrained_layout=True)
    columns = [
        (
            "A. Classical Feature Baseline\n(31 trainable parameters)",
            "#4c78a8",
            [
                ("Input Window $X$", "$(C_r, 3072)$ in $\\mu$V\n($C_r \\in \\{18, 23\\}$ active ch)", "#eef4fa"),
                ("Per-Channel Features", "5 time: log RMS, log PTP,\nline length, skew, kurtosis\n5 Welch PSD bands ($\\delta..\\gamma$)", "#dce8f5"),
                ("Channel Aggregation", "mean, std, median across $C_r$\n$\\rightarrow x_{\\mathrm{feat}} \\in \\mathbb{R}^{30}$", "#c6dbf0"),
                ("Train-Only Scaler", "$z = (x - \\mu_{\\mathrm{tr}}) / \\sigma_{\\mathrm{tr}}$", "#b3d1ec"),
                ("Class-Weighted LogReg", "$p = \\sigma(w^\\top z + b)$\n$\\mathrm{max\\_iter}=2000$, liblinear", "#9ec5e8"),
            ],
        ),
        (
            "B. CompactEEGCNN Baseline\n(3,969 trainable parameters)",
            "#f58518",
            [
                ("Padded Input $X$", "$(B, 23, 3072)$ scaled $/ 100\\,\\mu$V\nZero-padded where $C_r < 23$", "#fff5eb"),
                ("Channel-Shared Conv1D", "Conv1D(1->16, k=63) + BN + GELU\n+ AvgPool1D(4) [$\\rightarrow 768$ steps]", "#ffe6cc"),
                ("Depthwise-Separable", "DWConv(16, k=15) + PWConv(16->32)\n+ BN + GELU + AdaptiveAvgPool(1)", "#ffd7ad"),
                ("Masked Channel Pool", "Valid mask $m = (\\|X_c\\|_\\infty > 0)$\nConcat[masked mean, masked max] $\\in \\mathbb{R}^{64}$", "#ffc78e"),
                ("MLP + Weighted BCE", "Linear(64->32)->GELU->Drop(0.2)->1\nAdamW, val AP early stop (ep 1)", "#ffb66e"),
            ],
        ),
        (
            "C. Frozen EpiNT + Linear Probe\n(19.2M frozen + 513 trainable)",
            "#54a24b",
            [
                ("Padded Input + Mask", "$(B, 23, 3072)$ in $\\mu$V + ch_mask\nPinned rev 2cac9ae0", "#eef8ed"),
                ("Frozen EpiNT Encoder", "Channel-independent Transformer\nFreq-domain quantization pretrain\nAll weights requires_grad=False", "#d8eed6"),
                ("Masked Pooled Embed", "return_features=True\n$\\rightarrow e \\in \\mathbb{R}^{512}$ (CPU: 211.9 s)", "#c2e4bf"),
                ("Train-Only Scaler", "$z = (e - \\mu_{\\mathrm{tr}}) / \\sigma_{\\mathrm{tr}}$\nFit on 6 train cases only", "#ace0a8"),
                ("Class-Weighted LogReg", "$p = \\sigma(w^\\top z + b)$\nUpstream random head discarded", "#95d390"),
            ],
        ),
    ]
    for ax, (title, border_col, blocks) in zip(axes, columns, strict=True):
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 11)
        ax.axis("off")
        ax.set_title(title, fontsize=10.2, fontweight="bold", color=border_col)
        y_positions = [8.9, 6.9, 4.9, 2.9, 0.9]
        for idx, (y, (head, body, fill)) in enumerate(zip(y_positions, blocks, strict=True)):
            box = patches.FancyBboxPatch(
                (0.5, y), 9.0, 1.5, boxstyle="round,pad=0.15",
                facecolor=fill, edgecolor=border_col, linewidth=1.4,
            )
            ax.add_patch(box)
            ax.text(5.0, y + 1.12, head, ha="center", va="center", fontsize=8.8, fontweight="bold", color="#1a1a1a")
            ax.text(5.0, y + 0.52, body, ha="center", va="center", fontsize=7.6, color="#222222")
            if idx < len(y_positions) - 1:
                ax.annotate("", xy=(5.0, y_positions[idx + 1] + 1.68), xytext=(5.0, y - 0.16),
                            arrowprops={"arrowstyle": "->", "color": border_col, "lw": 1.6})

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_validation_threshold_and_curves(out_path: Path) -> Path:
    runs = _latest_runs()
    colors = {"classical": "#1f77b4", "compact": "#ff7f0e", "epint": "#2ca02c"}
    fig, (ax_thr, ax_roc, ax_pr) = plt.subplots(1, 3, figsize=(14.0, 4.4), constrained_layout=True)
    ax_fa = ax_thr.twinx()

    for cat in ("classical", "compact", "epint"):
        run_dir, report = runs[cat]
        col = colors[cat]
        grid = report["threshold_selection"]["validation_grid"]
        thrs = [g["threshold"] for g in grid]
        f1s = [g["event_f1"] for g in grid]
        fas = [g["false_alarms_per_hour"] for g in grid]
        sel_thr = float(report["threshold_selection"]["threshold"])
        ax_thr.plot(thrs, f1s, color=col, linewidth=1.6, label=f"{cat} F1 (thr={sel_thr:g})")
        ax_fa.plot(thrs, fas, color=col, linewidth=1.0, linestyle="--", alpha=0.65)
        sel_pt = next(g for g in grid if abs(g["threshold"] - sel_thr) < 1e-6)
        ax_thr.scatter([sel_thr], [sel_pt["event_f1"]], color=col, s=45, zorder=5)

        with (run_dir / "test_predictions.csv").open("r", encoding="utf-8", newline="") as handle:
            rows = [r for r in csv.DictReader(handle) if r.get("label") not in (None, "", "None")]
        y_true = np.asarray([int(float(r["label"])) for r in rows], dtype=np.int64)
        y_score = np.asarray([float(r["score"]) for r in rows], dtype=np.float64)
        fpr, tpr, _ = roc_curve(y_true, y_score)
        roc_auc = auc(fpr, tpr)
        ax_roc.plot(fpr, tpr, color=col, linewidth=1.6, label=f"{cat} (AUROC={roc_auc:.3f})")

        prec, rec, _ = precision_recall_curve(y_true, y_score)
        ap = report["test_metrics"]["window_average_precision"]
        ax_pr.plot(rec, prec, color=col, linewidth=1.6, label=f"{cat} (AP={ap:.3f})")

    ax_thr.set_xlabel("Probability threshold $\\tau$")
    ax_thr.set_ylabel("Validation Event F1 (solid)")
    ax_fa.set_ylabel("Validation FA/h (dashed)")
    ax_thr.set_ylim(-0.02, 0.58)
    ax_thr.set_title("A. Validation threshold sweep")
    ax_thr.legend(fontsize=7.5, loc="upper right")
    ax_thr.grid(alpha=0.25)

    ax_roc.plot([0, 1], [0, 1], color="#888888", linestyle=":", linewidth=1.0, label="Chance (0.500)")
    ax_roc.set_xlabel("False positive rate")
    ax_roc.set_ylabel("True positive rate")
    ax_roc.set_title("B. Held-out window ROC (1,190 labeled)")
    ax_roc.legend(fontsize=7.5, loc="lower right")
    ax_roc.grid(alpha=0.25)

    prevalence = 8.0 / 1190.0
    ax_pr.axhline(prevalence, color="#888888", linestyle=":", linewidth=1.0, label=f"Prevalence ({prevalence:.4f})")
    ax_pr.set_xlabel("Window recall")
    ax_pr.set_ylabel("Window precision")
    ax_pr.set_ylim(-0.02, 0.55)
    ax_pr.set_title("C. Held-out window Precision-Recall")
    ax_pr.legend(fontsize=7.5, loc="upper right")
    ax_pr.grid(alpha=0.25)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_feature_separability_and_failure_cases(out_path: Path) -> Path:
    runs = _latest_runs()
    classical_dir = runs["classical"][0]
    with (classical_dir / "window_features.csv").open("r", encoding="utf-8", newline="") as handle:
        feat_rows = list(csv.DictReader(handle))

    fig = plt.figure(figsize=(13.5, 6.8), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.1, 1.2])
    ax_feat = fig.add_subplot(gs[:, 0])
    ax_brief = fig.add_subplot(gs[0, 1])
    ax_zoom18 = fig.add_subplot(gs[1, 1])

    groups = [
        ("Train bg", lambda r: r["split"] == "train" and r["label_name"] == "background_unannotated", "#a6cee3", "o", 10, 0.28),
        ("Train seizure", lambda r: r["split"] == "train" and r["label_name"] == "seizure", "#e31a1c", "^", 40, 0.85),
        ("Test chb16_17 sz", lambda r: r["record_id"] == "chb16/chb16_17.edf" and r["label_name"] == "seizure", "#ff7f00", "s", 65, 0.95),
        ("Test chb18_29 sz", lambda r: r["record_id"] == "chb18/chb18_29.edf" and r["label_name"] == "seizure", "#6a3d9a", "D", 75, 0.98),
        ("Test chb18_29 bg", lambda r: r["record_id"] == "chb18/chb18_29.edf" and r["label_name"] == "background_unannotated", "#cab2d6", ".", 12, 0.45),
    ]
    for label, pred, col, marker, size, alpha in groups:
        sub = [r for r in feat_rows if pred(r)]
        xs = [float(r["mean_log_rms"]) for r in sub]
        ys = [float(r["mean_line_length"]) for r in sub]
        ax_feat.scatter(xs, ys, c=col, marker=marker, s=size, alpha=alpha, label=f"{label} (n={len(sub)})")
    ax_feat.set_xlabel("Channel-mean $\\log(\\mathrm{RMS})$")
    ax_feat.set_ylabel("Channel-mean line length ($\\mu\\mathrm{V}/\\mathrm{sample}$)")
    ax_feat.set_title("A. Cross-patient feature domain shift (chb18_29 vs train)")
    ax_feat.legend(fontsize=7.6, loc="upper left")
    ax_feat.grid(alpha=0.25)

    # Panel B: Brief 6s seizure in chb16_17 inside 12s windows
    raw16 = open_mne_raw(RAW_ROOT / "chb16" / "chb16_17.edf", preload=True)
    picks16 = eeg_channel_indices(read_edf_metadata(RAW_ROOT / "chb16" / "chb16_17.edf"))
    filt16 = preprocess_raw(raw16, picks16, PreprocessingConfig())
    sfreq = float(filt16.info["sfreq"])
    s0, s1 = round(1680.0 * sfreq), round(1716.0 * sfreq)
    sig16 = filt16.get_data(picks=[picks16[0]], start=s0, stop=s1)[0] * 1e6
    t16 = np.arange(sig16.size) / sfreq + 1680.0
    ax_brief.plot(t16, sig16, color="#1f77b4", linewidth=0.75)
    ax_brief.axvspan(1694.0, 1700.0, color="#e45756", alpha=0.28, label="6 s annotated seizure (1694-1700 s)")
    for w_start, w_lbl in [(1680, "bg"), (1692, "seizure\n(50% overlap)"), (1704, "guard")]:
        ax_brief.axvline(w_start, color="#444444", linestyle="--", linewidth=0.8)
        ax_brief.text(w_start + 6, np.max(sig16) * 0.85, w_lbl, ha="center", va="top", fontsize=7.6,
                      bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none"})
    ax_brief.set_xlim(1680, 1716)
    ax_brief.set_xlabel("Time from EDF start (s)")
    ax_brief.set_ylabel("FP1-F7 (uV)")
    ax_brief.set_title("B. Brief 6 s seizure dilution inside fixed 12 s windows (chb16/chb16_17.edf)")
    ax_brief.legend(fontsize=7.6, loc="lower left")
    ax_brief.grid(alpha=0.25)

    # Panel C: Zoomed probability comparison around chb18_29 onset (3477-3527 s)
    colors = {"classical": "#1f77b4", "compact": "#ff7f0e", "epint": "#2ca02c"}
    for cat in ("classical", "compact", "epint"):
        run_dir = runs[cat][0]
        with (run_dir / "test_predictions.csv").open("r", encoding="utf-8", newline="") as handle:
            rows = [
                r for r in csv.DictReader(handle)
                if r.get("record_id") == "chb18/chb18_29.edf" and 3300.0 <= float(r["stop_sec"]) <= 3600.0
            ]
        rows.sort(key=lambda r: float(r["stop_sec"]))
        ax_zoom18.plot(
            [float(r["stop_sec"]) for r in rows],
            [float(r["score"]) for r in rows],
            marker="o", markersize=3, linewidth=1.3, color=colors[cat], label=cat,
        )
    ax_zoom18.axvspan(3477.0, 3527.0, color="#e45756", alpha=0.22, label="Seizure (3477-3527 s)")
    ax_zoom18.set_xlim(3300, 3600)
    ax_zoom18.set_ylim(-0.04, 1.05)
    ax_zoom18.set_xlabel("Window stop time (s)")
    ax_zoom18.set_ylabel("Predicted $P(\\mathrm{seizure})$")
    ax_zoom18.set_title("C. Failure modes around chb18_29 onset: miscalibration vs saturation vs FA spikes")
    ax_zoom18.legend(fontsize=7.5, loc="lower left", ncol=2)
    ax_zoom18.grid(alpha=0.25)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_neurobiology_and_acquisition(out_path: Path) -> Path:
    vol_path = ASSETS_DIR / "volume_conduction_base.png"
    hw_path = ASSETS_DIR / "eeg_hardware_base.png"
    if not vol_path.is_file() or not hw_path.is_file():
        raise FileNotFoundError("Missing anatomical/hardware base assets under paper/figures/assets/")
    vol_img = np.asarray(Image.open(vol_path).convert("RGB"))
    hw_img = np.asarray(Image.open(hw_path).convert("RGB"))

    fig, (ax_vol, ax_hw) = plt.subplots(1, 2, figsize=(13.8, 5.4), constrained_layout=True)

    ax_vol.imshow(vol_img)
    ax_vol.axis("off")
    ax_vol.set_title("A. Cortical volume conduction & differential bipolar derivation", fontsize=10.5, pad=10)
    vh, vw = vol_img.shape[:2]
    vol_callouts = [
        ("Differential amplifier\n$V_{A-B} = V_A - V_B$", (0.58 * vw, 0.17 * vh), (0.08 * vw, 0.10 * vh)),
        ("Scalp gold-cup\nelectrodes + gel", (0.31 * vw, 0.50 * vh), (0.03 * vw, 0.30 * vh)),
        ("Skull diploë\n(spatial smoothing)", (0.87 * vw, 0.65 * vh), (0.69 * vw, 0.38 * vh)),
        ("Meninges & CSF", (0.18 * vw, 0.72 * vh), (0.02 * vw, 0.52 * vh)),
        ("Cortical pyramidal\nneuronal dipole", (0.52 * vw, 0.71 * vh), (0.58 * vw, 0.90 * vh)),
    ]
    for txt, xy, xytext in vol_callouts:
        ax_vol.annotate(
            txt, xy=xy, xytext=xytext, fontsize=7.6, fontweight="bold", color="#1a1a1a",
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "alpha": 0.92, "edgecolor": "#888888"},
            arrowprops={"arrowstyle": "->", "color": "#222222", "lw": 1.2},
        )

    hh, hw = hw_img.shape[:2]
    # Pad hw_img top/bottom lightly with white so both panels share a 4:3 aspect ratio and aligned titles
    target_h = round(hw * (vh / vw))
    if target_h > hh:
        pad_top = (target_h - hh) // 2
        pad_bot = target_h - hh - pad_top
        hw_img = np.pad(hw_img, ((pad_top, pad_bot), (0, 0), (0, 0)), constant_values=255)
    else:
        pad_top = 0
    hh, hw = hw_img.shape[:2]
    ax_hw.imshow(hw_img)
    ax_hw.axis("off")
    ax_hw.set_title("B. Clinical 10-20 scalp EEG cap, shielded leads & 256 Hz ADC", fontsize=10.5, pad=10)
    hw_callouts = [
        ("10-20 electrode cap\n(18 or 23 active bipolar pairs)", (0.28 * hw, pad_top + 0.24 * (hh - 2 * pad_top)), (0.44 * hw, 0.12 * hh)),
        ("Multi-channel\nlead bundle", (0.47 * hw, pad_top + 0.75 * (hh - 2 * pad_top)), (0.36 * hw, 0.89 * hh)),
        ("Headbox, differential amp\n& 16-bit ADC (256 Hz, uV)", (0.72 * hw, pad_top + 0.56 * (hh - 2 * pad_top)), (0.54 * hw, 0.34 * hh)),
    ]
    for txt, xy, xytext in hw_callouts:
        ax_hw.annotate(
            txt, xy=xy, xytext=xytext, fontsize=7.6, fontweight="bold", color="#1a1a1a",
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "alpha": 0.92, "edgecolor": "#888888"},
            arrowprops={"arrowstyle": "->", "color": "#222222", "lw": 1.2},
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def generate_all() -> dict[str, Path]:
    return {
        "neurobiology_and_acquisition": plot_neurobiology_and_acquisition(
            FIGURES_DIR / "neurobiology_and_acquisition.png"
        ),
        "montage_and_signal_phenomena": plot_montage_and_signal_phenomena(
            FIGURES_DIR / "montage_and_signal_phenomena.png"
        ),
        "filtering_and_spectral_physics": plot_filtering_and_spectral_physics(
            FIGURES_DIR / "filtering_and_spectral_physics.png"
        ),
        "windowing_and_event_matching": plot_windowing_and_event_matching(
            FIGURES_DIR / "windowing_and_event_matching.png"
        ),
        "model_architectures_diagram": plot_model_architectures_diagram(
            FIGURES_DIR / "model_architectures_diagram.png"
        ),
        "validation_threshold_and_curves": plot_validation_threshold_and_curves(
            FIGURES_DIR / "validation_threshold_and_curves.png"
        ),
        "feature_separability_and_failure_cases": plot_feature_separability_and_failure_cases(
            FIGURES_DIR / "feature_separability_and_failure_cases.png"
        ),
    }


if __name__ == "__main__":
    for name, path in generate_all().items():
        print(f"{name}: {path.relative_to(PROJECT_ROOT).as_posix()}")
