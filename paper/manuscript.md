# Patient-Independent EEG Seizure-Event Detection with Pretrained Epilepsy Representations: A Reproducible Signal-Processing and Evaluation Pilot

**Pilot manuscript — reports an exploratory 10-case CHB-MIT software and evaluation pilot; not ready for clinical or generalizable benchmark submission without cohort expansion.**

## Abstract

Background. Patient-independent seizure-event detection from scalp EEG faces montage heterogeneity, severe class imbalance, inter-patient amplitude shifts, and evaluation pitfalls when window-level metrics hide continuous alarm behavior.

Objective. To build a reproducible, local-first Python pipeline and evaluate a classical spectral/time-domain baseline, a compact temporal CNN (`CompactEEGCNN`), and a frozen pretrained `EpiNT` representation on continuous CHB-MIT recordings using patient-disjoint splits and event-level metrics.

Methods. Ten CHB-MIT v1.0.0 cases (20 EDF recordings, 18 annotated seizure intervals, 59 total files occupying `972,286,747` bytes or `0.9055` GiB under a `2` GiB cap) were selected and split before windowing into six training cases, two validation cases, and two held-out test cases. After excluding non-alphanumeric dummy channels (`-` and `.`) and filtering (`0.5–40 Hz` zero-phase FIR, `60 Hz` notch at `256 Hz`), `6,380` non-overlapping 12-second windows (`3,072` samples) were extracted. Downstream models were fit on training cases only, thresholds were chosen on validation event F1, and held-out test recordings were scored continuously with a `12 s` merge gap.

Results. On the five held-out seizure events across two test cases (`3.940` analyzable background hours), the classical logistic-regression baseline (`threshold=0.10`) matched `2/5` events (event sensitivity `0.400`, precision `0.118`, F1 `0.182`, `3.807` false alarms/hour, mean latency `11.5 s`, `2.2%` alarmed windows, window AUROC `0.917`, window AP `0.064`). `CompactEEGCNN` (`threshold=0.35`, early-stopped at epoch 1) matched `2/5` events (`0.400` sensitivity, `0.444` F1, `0.508` FA/h) only by alarming `100.0%` of all test windows (`mean latency -1840.0 s`), yielding a degenerate whole-recording alarm. Frozen `EpiNT` (`threshold=0.70`) matched `1/5` events (`0.200` sensitivity, `0.014` precision, `0.027` F1, `17.259` FA/h, `12.8%` alarmed windows, window AUROC `0.577`, window AP `0.010`).

Conclusions. On this capped 10-case pilot, none of the three evaluated detectors achieves clinically useful sensitivity with acceptable false-alarm rates. The pilot establishes two concrete methodological results: (1) unannotated dummy channel placeholders such as `.` in `chb18/chb18_29.edf` can silently corrupt channel-aggregated and multi-channel features if ingestion checks only `-`, and (2) event-level F1 and false-alarms-per-hour alone can reward degenerate always-on alarms unless paired with alarmed-window fraction, latency, and score timelines.

## 1. Introduction

Continuous scalp EEG seizure detection differs fundamentally from isolated window classification. In long-term monitoring, seizures occupy a small fraction of recording time, inter-patient morphology and montage configurations vary across files, and a single missed boundary or poorly calibrated threshold can convert moderate window separation into dozens of false alarms per hour or multi-hour continuous alarms [@ali2024; @shoebGuttag2010].

Recent work has introduced large pretrained EEG transformers, including `EpiNT` [@zhang2025epint], and standardized window-level benchmarks such as OpenEEG-Bench [@guetschel2026openeegbench]. However, `EpiNT` already evaluated CHB-MIT in a cross-subject preictal-versus-interictal prediction setting, and OpenEEG-Bench evaluates pre-windowed CHB-MIT segments resampled to `100 Hz`. Neither replaces an auditable raw-EDF pipeline that preserves physical units, bipolar derivations, exact binary sidecar reconciliation, patient-disjoint splits, and continuous event-level scoring.

NeuroSignal was built to make every step of that pipeline inspectable on a local Windows workstation without Conda or cloud uploads. Because dataset acquisition was capped at `2 GiB`, this study is explicitly framed as a reproducible software and evaluation pilot rather than a clinical validation or population-level benchmark.

## 2. Related work

Foundational CHB-MIT work by @shoeb2009 and @shoebGuttag2010 demonstrated continuous event detection in a *patient-specific* regime, achieving `96%` sensitivity across `173` test seizures with low false-detection rates when trained on each patient's prior seizures. Those patient-specific results are not directly comparable to patient-disjoint transfer learning.

Methodological studies have shown that splitting correlated or same-subject EEG windows across training and test sets severely inflates performance estimates [@shafiezadeh2023; @brookshire2024]. Reviews of CHB-MIT seizure detection further emphasize that accuracy is misleading under extreme ictal class imbalance and advocate continuous event sensitivity, false alarms per hour, and latency [@ali2024]. Recent patient-independent detectors combine dual-branch time-frequency representations with event merging [@tiwary2026].

For pretrained representations, @zhang2025epint trained `EpiNT` (`~19.2M` parameters, channel-independent encoder, `12 s` at `256 Hz` in microvolts) over `2,741.1` hours from `1,199` patients across 13 public datasets (`TUEP`, `TUSZ`, Siena, OpenNeuro/NEMAR, ZJNU, AUB). The Braindecode [@aristimunha2025braindecode] release (`braindecode/epint-pretrained`) exports the `102` backbone tensors with an uninitialized classification head, requiring a locally trained downstream head. While CHB-MIT is not listed among the 13 public pretraining datasets, unlisted private pretraining data cannot be ruled out, and @zhang2025epint used CHB-MIT for downstream seizure prediction. Consequently, zero cohort overlap is not claimed.

## 3. Dataset and cohort audit

### 3.1 Acquisition and budget enforcement

All data come from the CHB-MIT Scalp EEG Database v1.0.0 [@chbmit2010] under the Open Data Commons Attribution License v1.0. A deterministic downloader enforced a `2 GiB` (`2,147,483,648` bytes) hard cap using pre-download HTTP `HEAD` size checks, range-based `.part` resume, and SHA-256 verification against `SHA256SUMS.txt`. The complete local download under `data/raw/chbmit_subset/` comprises 59 files (`20` EDFs, `24` case summaries, `5` dataset indexes, and `10` binary `.seizures` sidecars) totaling `972,286,747` bytes (`0.905513 GiB`).

### 3.2 Source index discrepancies and sidecar reconciliation

Auditing the downloaded v1.0.0 files ([chbmit_index_audit.json](../data/reports/chbmit_index_audit.json)) revealed differences relative to the PhysioNet landing page summary: `RECORDS` lists `686` EDF paths (page states `664`), `RECORDS-WITH-SEIZURES` lists `141` files (page states `129`), and the 24 case summaries parse to `197` seizure intervals (page states `198`). Specifically, `10` files in `chb24` appear in `RECORDS` without summary entries, and `chb07_18.edf` appears in `RECORDS-WITH-SEIZURES` whereas `chb07-summary.txt` assigns the seizure to `chb07_19.edf`. None of the 10 selected pilot cases is affected by these discrepancies. Decoding all `10` binary MIT/WFDB `.seizures` sidecars at `256 Hz` resolution reproduced all `18` summary intervals (`10/10` exact match).

### 3.3 Cohort split and channel audit

Ten distinct cases were selected (`chb02`, `chb03`, `chb05`, `chb08`, `chb10`, `chb12`, `chb13`, `chb14`, `chb16`, `chb18`), avoiding the known `chb01`/`chb21` same-subject alias. Each case contributes one seizure-bearing EDF and one comparison EDF whose summary lists zero seizures (not claimed clinically normal). Cases were assigned before windowing into 6 training (`chb02`, `chb03`, `chb05`, `chb08`, `chb10`, `chb12`), 2 validation (`chb13`, `chb14`), and 2 held-out test cases (`chb16`, `chb18`), yielding `6,380` 12-second windows (`Figure 1`).

All 20 EDF headers verified `256 Hz` sampling and `uV` physical units. Twelve files contain dummy placeholder channels labeled `-` (`chb12`, `chb13`, `chb14`, `chb16`, `chb18_01`), and `chb18/chb18_29.edf` contains five dummy channels labeled `.` holding a constant `0.19536 uV`. After fixing `is_scalp_eeg_channel` to exclude all non-alphanumeric placeholders, every EDF yielded either `18` (`chb13_40`, `chb18_01`) or `23` active longitudinal bipolar scalp EEG derivations (`input_shape = [23, 3072]`).

![Patient-disjoint cohort split and window imbalance](figures/cohort_split_summary.png)

## 4. Methods

### 4.1 Preprocessing and window labeling

Recordings are filtered offline with MNE-Python using a `0.5–40 Hz` zero-phase FIR band-pass filter and a `60 Hz` notch filter (`Figure 2`). Because zero-phase FIR filtering uses future samples within each recording, this pilot models offline detection rather than causal real-time alerting. Signals are converted from volts to microvolts at the feature/model boundary.

Each recording is partitioned into non-overlapping `12 s` (`3,072`-sample) windows. Windows with `>= 50%` overlap (`>= 6 s`) with an annotated seizure are labeled `1` (`seizure`). Remaining overlapping windows (`boundary`) and no-overlap windows within `5 s` of a seizure boundary (`guard`) are excluded from supervised fitting (`label=None`) but retained in continuous inference scoring. Remaining complete windows are labeled `0` (`background_unannotated`). Across the 20 EDFs, zero windows failed finite-sample or all-flat quality checks; incomplete trailing samples (`11.0 s` in `chb02_16`, `8.0 s` in `chb10_01`, `11.0 s` in `chb18_01`) are excluded and logged as uncovered tail time.

![Filtered EEG excerpt, Welch PSD, and STFT spectrogram on chb02/chb02_16.edf](figures/sample_trace_and_spectrogram.png)

### 4.2 Models and training

All models share the same `12 s` windows, `6/2/2` patient split, and `seed=42` on Windows 10 (`10.0.26300`), Python `3.11.9`, PyTorch `2.16.0+cpu`, Braindecode `2.1.0`, and MNE `1.13.2` (CPU-only):

1. **Classical baseline** (`classical_20261218T092220Z`): extracts 10 features per channel (`log_rms`, `log_ptp`, `line_length`, `skew`, `kurtosis`, and 5 Welch band powers over delta `0.5–4`, theta `4–8`, alpha `8–13`, beta `13–30`, gamma `30–40 Hz`), aggregates `mean`, `std`, and `median` across active channels (`30` features), and fits training-only `StandardScaler` + class-weighted `LogisticRegression`.
2. **Compact neural baseline** (`compact_cnn_20261218T093748Z`): `CompactEEGCNN`, a channel-independent 1D temporal CNN (`16` temporal filters, `32`-dim depthwise-separable projection, masked mean+max channel pooling, 2-layer MLP head) trained on signals scaled by `1/100 uV` using weighted `BCEWithLogitsLoss`, `AdamW` (`lr=1e-3`, `weight_decay=1e-4`), batch size `32`, max `10` epochs, and early stopping on validation average precision (`patience=3`, stopping with `best_epoch=1`).
3. **Frozen EpiNT representation** (`epint_20261218T092952Z`): loads `braindecode/epint-pretrained` (pinned revision `2cac9ae06e91d100bed9ff7acf0d8326dd25435b`, `model.safetensors` SHA-256 `a9550cc5...`) after passing the single-window real-EDF gate (`chb02/chb02_16.edf` at `130 s`, `(1, 23, 3072) -> (1, 512)` in `0.82 s`). All backbone weights remain frozen. Pooled `512`-dimensional embeddings (`211.94 s` CPU extraction for `6,380` windows, zero-padded channels masked via `ch_mask`) feed a training-fit `StandardScaler` + class-weighted `LogisticRegression`.

### 4.3 Event postprocessing and evaluation

For each model, probability thresholds `[0.10, 0.15, ..., 0.90]` are swept on the validation split (`chb13`, `chb14`) to maximize pooled validation event F1, breaking ties by lower false alarms/hour, higher sensitivity, and higher threshold. Contiguous threshold-positive windows separated by `<= 12 s` are merged into candidate events (minimum event duration `12 s`). Reference and predicted events are matched one-to-one by maximum temporal overlap (`linear_sum_assignment`). Alarm availability is the stop time of the first threshold-positive window in a matched event (`latency = alarm_available_sec - onset_sec`). False alarms per hour divide unmatched predictions touching scored background or truth by quality-valid, labeled unannotated background hours (`3.940 h` in test). Secondary window metrics (AP, AUROC, Brier) use labeled windows only.

## 5. Results

Aggregate held-out results generated directly from `data/experiments/*/experiment.json` and `test_predictions.csv` appear in [RESULTS_TABLE.md](RESULTS_TABLE.md) and `Figure 3`.

| Model | Run ID | Val thr | Events | Matched | Event Sens | Event Prec | Event F1 | FA/h | Alarm win % | Mean lat (s) | Win AP | Win AUROC | Brier |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| classical | `classical_20261218T092220Z` | 0.10 | 5 | 2 | 0.400 | 0.118 | 0.182 | 3.807 | 2.2% | 11.5 | 0.064 | 0.917 | 0.014 |
| compact | `compact_cnn_20261218T093748Z` | 0.35 | 5 | 2 | 0.400 | 0.500 | 0.444 | 0.508 | 100.0% | -1840.0 | 0.014 | 0.746 | 0.297 |
| epint | `epint_20261218T092952Z` | 0.70 | 5 | 1 | 0.200 | 0.014 | 0.027 | 17.259 | 12.8% | -33.0 | 0.010 | 0.577 | 0.133 |

![Held-out pooled and case-wise model comparison](figures/held_out_model_comparison.png)

### 5.1 Patient-wise breakdown and failure analysis

Per-recording held-out metrics reveal why pooled summaries alone are deceptive (`Figure 4` and [test_case_metrics.csv](../reports/generated/results/test_case_metrics.csv)):

| Model | Recording | True events | Matched | Event Sens | Event F1 | FA/h | Alarm win % | Mean lat (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| classical | `chb16/chb16_17.edf` | 4 | 2 | 0.500 | 0.500 | 2.083 | 1.7% | 11.5 |
| classical | `chb16/chb16_01.edf` | 0 | 0 | NA | NA | 7.000 | 2.3% | NA |
| classical | `chb18/chb18_29.edf` | 1 | 0 | 0.000 | 0.000 | 0.000 | 0.0% | NA |
| classical | `chb18/chb18_01.edf` | 0 | 0 | NA | NA | 6.000 | 5.0% | NA |
| compact | `chb16/chb16_17.edf` | 4 | 1 | 0.250 | 0.400 | 0.000 | 100.0% | -215.0 |
| compact | `chb16/chb16_01.edf` | 0 | 0 | NA | NA | 1.000 | 100.0% | NA |
| compact | `chb18/chb18_29.edf` | 1 | 1 | 1.000 | 1.000 | 0.000 | 100.0% | -3465.0 |
| compact | `chb18/chb18_01.edf` | 0 | 0 | NA | NA | 1.000 | 100.0% | NA |
| epint | `chb16/chb16_17.edf` | 4 | 0 | 0.000 | 0.000 | 3.125 | 1.0% | NA |
| epint | `chb16/chb16_01.edf` | 0 | 0 | NA | NA | 10.000 | 3.7% | NA |
| epint | `chb18/chb18_29.edf` | 1 | 1 | 1.000 | 0.065 | 29.592 | 29.7% | -33.0 |
| epint | `chb18/chb18_01.edf` | 0 | 0 | NA | NA | 26.000 | 17.0% | NA |

![Continuous test probability timelines for chb16/chb16_17.edf and chb18/chb18_29.edf](figures/test_score_timelines.png)

Three distinct failure mechanisms emerge from the continuous score traces (`Figure 4`):

1. **Degenerate event-merging collapse (`CompactEEGCNN`)**: With `1,200` validation windows and only `12` positive windows, early stopping stopped at epoch 1 (`validation AP = 0.0066`). On validation, probabilities clustered tightly around `0.36–0.50`, so `threshold=0.35` triggered a single continuous `[0, 3600] s` alarm in all four validation files (`validation F1 = 0.500`, `FA/h = 0.508`). On test, `CompactEEGCNN` alarmed `300/300` (`100.0%`) windows in every EDF. Event merging collapsed each 1-hour alarm into one event, giving an illusory `F1 = 0.444` and `FA/h = 0.508` despite `100%` false-alarm duty cycle (`latency = -215 s` and `-3465 s`).
2. **Cross-patient calibration shift (`classical`)**: `classical` achieved the strongest window ranking (`AUROC = 0.917`, `AP = 0.064`, `2.2%` alarmed windows) and detected 2 of 4 brief (`6–9 s`) seizures in `chb16/chb16_17.edf` (`latencies 13.0 s` and `10.0 s`) with `3.807` FA/h. However, on `chb18/chb18_29.edf`, all seizure window scores fell in `1.1e-6` to `4.6e-4` (above its `0.0` background median, yielding high AUROC, but far below the `0.10` validation threshold), causing a complete miss on `chb18`. Notably, before fixing `.` dummy-channel ingestion in `edf.py`, those five constant channels distorted `chb18_29` features to `0.0` everywhere and depressed classical test AUROC from `0.917` to `0.606`.
3. **High inter-patient background false-alarm rate (`frozen EpiNT`)**: With a linear probe on 512-dimensional frozen features, `EpiNT` achieved near-chance window AP (`0.010`, AUROC `0.577`), missed all four brief (`6–9 s`) seizures in `chb16/chb16_17.edf`, and fired at `29.592` FA/h (`29.7%` of windows) on `chb18_29.edf` and `26.000` FA/h (`17.0%`) on `chb18_01.edf`. Its single matched event (`chb18_29` onset `3477 s`) was part of a 72-second alarm starting at `3432 s` (`latency = -33.0 s`).

## 6. Discussion

These results align with prior cautions in @ali2024 and @brookshire2024: window-level ranking (`AUROC = 0.917` for classical, `0.746` for compact CNN) does not translate to reliable continuous event detection under patient-disjoint thresholds. Two protocol lessons generalize beyond this pilot. First, silent montage/dummy inconsistencies (`.` alongside `-`) disproportionately affect individual patients unless verified at ingestion. Second, event-F1 threshold selection without an explicit alarm-duty-cycle or minimum-precision/specificity constraint allows a poorly calibrated model to game event F1 by issuing continuous whole-recording alarms.

Why frozen `EpiNT` underperformed the 30-feature baseline here remains open within this pilot's scope. Possible factors include mismatch between `EpiNT`'s 12-second pretraining representations and CHB-MIT longitudinal bipolar derivations, brief `6–9 s` ictal events diluted inside `12 s` windows (`chb16_17`), lack of linear separability on only 6 training patients (`46` positive windows), or uncalibrated linear probing without parameter-efficient fine-tuning.

## 7. Limitations

- **Sample size**: Only 10 cases (`6` train, `2` validation, `2` test; `5` held-out events) fit comfortably under the pilot scope; statistical confidence intervals across patients are not supportable, and findings are strictly exploratory.
- **Cohort specificity**: CHB-MIT is a single-center pediatric cohort sampled at `256 Hz` in `uV` with longitudinal bipolar montages; results do not generalize to adult, ICU, or referential EEG.
- **Label uncertainty**: Comparison EDFs (`role=no_seizure_annotation`) have zero summary seizure annotations but are not confirmed normal EEG.
- **Offline filtering**: Zero-phase FIR filtering uses future samples and cannot be claimed as causal online processing.
- **Pretraining overlap uncertainty**: Although CHB-MIT is not in `EpiNT`'s 13 named public pretraining sources, undisclosed private pretraining sources prevent guaranteeing zero overlap.
- **No clinical validation**: NeuroSignal is research-only software and is not a diagnostic tool or clinical seizure alarm.

## 8. Future expansion protocol (unexecuted)

Expanding this pilot into a publishable patient-independent benchmark requires explicit user authorization to exceed the `2 GiB` CHB-MIT cap:

1. Acquire all 22 distinct CHB-MIT subjects (grouping `chb01` and `chb21` into one fold) under the full dataset checksum verification workflow (`~42.6 GB`).
2. Replace the single `6/2/2` split with nested patient-grouped cross-validation (for example, 5 outer folds of 4–5 subjects each) so patient-level confidence intervals across `>= 20` held-out subjects are well-posed.
3. Add a maximum alarm-duty-cycle guard (`<= 20%` positive windows) or minimum event precision constraint during validation threshold selection to prevent whole-recording alarm collapse.
4. Evaluate causal filtering latency alongside zero-phase offline filtering, and test parameter-efficient `EpiNT` adaptation (`LoRA` or last-block tuning) against `EEGNet` and `classical` baselines on the expanded training folds.

## 9. Reproducibility and software availability

All source code is MIT-licensed; CHB-MIT data remain under ODC-By v1.0 [@chbmit2010] and `EpiNT` weights under MIT. No raw EEG or model checkpoints are tracked in Git. Exact environment versions (`requirements-lock.txt`), subset manifests, verification scripts, and figure/table regeneration (`python scripts/generate_result_artifacts.py`) are documented in [REPRODUCIBILITY.md](../REPRODUCIBILITY.md).

## 10. Conclusion

NeuroSignal delivers an end-to-end, verified local research framework linking raw CHB-MIT EDF provenance and binary `.seizures` decoding to patient-disjoint training, frozen `EpiNT` feature extraction, continuous event evaluation, and a local Streamlit exploration app. Empirical results across the 2 held-out test cases show that none of the pilot models provides reliable patient-independent seizure detection (`classical` F1 `0.182` at `3.81` FA/h; degenerate `100%`-alarm `CompactEEGCNN`; `frozen EpiNT` F1 `0.027` at `17.26` FA/h), establishing a reproducible baseline and concrete diagnostic benchmarks for an authorized full-cohort expansion.

## References

Verified BibTeX records are maintained in [references.bib](references.bib).
