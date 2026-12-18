# Final project report: NeuroSignal

Report date: 2026-12-18

## Executive summary

NeuroSignal is complete as a verified, reproducible local Windows research framework for scalp EEG inspection and patient-grouped seizure-event detection evaluation on a capped 10-case CHB-MIT pilot (`0.9055 GiB` downloaded under a `2 GiB` hard cap).

During post-handover verification, an ingestion bug was identified in `neurosignal.data.edf.is_scalp_eeg_channel`: it excluded `-` dummy channels but admitted five `.` dummy channels (`0.19536 uV` constant) in held-out test recording `chb18/chb18_29.edf`. Fixing `is_scalp_eeg_channel` to reject all non-alphanumeric channel names corrected the input tensor shape across all recordings from `[28, 3072]` to `[23, 3072]`. All three experiments were cleanly re-run after that fix, superseded pre-fix experiment directories were removed from `data/experiments/`, and all tables, figures, and manuscript claims were regenerated directly from the saved post-fix artifacts.

## Local environment and resource paths

- Workspace root: `C:\Users\Andrey\Desktop\Sousse Research\NeuroSignal`
- Python environment: `.venv` (`Python 3.11.9`, `pip 24.0`, no Conda)
- Core pinned dependencies (`requirements-lock.txt`): `torch==2.16.0+cpu` (`cuda=False`), `braindecode==2.1.0`, `mne==1.13.2`, `numpy==2.4.6`, `scipy==1.17.1`, `scikit-learn==1.9.1`, `streamlit==1.68.0`, `pytest==8.4.2`, `ruff==0.17.8`
- CHB-MIT subset path (Git-ignored): `data/raw/chbmit_subset/` (`59` files, `972,286,747` bytes / `0.905513 GiB`, `10` cases, `20` EDFs, `18` annotated seizure intervals)
- EpiNT checkpoint path (Git-ignored): `data/checkpoints/epint-pretrained/` (`76,798,069` bytes; `model.safetensors` SHA-256 `a9550cc54c2d0f8d103610db529a1046e91f056a5e3b10b3d33ec622ed6b4a5b`, revision `2cac9ae06e91d100bed9ff7acf0d8326dd25435b`)
- Saved experiment runs (Git-ignored): `data/experiments/classical_20261218T092220Z/`, `data/experiments/epint_20261218T092952Z/`, `data/experiments/compact_cnn_20261218T093748Z/`
- Generated tabular/figure outputs (Git-ignored): `reports/generated/results/` (`test_summary.csv`, `test_case_metrics.csv`, `held_out_model_comparison.png`) and `reports/generated/edf/` (`chb02_16_inspection.json`, `chb02_16_trace.png`)
- Tracked paper outputs: `paper/RESULTS_TABLE.md`, `paper/manuscript.md`, `paper/figures/` (`held_out_model_comparison.png`, `cohort_split_summary.png`, `test_score_timelines.png`, `sample_trace_and_spectrogram.png`)

## Verification commands and status

- `.\.venv\Scripts\python.exe scripts\verify_chbmit_subset.py --require-edf`: passed (`59` files verified, `10` sidecars matched summaries `True`, `20` EDF headers parsed at `256 Hz` in `uV`).
- `.\.venv\Scripts\python.exe -m neurosignal inspect data\raw\chbmit_subset\chb02\chb02_16.edf --start-sec 100 --duration-sec 30`: passed, wrote JSON and trace PNG.
- `.\.venv\Scripts\python.exe -m neurosignal audit-epint`: passed on `chb02/chb02_16.edf` (`(1, 23, 3072)` uV to `(1, 512)` finite features in `0.82 s` on CPU).
- `.\.venv\Scripts\python.exe -m pytest --cov=neurosignal --cov-report=term-missing`: `24 passed` (`61%` overall statement coverage; core signal/windowing/metrics/EDF/experiment modules `79–100%`, Streamlit `app.py` helper tested, `run_compact`/`run_epint` verified via full CLI runs on real CHB-MIT data).
- `.\.venv\Scripts\python.exe -m ruff check .` and `compileall`: passed with zero errors.
- `.\.venv\Scripts\python.exe scripts\generate_result_artifacts.py`: passed, regenerated all CSV, Markdown, and PNG artifacts.

## Experiment status (post-fix held-out test split: `chb16`, `chb18`, 5 events, 3.940 h)

| Model | Run ID | Val Thr | Matched / 5 | Event Sens | Event Prec | Event F1 | FA/h | Alarm win % | Mean lat (s) | Win AP | Win AUROC |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Classical logistic regression | `classical_20261218T092220Z` | 0.10 | 2 | 0.400 | 0.118 | 0.182 | 3.807 | 2.2% | 11.5 | 0.064 | 0.917 |
| CompactEEGCNN | `compact_cnn_20261218T093748Z` | 0.35 | 2 | 0.400 | 0.500 | 0.444 | 0.508 | 100.0% | -1840.0 | 0.014 | 0.746 |
| Frozen EpiNT + linear probe | `epint_20261218T092952Z` | 0.70 | 1 | 0.200 | 0.014 | 0.027 | 17.259 | 12.8% | -33.0 | 0.010 | 0.577 |

Note on superseded runs: Four earlier runs (`classical_20261217T220650Z`, `classical_20261217T221430Z`, `compact_cnn_20261217T223601Z`, `epint_20261217T223215Z`) predated the `.` dummy-channel fix (or earlier false-alarm scoring fix) and were removed so `data/experiments/` and NeuroSignal Studio reflect only valid 23-channel runs.

## Recommendations

- **Public GitHub source release**: **Ready (pending explicit user push authorization).** `.gitignore` excludes raw EDFs, checkpoints, caches, experiment artifacts, and `reports/generated/`. Code, tests, CI workflow, license (`MIT`), third-party notices (`ODC-By v1.0` for CHB-MIT, `MIT` for EpiNT weights), `CITATION.cff`, cards, and reproducible scripts are in place. Do not push or publish without explicit user permission.
- **Paper / journal submission**: **Not ready as a clinical or generalizable benchmark paper.** The `10`-case / `2`-test-case pilot (`5` held-out events) and poor detector performance (`CompactEEGCNN` whole-record alarm saturation, `classical` cross-patient miscalibration on `chb18`, `EpiNT` `17.26` FA/h) support only a transparent methods/software pilot report. Follow Section 8 of [paper/manuscript.md](../../paper/manuscript.md) to request user authorization before expanding to the full `42.6 GB` CHB-MIT cohort.
