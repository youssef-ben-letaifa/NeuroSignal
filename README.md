# NeuroSignal

NeuroSignal is a local Python research project for inspecting scalp EEG and evaluating seizure-event detection methods. The initial pilot uses a capped 10-case CHB-MIT cohort and compares a classical time/spectral baseline, a compact temporal CNN (`CompactEEGCNN`), and a frozen pretrained `EpiNT` representation.

This software is for research and education. It does not diagnose epilepsy, predict future seizures, or provide a clinical alarm. A recording without a seizure annotation is labeled as unannotated background; it is not assumed to be clinically normal.

## Project status

- **Cohort acquisition and audit**: All 59 selected CHB-MIT v1.0.0 resources (20 EDFs, 24 case summaries, 5 official indexes, 10 `.seizures` sidecars) are local, checksum-verified, and EDF-header parsed under `data/raw/chbmit_subset/` (`972,286,747` bytes / `0.905513 GiB`, below the `2 GiB` cap). All 10 sidecars match the 18 summary intervals.
- **Pretrained model gate**: `braindecode/epint-pretrained` (pinned revision `2cac9ae06e91d100bed9ff7acf0d8326dd25435b`, `76,798,069` bytes total) passed the real-EDF compatibility check on `chb02/chb02_16.edf` (`(1, 23, 3072)` microvolts to `(1, 512)` features in `0.82 s` on CPU).
- **Channel bug fix and verified re-runs**: Fixed `neurosignal.data.edf.is_scalp_eeg_channel` to exclude `.` dummy channels (found in `chb18/chb18_29.edf`) alongside `-` dummy channels, and re-ran all three experiments cleanly (`classical_20261218T092220Z`, `epint_20261218T092952Z`, `compact_cnn_20261218T093748Z`).
- **Results and manuscript**: Held-out pilot tables, figures, manuscript draft, cards, and release audit reports are generated from saved outputs under `data/experiments/`.

The current PhysioNet file indexes differ from totals still shown on the dataset overview page. See [the subset audit](docs/CHBMIT_SUBSET_SELECTION.md) and [index report](data/reports/chbmit_index_audit.json) for details.

## Windows setup

Use Python 3.11 or another Python version supported by the installed MNE, PyTorch, and Braindecode releases. Use `venv` and pip; Conda is not supported.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[app,test]"
```

`requirements-lock.txt` captures the exact pip versions used for the completed local implementation and model audit. To reproduce that Windows Python 3.11 environment, install it and then install NeuroSignal in editable mode:

```powershell
python -m pip install -r requirements-lock.txt
python -m pip install -e .
```

Install the optional pretrained-model dependencies only after reviewing [MODEL_CARD.md](MODEL_CARD.md) and [docs/MODEL_AUDIT.md](docs/MODEL_AUDIT.md):

```powershell
python -m pip install "torch>=2.5,<3"
python -m pip install -e ".[pretrained]"
python scripts/download_epint_checkpoint.py --dry-run
python scripts/download_epint_checkpoint.py --max-bytes 536870912
neurosignal audit-epint
neurosignal run-epint
```

The checkpoint downloader reports a remote file-size estimate, enforces a separate 512 MiB model cap by default, pins the Hub commit it inspected, and records local hashes.

The local environment audit is in [docs/ENVIRONMENT_REPORT.md](docs/ENVIRONMENT_REPORT.md). The current project `.venv` uses Python 3.11.9 and pip; no Conda environment was created.

## CHB-MIT data workflow

The raw EDFs and source metadata are kept under `data/raw/chbmit_subset/` and excluded from Git.

```powershell
python scripts/select_chbmit_subset.py
python scripts/download_chbmit_subset.py --metadata-only
python scripts/inspect_chbmit_index.py
python scripts/verify_chbmit_subset.py
python scripts/select_chbmit_subset.py --validate-source
python scripts/download_chbmit_subset.py --only-edf --download-workers 4
python scripts/verify_chbmit_subset.py --require-edf
```

Read [DATA_CARD.md](DATA_CARD.md) and [docs/CHBMIT_SUBSET_SELECTION.md](docs/CHBMIT_SUBSET_SELECTION.md) before changing the cohort. Do not widen the subset beyond the manifest without updating the byte estimate and verifying the cap.

## Local workflows

Inspect an EDF excerpt and save its metadata and trace plot:

```powershell
neurosignal inspect data\raw\chbmit_subset\chb02\chb02_16.edf --start-sec 100 --duration-sec 30
```

Run the patient-grouped experiments after all EDFs pass verification:

```powershell
neurosignal run-classical
neurosignal run-compact
neurosignal run-epint
python scripts/generate_result_artifacts.py
python scripts/generate_scientific_figures.py
```

Launch the local exploration interface on loopback:

```powershell
streamlit run neurosignal\app.py --server.address 127.0.0.1 --server.port 8501
```

The app reads local files and does not upload EEG. It displays source file metadata, excerpt quality summaries, PSD/spectrogram views, summary seizure intervals, and saved experiment outputs.

## Key documentation

- Research and manuscript: [paper/neurosignal_report.tex](paper/neurosignal_report.tex) (full LaTeX technical & mathematical report), [paper/manuscript.md](paper/manuscript.md), [paper/RESULTS_TABLE.md](paper/RESULTS_TABLE.md), [paper/RESEARCH_BRIEF.md](paper/RESEARCH_BRIEF.md), [paper/RELATED_WORK.md](paper/RELATED_WORK.md), [paper/references.bib](paper/references.bib)
- Cards and reproducibility: [MODEL_CARD.md](MODEL_CARD.md), [DATA_CARD.md](DATA_CARD.md), [REPRODUCIBILITY.md](REPRODUCIBILITY.md)
- Technical docs: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/EXPERIMENT_PROTOCOL.md](docs/EXPERIMENT_PROTOCOL.md), [docs/MODEL_AUDIT.md](docs/MODEL_AUDIT.md), [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md)
- Release reports: [reports/release/FINAL_PROJECT_REPORT.md](reports/release/FINAL_PROJECT_REPORT.md), [reports/release/INDEPENDENT_VERIFICATION_REPORT.md](reports/release/INDEPENDENT_VERIFICATION_REPORT.md), [reports/release/RELEASE_CHECKLIST.md](reports/release/RELEASE_CHECKLIST.md)

## Data, model, and code licenses

CHB-MIT is a separate resource under the Open Data Commons Attribution License v1.0. Cite the [PhysioNet dataset DOI](https://doi.org/10.13026/C2K01R) and follow its attribution requirements. The dataset and checkpoint files are not included in a source release.

The EpiNT checkpoint is released under MIT terms by its source project; checkpoint license and provenance are separate from the CHB-MIT data terms. The NeuroSignal source license is in [LICENSE](LICENSE), and third-party notices are summarized in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
