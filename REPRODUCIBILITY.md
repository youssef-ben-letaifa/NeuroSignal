# Reproducibility guide

The canonical environment specification, dataset acquisition sequence, and experiment tracking rules live in [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) and [docs/ENVIRONMENT_REPORT.md](docs/ENVIRONMENT_REPORT.md).

## Tested Windows environment (no Conda)

- OS: Microsoft Windows `10.0.26300` (CPU execution; AMD Ryzen 9 270, 31.26 GiB RAM, no NVIDIA CUDA device)
- Python: `3.11.9` (`python -m venv .venv` and `pip` only; Conda is prohibited)
- Locked packages: [requirements-lock.txt](requirements-lock.txt) (`torch==2.16.0+cpu`, `braindecode==2.1.0`, `mne==1.13.2`, `numpy==2.4.6`, `scipy==1.17.1`, `scikit-learn==1.9.1`, `streamlit==1.68.0`, `pytest==8.4.2`, `ruff==0.17.8`)

## Quick verification commands (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-lock.txt
python -m pip install -e .
python -m ruff check .
python -m compileall -q neurosignal scripts tests
python -m pytest --cov=neurosignal --cov-report=term-missing
```

## Cohort, checkpoint, and experiment reproduction

```powershell
python scripts/select_chbmit_subset.py
python scripts/download_chbmit_subset.py --metadata-only
python scripts/inspect_chbmit_index.py
python scripts/verify_chbmit_subset.py
python scripts/select_chbmit_subset.py --validate-source
python scripts/download_chbmit_subset.py --only-edf --download-workers 4
python scripts/verify_chbmit_subset.py --require-edf

python scripts/download_epint_checkpoint.py --dry-run
python scripts/download_epint_checkpoint.py --max-bytes 536870912
neurosignal audit-epint

neurosignal run-classical
neurosignal run-compact
neurosignal run-epint
python scripts/generate_result_artifacts.py
```

All dataset files (`data/raw/chbmit_subset/`), model checkpoints (`data/checkpoints/`), experiment logs (`data/experiments/`), and generated result artifacts (`reports/generated/`) stay local and excluded from Git.
