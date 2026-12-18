# Reproducibility guide

## Environment

Use a local Windows Python environment created with `python -m venv .venv` and pip. Conda, WSL, Docker, and a cloud GPU are not required. Install base dependencies with `python -m pip install -e ".[test,app]"`; install the optional `deep` extra for the compact PyTorch baseline. Install the `pretrained` extra only after checking the current model audit.

Run deterministic checks and the coverage summary with `python -m pytest --cov=neurosignal --cov-report=term-missing`; run `ruff check .` for lint checks. The CI workflow uses the same test extra and linter.

For the exact environment used for this local run, install `requirements-lock.txt` and then `python -m pip install -e .`. The lock was generated from pip with the editable NeuroSignal package omitted so it contains no user-specific source path.

The exact machine and software audit is saved in [ENVIRONMENT_REPORT.md](ENVIRONMENT_REPORT.md). At experiment time, each run must record Python, NeuroSignal, MNE, NumPy, SciPy, scikit-learn, Braindecode, PyTorch, OS, CPU/GPU, and thread settings.

## Dataset reproduction

1. Regenerate `data/manifests/chbmit_subset_manifest.json` and `.csv` with `python scripts/select_chbmit_subset.py`.
2. Download only small metadata first with `python scripts/download_chbmit_subset.py --metadata-only`.
3. Parse all case summaries and source indexes with `python scripts/inspect_chbmit_index.py`.
4. Validate selected records against current source metadata with `python scripts/select_chbmit_subset.py --validate-source`.
5. Validate selected annotation sidecars with `python scripts/verify_chbmit_subset.py`.
6. Transfer selected EDF files with `python scripts/download_chbmit_subset.py --only-edf --download-workers 4`.
7. Run `python scripts/verify_chbmit_subset.py --require-edf` and archive its JSON report alongside the manifests.

The downloader checks remote sizes before transfer, preserves partial files for resume, uses the official checksum index, and refuses to exceed `2 * 1024**3` bytes. Raw dataset content is excluded from Git.

## Experiment reproduction

Run `neurosignal run-classical` after dataset verification. The manifest fixes the 6/2/2 case split before windows are created. Scalers and logistic regression fit on training cases only; the score threshold is selected on validation event F1, with the prespecified tie-break. The test group is evaluated once.

Each run directory under `data/experiments/` should contain the model artifact, complete window-feature table, validation and test score tables, metric JSON, split, preprocessing choices, threshold grid, environment details, and run configuration. Never manually type experiment values into a manuscript or README.

After the model runs, regenerate the aggregate paper table and held-out comparison figure with `python scripts/generate_result_artifacts.py`. This reads the latest saved JSON for each model family; the case-wise CSV and plots stay under the ignored `reports/generated/results/` directory.

## Model reproduction

See [MODEL_AUDIT.md](MODEL_AUDIT.md). EpiNT requires 12-second, 256-Hz windows in microvolts. Record the exact Hub revision and checkpoint hash, freeze the backbone, and train the local task classifier from its pooled features. Keep the pretrained model assets under `data/checkpoints/` and out of Git.

## Data and output boundary

Keep raw EEG and model weights local. The Streamlit app binds to loopback by default. Do not upload raw EDFs or include participant-level examples with identifying information in public logs. Experiment and visualization outputs should be generated locally from the exact run files.
