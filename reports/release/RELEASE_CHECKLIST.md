# Release checklist

Checklist date: 2026-12-18  
Release: 0.1.0

## Environment

- [x] Python 3.11, `venv`, and pip. No Conda dependency.
- [x] Package versions pinned in `requirements-lock.txt` and declared in `pyproject.toml`.
- [x] CPU PyTorch wheel used for the pilot runs. Matplotlib uses a non-interactive backend in batch scripts.
- [x] GitHub Actions workflow runs Ruff, `compileall`, and pytest on `windows-latest`.

## Data and models

- [x] CHB-MIT v1.0.0 subset verified under the 2 GiB cap (`scripts/verify_chbmit_subset.py --require-edf`).
- [x] Ten `.seizures` sidecars reconciled with 18 summary intervals.
- [x] Twenty EDF headers parsed at 256 Hz in microvolts. Non-alphanumeric channel names are excluded.
- [x] Raw EEG, checkpoints, caches, experiment outputs, and `reports/generated/` are listed in `.gitignore`.
- [x] No credentials or access tokens are stored in the repository.
- [x] EpiNT checkpoint pinned to revision `2cac9ae06e91d100bed9ff7acf0d8326dd25435b`, with the weight hash recorded in the model audit.
- [x] Real-EDF compatibility check passed on `chb02/chb02_16.edf`.
- [x] Downstream head trained on training cases only. The upstream random head is discarded.

## Experiments and software

- [x] Patient-first 6/2/2 split is fixed before windowing.
- [x] Classical, compact CNN, and frozen EpiNT runs completed on 23-channel inputs after the dummy-channel filter.
- [x] Held-out tables in the release notes match the saved experiment JSON for those three runs.
- [x] Public figures under `docs/figures/` match the pilot plots used in the README.
- [x] `pytest`, `ruff check .`, and `compileall` pass on the source tree.
- [x] Streamlit UI is loopback-oriented and states the research-only limit.

## Licensing

- [x] MIT `LICENSE`, `THIRD_PARTY_NOTICES.md`, and `CITATION.cff` are present.
- [x] CHB-MIT (ODC-By v1.0) and the EpiNT checkpoint (MIT, upstream project) are named as separate terms.
- [x] Recordings and weights are not included in the source release.
