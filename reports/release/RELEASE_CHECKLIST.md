# Release checklist

Checklist date: 2026-12-18

## Environment and dependencies

- [x] Local Windows Python 3.11.9 `.venv` + `pip` setup verified; zero Conda dependency (`docs/ENVIRONMENT_REPORT.md`).
- [x] Exact package versions pinned in `requirements-lock.txt` and `pyproject.toml`.
- [x] CPU-only PyTorch (`2.16.0+cpu`) verified; Matplotlib configured with headless `Agg` backend.

## Data provenance and safety

- [x] CHB-MIT v1.0.0 subset (`59` files, `972,286,747` bytes / `0.905513 GiB`) verified under `2 GiB` hard cap (`scripts/verify_chbmit_subset.py --require-edf`).
- [x] All `10` binary `.seizures` sidecars decoded and reconciled against `18` summary seizure intervals.
- [x] All `20` EDF headers verified at `256 Hz` in `uV`; `-` and `.` dummy channels excluded by `is_scalp_eeg_channel`.
- [x] Raw EEG (`data/raw/chbmit_subset/`), model checkpoints (`data/checkpoints/`), experiment logs (`data/experiments/`), and `reports/generated/` excluded in `.gitignore`.
- [x] Zero tokens, PhysioNet credentials, or personal health data stored in code or Git.

## Pretrained model audit

- [x] `braindecode/epint-pretrained` pinned to revision `2cac9ae06e91d100bed9ff7acf0d8326dd25435b` with SHA-256 recorded.
- [x] Real-EDF inference gate passed on `chb02/chb02_16.edf` (`data/reports/epint_sample_audit.json`).
- [x] Randomly initialized upstream head excluded; local downstream head trained on training cases only.
- [x] BIOT six-dataset checkpoint excluded due to disclosed CHB-MIT training contamination; Helical marked not applicable.

## Software, experiments, and verification

- [x] Patient-first `6/2/2` split enforced before windowing (`tests/test_splits_and_download_cap.py`).
- [x] Classical, compact CNN, and frozen EpiNT runs re-executed cleanly after dummy-channel fix.
- [x] Aggregate tables and figures generated from saved experiment outputs (`scripts/generate_result_artifacts.py`).
- [x] `pytest`, `ruff check .`, and `compileall` pass on current tree.
- [x] Local Streamlit UI (`neurosignal/app.py`) tested and carries research-only / non-clinical notice.
- [x] Programmatic verification and artifact cross-checks completed in `reports/release/INDEPENDENT_VERIFICATION_REPORT.md` (external subagent review blocked by platform `429` quota limit).
- [x] Comprehensive LaTeX technical & mathematical report (`paper/neurosignal_report.tex`) and `10` verified figures (`paper/figures/*.png`) complete.
- [x] Local Git initial commit created on `main` (no remote configured or pushed).

## Licensing and publication boundaries

- [x] `LICENSE` (MIT), `THIRD_PARTY_NOTICES.md`, `CITATION.cff`, `MODEL_CARD.md`, and `DATA_CARD.md` present.
- [x] `paper/manuscript.md` populated exclusively from verified outputs and `paper/references.bib`, with pilot scope and non-clinical disclaimer clearly stated.
