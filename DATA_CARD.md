# NeuroSignal data card

Detailed dataset provenance, acquisition rules, and source-index discrepancy audits live in [docs/DATASET_CARD.md](docs/DATASET_CARD.md) and [docs/CHBMIT_SUBSET_SELECTION.md](docs/CHBMIT_SUBSET_SELECTION.md).

## Summary

- Source dataset: CHB-MIT Scalp EEG Database v1.0.0 ([PhysioNet](https://physionet.org/content/chbmit/1.0.0/), DOI `10.13026/C2K01R`).
- License: Open Data Commons Attribution License v1.0 (separate from NeuroSignal MIT source license).
- Local subset footprint: 59 files (`972,286,747` bytes / `0.905513 GiB`), enforced below the `2 GiB` (`2 * 1024**3` bytes) hard cap.
- Cohort: 10 distinct cases (`chb02`, `chb03`, `chb05`, `chb08`, `chb10`, `chb12`, `chb13`, `chb14`, `chb16`, `chb18`), avoiding the `chb01`/`chb21` same-subject alias.
- Composition: 20 EDF files (one seizure-annotated EDF and one comparison EDF without summary seizures per case) and 18 annotated seizure intervals.
- Patient-first split: 6 train cases (`chb02`, `chb03`, `chb05`, `chb08`, `chb10`, `chb12`), 2 validation cases (`chb13`, `chb14`), and 2 test cases (`chb16`, `chb18`).
- Channel audit: All 20 EDFs are sampled at `256 Hz` in `uV`. Twelve files contain `-` dummy placeholders (`chb12`, `chb13`, `chb14`, `chb16`, `chb18_01`) and `chb18/chb18_29.edf` contains five `.` dummy placeholders; `neurosignal.data.edf.is_scalp_eeg_channel` excludes all non-alphanumeric placeholders so every file contributes 18 or 23 active scalp EEG derivations.
- Redistribution: Raw EDF recordings and sidecars remain in `data/raw/chbmit_subset/` and are excluded from Git.
