# Architecture

NeuroSignal keeps dataset acquisition, signal reading, model inference, evaluation, and local visualization as separate steps. Raw EEG remains on the local machine; the code stores source manifests and provenance beside reproducible experiment outputs.

```mermaid
flowchart TD
    A[PhysioNet indexes and summaries] --> B[Subset manifest]
    B --> C[Hard-capped resumable downloader]
    C --> D[Raw EDF and annotation files]
    D --> E[Checksum and EDF-header validation]
    E --> F[MNE signal reader]
    F --> G[Channel and unit checks]
    G --> H[Configured filtering and quality checks]
    H --> I[Patient-grouped windows and labels]
    I --> J[Classical features and baseline]
    I --> K[Frozen EpiNT features]
    J --> L[Validation threshold selection]
    K --> L
    L --> M[Event matching and test metrics]
    M --> N[Saved experiment files]
    N --> O[NeuroSignal Studio and paper tables]
```

## Main components

- `scripts/select_chbmit_subset.py` freezes the selection and writes deterministic JSON/CSV manifests.
- `scripts/download_chbmit_subset.py` fetches only those manifest paths, checks HTTP sizes, resumes partial files, verifies source hashes, and enforces a shared 2 GiB cap.
- `scripts/inspect_chbmit_index.py` parses the official source indexes and all case summaries.
- `scripts/verify_chbmit_subset.py` checks downloaded metadata, selected sidecars, EDF file sizes, checksums, and actual header fields.
- `neurosignal.data` parses CHB-MIT intervals, reads EDF metadata, preserves original channels, and converts MNE's volt values to microvolts only at the model/feature boundary.
- `neurosignal.preprocessing` applies explicit filtering and quality summaries.
- `neurosignal.windowing` labels fixed windows after the case split is fixed.
- `neurosignal.features` creates channel-aggregated baseline features; `neurosignal.pretrained` is the frozen EpiNT adapter; `neurosignal.deep_learning` provides `CompactEEGCNN`.
- `neurosignal.metrics` converts window scores to events and scores one-to-one event matches.
- `neurosignal.app` provides a loopback-only Streamlit viewer.

## Data flow and leakage boundary

The manifest assigns every case to one patient-level split before any windows are made. Feature scaling and model fitting use training windows only. Threshold selection uses validation cases only. Test cases are evaluated with the frozen model and threshold. Record-relative seizure intervals are kept with their source EDF path so two files with the same local time do not get mixed during event matching.

## Storage and network boundary

Raw EDFs, downloaded model files, caches, and experiment outputs are excluded from Git. The app reads local files and binds to `127.0.0.1` in its documented command. No workflow uploads EDF data to a third-party service.
