# NeuroSignal model card

## Overview

NeuroSignal evaluates three models on a capped 10-case CHB-MIT scalp EEG pilot for offline ictal seizure-event detection:

1. Classical baseline: 30 channel-aggregated time-domain and Welch band-power features per 12-second window with training-fitted `StandardScaler` and class-weighted `LogisticRegression`.
2. Compact neural baseline: `CompactEEGCNN`, a 1D temporal convolutional network with shared per-channel filters and masked mean/max pooling across variable channel counts, trained from scratch on training cases with validation average-precision early stopping.
3. Pretrained representation baseline: frozen `braindecode/epint-pretrained` (`EpiNT`, ~19.2M backbone parameters, 512-dimensional pooled features) paired with a locally trained `StandardScaler` and class-weighted `LogisticRegression` task head.

This software and its downstream heads are for research use only. They are not a medical device, do not diagnose epilepsy, do not forecast future seizures, and are not a clinical seizure alarm.

## Pretrained checkpoint provenance

- Hugging Face repository: `braindecode/epint-pretrained`
- Pinned Hub revision: `2cac9ae06e91d100bed9ff7acf0d8326dd25435b`
- Local weight file: `model.safetensors` (`76,789,328` bytes, SHA-256 `a9550cc54c2d0f8d103610db529a1046e91f056a5e3b10b3d33ec622ed6b4a5b`, excluded from Git)
- Upstream weights source: `weights/representations.bin` at `RunKZhang/EpiNT` commit `781e1d61`
- Checkpoint license: MIT (per upstream model card); separate from CHB-MIT dataset terms (ODC-By v1.0) and NeuroSignal code license (MIT)
- Pretraining contract: 12-second scalp EEG windows (`3,072` samples at `256 Hz`), physical units in microvolts, channel-independent encoder

The released `EpiNT` checkpoint provides backbone representations only. Its classification head is randomly initialized on load and is never treated as a trained detector. See [docs/MODEL_AUDIT.md](docs/MODEL_AUDIT.md) for the full provenance and real-sample compatibility audit.

## Intended use and out-of-scope use

- Intended use: reproducible evaluation of patient-grouped seizure-event detection, preprocessing effects, false-alarm accounting, and failure modes on local EDF files.
- Out-of-scope use: clinical decision-making, patient monitoring, seizure forecasting, or generalizing performance claims beyond this 10-case CHB-MIT pilot.

## Pretraining overlap and montage caveats

- The EpiNT model card enumerates 13 public pretraining datasets (including TUEP, TUSZ, Siena, OpenNeuro/NEMAR datasets, ZJNU, and AUB) and does not list CHB-MIT. However, unlisted private pretraining sources cannot be ruled out, and the EpiNT paper separately evaluated CHB-MIT for preictal/interictal prediction. Zero cohort overlap is not claimed.
- CHB-MIT recordings use longitudinal bipolar derivations (18 or 23 active scalp EEG derivations per file, with `-` or `.` dummy placeholders dropped at ingestion). Bipolar derivations are preserved rather than remapped to referential 10-20 coordinates.

## Limitations

- Held-out evaluation uses only two pediatric CHB-MIT cases (`chb16` and `chb18`, five annotated events total).
- Unannotated intervals and comparison EDFs lack confirmed normal labels and may contain undocumented interictal activity or artifacts.
- CPU-first evaluation uses offline zero-phase FIR filtering (0.5–40 Hz bandpass, 60 Hz notch), which uses future samples within the recording and is not causal real-time processing.
