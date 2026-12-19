# NeuroSignal

NeuroSignal is research software for inspecting scalp EEG and comparing seizure-event detectors under a fixed, patient-disjoint protocol. The public pilot uses a capped 10-case subset of the [CHB-MIT Scalp EEG Database](https://doi.org/10.13026/C2K01R) (v1.0.0) and evaluates three models on the same 12-second windows:

- a classical time- and spectral-feature logistic regression baseline
- `CompactEEGCNN`, a small temporal convolutional network trained from scratch
- a frozen [EpiNT](https://huggingface.co/braindecode/epint-pretrained) encoder with a linear probe fit only on the training cases

This software is for research and education. It does not diagnose epilepsy, predict future seizures, or provide a clinical alarm. A recording without a seizure annotation is labeled as unannotated background. It is not treated as clinically normal.

Raw EEG, pretrained weights, experiment directories, and the local manuscript stay on the machine that runs the study. They are not part of this source repository.

## Pilot at a glance

| Item | Setting |
| --- | --- |
| Cohort | 10 CHB-MIT cases, 20 EDF recordings, 18 annotated seizure intervals |
| Download cap | 0.91 GiB stored, hard limit 2 GiB |
| Sampling | 256 Hz scalp EEG, microvolts, dummy channels excluded |
| Split | Patient-disjoint 6 / 2 / 2 cases (train / validation / test), fixed before windowing |
| Windows | Non-overlapping 12 s (3,072 samples); seizure label requires at least 50% overlap |
| Held-out test | `chb16` and `chb18`: 5 events, 3.94 analyzable hours |
| Interface | Local Streamlit app on loopback; files are not uploaded |

Held-out event metrics below are taken from the saved post-fix runs. They describe this pilot only.

| Model | Run | Threshold | Events matched | Event F1 | False alarms / h | Window AUROC |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Classical logistic regression | `classical_20261218T092220Z` | 0.10 | 2 / 5 | 0.182 | 3.81 | 0.917 |
| CompactEEGCNN | `compact_cnn_20261218T093748Z` | 0.35 | 2 / 5 | 0.444 | 0.51 | 0.746 |
| Frozen EpiNT + linear probe | `epint_20261218T092952Z` | 0.70 | 1 / 5 | 0.027 | 17.26 | 0.577 |

Thresholds are chosen on the validation split. The compact model matched two events at a low false-alarm rate and also alarmed on every test window, so event F1 alone does not describe operating behavior. See [reports/release/RELEASE_NOTES.md](reports/release/RELEASE_NOTES.md).

## System figures

The three detectors share the same window contract and differ in how a score is produced.

![Model architectures](docs/figures/model_architectures.png)

Cases are assigned to train, validation, or test before any window is cut. Seizure windows are a small fraction of each split.

![Cohort split](docs/figures/cohort_split.png)

Windows are labeled from annotated intervals, with guard time held out of both the positive class and the false-alarm denominator. Adjacent alarms are merged into candidate events.

![Windowing and event matching](docs/figures/windowing.png)

Recordings are band-limited with a zero-phase FIR filter (0.5–40 Hz) and a 60 Hz notch before features or network inputs are computed.

![Filtering](docs/figures/filtering.png)

A verified excerpt from `chb02_16.edf` shows the bipolar montage, the pre-onset versus ictal spectrum, and the spectrogram around the annotated onset at 130 s.

![Signal excerpt](docs/figures/signal_excerpt.png)

On the held-out cases, event sensitivity and false alarms per analyzable background hour separate the three operating points. Case-wise sensitivity is reported separately because the two test cases do not behave alike.

![Held-out comparison](docs/figures/held_out_comparison.png)

## Install

Use Python 3.11 or newer, `venv`, and pip. Conda is not used.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[app,test]"
```

To match the environment that produced the pilot numbers, install the lockfile and then the package:

```powershell
python -m pip install -r requirements-lock.txt
python -m pip install -e .
```

The compact network needs the `deep` extra (`torch`). The EpiNT probe needs the `pretrained` extra. Review [MODEL_CARD.md](MODEL_CARD.md) and [docs/MODEL_AUDIT.md](docs/MODEL_AUDIT.md) before downloading the checkpoint. The downloader pins the Hub revision it inspected and enforces a separate 512 MiB model cap.

```powershell
python -m pip install -e ".[deep,pretrained]"
python scripts/download_epint_checkpoint.py --dry-run
python scripts/download_epint_checkpoint.py --max-bytes 536870912
neurosignal audit-epint
```

Continuous integration on Windows runs Ruff, bytecode compilation, and the test suite. See [.github/workflows/ci.yml](.github/workflows/ci.yml).

## Data

CHB-MIT remains under the Open Data Commons Attribution License v1.0. Cite the dataset DOI. This repository ships the subset manifest and verification reports, not the recordings.

```powershell
python scripts/select_chbmit_subset.py
python scripts/download_chbmit_subset.py --metadata-only
python scripts/inspect_chbmit_index.py
python scripts/verify_chbmit_subset.py
python scripts/select_chbmit_subset.py --validate-source
python scripts/download_chbmit_subset.py --only-edf --download-workers 4
python scripts/verify_chbmit_subset.py --require-edf
```

Read [DATA_CARD.md](DATA_CARD.md) and [docs/CHBMIT_SUBSET_SELECTION.md](docs/CHBMIT_SUBSET_SELECTION.md) before changing the cohort. The downloader refuses to exceed 2 GiB.

## Run

Inspect a local excerpt:

```powershell
neurosignal inspect data\raw\chbmit_subset\chb02\chb02_16.edf --start-sec 100 --duration-sec 30
```

Run the three patient-grouped experiments after verification, then refresh tables and figures from the saved outputs:

```powershell
neurosignal run-classical
neurosignal run-compact
neurosignal run-epint
python scripts/generate_result_artifacts.py
python scripts/generate_scientific_figures.py
```

Open the local explorer:

```powershell
streamlit run neurosignal\app.py --server.address 127.0.0.1 --server.port 8501
```

The app reads files on the machine. It shows source metadata, excerpt quality, spectra, summary seizure intervals, and saved experiment outputs.

## Documentation

| Document | Contents |
| --- | --- |
| [MODEL_CARD.md](MODEL_CARD.md) | Models, training scope, and claim limits |
| [DATA_CARD.md](DATA_CARD.md) | Cohort, labels, and what is not redistributed |
| [REPRODUCIBILITY.md](REPRODUCIBILITY.md) | Environment, acquisition, and experiment commands |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Package layout and data flow |
| [docs/EXPERIMENT_PROTOCOL.md](docs/EXPERIMENT_PROTOCOL.md) | Split, threshold, and event metrics |
| [docs/MODEL_AUDIT.md](docs/MODEL_AUDIT.md) | EpiNT revision, hash, and compatibility gate |
| [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) | Setup and run failures |
| [reports/release/RELEASE_NOTES.md](reports/release/RELEASE_NOTES.md) | Pilot results written for a public release |
| [reports/release/RELEASE_CHECKLIST.md](reports/release/RELEASE_CHECKLIST.md) | What was checked before release |

## License and citation

NeuroSignal source code is released under the MIT License. See [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Dataset terms and checkpoint terms are separate from that license.

If you use this software, cite it together with the CHB-MIT dataset and, when the pretrained encoder is used, the EpiNT paper and Braindecode. A citation record is in [CITATION.cff](CITATION.cff).
