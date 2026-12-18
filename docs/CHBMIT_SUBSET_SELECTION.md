# CHB-MIT subset selection

## Decision

The development cohort uses ten distinct CHB-MIT cases: `chb02`, `chb03`, `chb05`, `chb08`, `chb10`, `chb12`, `chb13`, `chb14`, `chb16`, and `chb18`. Each case contributes one EDF with at least one annotated seizure and one separate EDF whose official summary reports zero seizures. The case summaries give 18 annotated seizure intervals across the ten positive EDFs.

CHB-MIT is organized as 23 original cases from 22 subjects, with `chb21` belonging to the same subject as `chb01`; the current file tree also contains the later `chb24` case. The selected cases avoid the known `chb01`/`chb21` overlap. The intended patient-group split is fixed before windowing: six cases for training, two for validation, and two for test. The two-case test set makes this a software and methods pilot, not a definitive patient-independent benchmark.

## Selected recordings

All event times below are seconds from the beginning of the named EDF, as recorded in the official case summary. A comparison file means “no seizure annotation in the summary,” not clinically normal EEG.

| Case / split | Seizure EDF (bytes) | Annotated intervals (s) | Comparison EDF (bytes) |
|---|---:|---|---:|
| `chb02` / train | `chb02_16.edf` — 11,299,328 | 130–212 | `chb02_01.edf` — 42,399,744 |
| `chb03` / train | `chb03_01.edf` — 42,399,744 | 362–414 | `chb03_05.edf` — 42,399,744 |
| `chb05` / train | `chb05_06.edf` — 42,399,744 | 417–532 | `chb05_07.edf` — 42,399,744 |
| `chb08` / train | `chb08_02.edf` — 42,399,744 | 2670–2841 | `chb08_03.edf` — 42,399,744 |
| `chb10` / train | `chb10_12.edf` — 84,793,344 | 6313–6348 | `chb10_01.edf` — 85,028,864 |
| `chb12` / train | `chb12_08.edf` — 51,617,024 | 1426–1439; 1591–1614; 1957–1977; 2798–2824 | `chb12_19.edf` — 51,617,024 |
| `chb13` / validation | `chb13_40.edf` — 40,556,288 | 142–173; 530–594 | `chb13_02.edf` — 51,617,024 |
| `chb14` / validation | `chb14_04.edf` — 51,617,024 | 1372–1392; 2817–2839 | `chb14_01.edf` — 51,617,024 |
| `chb16` / test | `chb16_17.edf` — 51,617,024 | 227–236; 1694–1700; 2162–2170; 3290–3298 | `chb16_01.edf` — 51,617,024 |
| `chb18` / test | `chb18_29.edf` — 51,617,024 | 3477–3527 | `chb18_01.edf` — 40,680,192 |

Every file size was checked with a read-only HTTP `HEAD` request to PhysioNet's public object store. EDF SHA-256 values in the manifest come from the official `SHA256SUMS.txt`; the selected EDFs total 972,092,416 bytes. Files are chosen to preserve broad case coverage, include multiple annotated events where available, and include a within-case comparison recording. The two-hour `chb10` files are retained because the summary places its seizure at 6313 seconds.

## Full planned acquisition and cap

The plan includes the selected EDFs, all 24 current case summary files, the ten selected `.seizures` sidecars, and the small official `RECORDS`, `RECORDS-WITH-SEIZURES`, `SUBJECT-INFO`, `ANNOTATORS`, and `SHA256SUMS.txt` files. Their checked sizes produce this estimate:

| Content | Files | Planned bytes |
|---|---:|---:|
| Selected EDF recordings | 20 | 972,092,416 |
| Official indexes / provenance / checksum list | 5 | 89,365 |
| Case summaries (`chb01` through `chb24`) | 24 | 104,298 |
| Selected seizure annotation sidecars | 10 | 668 |
| **Total planned CHB-MIT content** | **59** | **972,286,747 (0.9055 GiB)** |

This is below the preferred 1.8 GiB target and the absolute 2 GiB cap, with over 1.09 GiB of headroom. The downloader counts the complete `data/raw/chbmit_subset/` tree, checks each remote size before transfer, resumes partial files where the server permits, verifies checksums, and checks the running byte total before writing each chunk. It does not request a ZIP or recursively crawl the dataset.

## Current-index audit findings

The manifest-approved metadata bundle has now been downloaded and checksum-checked. The local audit parsed all 24 current case summaries and found 686 EDF paths in `RECORDS`, 141 paths in `RECORDS-WITH-SEIZURES`, and 197 seizure intervals in the summaries. Those figures differ from the overview page's stated 664 files, 129 seizure-bearing files, and 198 intervals. The current index contains ten EDFs from `chb24` that are not listed in `chb24-summary.txt`; the seizure index lists `chb07_18.edf`, while the summary's event is assigned to `chb07_19.edf`. These source inconsistencies are outside the selected cases. Every selected EDF is present in both applicable indexes and its event intervals match its case summary. The full differences are recorded in [the index audit JSON](../data/reports/chbmit_index_audit.json).

The ten selected `.seizures` sidecars are compact binary MIT/WFDB annotation resources, not plain text. Their source checksums passed. The project decoder reads the 256 Hz resolution header, accumulates encoded start/duration deltas, and compares the reconstructed second-based intervals to the case summaries. All ten sidecars agree on all 18 selected seizure intervals. The EDF transfer command repeats these metadata, index, checksum, and sidecar checks as a mandatory gate.

## Preprocessing and analysis implications

- PhysioNet reports 256 Hz sampling for CHB-MIT, but the downloaded EDF headers will be checked individually for sample rate, duration, physical units, and channel labels. Channel lists are deliberately left unfilled in the planned manifest until the actual headers are read.
- EDFs can have differing channel lists, dummy `-` channels, extra signals, and gaps between consecutively numbered recordings. The reader must preserve the original channel names and timestamps; dummy or non-EEG channels must not be silently relabeled as EEG.
- Seizure intervals are file-relative. The selected sidecars will be compared with the corresponding summary intervals after download. Annotation disagreements will be recorded and block model evaluation until resolved.
- Train/validation/test assignment is by case and is applied before window creation. No window from one case may cross a split.
- Event-level results will be reported per held-out case as well as pooled. The limited two-case test split, pediatric cohort, one seizure EDF per case, and sparse annotation coverage limit generalization claims.

## Reproducible artifacts

- [Planned JSON manifest](../data/manifests/chbmit_subset_manifest.json) contains exact source paths, bytes, official EDF checksums, event intervals, split, and selection rationale.
- [Planned CSV manifest](../data/manifests/chbmit_subset_manifest.csv) provides the same selection in a tabular form.
- [Selection script](../scripts/select_chbmit_subset.py) regenerates the manifests and can validate the selections against the downloaded official indexes and summaries.
- The acquisition scripts place all CHB-MIT files under `data/raw/chbmit_subset/`; this directory must remain excluded from Git.

## Sources and attribution

- [CHB-MIT official PhysioNet record](https://physionet.org/content/chbmit/1.0.0/): dataset description, file indexes, sampling rate, case/subject relationship, annotations, and Open Data Commons Attribution License v1.0.
- [Official CHB-MIT file tree](https://physionet.org/files/chbmit/1.0.0/): exact recording and metadata resources.
- [Dataset DOI](https://doi.org/10.13026/C2K01R).

## Status

The Phase 2 selection gate is complete. All 59 planned resources are present and verified under `data/raw/chbmit_subset/`, totaling exactly 972,286,747 bytes (0.905513 GiB). The 20 selected EDFs pass official SHA-256 and header checks, and all ten selected sidecars reproduce the 18 selected summary intervals. No failures remain in `data/reports/chbmit_subset_validation.json`.
