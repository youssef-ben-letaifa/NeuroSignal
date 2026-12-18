# Dataset card: CHB-MIT capped pilot

## Source and terms

- Dataset: CHB-MIT Scalp EEG Database, PhysioNet version 1.0.0.
- DOI: [10.13026/C2K01R](https://doi.org/10.13026/C2K01R).
- Official source: [PhysioNet record](https://physionet.org/content/chbmit/1.0.0/).
- Terms: Open Data Commons Attribution License v1.0. Dataset access and attribution terms are separate from NeuroSignal's source-code license.
- The database is not redistributed by this project. Raw files remain in the ignored local directory `data/raw/chbmit_subset/`.

## Selection summary

The selected development cohort contains cases `chb02`, `chb03`, `chb05`, `chb08`, `chb10`, `chb12`, `chb13`, `chb14`, `chb16`, and `chb18`. Each contributes one seizure-annotated EDF and one separate EDF whose summary contains zero seizure intervals. That is 20 EDFs, 18 summary events, ten cases, and a 0.9055 GiB complete planned download including indexes, 24 current case summaries, and the selected binary annotation sidecars.

The deterministic file list, byte counts, checksums, event times, and split are in [the subset manifest](../data/manifests/chbmit_subset_manifest.json). The selection rationale and cap calculation are in [CHBMIT_SUBSET_SELECTION.md](CHBMIT_SUBSET_SELECTION.md).

## Source-data audit notes

The downloaded current `RECORDS` and seizure indexes list 686 EDF paths and 141 seizure-bearing paths; all 24 summaries parse to 197 seizure intervals. The overview page still reports 664, 129, and 198. Ten `chb24` files are index-only, and the summary/index assign one case 7 event to different file numbers. The selected ten cases are unaffected: every selected EDF is present in the applicable indexes; the ten selected `.seizures` sidecars decode to the same 18 intervals as the selected summaries.

Every selected EDF is individually checked for byte length, official checksum, sampling rate, duration, channel labels, and physical units. The complete machine-readable report is `data/reports/chbmit_subset_validation.json`.

## Known limitations

- A ten-case subset with two held-out test cases is a small software/methods pilot.
- CHB-MIT is a pediatric epilepsy cohort and does not represent all seizure populations or recording environments.
- Files called comparison recordings have no seizure interval in their summary; they are not asserted to be clinically seizure-free.
- Gaps between EDF files are not continuous recordings and are never joined silently.
- Channel lists, extra physiological channels, dummy channels, and recording lengths vary.
- The subset is not a clinical validation study and cannot support patient-care claims.
