# Research brief

Status: discovery-stage protocol, not a report of results  
Review date: 2026-12-17

## Problem and intended use

Continuous scalp EEG seizure-event detection is an imbalanced, patient-variable time-series task. A useful research tool must preserve the original recording and annotation provenance, evaluate complete recordings as events, and report false alarms and detection delay alongside window metrics. The initial project target is offline research on CHB-MIT, a pediatric hospital cohort. It is not seizure forecasting, a diagnosis, or a clinical alarm.

## Research question

On a documented, patient-disjoint CHB-MIT pilot cohort, how do transparent hand-engineered features and a compact task-trained EEG model compare with a frozen, epilepsy-pretrained EpiNT representation when all are evaluated on the same continuous recordings using event-level seizure sensitivity, false alarms per non-ictal hour, and latency?

The pilot will test feasibility and reproducibility. It will not claim a definitive benchmark or clinical generalization. The sample will be capped at 2 GiB of all CHB-MIT content and selected from current official metadata before EEG download.

## Hypothesis to challenge

The initial working hypothesis is that a frozen EpiNT representation may be competitive with compact task-trained baselines under patient-disjoint evaluation. This is not assumed to be true: EpiNT's paper reports cross-subject CHB-MIT results for a different task (preictal/interictal seizure prediction), and its authors report domain-shift concerns. The present event-detection task and the released pretrained backbone must be evaluated independently; published window scores will not be treated as expected results.

## Contribution candidate and novelty boundary

The candidate contribution is a reproducible, local-first implementation that connects raw EDF provenance and seizure annotations to a predeclared patient-grouped experiment and event-level evaluation. It would make the model, preprocessing, label policy, event matching, thresholds, and patient-wise failures inspectable. This is a software/methods reproducibility contribution, not a novel neural architecture or a first evaluation of EpiNT on CHB-MIT.

This framing is deliberately narrow. EpiNT already reports cross-subject CHB-MIT experiments, and the 2026 OpenEEG-Bench repository includes a CHB-MIT window-classification task. Published CHB-MIT seizure detectors have also reported continuous event sensitivity, false detections, and latency. Any paper must therefore compare protocols directly, state that the cohort is a capped pilot, and avoid priority/novelty claims unless a fuller search supports them.

## Scope

- EDF/EDF+ metadata and signal inspection with original channel names and units preserved.
- Explicit parsing and reconciliation of CHB-MIT summaries and annotation sidecars.
- Reproducible signal-quality, time/frequency feature, and visualization paths.
- A classical feature baseline, a compact task-trained model if compute permits, and a frozen EpiNT backbone only after provenance and inference compatibility checks.
- Patient-grouped splits made before window extraction; validation-only selection of thresholds and post-processing.
- Continuous-recording event evaluation with patient-wise reporting.
- A Windows/Python-venv/pip workflow and a local research UI.

## Non-goals

- Seizure prediction/forecasting, epilepsy diagnosis, or clinical/real-time alarm claims.
- Pretraining a foundation model from scratch.
- Treating unannotated intervals as clinically verified normal EEG.
- Claiming that montage-independent architecture alone makes EpiNT representations physiologically equivalent across bipolar and referential channels.
- Downloading the full CHB-MIT database, downloading additional datasets, or uploading EEG to a cloud service.
- Claiming generalization to adults, other hospitals, or prospective practice from a small pediatric cohort.

## Evidence and capability limits

The discovery reviewed PhysioNet's CHB-MIT version 1.0.0 record, the EpiNT paper and Braindecode model card, Braindecode/OpenEEG-Bench documentation, and work on patient-level evaluation and EEG leakage. The plugin directory listed Life Sciences Literature and Life Sciences Databases but reported both as not installed in this session; no dedicated pstack tool was connected. Research therefore used the available web search and direct authoritative pages. Helical's current [official model catalogue](https://www.helical.bio/models) covers gene, transcriptomic, and cell-data model families; it does not document a scalp EEG model or input contract, so Helical is not applicable to this EEG task. The capped CHB-MIT subset has been acquired and validated, and the local EpiNT provenance and real-sample inference gate has passed.

## Decision gate

Proceed with a pilot only if the official CHB-MIT file index and subject summaries yield a safe, exact sub-2-GiB multi-patient manifest with usable seizure and unannotated monitoring periods. After the cohort is known, finalize group splits and inference feasibility. If the capped sample cannot support a held-out patient test with enough seizure events, report only software validation/descriptive pilot outcomes and mark comparative generalization incomplete.
