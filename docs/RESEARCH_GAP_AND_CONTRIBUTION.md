# Research gap and contribution boundary

Review date: 2026-12-17

## What is already established

- Continuous seizure-event detection and patient-specific detectors on CHB-MIT predate this project by many years.
- Patient-independent seizure detection and event-level post-processing on CHB-MIT are active, established research topics.
- EpiNT's 2025 arXiv paper already reports cross-subject CHB-MIT evaluation, but that dataset task is interictal-versus-preictal prediction, not ictal event detection. Its public Braindecode checkpoint is documented as a pretrained backbone with no trained task head.
- OpenEEG-Bench includes a CHB-MIT window-classification task and standardizes foundation-model comparisons.
- EEG leakage and subject identity can inflate estimates when windows from one person are split across partitions. Patient grouping and patient-level summaries are necessary for the intended claim.

## Candidate research question

For a strict ≤2-GiB, multi-patient CHB-MIT pilot, what changes when a reproducible frozen-EpiNT-versus-compact-baseline comparison is evaluated on continuous seizure events rather than only window labels, with a prespecified patient-disjoint split, threshold policy, and false-alarm denominator?

This question is operational and comparative, not a claim that either EpiNT or event-level evaluation is new. It is only answerable if the selected cohort supports enough patients, seizure events, and non-ictal recording hours. The exact denominator must be computed from the downloaded manifest and verified annotation intervals.

## Contribution candidate

1. A tested raw-EDF-to-event pipeline that retains file checksums, original channel derivations, units, annotation provenance, and absolute time.
2. A predeclared patient-grouped comparison of a classical feature model, compact neural model if feasible, and frozen pretrained EpiNT encoder; all models receive equivalent 12-second windows for the primary comparison.
3. An event evaluator that generates matched seizure/event tables, false alarms per annotated non-ictal monitoring hour, detection latency, per-patient summaries, and plots directly from stored predictions.

The contribution is a reproducible software/methods artifact and a feasibility pilot. It does not include a new model architecture, a new dataset, clinical validation, or evidence of generalization beyond CHB-MIT.

## Novelty and claim limits

Do not claim:

- the first patient-independent CHB-MIT detector;
- the first EpiNT evaluation on CHB-MIT;
- an unbiased first foundation-model comparison on CHB-MIT;
- that windows are independent observations;
- that the EpiNT representation has no possible cohort overlap;
- that a 2-GiB subset represents the full cohort or other hospitals.

The EpiNT checkpoint's disclosed *pretraining* source list does not name CHB-MIT, but EpiNT's paper already used CHB-MIT for a distinct supervised downstream task. That prior literature exposure and any undisclosed data provenance must be discussed. The paper's CHB-MIT output is a prediction task result, not proof that the released checkpoint was trained on the same patients or labels.

## Decision conditions

- First verify source records, annotation agreement, and planned byte total. No file with unknown size enters a download manifest.
- Proceed to inferential comparison only with a patient-level test partition containing multiple patients and seizure events, plus validation patients for threshold selection.
- If the subset yields too few independent test patients/events, report the pipeline and patient-wise descriptive results as a pilot; mark generalization claims and paper conclusions incomplete.
- Compare the exact task and metric definitions in published benchmarks before writing any performance comparison.
- Include a larger, unexecuted expansion protocol; downloading or analyzing additional data requires a later explicit instruction.
