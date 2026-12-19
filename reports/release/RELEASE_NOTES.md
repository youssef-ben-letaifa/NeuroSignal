# Release notes

Release: 0.1.0  
Date: 2026-12-18  
Scope: source release of a 10-case CHB-MIT seizure-event detection pilot

## Summary

NeuroSignal 0.1.0 provides a tested path from verified EDF recordings to patient-grouped event metrics. The public repository contains the library, command-line tools, tests, subset manifest, model and data cards, and the figures in `docs/figures/`. Raw recordings, checkpoints, experiment artifacts, and the manuscript are local research files and are omitted from version control.

The pilot downloaded 59 CHB-MIT v1.0.0 resources (20 EDFs, summaries, indexes, and 10 `.seizures` sidecars): 972,286,747 bytes (0.91 GiB), under a 2 GiB cap. All 10 sidecars match the 18 summary seizure intervals. Headers are 256 Hz scalp EEG in microvolts. Channel names that are not alphanumeric, including `-` and `.` placeholders, are excluded before modeling.

The pretrained encoder is `braindecode/epint-pretrained` at revision `2cac9ae06e91d100bed9ff7acf0d8326dd25435b`. A compatibility check on `chb02/chb02_16.edf` mapped a `(1, 23, 3072)` microvolt window to a finite 512-dimensional embedding on CPU. The upstream task head is not used. The linear probe is fit on the six training cases only.

## Held-out results

Test cases: `chb16`, `chb18`. Reference events: 5. Analyzable background: 3.940 h. Thresholds maximize validation event F1.

| Model | Run ID | Val. threshold | Matched | Sensitivity | Precision | Event F1 | FA/h | Alarmed windows | Mean latency (s) | Window AP | Window AUROC |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Classical logistic regression | `classical_20261218T092220Z` | 0.10 | 2 / 5 | 0.400 | 0.118 | 0.182 | 3.807 | 2.2% | 11.5 | 0.064 | 0.917 |
| CompactEEGCNN | `compact_cnn_20261218T093748Z` | 0.35 | 2 / 5 | 0.400 | 0.500 | 0.444 | 0.508 | 100% | −1840 | 0.014 | 0.746 |
| Frozen EpiNT + linear probe | `epint_20261218T092952Z` | 0.70 | 1 / 5 | 0.200 | 0.014 | 0.027 | 17.259 | 12.8% | −33.0 | 0.010 | 0.577 |

Negative mean latency means the merged alarm began before the annotated onset. The compact network’s perfect window-alarm rate means its event F1 should be read together with the timeline plots, not as a calibrated detector.

These numbers support a methods and software pilot. They are not a clinical performance claim and do not estimate performance on the full CHB-MIT cohort or on other hospitals.

## What shipped

- Library and CLI for inspection, classical training, compact CNN training, and the frozen-encoder probe
- Patient-disjoint split enforced before windowing, with tests
- Subset manifest, index audit, and validation report under `data/`
- Model card, data card, reproducibility guide, and architecture notes
- Figures for architecture, cohort balance, filtering, windowing, a verified signal excerpt, and held-out comparison

## Reproduce

Follow [REPRODUCIBILITY.md](../../REPRODUCIBILITY.md). After the three `neurosignal run-*` commands, regenerate aggregate tables with `python scripts/generate_result_artifacts.py`. Scientific figure scripts write local manuscript assets; the images linked from the README are the copies under `docs/figures/`.
