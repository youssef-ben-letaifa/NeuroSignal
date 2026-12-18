# Related work and methods review

Review date: 2026-12-17. This is a critical discovery summary; author-reported findings are identified as such and are not project results.

## Dataset and task definition

CHB-MIT is a public, versioned PhysioNet collection of continuous pediatric scalp EEG. The official v1.0.0 page states 42.6 GB uncompressed, ODC-By v1.0 terms, and DOI `10.13026/C2K01R`; it links the original MIT thesis and seizure-detection papers. The corpus is not a uniform set of independent windows: recordings, annotations, channel availability, and patient grouping matter. The original acquisition/analysis context is Ali Shoeb's 2009 thesis and the CHB-MIT PhysioNet release record, not a separate modern prospective benchmark.

Shoeb and Guttag's 2010 ICML paper is an important continuous event-detection reference. It explicitly studies *patient-specific* detectors trained from prior seizures; its reported 96% detection of 173 test seizures, median 3-second delay, and false-detection rate are author-reported, under that personalized protocol. Those results cannot be compared directly with a patient-disjoint frozen-representation pilot.

The 2024 review *Epileptic seizure detection using CHB-MIT dataset: The overlooked perspectives* highlights the mismatch between sample/window classification and seizure-event detection under severe imbalance. Continuous alarm evaluation needs event matching, false alarms per monitoring time, and clear seizure/non-seizure interval definitions. Accuracy alone is especially uninformative when positive ictal time is rare.

## Patient-independent evaluation and leakage

Shafiezadeh et al. (2023) compared random cross-validation with leave-one-patient-out evaluation for a *prediction* task using CHB-MIT and another dataset. Their paper reports a marked reduction in average accuracy under the patient-held-out strategy (roughly 80% to 50% for an XGBoost example). Because this is prediction rather than ongoing-seizure detection, it is methodological evidence about split choice, not a directly comparable detector result.

The 2024 paper *Data leakage in deep learning studies of translational EEG* describes leakage when segments from the same participant occur in both train and test sets, with examples including seizure-related EEG. Later work emphasizes even stronger window leakage when temporally overlapping windows cross the split boundary. These sources support splitting on patient/case before window extraction and reporting patient-level outcomes. Any fitted scaling, feature selection, threshold, or event post-processing parameter must also be learned without the final test patients.

## Pretrained EEG representation

Zhang et al.'s EpiNT manuscript (arXiv v1, 2025-06-20) proposes a channel-independent Transformer with masked reconstruction and frequency-domain quantization. The authors report pretraining over 2,741.1 hours and 1,199 patients and evaluate cross-subject downstream tasks. CHB-MIT appears in their downstream experiments as *interictal versus preictal seizure prediction*, not ongoing ictal event detection. Their paper reports that task-specific results on CHB-MIT and other cohorts, but the Braindecode Hub card describes the released object as the pretrained backbone: 102 backbone tensors from a pinned original commit, with the classification head omitted and randomly initialized. Therefore the paper establishes that EpiNT-on-CHB-MIT is not itself a new question; it does not show that this released checkpoint contains a trained CHB-MIT event-detection head.

The current Braindecode EpiNT card lists 13 public pretraining sources (including TUEP/TUSZ, Siena, OpenNeuro sources, ZJNU and AUB) and does not list CHB-MIT among those sources. This is reassuring but not proof of zero cohort overlap: source disclosure, participant identity, the exact checkpoint lineage, and the paper's separate downstream uses must be distinguished. Treat the model as having no *disclosed CHB-MIT pretraining source*, not as guaranteed independent. The released configuration expects 3,072 samples (12 seconds at 256 Hz for scalp EEG) in microvolts, has about 19.2 million parameters, and encodes channels independently. Independent channel encoding removes a fixed channel-count constraint; it does not establish physiological equivalence between CHB-MIT bipolar derivations and referential electrodes.

## Benchmarking and software context

Braindecode is a maintained Python/PyTorch toolbox and model hub for electrophysiology; its current documentation provides EpiNT and other pretrained models and a consistent model API. It is an implementation dependency, not a scientific contribution by itself.

The 2026 OpenEEG-Bench project (EUSIPCO proceedings and a public Braindecode repository) proposes a live, standardized EEG foundation-model benchmark and currently documents 12 datasets, including CHB-MIT. Its repository provides multiple frozen and parameter-efficient fine-tuning strategies. The documented benchmark inputs are pre-windowed, common preprocessing includes resampling to 100 Hz, and its CHB-MIT task is a 10-second window-classification task. It is highly relevant for model comparison and reproducibility, but the documented benchmark interface does not replace this project's planned raw EDF provenance, exact CHB-MIT subset acquisition, or continuous event/false-alarm analysis. It also means broad claims that a CHB-MIT EpiNT benchmark comparison is unprecedented are untenable.

A 2026 patient-independent CHB-MIT/TUSZ study reports continuous-recording evaluation and merges consecutive positive windows into candidate alarms. This is a close precedent for event-level patient-independent detector design; it further narrows the novelty case. The 2024 translational EEG leakage analysis and CHB-MIT review should be read alongside current benchmark papers rather than relying only on headline window F1 scores.

## Helical modality check

The current official Helical framework description characterizes its model suite around genomics, transcriptomics, and single-cell data. No scalp EEG/electrophysiological time-series input contract, sampling-rate/channel schema, or EEG model was found in the connected tool inventory or official project description. Helical is therefore not applicable to this project as audited on 2026-12-17; it should not be inserted into the EEG pipeline.

## Implications for this project

1. Keep ictal event detection distinct from preictal seizure prediction.
2. Split by patient before any windows are produced; fit preprocessing and choose thresholds only inside training/validation folds.
3. Treat EpiNT as a frozen representation whose task head must be trained locally. Document the checkpoint's pretraining lineage separately from the original paper's downstream experiments.
4. Keep original bipolar channel names and units. Check the actual EDF channels and model input numerically before accepting compatibility.
5. Evaluate complete recordings at event level. Report event sensitivity, false alarms/hour, precision/F1, latency and per-patient failures; retain window AUPRC only as a secondary view.
6. Describe the ≤2-GiB sample as a software/development pilot. Avoid publication-grade superiority or clinical-generalization claims unless patient/event coverage and external validation warrant them.

## Sources reviewed

- [CHB-MIT Scalp EEG Database v1.0.0, PhysioNet](https://physionet.org/content/chbmit/1.0.0/), DOI [10.13026/C2K01R](https://doi.org/10.13026/C2K01R).
- [Shoeb and Guttag, Application of Machine Learning to Epileptic Seizure Detection, ICML 2010](https://physionet.org/content/chbmit/1.0.0/shoeb-icml-2010.pdf); [Shoeb, PhD thesis, 2009](https://dspace.mit.edu/handle/1721.1/54669).
- [Shafiezadeh et al., Methodological Issues in Evaluating Machine Learning Models for EEG Seizure Prediction, Applied Sciences 2023](https://doi.org/10.3390/app13074262).
- [Data leakage in deep learning studies of translational EEG, 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11099244/).
- [Epileptic seizure detection using CHB-MIT dataset: The overlooked perspectives, 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11286169/).
- [Zhang et al., EpiNT, arXiv:2506.17068 v1, 2025](https://arxiv.org/abs/2506.17068); [Braindecode EpiNT checkpoint card](https://huggingface.co/braindecode/epint-pretrained).
- [Braindecode software release and citation](https://doi.org/10.5281/zenodo.17699192); [Braindecode documentation](https://braindecode.org/stable/).
- [Guetschel et al., Toward OpenEEG-Bench, EUSIPCO 2026](https://github.com/braindecode/OpenEEGBench).
- [Patient-independent EEG seizure detection using channel attention and dual-branch time-frequency features, Neural Computing and Applications (2026)](https://doi.org/10.1007/s00521-026-12518-w).
- [Helical project and documented modalities](https://github.com/helicalAI/helical).
