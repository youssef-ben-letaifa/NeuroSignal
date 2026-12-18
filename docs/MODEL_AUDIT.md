# Pretrained model audit: EpiNT

## Candidate and task fit

EpiNT is the primary pretrained representation candidate for the pilot. The official Braindecode model card describes a channel-independent epilepsy EEG/iEEG transformer and provides `braindecode.models.EpiNT.from_pretrained`. The model input contract is 3,072 samples, 12 seconds at 256 Hz for scalp EEG, expressed in microvolts. Its encoder processes channels independently, so variable channel counts do not require fabricated electrode coordinates. The model card gives a 512-dimensional pooled feature representation and a 19.2M-parameter checkpoint.

The project will freeze the pretrained encoder and train a separate small task classifier on its pooled features. The released classification head is randomly initialized and will not be presented as a trained detector. The primary cohort-level split remains by CHB-MIT case.

## Provenance and license

The EpiNT model card identifies the source as `weights/representations.bin` at original repository commit `781e1d61`, with source SHA-256 `b4449974058fd6d314debeef0a09c05730a70e822f17244e88d1ee4e7d9a8b1d`. The Braindecode Hub release converts the 102 backbone tensors; the pretraining mask token is unused downstream. The model card labels the checkpoint MIT licensed. Preserve the copyright and license notice if distributing permitted model-derived assets.

The local download was pinned to Hugging Face repository revision `2cac9ae06e91d100bed9ff7acf0d8326dd25435b`. The downloaded `model.safetensors` is 76,789,328 bytes with SHA-256 `a9550cc54c2d0f8d103610db529a1046e91f056a5e3b10b3d33ec622ed6b4a5b`; the verified file list and sizes are in the ignored local `data/checkpoints/epint-pretrained/model_download_report.json`.

The model card lists 13 public pretraining sources, including TUH EEG/TUSZ, Siena, ZJNU, AUB, and several OpenNeuro/NEMAR resources. CHB-MIT is not named in the listed public sources, but the paper/model card note that unlisted private data may exist. The project therefore cannot establish zero pretraining overlap and will not claim that it does.

## Compatibility and planned use

- Source EDF sampling: PhysioNet reports 256 Hz; every selected EDF header must confirm the actual EEG rate.
- Input window: exactly 3,072 samples; incomplete tail samples are excluded.
- Units: MNE reads calibrated physical signals in volts; the adapter converts to microvolts before EpiNT.
- Channels: keep actual scalp EEG labels, drop dummy `-` and non-EEG channels, and do not fabricate referential channels from bipolar derivations.
- Output: call the model with `return_features=True`; feed the pooled feature to a separate classifier. The model head is not used as evidence of downstream training.
- Device: CPU is the verified local plan; no NVIDIA CUDA device was detected in the Phase 0 audit.

## Local verification status

The provenance and real-sample compatibility gate passed on the selected local EDF `chb02/chb02_16.edf` at 130 seconds. The calibrated and filtered input was `(1, 23, 3072)` in microvolts; Braindecode 2.1.0 returned a finite `(1, 512)` pooled representation in 0.82 seconds on CPU using Python 3.11.9, PyTorch 2.16.0+cpu, and MNE 1.13.2. The SHA-256 of the source EDF and downloaded checkpoint, input/output shapes, and timing are recorded in [the machine-readable sample audit](../data/reports/epint_sample_audit.json). The frozen-feature experiment can now proceed; no task head from the checkpoint is treated as trained.

## Sources

- [EpiNT Hugging Face model card](https://huggingface.co/braindecode/epint-pretrained)
- [EpiNT original code repository](https://github.com/RunKZhang/EpiNT)
- [Braindecode EpiNT API documentation](https://braindecode.org/stable/generated/braindecode.models.EpiNT.html)
- [EpiNT paper](https://arxiv.org/abs/2506.17068)
- [Braindecode pretrained-model guide](https://braindecode.org/stable/auto_examples/model_building/plot_load_pretrained_models.html)
