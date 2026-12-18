# Independent verification report: NeuroSignal

Audit date: 2026-12-18

## Verification status summary

- **Deterministic programmatic & artifact verification**: **VERIFIED** (executed directly on the final workspace state).
- **External read-only subagent review**: **BLOCKED (platform quota exhausted)** — subagent `dc94be15-fb58-45b8-a666-16f1b7e692bd` terminated with `RESOURCE_EXHAUSTED (code 429)`. Per project reporting standards, external subagent sign-off is marked blocked rather than substituted.

## Programmatic checks verified on final tree

| Check | Command | Observed outcome |
| --- | --- | --- |
| Subset checksums, headers & sidecars | `.\.venv\Scripts\python.exe scripts\verify_chbmit_subset.py --require-edf` | Passed: `59` files verified, `972,286,747` bytes (`0.905513 GiB < 2 GiB`), `10/10` `.seizures` sidecars match `18` summary intervals, `20/20` EDF headers parsed at `256 Hz` in `uV`. |
| EpiNT real-EDF gate | `.\.venv\Scripts\python.exe -m neurosignal audit-epint` (`data/reports/epint_sample_audit.json`) | Passed on `chb02/chb02_16.edf` at `130 s`: `(1, 23, 3072)` microvolts $\to$ `(1, 512)` finite features in `0.818 s` CPU (`model.safetensors` SHA-256 `a9550cc5...`). |
| Unit & synthetic pipeline tests | `.\.venv\Scripts\python.exe -m pytest --cov=neurosignal --cov-report=term-missing` | Passed: `24 passed`, `61%` overall statement coverage (`neurosignal.modeling` `100%`, `features` `94%`, `metrics` `91%`, `preprocessing` `90%`, `deep_learning` `90%`, `windowing` `88%`, `data.chbmit` `87%`, `experiment` `87%`, `data.edf` `79%`, `cli` `75%`). |
| Linter & bytecode compile | `.\.venv\Scripts\python.exe -m ruff check .` and `compileall -q neurosignal scripts tests` | Passed with zero errors. |
| Result artifacts & scientific figures | `scripts/generate_result_artifacts.py` and `scripts/generate_scientific_figures.py` | Passed: generated `paper/RESULTS_TABLE.md`, `reports/generated/results/*.csv`, and `11` PNG figures in `paper/figures/` (with `3` anatomical/hardware base assets in `paper/figures/assets/`, all visually inspected). |
| LaTeX cross-check | Programmatic check on `paper/neurosignal_report.tex` | Verified: all `11` `\includegraphics` figure paths exist (`>1 KB`), all `8` BibTeX citation keys resolve in `paper/references.bib`, and `30` `\begin/\end` environments balance (`pdflatex` binary is not installed on this Windows host). |
| Git safety & no-Conda policy | `.gitignore` & environment check | `.gitignore` excludes `data/raw/chbmit_subset/`, `data/checkpoints/`, `data/cache/`, `data/experiments/`, `reports/generated/`, and `.venv/`. No Conda dependency or hardcoded secret exists. |

## Numeric cross-check against saved experiment artifacts

All numeric tables and text in `paper/neurosignal_report.tex`, `paper/manuscript.md`, `paper/RESULTS_TABLE.md`, and `reports/release/FINAL_PROJECT_REPORT.md` match the three post-fix experiment directories:

- `data/experiments/classical_20261218T092220Z/experiment.json`: `test_metrics` `2/5` matched (`sens=0.400`, `prec=0.118`, `F1=0.182`, `FA/h=3.807`, `mean_latency=11.5 s`, `win_AP=0.064`, `win_AUROC=0.917`, `brier=0.014`).
- `data/experiments/compact_cnn_20261218T093748Z/experiment.json`: `input_shape=[23, 3072]`, `test_metrics` `2/5` matched (`sens=0.400`, `prec=0.500`, `F1=0.444`, `FA/h=0.508`, `mean_latency=-1840.0 s`, `win_AP=0.014`, `win_AUROC=0.746`, `brier=0.297`), `100.0%` alarmed windows (`300/300` per test EDF).
- `data/experiments/epint_20261218T092952Z/experiment.json`: `input_shape=[23, 3072]`, `test_metrics` `1/5` matched (`sens=0.200`, `prec=0.014`, `F1=0.027`, `FA/h=17.259`, `mean_latency=-33.0 s`, `win_AP=0.010`, `win_AUROC=0.577`, `brier=0.133`), `12.8%` alarmed windows.

## Findings resolved during verification

1. Fixed `neurosignal.data.edf.is_scalp_eeg_channel` so `.` dummy placeholder channels in `chb18/chb18_29.edf` (`0.19536 uV` constant) are excluded alongside `-` placeholders, then re-ran all three experiments and removed superseded pre-fix runs.
2. Fixed the case-wise sensitivity bar chart in `scripts/generate_result_artifacts.py` where `chb16` and `chb18` comparison files (`true_events=0`, `event_sensitivity=null`) overwrote seizure-file sensitivity in the plotting lookup dictionary.
3. Added `paper/neurosignal_report.tex` and `scripts/generate_scientific_figures.py` with `6` additional mathematical, signal-physics, and failure-diagnostic figures.
