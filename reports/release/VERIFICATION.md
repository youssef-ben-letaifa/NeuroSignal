# Verification summary

Audit date: 2026-12-18  
Release: 0.1.0

Checks below were run on the tree that produced release 0.1.0. Commands assume an activated virtual environment.

| Check | Command | Result |
| --- | --- | --- |
| Subset checksums, headers, and sidecars | `python scripts/verify_chbmit_subset.py --require-edf` | 59 files, 972,286,747 bytes, 10/10 sidecars match 18 intervals, 20/20 headers at 256 Hz in µV |
| EpiNT compatibility | `neurosignal audit-epint` | `chb02/chb02_16.edf`: `(1, 23, 3072)` µV to a finite 512-d vector on CPU |
| Tests | `python -m pytest --cov=neurosignal --cov-report=term-missing` | 24 passed |
| Lint and bytecode | `ruff check .` and `python -m compileall -q neurosignal scripts tests` | No errors |
| Result tables | `python scripts/generate_result_artifacts.py` | Aggregate CSV and comparison figure regenerated from saved run JSON |

## Numeric agreement

Release-note metrics match the saved `experiment.json` files:

| Run | Input channels | Matched events | Event F1 | FA/h | Window AUROC |
| --- | ---: | ---: | ---: | ---: | ---: |
| `classical_20261218T092220Z` | 23 | 2 / 5 | 0.182 | 3.807 | 0.917 |
| `compact_cnn_20261218T093748Z` | 23 | 2 / 5 | 0.444 | 0.508 | 0.746 |
| `epint_20261218T092952Z` | 23 | 1 / 5 | 0.027 | 17.259 | 0.577 |

## Corrections included in this release

- Scalp-channel selection rejects every non-alphanumeric name, so constant placeholder channels are not treated as EEG.
- Case-wise sensitivity plots keep seizure-file scores when a comparison file in the same case has no reference events.

The manuscript, its bibliography, and the full figure set used for local writing are kept outside the public repository.
