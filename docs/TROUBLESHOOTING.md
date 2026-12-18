# Troubleshooting

This guide records actual environment, data, and runtime issues verified on Windows with Python 3.11.9 and pip.

## Missing Tcl/Tk or GUI backend errors in Matplotlib

Symptom: `neurosignal inspect` or plotting raises a `_tkinter.TclError` on Python installations without Tcl/Tk.

Resolution: `neurosignal/cli.py`, `neurosignal/app.py`, and `scripts/generate_result_artifacts.py` force `matplotlib.use("Agg")` before importing `pyplot`. Keep `MPLBACKEND=Agg` if running custom plotting scripts in headless shells.

## PowerShell script activation blocked

Symptom: `.\.venv\Scripts\Activate.ps1` fails under restricted execution policy.

Resolution: Do not modify machine-wide execution policy unless required. Invoke the virtual environment interpreter directly:

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m neurosignal --help
```

## PyTorch and EpiNT on a CPU-only Windows machine

Symptom: `torch.cuda.is_available()` returns `False`, or CPU runs hit high memory/thread contention.

Resolution: Install the official CPU PyTorch wheel (`torch>=2.5,<3`), keep `inference_batch_size` small (`2` for `neurosignal run-epint`), and let `run-compact` bound CPU threads (`torch.set_num_threads(min(4, os.cpu_count()))`). Run `neurosignal audit-epint` before `neurosignal run-epint`.

## EDF dummy channels (`-` and `.`)

Symptom: CHB-MIT EDFs include placeholder channels labeled `-` or `.` (for example `chb18/chb18_29.edf` has five `.` channels holding constant `0.195 uV`).

Resolution: `neurosignal.data.edf.is_scalp_eeg_channel` rejects any channel name without alphanumeric characters as well as non-EEG channels (`ECG`, `EKG`, `VNS`, `EMG`, `EOG`, `EDF ANNOTATIONS`). Do not map or interpolate dummy channels as EEG.

## MNE EDF export error (`edfio` missing)

Symptom: Calling `mne.export.export_raw(..., fmt="edf")` fails with `ModuleNotFoundError: No module named 'edfio'`.

Resolution: NeuroSignal only reads EDFs via MNE and writes synthetic EDF test fixtures directly in binary EDF format, so `edfio` is not required.

## PhysioNet HTTP 502 or interrupted EDF downloads

Symptom: Transient HTTP 502 errors or stalled transfers during `scripts/download_chbmit_subset.py`.

Resolution: Re-run the downloader with `--only-edf --download-workers 4`. It preserves `.part` files for HTTP range resume, verifies official sizes and SHA-256 hashes, and enforces the `2 GiB` hard cap.
