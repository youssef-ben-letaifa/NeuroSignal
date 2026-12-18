# Environment report

Audit date: 2026-12-17 (Africa/Lagos)

## Execution location and workspace

- PowerShell 5.1 was running in the requested local Windows workspace on the C: drive. The working directory and C: volume were queried directly, confirming local execution.
- The workspace was inspected before edits. It contained only the hidden Windows `desktop.ini`; there was no `.git` repository, `.venv`, `AGENTS.md`, or existing project content to preserve.
- No project code, data, model, or environment has been created or downloaded yet.

## Machine and available resources

| Item | Observed value | Evidence / limitation |
|---|---|---|
| OS | Microsoft Windows `10.0.26300` | PowerShell/.NET runtime reported this version and build. The CIM query for OS details was denied by the environment. |
| CPU | AMD Ryzen 9 270 w/ Radeon 780M Graphics | Read from the local Windows processor registry. |
| Logical processors | 16 | .NET `Environment.ProcessorCount` and `NUMBER_OF_PROCESSORS`. |
| Physical memory | 31.26 GiB total; 15.67 GiB available at audit | Windows `GlobalMemoryStatusEx` API. |
| Graphics | Radeon 780M integrated graphics is listed with the CPU; no NVIDIA tooling was found | `nvidia-smi` is unavailable. A usable CUDA device was not detected. PyTorch device support will be verified in the project venv; assume CPU execution until that check. |
| C: volume | 952.71 GiB total; 646.79 GiB free | .NET `DriveInfo`. |
| PowerShell execution policy | All scopes `Undefined` | `Get-ExecutionPolicy -List`; no activation script has been run. |

The available C: space comfortably exceeds the 2 GiB CHB-MIT download ceiling and the recommended 1.8 GiB target. Disk capacity is not a blocker for the planned pilot; the strict project downloader still must enforce the dataset cap.

## Software inventory

| Software | Observed value |
|---|---|
| Python | `3.11.9` from the local Python 3.11 installation |
| pip | `24.0` |
| Python launcher (`py`) | Not available on PATH |
| Git | `2.56.1.windows.1` |
| Conda | No `conda` command found on PATH; Conda is not required or permitted for this project |
| `pstack` | Command unavailable; use the required inspect/specify/design/implement/test/review/document/ship workflow manually |
| PyTorch, MNE, Braindecode, NumPy, SciPy, pandas, scikit-learn, Streamlit, pytest | Not installed in the base Python environment |

Python 3.11.9 is a viable starting interpreter based on the current official documentation checked on 2026-12-17: Braindecode stable documentation requires Python 3.11 or newer, MNE stable documentation requires Python 3.11 or newer, and the PyTorch Windows page lists Python 3.10–3.14 support. The project will use `python -m venv .venv` and pip only. Exact package versions and a CPU-first PyTorch wheel will be selected and verified in the isolated environment after the research and data/model gates; no package has been installed.

## Tool and audit limitations

- Windows CIM queries were blocked by the execution environment, so OS and memory details were gathered through .NET/Windows APIs and the CPU model through the local registry instead.
- No NVIDIA GPU or `nvidia-smi` was detected. A later `torch.cuda.is_available()` check is still required after PyTorch installation; the execution plan is CPU-first.
- The plugin directory search found Life Sciences Literature and Life Sciences Databases entries, but both reported `installed: false`; their dedicated tools are not connected in this session. No pstack tool was available in the active tool inventory. Helical's [current model catalogue](https://www.helical.bio/models) lists gene, transcriptomic, and cell-data model families and does not document a scalp EEG model/input contract, so it was judged not applicable rather than added as a dependency.

## Commands and checks run

- `Get-Location`, `Get-ChildItem -Force`, and recursive `AGENTS.md` search in the workspace.
- `python --version`, `python -m pip --version`, `Get-Command py/python/conda/pstack`, and `git --version`.
- Python package metadata checks for the EEG/research stack listed above.
- `nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader` availability check; executable not found.
- PowerShell/.NET OS, processor-count, memory, disk, and execution-policy queries.
- `Get-CimInstance` was attempted for Windows OS/CPU/RAM details and returned access denied; it was not used as evidence for those fields.

## Phase 0 status

**Complete with noted detection limits.** The initial local Windows workspace, Python interpreter, storage, RAM, CPU, Git, and absence of Conda were checked. Available disk space was sufficient for the capped pilot.

## Project update

The isolated `.venv` uses Python 3.11.9 and pip; MNE, scikit-learn, Streamlit, pytest, and Ruff were installed from the project configuration. The 59-resource cohort is now present at the relative path `data/raw/chbmit_subset/` and fully validated. The active pretrained-model runtime and exact package versions are recorded in the final model/environment reports after installation.

The completed implementation environment uses PyTorch `2.16.0` (CPU build), Braindecode `2.1.0`, MNE `1.13.2`, NumPy `2.4.6`, SciPy `1.17.1`, scikit-learn `1.9.1`, Streamlit `1.68.0`, pytest `8.4.2`, and Ruff `0.17.8`. CUDA availability is `False`. The exact pip package lock is `requirements-lock.txt`.

## Current compatibility references

- [Braindecode stable installation documentation](https://braindecode.org/stable/install/install_pip.html)
- [MNE-Python stable installation documentation](https://mne.tools/stable/install/manual_install.html)
- [PyTorch: Start Locally](https://pytorch.org/get-started/locally/)
