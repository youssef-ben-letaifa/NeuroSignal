# Third-party notices

This repository's source code is MIT licensed. The following resources and their terms remain separate from the project license:

- **CHB-MIT Scalp EEG Database v1.0.0**: Open Data Commons Attribution License v1.0. Cite DOI [10.13026/C2K01R](https://doi.org/10.13026/C2K01R). Raw recordings are not redistributed here.
- **EpiNT pretrained checkpoint**: MIT per the [official Braindecode model card](https://huggingface.co/braindecode/epint-pretrained). The downloaded checkpoint is kept local and its exact commit and file hashes are recorded in the model audit.
- **Braindecode**: BSD-3-Clause software; cite its [Zenodo record](https://doi.org/10.5281/zenodo.17699192) and the original EpiNT paper if using the pretrained representation.
- **MNE-Python, NumPy, SciPy, scikit-learn, PyTorch, Streamlit, Matplotlib, Plotly, pytest, Ruff, and other dependencies**: each retains its own license. Exact installed versions are captured in the local environment lock/report; consult package metadata before redistribution.
- **Literature**: papers are cited for scholarship and are not bundled with the repository. The bibliography is in [paper/references.bib](paper/references.bib).

The downloader and application keep raw EDF recordings and model weights outside Git. No third-party dataset or checkpoint is embedded in the source distribution.
