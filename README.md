# ML Fault Analysis

Classical machine learning for fault detection, fault classification, faulted-line identification, and fault localization on [PROTECT-90 v1.0.0](https://doi.org/10.5281/zenodo.21109169). The package provides the ICASSP and ISGT experiment protocols, 14 estimator families, and archived results.

## Papers and citation

- **Fault detection and line identification** · [A Systematic Evaluation of Machine Learning Methods for Fault Detection and Line Identification in Electrical Power Grids](https://doi.org/10.1109/ICASSP49660.2025.10890544), ICASSP 2025.
- **Fault classification and localization** · [Controlled Comparison of Machine Learning Models for Fault Classification and Localization in Power System Protection](https://arxiv.org/abs/2510.00831), ISGT Europe 2026 preprint.

Cite the paper for the methods you use, the dataset version, and this software. See [CITATION.cff](CITATION.cff) for the software citation and [methods and data](docs/PROVENANCE.md) for attribution.

<details>
<summary>BibTeX for both papers</summary>

```bibtex
@inproceedings{oelhaf2025faultDetection,
  author    = {Oelhaf, Julian and Kordowich, Georg and Pérez-Toro, Paula Andrea and Arias-Vergara, Tomás and Maier, Andreas and Jäger, Johann and Bayer, Siming},
  title     = {A Systematic Evaluation of Machine Learning Methods for Fault Detection and Line Identification in Electrical Power Grids},
  booktitle = {2025 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)},
  year      = {2025},
  pages     = {1--5},
  doi       = {10.1109/ICASSP49660.2025.10890544}
}

@misc{oelhaf2026faultClassification,
  author        = {Oelhaf, Julian and Kordowich, Georg and Kim, Changhun and Pérez-Toro, Paula Andrea and Bergler, Christian and Maier, Andreas and Jäger, Johann and Bayer, Siming},
  title         = {Controlled Comparison of Machine Learning Models for Fault Classification and Localization in Power System Protection},
  year          = {2026},
  eprint        = {2510.00831},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2510.00831v2},
  note          = {Version 2, accepted at IEEE PES ISGT Europe 2026}
}
```

</details>

## Quick start

From the repository root, in a Python 3.11 or 3.12 virtual environment:

```sh
python -m pip install --no-deps -r requirements-github.txt
python -m pip install -e .
python -m ml_fault_analysis
python tools/verify_snapshot.py
```

For a paper replay, use its pinned `icassp` or `isgt` extra in a separate environment. See the [experiment guide](docs/USAGE.md) for data preparation, splits, training commands, and Slurm.

[Archived results](results/SNAPSHOT.md) · [Verify and aggregate runs](docs/RESULTS.md) · [Generate tables and figures](docs/FIGURES.md) · [MIT software license](LICENSE) · [Data attribution](DATA-NOTICE.md)
