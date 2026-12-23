<h1 align="center">Machine Learning for Fault Analysis in Power System Protection</h1>

<p align="center">
  <a href="https://github.com/julianoelhaf/ml-fault-analysis/actions/workflows/verify.yml"><img src="https://img.shields.io/github/actions/workflow/status/julianoelhaf/ml-fault-analysis/verify.yml?branch=main&label=Tests" alt="Test status on main"></a>
  <a href="https://github.com/julianoelhaf/ml-fault-analysis/releases"><img src="https://img.shields.io/github/v/release/julianoelhaf/ml-fault-analysis?label=Release&color=33465C" alt="Latest release"></a>
  <a href="https://doi.org/10.1109/ICASSP49660.2025.10890544"><img src="https://img.shields.io/badge/IEEE-ICASSP_2025-2457AD" alt="ICASSP 2025 paper (IEEE)"></a>
  <a href="https://arxiv.org/abs/2510.00831"><img src="https://img.shields.io/badge/arXiv-2510.00831-B31B1B" alt="ISGT Europe 2026 preprint (arXiv)"></a>
  <a href="https://doi.org/10.5281/zenodo.21109169"><img src="https://img.shields.io/badge/Dataset-PROTECT--90-00645C" alt="PROTECT-90 dataset"></a>
</p>

How well do classical models detect, classify, and locate faults on power lines? This benchmark compares 14 models per task on [PROTECT-90 v1.0.0](https://doi.org/10.5281/zenodo.21109169), following the protocols of our ICASSP and ISGT papers.

| Benchmark | Scope |
| --- | --- |
| **Tasks in [ICASSP 2025](https://doi.org/10.1109/ICASSP49660.2025.10890544)** | Fault detection and faulted-line identification with 14 models |
| **Tasks in [ISGT Europe 2026](https://arxiv.org/abs/2510.00831)** | Fault classification and fault localization with 7 models each |
| **Extension** | The other 7 models for classification and for localization, following the ISGT protocol |
| **Window lengths** | 10, 20, 30, 40, and 50 ms |
| **Linear models** | Linear or logistic regression, ridge, stochastic gradient descent |
| **Neighbors and kernels** | k-nearest neighbors, support vector machine |
| **Trees** | Decision tree, random forest, extra trees |
| **Boosting and ensembles** | AdaBoost, histogram gradient boosting, bagging, voting, stacking |
| **Neural network** | Multilayer perceptron |

All scores for every model and window length are in the [archived results](results/SNAPSHOT.md).

## Quick start

From the repository root, in a Python 3.11 or 3.12 virtual environment:

```sh
python -m pip install --no-deps -r requirements-github.txt
python -m pip install -e .
python -m ml_fault_analysis
python tools/verify_snapshot.py
```

[Experiment guide](docs/USAGE.md) · [Verify and aggregate runs](docs/RESULTS.md) · [Tables and figures](docs/FIGURES.md) · [Methods and data](docs/PROVENANCE.md)

## Citation

Cite the paper for the methods you use, the dataset version, and this software ([CITATION.cff](CITATION.cff)).

**ICASSP 2025**, fault detection and line identification

```bibtex
@inproceedings{oelhaf2025faultDetection,
  author    = {Oelhaf, Julian and Kordowich, Georg and Pérez-Toro, Paula Andrea and Arias-Vergara, Tomás and Maier, Andreas and Jäger, Johann and Bayer, Siming},
  title     = {A Systematic Evaluation of Machine Learning Methods for Fault Detection and Line Identification in Electrical Power Grids},
  booktitle = {2025 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)},
  year      = {2025},
  pages     = {1--5},
  doi       = {10.1109/ICASSP49660.2025.10890544}
}
```

**ISGT Europe 2026**, fault classification and localization

```bibtex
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

[MIT software license](LICENSE) · [Data attribution](DATA-NOTICE.md)
