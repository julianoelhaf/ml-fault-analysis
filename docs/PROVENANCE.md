# Methods and data

This package implements classical estimators with scikit-learn for the
PROTECT-90 release. The catalog identifies methods by their original task.
The additional task assignments extend the comparison. A shared family name
alone does not establish a numerical reproduction of a paper.

## Methods to cite

* FD and FLI. Julian Oelhaf, Georg Kordowich, Paula Andrea Pérez-Toro,
  Tomás Arias-Vergara, Andreas Maier, Johann Jäger and Siming Bayer.
  [A Systematic Evaluation of Machine Learning Methods for Fault Detection and
  Line Identification in Electrical Power Grids](https://doi.org/10.1109/ICASSP49660.2025.10890544).
  ICASSP 2025.
* FC and FL. Julian Oelhaf, Georg Kordowich, Changhun Kim, Paula Andrea
  Pérez-Toro, Christian Bergler, Andreas Maier, Johann Jäger and Siming Bayer.
  [Controlled Comparison of Machine Learning Models for Fault Classification
  and Localization in Power System Protection](https://arxiv.org/abs/2510.00831).
  ISGT Europe 2026.

## Data and derived files

Georg Kordowich, Julian Oelhaf, Christian Bergler, Andreas Maier, Johann
Jäger and Siming Bayer. [PROTECT-90 v1.0.0](https://doi.org/10.5281/zenodo.21109169),
2026, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The six JSON profiles add train, validation and test roles to episode IDs
from the dataset. Retain the dataset attribution with these derived files.
The package includes no original waveforms, trained models or raw predictions.

The archived profiles support paired comparisons with
[DL Fault Analysis](https://github.com/julianoelhaf/dl-fault-analysis).
The optional `protect90-v1` profile is provided by
[GridWaveforms](https://github.com/julianoelhaf/GridWaveforms). It is a
separate protocol for future comparisons. Report the profile, task, window
duration, eligibility criteria, scaling, estimator settings and software versions.
For FD also report the target definition.

## Reference check

The [10 ms random forest example](../examples/rf_fli_10/check.py) checks
archived FLI scores and prediction digests under two preprocessing settings.
It uses archived folds. The example is specific to those settings.
The package verifies the input waveform and index digests independently
of model fitting. The six profile files are checked against the packaged
manifest and each episode must occur exactly once in the outer test sets.
