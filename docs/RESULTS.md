# Verify and aggregate saved predictions

Run the following command from an installed environment. It reads all five
verified GridWaveforms partitions, saved receipts and test predictions.
It never calls a model or submits a job. Use a new directory for each report.

```bash
python -m ml_fault_analysis.results --work WORK --results INPUT --output REPORT --references references.csv
```

## Input layout

Choose a single source per task, family and window length. Use a dedicated
input directory containing only the intended experiment exports.
The grid has 14 FD and 14 FLI families, seven FC and seven FL families,
five durations and five test folds per configuration. Only these expected
keys are queried. Additional experiments outside the grid are ignored.

- Native paper profiles use `INPUT/native/TASK/FAMILY/MS/fold-J/`.
  For example, the training CLI output directory for the ICASSP 10 ms
  random forest would be `INPUT/native/FLI/random_forest/10`. Use the
  paper protocol flags from the README. A paired or shared split is not
  eligible for this grid.
- Historical ICASSP exports use
  `INPUT/icassp/FD_ONSET__RandomForestClassifier__W010__fold0/`
  or the corresponding FLI, estimator, duration and fold. Include
  `record.json`, `COMPLETE` and `predictions.parquet`.
- Historical ISGT exports use `INPUT/isgt/plan.json`,
  `INPUT/isgt/FC10.json` and the corresponding split files for the other
  tasks and durations. Include `INPUT/isgt/results/I/J.json` and
  `INPUT/isgt/results/I/J.parquet`. I is the zero-based plan position and
  J is the zero-based fold. The plan must map all 70 configurations uniquely.

The optional reference CSV has columns `task,family,window_ms,mean,sd,digits`.
Use the family identifiers from the package. Give the number of decimal
places for rounded sources, for example 7 for a seven-decimal archive.
Leave digits empty for full-precision values (absolute tolerance 1e-12).
Omit the row if there is no reference. Include only one row per key.
The three-decimal comparison uses the supplied reference precision and may
reflect intermediate rounding. Round the recomputed values only at display time.

## Output

- `folds.csv` covers all 1,050 positions. Each available fold is checked
  against its prediction checksum, input identity, test rows, episode IDs,
  window indices and targets. Scores are recomputed from predictions.
  A difference greater than 1e-12 from a recorded score is a score mismatch.
  Missing files, invalid receipts and score mismatches are distinguished.
- `configurations.csv` covers all 210 configurations. Missing and invalid
  fold IDs are zero-based. Only five verified folds of a single source
  yield unweighted means and standard deviations. ICASSP uses sample SD
  and ISGT uses population SD. FD, FC and FLI use macro F1. FL uses MAE in
  percent of line length. Deltas are recomputed minus reference.
- `summary.json` counts fold and configuration statuses and reference checks.

Preparation, fitting and batch prediction times are reported in seconds.
Preparation covers feature extraction and standardization as timed by the
producer. Prediction time per window is batch prediction time divided by
the test count, in microseconds. Its mean weights folds equally. It estimates
amortized compute time, not single-window latency. Worker counts are the
producer's reported settings. Hardware, threading and timing boundaries can
differ across exports. Timing statistics describe the recorded runs.

An incomplete grid is allowed by default. Exit status 1 flags invalid
results, mixed sources or a reference difference. With `--require-complete`,
status 2 flags missing folds when no other errors occurred. A missing
reference is reported separately. Verification of saved outputs does not
establish repeatability of a new fit.

A native receipt must agree with its metrics on seed, scaling, target
semantics and split profile. Episode counts are checked against the
prepared fold. A historical completion marker without its files is invalid.
Incomplete evidence cannot contribute to a published five-fold mean.

The ICASSP importer recomputes the canonical configuration digest and checks
the estimator class and scaler fit population. ISGT imports check the plan's
target, sampling rate, feature dimensions, fold settings, split counts and
estimator class. These checks cover recorded metadata. They cannot reconstruct
unrecorded settings or establish which rows a historical estimator saw.
