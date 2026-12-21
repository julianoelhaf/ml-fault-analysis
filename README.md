# ML Fault Analysis

Classical machine learning for PROTECT-90. This package implements the model
families evaluated in ICASSP (FD and FLI) and ISGT (FC and FL) and extends
the catalog to 14 estimators per task. The reported subset refers to model
membership only. Reproducing numerical results also requires the original
splits, preprocessing, estimator parameters and software versions.

## License

The software uses the [MIT license](LICENSE). The [data notice](DATA-NOTICE.md)
covers the PROTECT-90 episode assignments.

## Scope and citation

FD denotes fault detection, FC fault classification, FLI faulted-line
identification and FL fault localization. See [methods and data](docs/PROVENANCE.md)
for references, data attribution and the scope of the numerical checks.
[CITATION.cff](CITATION.cff) describes this software release.

## Inspect the catalog

[Verify the installed wheel and record the environment](docs/RELEASE.md) before running experiments.

Use Python 3.11 or 3.12. Install the checksum-pinned GridWaveforms wheel
from GitHub Releases before installing this package. The ISGT extra
selects the scikit-learn 1.7.2 environment.

```bash
python -m pip install --no-deps -r requirements-github.txt
python -m pip install -e ".[isgt]"
python -m pip check
```

The commands below inspect the catalog and check the splits without fitting models.

```bash
python -m ml_fault_analysis
python -m ml_fault_analysis --paper isgt --reported-only
python -m ml_fault_analysis --task FL --model svm
python -m unittest discover -s tests -p test_splits.py -v
```

| Family | FD, FC, FLI | FL |
|---|---|---|
| ada_boost | AdaBoostClassifier | AdaBoostRegressor |
| bagging | BaggingClassifier | BaggingRegressor |
| decision_tree | DecisionTreeClassifier | DecisionTreeRegressor |
| extra_trees | ExtraTreesClassifier | ExtraTreesRegressor |
| hist_gradient_boosting | HistGradientBoostingClassifier | HistGradientBoostingRegressor |
| k_neighbors | KNeighborsClassifier | KNeighborsRegressor |
| linear | LogisticRegression | LinearRegression |
| mlp | MLPClassifier | MLPRegressor |
| random_forest | RandomForestClassifier | RandomForestRegressor |
| ridge | RidgeClassifier | Ridge |
| sgd | SGDClassifier | SGDRegressor |
| stacking | StackingClassifier | StackingRegressor |
| svm | SVC | SVR |
| voting | VotingClassifier | VotingRegressor |

The 42 reported taskâ€“model pairs and 14 extensions share one registry.
FD onset and presence are alternative targets for the same task.
The ISGT classifiers originally reported are MLP, histogram gradient boosting,
KNN, random forest, extra trees, ridge and logistic regression. The reported
regressors are stacking, MLP, voting, histogram gradient boosting, KNN,
decision tree and extra trees.

## Prepare PROTECT-90 inputs

The builder checks the GridWaveforms version and source digest before
processing inputs. Existing receipts from revision `c20d6a3` retain their
producer metadata. The reader verifies all partition files and the ordered
window index before reuse. Place the two original [PROTECT-90 v1.0.0](https://doi.org/10.5281/zenodo.21109169)
files in one directory:

- `hv_double_line_90kv_preprocessed_data.zip` (also accepted as `waveforms.zip`)
- `hv_double_line_90kv_labels.csv` (also accepted as `labels.csv`)

```bash
python -m ml_fault_analysis.scripts.prepare_windows build --data-dir DATA --work-dir WORK --workers 4
python -m ml_fault_analysis.scripts.prepare_windows verify --work-dir WORK
```

Replace DATA and WORK with the input and separate output directories.
Omit `--workers` for one process. Both commands default to 10, 20, 30, 40
and 50 ms. Repeat `--window-ms 10 --window-ms 50` to select a subset.
Allow at least 45 GiB of free space for all five widths in addition to the
download. Use a filesystem that supports hard links. Workers write disjoint
episode blocks. On success the verified files appear under
`WORK/windows/PROTECT-90/` with the build receipt written last.
The build refuses to replace incomplete or unrelated caches. Choose a new
work directory if a check fails.

For automatic preparation from Python:

```python
from ml_fault_analysis.data import open_or_build

if __name__ == "__main__":
    data = open_or_build("DATA", "WORK", 20, workers=2)
    print(data.x.shape, data.labels.shape)
```

The loader verifies existing partitions without requiring the original
archive. On a cache miss the builder checks the full ZIP and CSV SHA-256
before reading any pickle. Use trusted original files only. In each pass,
GridWaveforms extracts all requested widths from each episode, with legacy
alignment, recorded timestamps, a Â±80 ms interval, a 5 ms stride and all
windows retained. The API preserves full-precision times and adds physical
clearing time and simulation flags to the window labels.

Each partition contains the native raw float32 file, channel metadata,
manifest and Parquet labels, plus a local `.raw.ml.json` receipt. Verification
checks GridWaveforms conformance, source digest, channel order, label
coverage and the SHA-256 of every signal byte against frozen references.
An independent ordered digest covers the 14 common index fields, including
the two clearing flags derived from the recorded start and window duration.
New FC and FL label fields are outside this historical digest. The receipt
also binds the complete Parquet file and both JSON sidecars. Re-verification
reads all selected partitions. No model is fitted by these commands.

## Reproduce the PROTECT-90 protocols

Install each profile in a separate Python 3.12 environment. Use the wheel
command above with `.[icassp]` or `.[isgt]`. These extras pin the recorded
NumPy, pandas, SciPy and scikit-learn versions. A bare install allows a
range of scikit-learn versions. The training code checks the scikit-learn
version for each paper profile.

| CLI profile | Tasks and eligible windows | Scaling flags | Fold SD |
|---|---|---|---|
| `--split-protocol icassp` | FD on all windows with `--detection onset`, FLI on fault starts | `--minmax --standardize` | sample |
| `--split-protocol isgt` | FC on all windows, FL on fault starts | `--no-minmax --standardize` | population |

Both profiles require seed 42, a reported model and a numeric fold.
Omit `--dl-model`. The original ICASSP implementation used ten folds.
The PROTECT-90 experiments use five frozen outer folds and exclude 1,083
validation episodes per fold. FLI uses the same assignment through 50 ms.
ISGT uses five GroupKFold partitions, fitting on every non-test episode.
Its FL targets pass through float32 before conversion to float64.

The paper profiles standardize individual features on the outer training
pool before stacking. ICASSP uses five episode-grouped inner folds.
ISGT uses the default regression stacking splits. The latter can place
windows of the same training episode on both sides of an inner split.
The outer test episodes remain disjoint. Preprocessing time includes
the external standardization step in these profiles.

Inspect all roles and targets without fitting a model on a verified partition.

```python
from ml_fault_analysis.data.windows import verify
from ml_fault_analysis.evaluation import prepare_fold

data = verify("WORK", 10)
for protocol, task in (("icassp", "FD"), ("icassp", "FLI"), ("isgt", "FC"), ("isgt", "FL")):
    for fold in range(5):
        part = prepare_fold(data.labels, fold, task, 10, protocol=protocol,
                            detection="onset" if task == "FD" else None)
        print(task, fold, len(part.train_rows), len(part.validation_rows), len(part.test_rows))
```

For each task and duration, `paper_targets.json` records SHA-256 digests
of ordered eligible row indices and corresponding targets. Indices and
class IDs use little-endian int64 and FL uses little-endian float64.
The reference values come from the frozen window index, ISGT label
construction and source locations. These checks cover inputs and targets.
Agreement of predictions requires separate evidence.

## Select a paired reference split

The package includes six checksummed episode partitions from the 180
reference DL runs (four tasks, five durations, nine architectures).
Each partition covers 9,022 episodes with disjoint training, validation and
test sets. Every episode occurs in exactly one of the five outer test sets.

```python
from ml_fault_analysis.splits import load_fold

groups = load_fold("FC", 20, 0)
paired = load_fold("FLI", 50, 0, dl_model="gru")
```

FD and FL share a partition across durations. FC uses one for 10, 40 and
50 ms and separate partitions for 20 and 30 ms. FLI uses a common partition
through 40 ms. At 50 ms, lstm, rnn, tcn and tft retain it. The other five
(cnn, cnn_lstm, dilated_cnn, gru and inceptiontime) use a second partition.
Specify the reference architecture at 50 ms for FLI. Compare paired scores
only within the same partition and with matching targets and preprocessing.
The archive establishes episode membership, not within-batch ordering.

FC follows the ISGT class construction. IDs 0 through 10 denote no_fault,
AG, BG, CG, AB, AC, BC, ABG, ACG, BCG and ABC, respectively. Additional
event types in the helper library are outside PROTECT-90.

The paired protocol differs from applying the ISGT five-fold GroupKFold
procedure to these same inputs (scikit-learn 1.7.2). FL has identical outer
test sets. For FC, 7,190 episodes change test fold at 10, 40 and 50 ms,
7,237 at 20 ms and 7,309 at 30 ms. The paired protocol also excludes
1,083 validation episodes per fold from fitting for both tasks. These
observations compare split procedures on PROTECT-90.

### Optional shared PROTECT-90 split

For new comparisons use `--split-protocol protect90-v1` with the training CLI
or Slurm wrapper and choose a separate output directory. In Python, specify
`protocol="protect90-v1"` on `load_fold` or `evaluate_fold` with a numeric fold.
Omit `--dl-model` even for FLI at 50 ms. The default `archived` protocol keeps
the six historical profiles. The selected profile is recorded in each fold.
FD target semantics and scaling remain explicit choices.

GridWaveforms 0.3.0rc8 includes the frozen assignment and verifies its
checksum locally. No separate checkout or path override is required.
The option selects a shared partition only. Keep the original target,
preprocessing, training population and split settings for historical results.

## Evaluate a single fold from prepared data

Provide aligned GridWaveforms windows with shape (N, T, 48) in time-major
order (T = 64, 128, 192, 256 or 320 at 6.4 kHz) and a pandas label table.
Use the recorded_timestamps crop policy and a 5 ms stride. Pass a fold index (0 to 4) and, where required,
dl_model to evaluate_fold to record the reference profile in the result.
Alternatively, supply a custom mapping with train_groups, val_groups and
test_groups as episode IDs and omit dl_model.
Use data.x and data.labels from open_or_build. Check the split provenance before evaluation.
No training, validation or test assignment is inferred from row position.

```python
from ml_fault_analysis.evaluation import evaluate_fold

def run_one(windows, labels, fold, *, minmax, standardize):
    return evaluate_fold(
        windows, labels, fold, "FD", "random_forest",
        detection="onset", minmax=minmax, standardize=standardize,
        seed=42, jobs=1,
    )
```

- All labels require sample_id and status. An optional row column must match array order.
- FD requires detection="onset" (fault_start) or "present" (y_fault_present).
  Both positive-class and macro F1 are returned. The event status comes from
  the supplied labels. Historical time margins are not reapplied.
- FC uses all windows and assigns no_fault outside fault_start. The label
  columns event_type, y_phase_A, y_phase_B, y_phase_C and y_is_grounded
  determine the ten fault types using the PROTECT-90 GridWaveforms IDs.
- FLI uses y_fault_line or fault_target on fault_start rows. FC and FLI use macro F1.
- FL uses y_fault_location in percent of line length on fault_start rows.
  MAE is in that same unit. Predictions are not clipped.

The minmax switch controls joint scaling to [âˆ’1, 1] over time and all channels
of each window. The standardize switch controls feature-wise scaling fitted
on training rows. Both choices are required. For paired runs, stacking uses five inner folds
grouped by episode and fits each base scaler within its inner training fold.
Validation episodes are excluded from fitting. The returned dictionary contains
aggregate metrics. The caller controls persistence.

The paired reference environment uses scikit-learn 1.7.2. The defaults are
seed 42 and one worker. FC and FL use 100 trees with maximum depth 10 for random forest
and extra trees, and 100 boosting rounds for AdaBoost. FD and FLI ensembles
combine a decision tree, logistic regression and random forest. FC and FL
ensembles combine histogram gradient boosting and MLP. No parameter search runs.
Other estimator defaults follow the pinned scikit-learn version.

The feature matrix is materialized in memory. Large windows, dense linear
regression, kernel methods and nested ensembles may require substantial
memory and CPU time. Unit tests use small synthetic samples and check execution
and data selection. They do not measure predictive performance.

## Verify and aggregate saved results

Use the [training-free results audit](docs/RESULTS.md) for all 210 paper
configurations. It checks prediction files, recomputes fold scores, reports
missing folds and aggregates scores and timings for complete runs.

Generate [paper tables and figures](docs/FIGURES.md) from the checked CSV files.

## Train and reproduce the 10 ms FLI comparison

Prepare WORK as above (one width suffices with `--window-ms 10`). From the
repository root, use separate output directories for the two protocols.

```bash
python -m ml_fault_analysis.train run --work WORK --task FLI --model random_forest --window-ms 10 --standardize --minmax --jobs 4 --output outputs/rf/minmax
python -m ml_fault_analysis.train run --work WORK --task FLI --model random_forest --window-ms 10 --standardize --no-minmax --jobs 4 --output outputs/rf/no-minmax
python examples/rf_fli_10/check.py outputs/rf
```

The reference macro F1 values are 0.8213674 and 0.9945349 respectively
(unweighted means of five folds). Each test episode contributes one onset
window at this duration. Both runs use seed 42, 100 trees, the same folds
and a StandardScaler fitted only on the training rows. The check recomputes
macro F1 and verifies each fold against archived SHA-256 digests of ordered
(episode ID, true class, predicted class) triples encoded as little-endian
signed 64-bit integers. Other widths, tasks and estimators need separate
validation.

Use `--fold 0` through `--fold 4` for individual folds. Select both
`--[no-]minmax` and `--[no-]standardize` explicitly. FD requires
`--detection onset` or `--detection present`. In the default archived profile, FLI at 50 ms requires
`--dl-model` as described above. Each completed fold directory contains:

- `config.json` with input fingerprints, split profile, versions, seed and scalar model settings
- `predictions.parquet` with source row, episode, window index, target and prediction
- `metrics.json` with test scores and training and test counts
- `timing.json` with feature preparation, fit and batch prediction times in seconds
- `complete.json` with checksums of the four files

For paired runs, fit and predict times include pipeline transforms. Input verification is timed
once per invocation and recorded in each fold. Existing fold directories are
protected. Resume by running missing fold IDs individually. Summarization
checks hashes and matching configurations before writing `folds.csv` and
`summary.json` (mean and fold SD as specified above, with sample SD for paired runs).

### Slurm

Activate the environment on a shared filesystem. Prepare the inputs once.
The example requests resources for a 10 ms RF run. Adjust for other models,
longer windows and site limits. Job logs use the array and task IDs.

```bash
sbatch slurm/train.sbatch --work WORK --task FLI --model random_forest --window-ms 10 --standardize --minmax --output outputs/array
# After all five tasks finish
python -m ml_fault_analysis.train summarize --output outputs/array
```

Run `python -m unittest discover -s tests -v` for the full local test suite,
including small synthetic model fits. Keep generated outputs outside release archives.

### Inspecting the ISGT regression stack

Add `--stacking-diagnostics` to a training command with
`--split-protocol isgt --task FL --model stacking --no-minmax --standardize`.
The flag is optional. Each fold stores two additional checksummed files.
Keep these run-specific files private.

* `stacking.npz` uses global row indices in `train` and `test`.
  Each row of `inner_oof` holds one model's out-of-fold predictions in training
  order. Each column of `base` holds one model's test predictions. Both follow
  `names`. Compare `base @ coef + intercept` with the saved predictions.
  The outer training statistics are `mean` and `scale`.
* `environment.json` records the CPU model, requested CPUs and loaded thread
  pools. Pool limits do not measure actual CPU utilization.

The final regression retains its input matrix during the ordinary fit. Export
repeats base prediction after the prediction timer stops. No model is retrained.

## Numeric snapshots

[Reference scores, repeated runs and supplementary controls](results/SNAPSHOT.md)
are available as CSV files in the source distribution. Verify them without
training using `python tools/verify_snapshot.py`.
