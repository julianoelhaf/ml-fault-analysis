# Archived PROTECT-90 scores

Run `python tools/verify_snapshot.py` from the repository root. This checks
CSV integrity and recomputes five-fold aggregates without training. See
[method sources](../docs/PROVENANCE.md) and [input formats](../docs/RESULTS.md).

## Historical references

`historical/reference.csv` records ICASSP and ISGT archive values at their
available precision, including a status for four absent FD references
(SVC 30 ms, Stacking 30/40/50 ms). The 206 available rows are also provided
as `historical/cli_reference.csv` in the reference reader's input format.
These are protocol references. An archived value does not imply that the
paper printed that cell.

## Reproduction

`reproduction/folds.csv` contains 1,050 scores. FD and FLI use macro F1
and sample SD. FC uses macro F1, FL uses MAE in percent of line length,
both with population SD. Each fold contributes equally. Round once after
aggregation. Deltas in configurations.csv are reproduction minus reference.
Blank deltas indicate missing evidence. FC logistic regression at 10 and
50 ms differs at full precision. Keep both versions.

For FL Stacking at 10, 20 and 30 ms, the Woody repeats match the three
original metrics at log precision. The alternative TinyFat results remain
in tinyfat_stacking.csv. Never pool them. For the 15 Woody rows the
evidence digest covers the sorted-key Python JSON serialization of the
corresponding string-valued stacking_evidence.csv row, using default
separators. Other digests are inherited from the archived result importer.

## Extension to 14 models

`extension/folds.csv` contains 350 further scores for the seven FC and seven
FL models that the ISGT paper does not report. Together with the reproduction
tables, all 14 models are available for every task and window length. The
runs use the ISGT folds, preprocessing, metrics and population SD, with
scikit-learn 1.7.2 and the package model settings. Stacking uses the ISGT
inner split. The ISGT paper gives no reference for these models, so
`extension/configurations.csv` has no deltas.

Every score was recomputed from its stored predictions. Test rows and
targets match the ISGT reproduction. The digests identify the prediction
files. The FC support vector machine at 20 to 50 ms was trained as separate
class pairs and combined with the voting rule of scikit-learn. Three folds
at 20 ms were also trained in one piece and gave identical predictions.

Stochastic gradient descent diverges for FL, with a mean MAE above 10^9 percent
of line length. The values are kept as computed.

## Supplementary preprocessing controls

All control summaries report macro F1 with sample SD over five folds.
The RF FLI experiment crosses window-wise MinMax (1 enabled, 0 omitted)
with training population (full=1 includes validation episodes). Both
arms use feature standardization. N4 compares the original baseline
with standardization alone. Its 700 planned keys include 90 N1/N2 rows
and ten RF rows reused once with full=0. Only complete groups enter
n4_summary.csv. n4_missing.csv records the snapshot gaps and the initial
plan state. N5 crosses MLP seeds with MinMax on/off. Compare like seeds.

Supplementary SHA-256 values identify the private prediction archives.
Scores were checked against their stored labels and predictions. The
CSV checker requires neither raw predictions nor credentials. It verifies
numeric consistency, not a fresh fit. Snapshot hashes normalize CRLF to LF.
