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
