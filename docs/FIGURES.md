# Tables and figures from verified results

Run the [results audit](RESULTS.md) first. Use a new directory outside the
source tree for the generated files. The generator needs the two CSV files
from the same audit. It checks all 1,050 fold positions and reaggregates
the 210 configurations before writing LaTeX. It reads no model weights.

```bash
python -m ml_fault_analysis.figures --report REPORT --output FIGURES --results INPUT --work WORK
cd FIGURES
pdflatex -no-shell-escape -halt-on-error results.tex
```

The Python step produces editable TikZ and booktabs fragments, a standalone
article and a manifest with the input checksums. The optional compilation
step requires LaTeX with geometry, T1 fonts, booktabs, TikZ and graphicx.
For inclusion in a two-column article, use a full-width table or figure
and supply a caption and label in the parent document.

## Relationship to the papers

See [paper references](PROVENANCE.md). The figures present PROTECT-90
reevaluations with the verified protocols.

| Source item | Generated material |
|---|---|
| ICASSP fault detection and line identification heatmaps | FD.tex and FLI.tex with the respective original model order, descending window lengths, RF for random forest and a shared macro F1 scale. Cells add sample SD. |
| ISGT classification and localization tables | FC.tex and FL.tex retain the published columns and descending horizons. Cells show the mean and population SD. |
| ISGT localization by segment | segments.tex uses the 50 ms MLP only. The generator requires all five test predictions, their recorded hashes and verified line labels. The dashed line averages the four line MAEs equally. |
| ICASSP and ISGT runtime plots | time-FD.tex, time-FLI.tex, time-FC.tex and time-FL.tex distinguish all horizons. A common logarithmic scale accommodates KNN and SVC without axis breaks. Batch measurements cannot reproduce the original single-core or repeated inference benchmarks. |
| Topology diagrams, sliding window illustration and parameter tables | Experimental design material remains in the cited publications. Fold outputs do not define the network or simulation parameter ranges. |

Omit both optional arguments `--results` and `--work` to skip the
line-level plot. The manifest records whether that plot was generated.
A dash in a score table or heatmap means the full five-fold result is
unavailable. The CSV audit distinguishes missing, partial and invalid sets.
Timing plots omit these points. Only fully populated rows receive a best
mark. Exact ties share the mark. The generator rounds once to three decimals.
A result can agree with its saved predictions and differ from its independent
historical reference. The article explicitly flags such cases.
