# Verify a release locally

Use a fresh Python 3.12 environment and a clean source tree.
requirements-github.txt pins the GitHub release URL and SHA-256 for the
GridWaveforms wheel. Run the pinned installation in each fresh environment.

```bash
python -m pip install build
python -m build
python -m pip install --no-deps -r requirements-github.txt
python -m pip install dist/*.whl
python -m pip check
python tools/verify_release.py > release-check.json
python -m pip freeze --all > environment.txt
```

These commands use a POSIX shell. On Windows pass the exact wheel filename.
The verifier compares installed source and resource files against this tree,
normalizing CRLF to LF. It checks the citation version, GridWaveforms version
and reference folds. It requires no recordings, credentials or training.
Keep both output files with the wheel checksums and data manifest. Review
environment exports for local paths and private URLs before sharing.

Use PROTECT-90 v1.0.0 (DOI 10.5281/zenodo.21109169). The optional
`protect90-v1` split fixes the roles of 9,022 episodes across tasks and
window lengths. Retain the original protocols for historical experiments.
Matching episode roles alone does not establish identical input rows or
preprocessing.

## Experiment identity

Use separate Python 3.12 environments for the ICASSP and ISGT extras. After the wheel check, use a fresh environment
with the appropriate command for a numerical replay.

```bash
python -m pip install --no-deps -r requirements-github.txt
python -m pip install ".[icassp]"
# In another environment
python -m pip install --no-deps -r requirements-github.txt
python -m pip install ".[isgt]"
```

Record the estimator, task, window length, FD target where applicable,
preprocessing, seed, thread limits, split profile and training population.
For ICASSP use the FD or FLI protocol. For ISGT use FC or FL and include
validation episodes in the fit as specified by the protocol. For paired
comparisons use the archived profile for the reference architecture.
Specify the reference architecture explicitly for FLI at 50 ms.

Keep fold predictions, indices, timings, configuration, metrics and completion
checksums together. For FL stacking retain the inner predictions and fitted
meta-estimator diagnostics. Compare inputs and fold roles before comparing
metrics. Different linear algebra libraries and thread counts can change
floating-point results. Preserve the observed differences in a replay report.

See [provenance](PROVENANCE.md), [results](RESULTS.md) and
[figure generation](FIGURES.md).
