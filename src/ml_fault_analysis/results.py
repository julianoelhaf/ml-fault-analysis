"""Verify the complete PROTECT-90 paper grid and summarize without training."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data.windows import verify
from .evaluation import prepare_fold
from .models import model_names, TASKS
from .results_io import IC_SPLITS, isgt_index, read_fold, require

WIDTHS = (10, 20, 30, 40, 50)
TIMES = ("prepare_s", "fit_s", "predict_s", "predict_us_per_window")
KEY = ("task", "family", "window_ms")


def grid():
    for width in WIDTHS:
        for task in TASKS:
            for family in model_names(task, reported_only=True):
                yield task, family, width


def references(path):
    refs = {}
    if path:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                key = row["task"], row["family"], int(row["window_ms"])
                require(key not in refs and key in set(grid()), f"Duplicate or unknown reference: {key}")
                pair = float(row["mean"]), float(row["sd"])
                digits = int(row["digits"]) if row.get("digits") else None
                require(np.isfinite(pair).all() and pair[1] >= 0 and
                        (digits is None or 0 <= digits <= 15), "Invalid reference")
                refs[key] = (*pair, digits)
    return refs


def summarize(key, folds, reference=None):
    """Only complete and verified groups contribute scores or runtime statistics."""
    require(len(folds) == 5 and {x["fold"] for x in folds} == set(range(5)), "Expected folds 0-4")
    task, family, width = key
    valid = [x for x in folds if x["status"] == "verified"]
    missing = [x["fold"] for x in folds if x["status"] == "missing"]
    bad = [x["fold"] for x in folds if x["status"] not in ("missing", "verified")]
    ddof = int(task in IC_SPLITS)
    row = dict(task=task, family=family, window_ms=width, ddof=ddof,
               metric="mae_pct" if task == "FL" else "macro_f1",
               verified=len(valid), missing_folds=",".join(map(str, missing)),
               invalid_folds=",".join(map(str, bad)), comparison="incomplete",
               status="invalid" if bad else "missing" if not valid else "partial")
    if reference:
        row.update(reference_mean=reference[0], reference_sd=reference[1], digits=reference[2])
    if len(valid) < 5:
        return row
    if len({x["source"] for x in valid}) != 1:
        row.update(status="mixed_sources", comparison="incompatible")
        return row
    row.update(status="complete", source=valid[0]["source"], comparison="no_reference",
               workers=",".join(map(str, sorted({x["workers"] for x in valid}))))
    for field in ("score", *TIMES):
        values = np.asarray([x[field] for x in valid], dtype=float)
        row[field + "_mean"] = float(values.mean())
        row[field + "_sd"] = float(values.std(ddof=ddof))
    if reference:
        mean, sd, digits = reference
        actual = row["score_mean"], row["score_sd"]
        row.update(delta_mean=actual[0]-mean, delta_sd=actual[1]-sd)
        if digits is None:
            match = max(abs(row["delta_mean"]), abs(row["delta_sd"])) <= 1e-12
            row["comparison"] = "within_tolerance" if match else "different"
        else:
            match = all(round(v, digits) == round(r, digits) for v, r in zip(actual, (mean, sd)))
            row["comparison"] = "matches_precision" if match else "different"
        row["same_3dp"] = all(f"{v:.3f}" == f"{r:.3f}" for v, r in zip(actual, (mean, sd)))
    return row


def audit(results, work, refs):
    require(results.is_dir(), "Results directory does not exist")
    index = isgt_index(results / "isgt") if (results / "isgt").exists() else {}
    if index:
        require(set(index) == {k for k in grid() if k[0] not in IC_SPLITS}, "Unexpected ISGT plan")
    folds = []
    groups = []
    for width in WIDTHS:
        labels = verify(work, width).labels
        for task in TASKS:
            protocol = "icassp" if task in IC_SPLITS else "isgt"
            parts = [prepare_fold(labels, j, task, width, protocol=protocol,
                                  detection="onset" if task == "FD" else None) for j in range(5)]
            for family in model_names(task, reported_only=True):
                key = task, family, width
                group = []
                for j, part in enumerate(parts):
                    try:
                        result = read_fold(results, (*key, j), labels, part, index)
                    except (ValueError, KeyError, TypeError, IndexError, OSError) as exc:
                        result = dict(status="invalid", error=str(exc))
                    group.append(dict(zip(KEY, key), fold=j, **result))
                groups.append(summarize(key, group, refs.get(key)))
                folds.extend(group)
        print(f"{width} ms checked", flush=True)
    return folds, groups


def report(output, folds, groups):
    output.mkdir(parents=True, exist_ok=False)
    for name, rows in (("folds", folds), ("configurations", groups)):
        pd.DataFrame(rows).to_csv(output / (name + ".csv"), index=False)
    counts = dict(folds=Counter(x["status"] for x in folds),
                  configurations=Counter(x["status"] for x in groups),
                  comparison=Counter(x["comparison"] for x in groups))
    (output / "summary.json").write_text(json.dumps(counts, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(counts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "results", "output", "references"):
        parser.add_argument("--" + name, type=Path, required=name != "references")
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new report directory")
    folds, groups = audit(args.results, args.work, references(args.references))
    report(args.output, folds, groups)
    if any(x["status"] in ("invalid", "mixed_sources") or x["comparison"] == "different"
           for x in groups):
        return 1
    if args.require_complete and any(x["status"] != "complete" for x in groups):
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
