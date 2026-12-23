"""Run one selected fold or a five-fold experiment on verified windows."""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
from time import perf_counter

import pandas as pd

from .evaluation import evaluate_fold
from .models import model_names
from .splits import PROTOCOLS, profile_for


def write(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf-8")


def summarize(root):
    """Reject partial, modified or mixed runs before computing fold means."""
    rows = []
    reference = None
    for fold in range(5):
        path = root / f"fold-{fold}"
        hashes = json.loads((path / "complete.json").read_bytes())
        for name in ("config.json", "metrics.json", "predictions.parquet", "timing.json"):
            if sha256((path / name).read_bytes()).hexdigest() != hashes[name]:
                raise ValueError(f"Checksum mismatch: {path / name}")
        config = json.loads((path / "config.json").read_bytes())
        if config.get("stacking_diagnostics"):
            for name in ("stacking.npz", "environment.json"):
                if sha256((path / name).read_bytes()).hexdigest() != hashes.get(name):
                    raise ValueError(f"Checksum mismatch: {path / name}")
        # Worker counts may differ between folds, for example after a resubmission.
        config.pop("jobs", None)
        config["parameters"] = {k: v for k, v in config.get("parameters", {}).items()
                                if k.split("__")[-1] != "n_jobs"}
        if config.pop("fold") != fold or (reference is not None and config != reference):
            raise ValueError("Inconsistent fold configuration")
        reference = config
        metrics = json.loads((path / "metrics.json").read_bytes())
        if metrics["fold"] != fold:
            raise ValueError("Incorrect metric fold")
        rows.append(metrics)
    table = pd.DataFrame(rows)
    scores = table[[k for k in ("macro_f1", "positive_f1", "mae_pct") if k in table]]
    table.to_csv(root / "folds.csv", index=False)
    ddof = 0 if reference.get("protocol") == "isgt" else 1
    summary = {k: {"mean": float(scores[k].mean()), "std": float(scores[k].std(ddof=ddof))}
               for k in scores}
    write(root / "summary.json", summary)
    print(json.dumps(summary))


def run(args):
    from .data.windows import verify, raw_path, _receipt
    protocol = getattr(args, "split_protocol", "archived")
    diagnostics = getattr(args, "stacking_diagnostics", False)
    if diagnostics and (protocol, args.task, args.model) != ("isgt", "FL", "stacking"):
        raise ValueError("--stacking-diagnostics requires ISGT FL stacking")
    profile = profile_for(args.task, args.window_ms, dl_model=args.dl_model, protocol=protocol)
    if protocol == "protect90-v1":
        from .splits import load_fold
        load_fold(args.task, args.window_ms, 0, protocol=protocol)
    if args.model not in model_names(args.task) or (args.task == "FD") != bool(args.detection):
        raise ValueError("Choose a supported model and specify --detection only for FD")
    if args.jobs < 1:
        raise ValueError("Expected positive --jobs")
    start = perf_counter()
    data = verify(args.work, args.window_ms)
    verified = perf_counter() - start
    partition = json.loads(_receipt(raw_path(args.work, args.window_ms)).read_bytes())["partition"]
    args.output.mkdir(parents=True, exist_ok=True)
    for i in range(5) if args.fold is None else [args.fold]:
        dest = args.output / f"fold-{i}"
        if dest.exists():
            raise FileExistsError(dest)
        with TemporaryDirectory(dir=args.output, prefix=f".fold-{i}-") as tmp:
            path = Path(tmp)
            config = dict(task=args.task, model=args.model, window_ms=args.window_ms,
                          dl_model=args.dl_model, split_profile=profile, fold=i,
                          detection=args.detection, seed=args.seed, jobs=args.jobs,
                          minmax=args.minmax, standardize=args.standardize,
                          python=platform.python_version(), input=partition,
                          versions={k: version(k) for k in
                                    ("scikit-learn", "numpy", "pandas", "pyarrow", "gridwaveforms")})
            if protocol in ("icassp", "isgt"):
                config["versions"]["scipy"] = version("scipy")
                config["protocol"] = protocol
                config["fold_sd_ddof"] = int(protocol == "icassp")
            start = perf_counter()
            artifacts = {}
            metrics = evaluate_fold(data.x, data.labels, i, args.task, args.model,
                                    detection=args.detection, seed=args.seed, jobs=args.jobs,
                                    dl_model=args.dl_model, minmax=args.minmax,
                                    standardize=args.standardize, artifacts=artifacts, protocol=protocol,
                                    stacking_diagnostics=diagnostics)
            if diagnostics:
                import numpy as np
                config["stacking_diagnostics"] = True
                arrays, environment = artifacts["stacking"]
                np.savez(path / "stacking.npz", **arrays)
                write(path / "environment.json", environment)
            config["parameters"] = artifacts["parameters"]
            write(path / "config.json", config)
            write(path / "metrics.json", metrics)
            artifacts["predictions"].to_parquet(path / "predictions.parquet", index=False)
            write(path / "timing.json", dict(artifacts["timing"], verification_per_run_s=verified,
                  fold_wall_s=perf_counter()-start, platform=platform.platform(),
                  slurm_job=os.getenv("SLURM_JOB_ID"), array_index=os.getenv("SLURM_ARRAY_TASK_ID")))
            write(path / "complete.json", {p.name: sha256(p.read_bytes()).hexdigest()
                                           for p in path.iterdir()})
            path.rename(dest)
        print(json.dumps(metrics), flush=True)
    if args.fold is None:
        summarize(args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    summary = sub.add_parser("summarize")
    summary.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("run")
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--task", choices=("FD", "FC", "FLI", "FL"), required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--window-ms", type=int, choices=range(10, 51, 10), required=True)
    p.add_argument("--fold", type=int, choices=range(5))
    p.add_argument("--stacking-diagnostics", action="store_true",
                   help="Save inner predictions and CPU metadata for ISGT FL stacking")
    p.add_argument("--dl-model")
    p.add_argument("--split-protocol", choices=PROTOCOLS, default="archived")
    p.add_argument("--detection", choices=("onset", "present"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--jobs", type=int, default=1)
    for key in ("minmax", "standardize"):
        p.add_argument("--" + key, action=argparse.BooleanOptionalAction, required=True)
    args = parser.parse_args()
    if args.action == "summarize":
        summarize(args.output)
    else:
        run(args)


if __name__ == "__main__":
    main()
