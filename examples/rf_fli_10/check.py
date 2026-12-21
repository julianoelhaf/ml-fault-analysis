"""Check both 10 ms FLI random forests against the archived predictions."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import f1_score

from ml_fault_analysis.train import summarize
from ml_fault_analysis.splits import profile_for


def check(root):
    reference = json.loads(Path(__file__).with_name("reference.json").read_bytes())
    for name in ("minmax", "no-minmax"):
        run = root / name
        summarize(run)
        for i, expected in enumerate(reference[name]):
            path = run / f"fold-{i}"
            config = json.loads((path / "config.json").read_bytes())
            required = dict(task="FLI", window_ms=10, model="random_forest", seed=42,
                            minmax=name == "minmax", standardize=True,
                            split_profile=profile_for("FLI", 10))
            if any(config[key] != value for key, value in required.items()):
                raise ValueError(f"{path}: unexpected protocol")
            pred = pd.read_parquet(path / "predictions.parquet")
            rows = pred[["sample_id", "y_true", "y_pred"]].to_numpy(dtype="<i8")
            score = f1_score(pred.y_true, pred.y_pred, average="macro")
            saved = json.loads((path / "metrics.json").read_bytes())["macro_f1"]
            if abs(score - expected["score"]) > 1e-12 or abs(score - saved) > 1e-12:
                raise ValueError(f"{path}: macro F1 mismatch")
            if sha256(rows.tobytes()).hexdigest() != expected["sha256"]:
                raise ValueError(f"{path}: ordered prediction mismatch")
        print(f"{name}: all five folds match")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    check(parser.parse_args().root)
