"""Read the two historical formats and native paper-profile exports without fitting."""
from hashlib import sha256
from io import BytesIO
import json

import numpy as np
import pandas as pd

from .audit import score_predictions
from .data.extraction import RAW, LABELS
from .models import FAMILIES
from .splits import load_fold

IC_SPLITS = {
    "FD": "12056d5c5ba482c53ccf2c6322681a9e3134d3c5a91a4baf8063fe38d79bea19",
    "FLI": "fe1945553566bd0bc7ca4ec2ea5059f607f439dec014c3f2c0dc7b02e904fe9d",
}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def check_fields(record, **expected):
    for name, value in expected.items():
        require(record[name] == value, f"Unexpected {name}")


def isgt_index(folder):
    index = {}
    for i, item in enumerate(json.loads((folder / "plan.json").read_bytes())):
        family = item["model"].removesuffix("_classifier").removesuffix("_regressor")
        key = item["task"], "linear" if family == "logistic_regression" else family, item["w"]
        require(key not in index, f"Duplicate plan entry {key}")
        index[key] = (i, item)
    return index


def _native(path, key, prepared):
    task, family, width, j = key
    ic = task in IC_SPLITS
    hashes = json.loads((path / "complete.json").read_bytes())

    def read(name):
        buf = (path / name).read_bytes()
        require(sha256(buf).hexdigest() == hashes[name], f"Checksum mismatch: {name}")
        return json.loads(buf)

    cfg, metrics, times = map(read, ("config.json", "metrics.json", "timing.json"))
    profile = "icassp" if ic else "isgt"
    check_fields(cfg, task=task, model=family, window_ms=width, fold=j, protocol=profile,
                 detection="onset" if task == "FD" else None, seed=42, standardize=True,
                 minmax=ic, fold_sd_ddof=int(ic), split_profile=prepared.provenance["split_profile"])
    check_fields(cfg["input"]["files"], x=RAW[width])
    check_fields(metrics, task=task, family=family, window_ms=width, fold=j, protocol=profile,
                 train_rows=len(prepared.train_rows), test_rows=len(prepared.test_rows),
                 seed=cfg["seed"], detection=cfg["detection"], minmax=cfg["minmax"],
                 standardize=cfg["standardize"], split_profile=cfg["split_profile"],
                 **{role: prepared.provenance[role] for role in
                    ("train_episodes", "validation_episodes", "test_episodes")})
    require(cfg["dl_model"] is None and metrics["dl_model"] is None,
            "Unexpected reference architecture")
    for field in ("train_features_s", "test_features_s"):
        require(np.isfinite(times[field]) and times[field] >= 0, f"Invalid {field}")
    return (hashes["predictions.parquet"], metrics["mae_pct" if task == "FL" else "macro_f1"],
            times["train_features_s"] + times["test_features_s"], times, cfg["jobs"],
            cfg["versions"]["scikit-learn"])


def _check_icassp_config(record, train_count):
    cfg = record["config"]
    canonical = json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()
    require(sha256(canonical).hexdigest() == record["config_hash"], "Config checksum mismatch")
    check_fields(cfg, zero_division=0)
    check_fields(record["scaler"], dtype="float32", fit_rows=train_count)
    require(record["resolved_hyperparameters"]["class"] == cfg["model"], "Estimator mismatch")


def _check_isgt_config(item, record, task, family, width, train_count, test_count):
    steps = width * 64 // 10
    total = train_count + test_count
    check_fields(item["cfg"], **{
        "cv/n_splits": 5, "cv/random_state": 42, "model/name": item["model"],
        "dataset/sampling_frequency": 6400, "dataset/n_samples_total": total,
        "features/flat": 48 * steps, "features/per_timestep": 48,
        "window/n_timesteps": steps, "window/n_windows": total,
        "window/length_s": width / 1000,
        "task/type": "multiclass" if task == "FC" else "regression",
        "task/target_label": "event_type" if task == "FC" else "y_fault_location",
    })
    estimator = FAMILIES[family][int(task == "FL")].__name__
    require(str(record["parameters"]).startswith(estimator + "("), "Estimator mismatch")


def _icassp(path, key, prepared):
    task, family, width, j = key
    d = json.loads((path / "record.json").read_bytes())
    tag = "FD_ONSET" if task == "FD" else task
    fields = dict(task=tag, model=FAMILIES[family][0].__name__, window_ms=width, fold=j, seed=42)
    check_fields(d, **fields, completion_status="complete", dataset_hash=RAW[width],
                 labels_csv_hash=LABELS, split_hash=IC_SPLITS[task], validation_used_for_fit=False,
                 training_window_count=len(prepared.train_rows), test_window_count=len(prepared.test_rows),
                 training_episode_count=prepared.provenance["train_episodes"],
                 validation_episode_count=prepared.provenance["validation_episodes"],
                 test_episode_count=prepared.provenance["test_episodes"])
    check_fields(d["config"], **fields, standardize=True, split_sha256=IC_SPLITS[task])
    require((path / "COMPLETE").read_text().strip() == d["config_hash"], "Completion mismatch")
    _check_icassp_config(d, len(prepared.train_rows))
    times = d["runtime"]
    return (d["prediction_hash"], d["metrics"]["f1_macro" if task == "FD" else "f1"],
            times["features_s"] + times["standardize_s"], times, times["n_jobs"],
            d["environment"]["packages"]["scikit-learn"])


def _isgt(folder, path, key, prepared, index):
    task, family, width, j = key
    i, item = index[key[:3]]
    d = json.loads(path.read_bytes())
    raw = (folder / f"{task}{width}.json").read_bytes()
    split = json.loads(raw)[j]
    check_fields(split, n_train=len(prepared.train_rows), n_test=len(prepared.test_rows))
    _check_isgt_config(item, d, task, family, width, len(prepared.train_rows), len(prepared.test_rows))
    roles = load_fold(task, width, j, protocol="isgt")
    for role in ("train", "test"):
        require(sorted(split[role]) == sorted(roles[role + "_groups"]), f"Unexpected {role} episodes")
    check_fields(d, task=task, model=item["model"], ms=width, fold=j, index=i, run=item["selected"][0],
                 input_hash=RAW[width], split_hash=sha256(raw).hexdigest(), seed=42, validation=0,
                 n_train=len(prepared.train_rows), n_test=len(prepared.test_rows),
                 train_episodes=prepared.provenance["train_episodes"],
                 test_episodes=prepared.provenance["test_episodes"],
                 scaling="train-fold StandardScaler",
                 target_precision="float32 to float64" if task == "FL" else "int64")
    return d["predictions"], d["score"], d["prepare_s"], d, d["cpus"], d["sklearn"]


def read_fold(root, key, labels, prepared, index):
    task, family, width, j = key
    native = root / "native" / task / family / str(width) / f"fold-{j}"
    if task in IC_SPLITS:
        tag = "FD_ONSET" if task == "FD" else task
        path = root / "icassp" / f"{tag}__{FAMILIES[family][0].__name__}__W{width:03d}__fold{j}"
        receipt = path / "record.json"
        pred = path / "predictions.parquet"
    elif key[:3] in index:
        path = root / "isgt" / "results" / str(index[key[:3]][0])
        receipt, pred = path / f"{j}.json", path / f"{j}.parquet"
    else:
        receipt = pred = None
    archived = receipt is not None and (receipt.exists() or pred.exists())
    if task in IC_SPLITS and (path / "COMPLETE").exists():
        require(archived, "Completion marker without archived files")
    if native.exists():
        require(not archived, "Duplicate native and historical result")
        record = _native(native, key, prepared)
        pred = native / "predictions.parquet"
        source = "native"
    elif not archived:
        return {"status": "missing"}
    elif task in IC_SPLITS:
        record, source = _icassp(path, key, prepared), "icassp"
    else:
        record, source = _isgt(root / "isgt", receipt, key, prepared, index), "isgt"
    digest, reported, prep, times, workers, version = record
    require(version == ("1.9.1" if task in IC_SPLITS else "1.7.2"), "Unexpected sklearn version")
    require(type(workers) is int and workers > 0, "Invalid worker count")
    require(type(reported) in (float, int) and np.isfinite(reported) and reported >= 0
            and (task == "FL" or reported <= 1), "Invalid recorded score")
    buf = pred.read_bytes()
    require(sha256(buf).hexdigest() == digest, "Prediction checksum mismatch")
    frame = pd.read_parquet(BytesIO(buf), columns=["row", "sample_id", "window_idx", "y_true", "y_pred"])
    score = score_predictions(frame, labels, prepared, task)
    seconds = dict(prepare_s=prep, fit_s=times["fit_s"], predict_s=times["predict_s"])
    require(all(np.isfinite(v) and v >= 0 for v in seconds.values()), "Invalid timing")
    return dict(status="verified" if abs(score - reported) <= 1e-12 else "score_mismatch",
                source=source, sha256=digest, score=score, recorded=reported, delta=score-reported,
                test_rows=len(frame), workers=workers, sklearn=version, **seconds,
                predict_us_per_window=1e6 * seconds["predict_s"] / len(frame))
