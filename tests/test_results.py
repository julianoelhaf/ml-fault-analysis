"""Synthetic receipts and predictions only. No estimator is fitted."""
from hashlib import sha256
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from ml_fault_analysis.data.extraction import RAW
from ml_fault_analysis.results import grid, summarize, references, report
from ml_fault_analysis.results_io import read_fold


def rows():
    return [dict(fold=i, status="verified", source="native", workers=2, score=i/5,
                 prepare_s=2, fit_s=i, predict_s=.01, predict_us_per_window=10)
            for i in range(5)]


def test_catalog():
    keys = list(grid())
    assert len(set(keys)) == len(keys) == 210
    assert len(keys) * 5 == 1050


@pytest.mark.parametrize("task,ddof", [("FD", 1), ("FLI", 1), ("FC", 0), ("FL", 0)])
def test_stats(task, ddof):
    sd = np.std(np.arange(5)/5, ddof=ddof)
    result = summarize((task, "mlp", 10), rows(), (.4, sd, None))
    assert result["comparison"] == "within_tolerance"
    assert result["score_sd"] == pytest.approx(sd)
    assert result["fit_s_mean"] == 2
    assert result["fit_s_sd"] == pytest.approx(sd*5)
    assert result["predict_us_per_window_mean"] == 10


def test_reference_precision(tmp_path):
    key = "FC", "mlp", 10
    assert summarize(key, rows(), (.4, .283, 3))["comparison"] == "matches_precision"
    assert summarize(key, rows(), (.4, .283, None))["comparison"] == "different"
    p = tmp_path / "references.csv"
    p.write_text("task,family,window_ms,mean,sd,digits\n" + "FC,mlp,10,0.4,0.283,3\n"*2)
    with pytest.raises(ValueError):
        references(p)


def test_partial_or_incompatible():
    key = "FC", "mlp", 10
    group = rows()
    group[0]["status"] = "missing"
    assert summarize(key, group)["status"] == "partial"
    assert "score_mean" not in summarize(key, group)
    group[0]["status"] = "score_mismatch"
    assert summarize(key, group)["status"] == "invalid"
    group[0].update(status="verified", source="isgt")
    assert summarize(key, group)["status"] == "mixed_sources"
    with pytest.raises(ValueError):
        summarize(key, group[1:]+group[1:2])


def test_native_prediction_checks(tmp_path):
    labels = pd.DataFrame(dict(sample_id=[5, 6], window_idx=[0, 0]))
    part = SimpleNamespace(test_rows=np.array([0, 1]), test_y=np.array([0, 1]),
                           train_rows=[2], provenance=dict(split_profile="demo", train_episodes=1,
                                                           validation_episodes=1, test_episodes=2))
    key = "FD", "mlp", 10, 0
    assert read_fold(tmp_path, key, labels, part, {})["status"] == "missing"
    path = tmp_path / "native/FD/mlp/10/fold-0"
    path.mkdir(parents=True)
    shared = dict(task="FD", window_ms=10, fold=0, protocol="icassp", dl_model=None)
    cfg = dict(**shared, model="mlp", jobs=2, detection="onset", seed=42, standardize=True,
               minmax=True, fold_sd_ddof=1, split_profile="demo", input={"files": {"x": RAW[10]}},
               versions={"scikit-learn": "1.9.1"})
    metrics = dict(**shared, family="mlp", train_rows=1, test_rows=2, macro_f1=1, seed=42,
                   detection="onset", minmax=True, standardize=True, **part.provenance)
    times = dict(train_features_s=1, test_features_s=2, fit_s=3, predict_s=.01)
    pred = path / "predictions.parquet"
    labels.assign(row=[0, 1], y_true=[0, 1], y_pred=[0, 1]).to_parquet(pred, index=False)

    def save():
        for name, obj in (("config", cfg), ("metrics", metrics), ("timing", times)):
            (path / (name + ".json")).write_text(json.dumps(obj))
        (path / "complete.json").write_text(json.dumps(
            {p.name: sha256(p.read_bytes()).hexdigest() for p in path.iterdir()
             if p.name != "complete.json"}))

    save()
    result = read_fold(tmp_path, key, labels, part, {})
    assert result["status"] == "verified" and result["predict_us_per_window"] == 5000
    for target, name, wrong in ((metrics, "detection", "present"), (metrics, "seed", 7),
                                (metrics, "train_episodes", 9), (metrics, "minmax", False),
                                (metrics, "split_profile", "other"), (metrics, "dl_model", "gru"),
                                (cfg, "jobs", 0), (times, "train_features_s", -1),
                                (metrics, "macro_f1", float("nan"))):
        saved = target[name]
        target[name] = wrong
        save()
        with pytest.raises(ValueError):
            read_fold(tmp_path, key, labels, part, {})
        target[name] = saved
    metrics["macro_f1"] = .9
    save()
    assert read_fold(tmp_path, key, labels, part, {})["status"] == "score_mismatch"
    pred.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        read_fold(tmp_path, key, labels, part, {})


def test_report_never_replaces_existing_results(tmp_path):
    with pytest.raises(FileExistsError):
        report(tmp_path, [], [])


def test_incomplete_receipts_cannot_pass_as_absent(tmp_path):
    folder = tmp_path / "icassp/FD_ONSET__MLPClassifier__W010__fold0"
    folder.mkdir(parents=True)
    (folder / "COMPLETE").write_text("stale")
    with pytest.raises(ValueError, match="Completion marker"):
        read_fold(tmp_path, ("FD", "mlp", 10, 0), None, None, {})
    (folder / "predictions.parquet").touch()
    with pytest.raises(FileNotFoundError):
        read_fold(tmp_path, ("FD", "mlp", 10, 0), None, None, {})
    (tmp_path / "native/FD/mlp/10/fold-0").mkdir(parents=True)
    with pytest.raises(ValueError, match="Duplicate"):
        read_fold(tmp_path, ("FD", "mlp", 10, 0), None, None, {})


def test_archived_icassp_identity():
    from ml_fault_analysis.results_io import _check_icassp_config

    cfg = {"model": "MLPClassifier", "zero_division": 0.0}
    d = dict(config=cfg, scaler=dict(dtype="float32", fit_rows=10),
             resolved_hyperparameters={"class": "MLPClassifier"},
             config_hash=sha256(b'{"model":"MLPClassifier","zero_division":0.0}').hexdigest())
    _check_icassp_config(d, 10)
    with pytest.raises(ValueError, match="fit_rows"):
        _check_icassp_config(d, 11)
    with pytest.raises(ValueError, match="Estimator"):
        _check_icassp_config(dict(d, resolved_hyperparameters={"class": "Ridge"}), 10)
    cfg["seed"] = 123
    with pytest.raises(ValueError, match="checksum"):
        _check_icassp_config(d, 10)


def test_archived_isgt_identity():
    from ml_fault_analysis.results_io import _check_isgt_config

    item = dict(model="ridge_classifier", cfg={
        "cv/n_splits": 5, "cv/random_state": 42, "model/name": "ridge_classifier",
        "dataset/sampling_frequency": 6400, "dataset/n_samples_total": 100,
        "features/flat": 3072, "features/per_timestep": 48,
        "window/n_timesteps": 64, "window/n_windows": 100, "window/length_s": .01,
        "task/type": "multiclass", "task/target_label": "event_type",
    })
    args = ("FC", "ridge", 10, 80, 20)
    record = dict(parameters="RidgeClassifier()")
    _check_isgt_config(item, record, *args)
    with pytest.raises(ValueError, match="Estimator"):
        _check_isgt_config(item, dict(parameters="Ridge()"), *args)
    for field in ("cv/random_state", "window/n_windows", "features/flat", "task/type"):
        bad = dict(item, cfg={**item["cfg"], field: -1})
        with pytest.raises(ValueError, match=field):
            _check_isgt_config(bad, record, *args)
