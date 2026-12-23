"""Protocol checks use only labels, indices and unfitted estimators."""

import numpy as np
import pandas as pd
import pytest

from ml_fault_analysis.data.windows import validate_window_order
from ml_fault_analysis.evaluation import _paper_estimator, targets, _check_targets
from ml_fault_analysis.splits import load_fold


@pytest.mark.parametrize("width", range(10, 51, 10))
def test_paper_roles(width):
    for j in range(5):
        fd = load_fold("FD", width, j, protocol="icassp")
        assert len(fd["val_groups"]) == 1083
        assert fd == load_fold("FD", 10, j)
        assert load_fold("FLI", width, j, protocol="icassp") == load_fold("FLI", 10, j)
        for task in ("FC", "FL"):
            roles = load_fold(task, width, j, protocol="isgt")
            assert not roles["val_groups"]
            assert roles["test_groups"] == fd["test_groups"]
            assert roles["train_groups"] == sorted(fd["train_groups"] + fd["val_groups"])


def test_wrong_profile():
    with pytest.raises(ValueError):
        load_fold("FC", 10, 0, protocol="icassp")
    with pytest.raises(ValueError):
        load_fold("FLI", 50, 0, dl_model="gru", protocol="icassp")
    with pytest.raises(ValueError):
        targets(None, "FD", protocol="icassp", detection="present")
    with pytest.raises(ValueError, match="target mismatch"):
        _check_targets("FD", 10, [0], [1])


def test_window_order_and_onset():
    y = pd.DataFrame(dict(sample_id=1, window_idx=np.arange(31),
                          window_start_time=.005 * np.arange(31), window_duration=.01,
                          status=["fault_start"] + ["in_fault"] * 30, y_fault_location=7.123456789))
    validate_window_order(y, 10)
    rows, values = targets(y, "FD", protocol="icassp", detection="onset")
    assert len(rows) == 31 and values.sum() == values[0] == 1
    rows, values = targets(y, "FL", protocol="isgt")
    assert rows.tolist() == [0] and values.tolist() == [float(np.float32(7.123456789))]
    with pytest.raises(ValueError):
        validate_window_order(y.iloc[::-1], 10)
    y.loc[1, "status"] = "fault_start"
    with pytest.raises(ValueError):
        validate_window_order(y, 10)


def test_inner_splits():
    ids = np.repeat(np.arange(10), 3)
    model = _paper_estimator("icassp", "FD", "stacking", ids, 2)
    assert len(model.cv) == 5 and model.n_jobs == 2
    for a, b in model.cv:
        assert not set(ids[a]).intersection(ids[b])
    assert dict(model.estimators)["rf"].n_jobs is None
    model = _paper_estimator("isgt", "FL", "stacking", ids, 2)
    assert model.cv is None and model.n_jobs is None
    assert all(not hasattr(m, "steps") for _, m in model.estimators)


@pytest.mark.parametrize("protocol,ddof", [("icassp", 1), ("isgt", 0), ("archived", 1)])
def test_fold_sd(tmp_path, protocol, ddof):
    from hashlib import sha256
    import json
    from ml_fault_analysis.train import summarize, write

    scores = np.arange(5) / 5
    for fold, score in enumerate(scores):
        path = tmp_path / f"fold-{fold}"
        path.mkdir()
        write(path / "config.json", dict(fold=fold, protocol=protocol))
        write(path / "metrics.json", dict(fold=fold, macro_f1=float(score)))
        write(path / "timing.json", {})
        (path / "predictions.parquet").touch()
        write(path / "complete.json", {p.name: sha256(p.read_bytes()).hexdigest()
                                       for p in path.iterdir()})
    summarize(tmp_path)
    stats = json.loads((tmp_path / "summary.json").read_bytes())["macro_f1"]
    assert stats["std"] == pytest.approx(scores.std(ddof=ddof))


def test_summary_accepts_other_worker_counts_only(tmp_path):
    from hashlib import sha256
    from ml_fault_analysis.train import summarize, write

    def save(fold, jobs, depth):
        path = tmp_path / f"fold-{fold}"
        path.mkdir(exist_ok=True)
        write(path / "config.json", dict(fold=fold, jobs=jobs, parameters={
            "n_jobs": jobs, "rf__n_jobs": jobs, "max_depth": depth}))
        write(path / "metrics.json", dict(fold=fold, macro_f1=1.0))
        write(path / "timing.json", {})
        (path / "predictions.parquet").touch()
        write(path / "complete.json", {p.name: sha256(p.read_bytes()).hexdigest()
                                       for p in path.iterdir() if p.name != "complete.json"})

    for fold in range(5):
        save(fold, 8 if fold == 3 else 4, 10)
    summarize(tmp_path)
    save(3, 4, 5)
    with pytest.raises(ValueError, match="Inconsistent fold configuration"):
        summarize(tmp_path)
