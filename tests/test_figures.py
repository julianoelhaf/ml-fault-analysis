from hashlib import sha256
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from ml_fault_analysis.evaluation import LINES
from ml_fault_analysis.figures import (MODELS, ORDER, generate, heatmap, load_report,
                                       segment_mae, table, winners)
from ml_fault_analysis.results import grid, report, summarize


def fixture(folder):
    groups, rows = [], []
    for key in grid():
        task, family, width = key
        part = []
        for j in range(5):
            status = "missing" if task == "FL" and j == 4 else "verified"
            part.append(dict(task=task, family=family, window_ms=width, fold=j,
                             status=status, recorded=.8, score=.8, source="native",
                             test_rows=10, prepare_s=2, fit_s=3, predict_s=.01,
                             predict_us_per_window=1000, workers=1))
        groups.append(summarize(key, part))
        rows.extend(part)
    report(folder, rows, groups)


def test_paper_coverage(tmp_path):
    folder, dest = tmp_path / "report", tmp_path / "figures"
    fixture(folder)
    data = load_report(folder)
    assert set(grid()) == {(task, MODELS[m], w) for task in ORDER for m in ORDER[task]
                           for w in (10, 20, 30, 40, 50)}
    assert heatmap(data, "FD").count("0.800") == 70
    assert table(data, "FL").count("textemdash") == 35
    assert "0.800" not in table(data, "FL")
    manifest = generate(folder, dest)
    assert manifest["complete"] == 175 and not manifest["line_plot"]
    assert not (dest / "segments.tex").exists()
    with pytest.raises(FileExistsError):
        generate(folder, dest)
    q = folder / "configurations.csv"
    df = pd.read_csv(q)
    df.loc[0, "score_mean"] = .9
    df.to_csv(q, index=False)
    with pytest.raises(ValueError, match="Altered aggregate"):
        load_report(folder)


def test_best_uses_full_precision_and_complete_row():
    a, b = {"score_mean": .93311}, {"score_mean": .93312}
    assert winners([a, b], "FC") == {1}
    assert winners([a, b], "FL") == {0}
    assert winners([a, b, None], "FL") == set()


def test_segments(tmp_path):
    from types import SimpleNamespace
    y = pd.DataFrame(dict(sample_id=range(20), window_idx=0, y_fault_line=list(LINES)*5))
    rows, folds = [], []
    for j in range(5):
        path = tmp_path / f"native/FL/mlp/50/fold-{j}/predictions.parquet"
        path.parent.mkdir(parents=True)
        ids = np.arange(4*j, 4*j+4)
        folds.append(SimpleNamespace(test_rows=ids, test_y=np.ones(4)))
        y.iloc[ids].assign(row=ids, y_true=1., y_pred=[1., 2., 3., 4.]).to_parquet(path, index=False)
        rows.append(dict(task="FL", family="mlp", window_ms=50, fold=j, status="verified",
                         sha256=sha256(path.read_bytes()).hexdigest(), source="native", score=1.5))
    pd.DataFrame(rows).to_csv(tmp_path / "folds.csv", index=False)
    with patch("ml_fault_analysis.data.windows.verify", return_value=SimpleNamespace(labels=y)), \
         patch("ml_fault_analysis.evaluation.prepare_fold", side_effect=folds):
        assert list(segment_mae(tmp_path, tmp_path, tmp_path).values()) == [0, 1, 2, 3]
