from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest

from ml_fault_analysis.audit import macro_scores, score_predictions


def test_confusion_counts():
    np.testing.assert_allclose(macro_scores([[2, 0], [1, 0]]), [1/3, 1/2, .4])
    for m in ([[1, -1], [1, 2]], [[0]], [[1, 2]]):
        with pytest.raises(ValueError):
            macro_scores(m)


def test_alignment():
    labels = pd.DataFrame(dict(sample_id=[3, 7, 7], window_idx=[0, 0, 1]))
    fold = SimpleNamespace(test_rows=np.array([1, 2]), test_y=np.array([0, 1]))
    df = pd.DataFrame(dict(row=[1, 2], sample_id=[7, 7], window_idx=[0, 1],
                           y_true=[0, 1], y_pred=[0, 1]))
    assert score_predictions(df, labels, fold, "FC") == 1
    assert score_predictions(df, labels, fold, "FL") == 0
    for bad in (df.iloc[::-1], df.assign(y_true=0), df.assign(y_pred=np.nan),
                df.assign(window_idx=1), df.assign(y_pred=11)):
        with pytest.raises(ValueError):
            score_predictions(bad, labels, fold, "FC")
