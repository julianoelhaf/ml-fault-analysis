"""Training-free regression checks for optional diagnostic export."""
from types import SimpleNamespace
from unittest.mock import patch
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.linear_model import LinearRegression

from ml_fault_analysis.evaluation import _paper_estimator
from ml_fault_analysis.stacking_diagnostics import enable, collect
from ml_fault_analysis.train import main, summarize


def test_recording_stack():
    stack = _paper_estimator("isgt", "FL", "stacking", np.arange(10), 1)
    enable(stack)
    final = clone(stack.final_estimator)
    oof = np.arange(20.).reshape(10, 2)
    with patch.object(LinearRegression, "fit", return_value=final) as fit:
        final.fit(oof, np.arange(10))
        fit.assert_called_once()
    oof[:] = 0
    assert final.oof_[9, 1] == 19
    final.coef_ = np.array([0.5, 0.25])
    final.intercept_ = 1.
    stack.final_estimator_ = final
    scaler = SimpleNamespace(mean_=np.zeros(1), scale_=np.ones(1))
    with patch.object(stack, "transform", return_value=np.array([[4., 8.]])):
        args = stack, np.arange(10), [12], None
        evidence, env = collect(*args, np.array([5.]), scaler)
        assert evidence["inner_oof"].shape == (2, 10)
        assert "pools" in env
        with pytest.raises(ValueError):
            collect(*args, np.array([6.]), scaler)


def test_cli_export_and_integrity(tmp_path):
    out = tmp_path / "out"
    receipt = tmp_path / "receipt.json"
    receipt.write_text('{"partition": {}}')
    def fake(*args, artifacts, stacking_diagnostics, **kwargs):
        assert stacking_diagnostics
        artifacts.update(parameters={}, timing={}, predictions=pd.DataFrame({"row": [1]}),
                         stacking=({"base": np.ones((1, 2))}, {"cpu": "test"}))
        return {"fold": args[2], "mae_pct": 1.0}

    cmd = ["train", "run", "--task", "FL", "--window-ms", "10",
           "--model", "stacking", "--work", str(tmp_path), "--output", str(out),
           "--no-minmax", "--standardize", "--stacking-diagnostics"]
    with patch("sys.argv", cmd), pytest.raises(ValueError, match="requires ISGT"):
        main()
    with patch("sys.argv", cmd + ["--split-protocol", "isgt"]), patch(
            "ml_fault_analysis.data.windows.verify", return_value=SimpleNamespace(x=None, labels=None)), patch(
            "ml_fault_analysis.data.windows._receipt", return_value=receipt), patch(
            "ml_fault_analysis.train.evaluate_fold", fake):
        main()
    folder = out / "fold-1"
    assert json.loads((folder / "environment.json").read_text())["cpu"] == "test"
    (folder / "stacking.npz").write_bytes(b"modified")
    with pytest.raises(ValueError, match="Checksum"):
        summarize(out)
