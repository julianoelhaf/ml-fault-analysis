"""Exercise the CLI without access to the full input archive."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pandas as pd

from ml_fault_analysis.train import main, summarize


class OutputTests(unittest.TestCase):
    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "results"
            receipt = Path(tmp) / "receipt.json"
            receipt.write_text('{"partition": {}}')
            result = SimpleNamespace(x=None, labels=None)

            def fake(x, labels, fold, task, model, *, artifacts, **kw):
                artifacts.update(parameters={}, timing={}, predictions=pd.DataFrame(
                    dict(row=[fold], sample_id=[fold], y_true=[0], y_pred=[0])))
                return dict(fold=fold, macro_f1=1.0)

            args = ["train", "run", "--task", "FLI", "--window-ms", "10",
                    "--model", "random_forest", "--work", tmp, "--output", str(out),
                    "--no-minmax", "--standardize"]
            with patch("sys.argv", args), patch("ml_fault_analysis.data.windows.verify",
                    return_value=result), patch("ml_fault_analysis.data.windows._receipt",
                    return_value=receipt), patch("ml_fault_analysis.train.evaluate_fold", fake):
                main()
                with self.assertRaises(FileExistsError):
                    main()
            self.assertEqual(len(pd.read_csv(out / "folds.csv")), 5)
            (out / "fold-3" / "config.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "Checksum"):
                summarize(out)
