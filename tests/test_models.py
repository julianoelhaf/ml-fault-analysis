import unittest

import numpy as np
import pandas as pd
from sklearn.base import is_classifier, is_regressor

from ml_fault_analysis.models import TASKS, build_model, model_names
from ml_fault_analysis.evaluation import evaluate_fold, targets, features, LINES, FAULTS


class CatalogTests(unittest.TestCase):
    def test_matrix(self):
        groups = np.repeat(np.arange(10), 11)
        x = np.random.default_rng(42).normal(size=(len(groups), 6))
        for task in TASKS:
            names = model_names(task)
            self.assertEqual(len(set(names)), 14)
            self.assertEqual(len(model_names(task, reported_only=True)),
                             7 if task in ("FC", "FL") else 14)
            y = np.arange(len(x)) % {"FD": 2, "FC": 11, "FLI": 4, "FL": 100}[task]
            if task == "FL":
                y = 50 + x[:, 0]
            for family in names:
                with self.subTest(task=task, family=family):
                    m = build_model(task, family, standardize=True, train_groups=groups)
                    self.assertTrue(is_regressor(m) if task == "FL" else is_classifier(m))
                    if family == "stacking":
                        for tr, te in m.cv:
                            self.assertFalse(set(groups[tr]) & set(groups[te]))
                    yhat = m.fit(x, y).predict(x[:3])
                    self.assertEqual(yhat.shape, (3,))
                    self.assertTrue(np.isfinite(yhat).all())

    def test_targets_and_folds(self):
        d = pd.DataFrame(dict(sample_id=np.repeat(np.arange(12), 3),
                              status=["clean", "fault_start", "in_fault"] * 12,
                              y_fault_present=[0, 1, 1] * 12,
                              y_fault_location=np.arange(36), y_fault_line=list(LINES) * 9))
        d["row"] = np.arange(len(d))
        events = [FAULTS[1+i%10].rsplit("_", 1) for i in range(12)]
        d["event_type"] = np.repeat([a for a, _ in events], 3)
        for letter, col in zip("ABCG", ("y_phase_A", "y_phase_B", "y_phase_C", "y_is_grounded")):
            d[col] = np.repeat([letter in b for _, b in events], 3)
        self.assertEqual(targets(d, "FD", detection="onset")[1].sum(), 12)
        self.assertEqual(targets(d, "FD", detection="present")[1].sum(), 24)
        np.testing.assert_array_equal(targets(d, "FC")[1][1::3], 1+np.arange(12)%10)
        self.assertEqual(set(targets(d, "FC")[1]), set(range(11)))
        np.testing.assert_array_equal(targets(d, "FL")[1], np.arange(1, 36, 3))
        np.testing.assert_array_equal(targets(d, "FLI")[1], np.arange(1, 36, 3)%4)
        w = np.random.default_rng(42).normal(size=(len(d), 64, 48)).astype("f4")
        w[0] = 6
        w.flags.writeable = False
        norm = features(w, np.array([0, 1]), True)
        self.assertTrue((norm[0] == 0).all())
        self.assertEqual((norm[1].min(), norm[1].max()), (-1, 1))
        fold = dict(train_groups=list(range(10)), val_groups=[10], test_groups=[11])
        for task in TASKS:
            result = evaluate_fold(w, d, fold, task, "decision_tree", minmax=True,
                                   standardize=False, detection="onset" if task == "FD" else None)
            self.assertEqual(result["train_rows"], 10 if task in ("FL", "FLI") else 30)
            self.assertEqual(result["test_rows"], 1 if task in ("FL", "FLI") else 3)
        with self.assertRaises(ValueError):
            targets(d, "FD")
        with self.assertRaises(ValueError):
            evaluate_fold(w, d, dict(fold, test_groups=[10, 11]), "FL", "ridge",
                          minmax=False, standardize=True)
        with self.assertRaises(ValueError):
            build_model("FL", "stacking", standardize=False, train_groups=[0, 1])
