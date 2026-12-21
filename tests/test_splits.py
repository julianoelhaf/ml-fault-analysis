import unittest

import pandas as pd

from ml_fault_analysis.evaluation import targets
from ml_fault_analysis.splits import load_fold, profile_for


class ReferenceTests(unittest.TestCase):
    def test_isgt(self):
        rows = []
        for event, phases in [("1phg", ["AG", "BG", "CG"]), ("2ph", ["AB", "AC", "BC"]),
                              ("2phg", ["ABG", "ACG", "BCG"]), ("3ph", ["ABC"])]:
            for phase in phases:
                rows.append(["fault_start", f"flt_{event}_shc", *(p in phase for p in "ABCG")])
        rows.extend([[s, *rows[0][1:]] for s in ("in_fault", "pre_fault", "post_fault")])
        labels = pd.DataFrame(rows, columns=["status", "event_type", "y_phase_A",
                                             "y_phase_B", "y_phase_C", "y_is_grounded"])
        idx, y = targets(labels, "FC")
        self.assertEqual(list(idx), list(range(13)))
        self.assertEqual(list(y), [*range(1, 11), 0, 0, 0])

    def test_archive(self):
        profiles = set()
        for w in range(10, 51, 10):
            for task in ("FD", "FC", "FLI", "FL"):
                for model in ("gru", "lstm"):
                    profiles.add(profile_for(task, w, dl_model=model))
                    groups = load_fold(task, w, 0, dl_model=model)
                    self.assertEqual(len(set().union(*groups.values())), 9022)
            self.assertEqual(profile_for("FD", w), profile_for("FL", 10))
        self.assertEqual(len(profiles), 6)
        self.assertEqual(len({profile_for("FC", w) for w in (10, 40, 50)}), 1)
        self.assertEqual(len({profile_for("FC", w) for w in (10, 20, 30)}), 3)

    def test_ambiguity(self):
        with self.assertRaises(ValueError):
            load_fold("FLI", 50, 0)
        with self.assertRaises(ValueError):
            load_fold("FD", 10, -1)
        with self.assertRaises(ValueError):
            load_fold("FL", 20, 0, dl_model="unknown")
        a = profile_for("FLI", 10)
        for model in ("lstm", "rnn", "tcn", "tft"):
            self.assertEqual(a, profile_for("FLI", 50, dl_model=model))
        for model in ("cnn", "cnn_lstm", "dilated_cnn", "gru", "inceptiontime"):
            self.assertNotEqual(a, profile_for("FLI", 50, dl_model=model))
        g = load_fold("FC", 10, 0)
        g["test_groups"].clear()
        self.assertTrue(load_fold("FC", 10, 0)["test_groups"])
