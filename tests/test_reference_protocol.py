import unittest

from ml_fault_analysis.splits import load_fold, profile_for


class OptionalSplitTests(unittest.TestCase):
    def test_selectors(self):
        for args in ({"protocol": "unknown"}, {"protocol": "protect90-v1", "dl_model": "gru"}):
            with self.assertRaises(ValueError):
                profile_for("FLI", 50, **args)
        with self.assertRaises(ValueError):
            profile_for("FLI", 50)

    def test_frozen_groups(self):
        from gridwaveforms.splits import load_reference_split
        for j in range(5):
            expected = load_reference_split("PROTECT-90", "v1", j)
            groups = load_fold("FLI", 50, j, protocol="protect90-v1")
            for role in ("train", "val", "test"):
                self.assertEqual(groups[role + "_groups"], list(getattr(expected, role)))
