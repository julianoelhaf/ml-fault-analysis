"""Input-only checks. No fitting, downloads or cluster access."""

from pathlib import Path
import tempfile
import tomllib
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from ml_fault_analysis.data import extraction as ex
from ml_fault_analysis.data import windows as w


class WindowTests(unittest.TestCase):
    def test_revision_and_configuration(self):
        ex.check_version()
        project = Path(__file__).resolve().parents[1] / "pyproject.toml"
        deps = tomllib.loads(project.read_text(encoding="utf-8"))["project"]["dependencies"]
        self.assertTrue(any("gridwaveforms[contract]==" + ex.REVISION == d for d in deps))
        for width in ex.RAW:
            cfg = ex.config(Path("."), width)
            self.assertEqual(cfg.dataset.sampling_frequency, 6400)
            self.assertEqual(cfg.window_extraction.crop_boundary, "recorded_timestamps")
            self.assertEqual(cfg.window_extraction.window_length, width / 1000)
            self.assertEqual(cfg.window_extraction.step_length_seconds, .005)
            self.assertFalse(cfg.window_extraction.fault_start_only)
        with patch.object(ex, "source_hash", return_value="wrong"):
            with self.assertRaises(ValueError):
                ex.check_version()

    def test_public_label_api(self):
        cfg = ex.config(Path("."), 10)
        lab = pd.Series(dict(t_evnt_start=.428642301660816, t_evnt_end=.69480861661147,
                             fault_target="Line_2_3_a", sc_type=2, phase_select=1,
                             sc_location=19.547918468, fault_resistance=4.05), name=0)
        frame = pd.DataFrame({"time_s": np.round(np.arange(6400)/6400, 6)})
        slices = ex.wh.create_sliding_windows(frame, lab, cfg)
        ep = ex.wh.create_episode_labels(lab, 0, cfg)
        y = ex.wh.label_episode_windows_to_df(ep, [s.time_s.iloc[0] for s in slices], .01, cfg)
        self.assertEqual(len(y), 31)
        self.assertEqual(y.y_fault_present.sum(), 16)
        self.assertEqual(y.index[y.status == "fault_start"].tolist(), [15])
        y["t_clearing_s"], y["sc_type"], y["phase_select"] = .6948, 2, 1
        table = w.index_frame(y)
        original = w.index_digest(table)
        table.loc[15, "start_time_s"] += .000001
        self.assertNotEqual(w.index_digest(table), original)

    def test_unknown_archive_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "waveforms.zip").write_bytes(b"wrong archive")
            with self.assertRaisesRegex(ValueError, "checksum"):
                ex.inputs(Path(tmp))

    def test_external_cache_is_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = ex.raw_path(root, 10)
            raw.parent.mkdir(parents=True)
            raw.write_bytes(b"untouched")
            with self.assertRaises(FileExistsError):
                w.prepare(root, root, [10])
            self.assertEqual(raw.read_bytes(), b"untouched")

    def test_reuse_skips_extraction(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            receipt = w._receipt(ex.raw_path(root, 20))
            receipt.parent.mkdir(parents=True)
            receipt.touch()
            with patch.object(w, "verify") as verify, patch.object(w, "extract") as extract:
                w.prepare(root, root, [20, 20])
                verify.assert_called_once_with(root.resolve(), 20)
                extract.assert_not_called()
