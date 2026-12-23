"""Release metadata and cache compatibility checks without model fitting."""
from importlib.metadata import version
import json
from pathlib import Path
import tomllib
from unittest.mock import patch

import pytest
import yaml

from ml_fault_analysis.data import extraction as ex
from ml_fault_analysis.data import windows as w
from ml_fault_analysis.models import REPORTED, TASKS, model_names


def test_metadata_and_catalog():
    root = Path(__file__).resolve().parents[1]
    metadata = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    citation = yaml.safe_load((root / "CITATION.cff").read_bytes())
    assert citation["version"] == metadata["version"]
    assert version("gridwaveforms") == ex.REVISION
    assert len(TASKS) == 4 and all(len(model_names(t)) == 14 for t in TASKS)
    assert sum(len(REPORTED[t]) for t in TASKS) == 42


@pytest.mark.parametrize("producer", [ex.REVISION, *ex.PREVIOUS])
def test_receipt_identity(tmp_path, producer):
    receipt = tmp_path / "receipt.json"
    current = dict(revision=ex.REVISION, source=ex.SOURCE, files={"x": "expected"})
    saved = current.copy()
    if producer in ex.PREVIOUS:
        saved.update(revision=producer, source=ex.PREVIOUS[producer])
    receipt.write_text(json.dumps({"partition": saved}))
    before = receipt.read_bytes()
    with patch.object(w, "_receipt", return_value=receipt), patch.object(
        w, "_inspect", side_effect=lambda *args: ("verified", current.copy())
    ):
        assert w.verify(tmp_path, 10) == "verified"
        assert receipt.read_bytes() == before
        for key in ("source", "revision", "files"):
            invalid = dict(saved, **{key: "changed"})
            receipt.write_text(json.dumps({"partition": invalid}))
            with pytest.raises(ValueError, match="receipt mismatch"):
                w.verify(tmp_path, 10)
