"""Verify a wheel installation against the matching source tree, without fitting."""
import hashlib
from importlib.metadata import distribution, version
from importlib.util import find_spec
import json
from pathlib import Path
import platform
import sys

import yaml
from gridwaveforms.splits import load_reference_split

PACKAGE = "ml_fault_analysis"
ROOT = Path(__file__).resolve().parents[1]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def verify():
    dist = distribution(PACKAGE)
    installed = Path(dist.locate_file(PACKAGE)).resolve()
    spec = find_spec(PACKAGE)
    require(spec and {Path(p).resolve() for p in spec.submodule_search_locations or ()} == {installed},
            "Install the wheel in a clean environment without a source path override")
    citation = yaml.safe_load((ROOT / "CITATION.cff").read_bytes())
    require(dist.version == citation["version"], "Citation and installed release differ")
    require(version("gridwaveforms") == "0.3.0rc8", "Unexpected GridWaveforms version")
    source = ROOT / "src" / PACKAGE
    expected = {p.relative_to(source): p for p in source.rglob("*.py")}
    for path in (source / "config/paper/splits").glob("*.json"):
        expected[path.relative_to(source)] = path
    require(len(list((source / "config/paper/splits").glob("episodes_*.json"))) == 6,
            "Incomplete archived profiles")
    actual = {p.relative_to(installed) for p in installed.rglob("*")
              if p.is_file() and p.suffix in {".json", ".yaml", ".py"}}
    require(actual == set(expected), f"Missing or unexpected files: {actual ^ set(expected)}")
    hashes = {}
    for rel, path in expected.items():
        hashes[rel.as_posix()] = sha(path)
        require(sha(installed / rel) == hashes[rel.as_posix()], f"Content mismatch: {rel}")
    folds = [load_reference_split("PROTECT-90", "v1", i) for i in range(5)]
    require(sum(len(f.test) for f in folds) == len(set().union(*(f.test for f in folds))) == 9022,
            "Expected one test assignment per episode")
    from ml_fault_analysis.splits import load_fold

    manifest = json.loads((installed / "config/paper/splits/manifest.json").read_bytes())
    for task in ("FD", "FC", "FLI", "FL"):
        for width in range(10, 51, 10):
            profiles = manifest["assignments"][task][str(width)]
            for model in profiles:
                load_fold(task, width, 0, dl_model=model)
            for i, fold in enumerate(folds):
                roles = load_fold(task, width, i, protocol="protect90-v1")
                for role in ("train", "val", "test"):
                    require(roles[role + "_groups"] == list(getattr(fold, role)), role)
    return {"package": PACKAGE, "version": dist.version, "python": platform.python_version(),
            "system": platform.system(), "machine": platform.machine(),
            "dependencies": {n: version(n) for n in ["gridwaveforms","numpy","pandas","pyarrow","scipy","scikit-learn","hydra-core","threadpoolctl"]},
            "reference_split": "protect90-v1", "reference_folds": 5,
            "files_sha256_lf": hashes}


if __name__ == "__main__":
    json.dump(verify(), sys.stdout, indent=2, sort_keys=True)
    print()
