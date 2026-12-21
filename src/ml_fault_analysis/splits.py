"""Frozen PROTECT-90 roles for paper protocols and paired comparisons."""

from functools import lru_cache
from hashlib import sha256
from importlib.resources import files
import json
from numbers import Integral

_ROOT = files("ml_fault_analysis").joinpath("config", "paper", "splits")
_MANIFEST = "2caa7757f28dc30fe8247517a94290b3a5bdd4cd6aaa841c50e04cb3971c086d"


def _read(name, digest):
    data = _ROOT.joinpath(name + ".json").read_bytes().replace(b"\r\n", b"\n")
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"Split checksum mismatch: {name}")
    return json.loads(data)


_INDEX = _read("manifest", _MANIFEST)


# All three mappings were checked against the archived episode lists.
# ISGT uses the same held-out episodes as FD, with all remaining IDs for fitting.
_PAPER = {
    "icassp": {"FD": "episodes_db11baedc0f5", "FLI": "episodes_3ec281ed919c"},
    "isgt": {"FC": "episodes_db11baedc0f5", "FL": "episodes_db11baedc0f5"},
}
PROTOCOLS = ("archived", "protect90-v1", *_PAPER)


def profile_for(task, window_ms, *, dl_model=None, protocol="archived"):
    """Select by reference architecture, independently of the ML estimator."""
    options = _INDEX["assignments"].get(task, {}).get(str(window_ms))
    if not options:
        raise ValueError("Unknown task or window duration")
    if protocol in _PAPER:
        if dl_model is not None or task not in _PAPER[protocol]:
            raise ValueError(f"{protocol} requires a matching task and no dl_model")
        return protocol + "_" + _PAPER[protocol][task]
    if protocol == "protect90-v1":
        if dl_model is not None:
            raise ValueError("dl_model selects archived splits only")
        return protocol
    if protocol != "archived":
        raise ValueError(f"Unknown split protocol: {protocol}")
    if dl_model is not None:
        if dl_model not in options:
            raise ValueError(f"Expected one of {sorted(options)}")
        return options[dl_model]
    if len(set(options.values())) != 1:
        raise ValueError("FLI at 50 ms requires dl_model to select the archived split")
    return next(iter(options.values()))


@lru_cache(maxsize=6)
def _folds(profile):
    folds = _read(profile, _INDEX["sha256"][profile])
    test = []
    for i in range(5):
        fold = folds[str(i)]
        ids = fold["train_groups"] + fold["val_groups"] + fold["test_groups"]
        encoded = json.dumps(sorted(ids), separators=(",", ":")).encode()
        if len(set(ids)) != len(ids) or sha256(encoded).hexdigest() != _INDEX["episodes_sha256"]:
            raise ValueError("Overlapping or incomplete split")
        test.extend(fold["test_groups"])
    if sorted(test) != sorted(ids):
        raise ValueError("Each episode must occur in exactly one test fold")
    return folds


def load_fold(task, window_ms, fold, *, dl_model=None, protocol="archived"):
    """Return a fresh mapping of train, validation and test episode IDs."""
    if isinstance(fold, bool) or not isinstance(fold, Integral) or not 0 <= fold < 5:
        raise ValueError("Expected fold index 0 through 4")
    profile = profile_for(task, window_ms, dl_model=dl_model, protocol=protocol)
    if profile == "protect90-v1":
        try:
            from gridwaveforms.splits import load_reference_split
        except ModuleNotFoundError as exc:
            raise RuntimeError("protect90-v1 requires the GridWaveforms split API") from exc
        split = load_reference_split("PROTECT-90", "v1", fold)
        return {r + "_groups": list(getattr(split, r)) for r in ("train", "val", "test")}
    source = _PAPER[protocol][task] if protocol in _PAPER else profile
    roles = {k: list(v) for k, v in _folds(source)[str(fold)].items()}
    if protocol == "isgt":
        roles["train_groups"] = sorted(roles["train_groups"] + roles["val_groups"])
        roles["val_groups"] = []
    return roles
