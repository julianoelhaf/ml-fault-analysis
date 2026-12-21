"""Evaluate one preassigned fold on aligned GridWaveforms windows and labels."""

from dataclasses import dataclass
from hashlib import sha256
from importlib.resources import files
import json
from time import perf_counter

import numpy as np
from sklearn import __version__ as sklearn_version
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, mean_absolute_error

from .models import build_model, model_names
from .splits import load_fold, profile_for, PROTOCOLS

# ISGT IDs 0-10 observed in PROTECT-90. Other event types are rejected.
FAULTS = ("no_fault", "flt_1phg_shc_AG", "flt_1phg_shc_BG", "flt_1phg_shc_CG",
          "flt_2ph_shc_AB", "flt_2ph_shc_AC", "flt_2ph_shc_BC",
          "flt_2phg_shc_ABG", "flt_2phg_shc_ACG", "flt_2phg_shc_BCG", "flt_3ph_shc_ABC")
LINES = ("Line_1_2_a", "Line_1_2_b", "Line_2_3_a", "Line_2_3_b")


def targets(labels, task, *, detection=None, protocol="archived"):
    """Return original row indices and targets. Never infer FD semantics."""
    model_names(task)
    if protocol not in PROTOCOLS:
        raise ValueError(f"Unknown protocol: {protocol}")
    if protocol in ("icassp", "isgt"):
        if (task in ("FD", "FLI")) != (protocol == "icassp"):
            raise ValueError(f"{task} does not belong to {protocol}")
        if task == "FD" and detection != "onset":
            raise ValueError("The ICASSP profile requires detection=onset")
    if task != "FD" and detection is not None:
        raise ValueError("detection is only valid for FD")
    if labels.status.isna().any():
        raise ValueError("Missing window status")
    onset = labels.status.eq("fault_start").to_numpy(dtype=bool)
    rows = np.arange(len(labels))
    if task == "FD":
        if detection == "onset":
            return rows, onset.astype(int)
        if detection == "present":
            if not labels.y_fault_present.isin([0, 1]).all():
                raise ValueError("Expected binary y_fault_present")
            return rows, labels.y_fault_present.to_numpy(dtype=int)
        raise ValueError("Choose detection='onset' or 'present'")
    selected = labels.iloc[rows[onset]]
    if task == "FL":
        y = selected.y_fault_location.to_numpy(dtype=float)
        if not np.all((0 <= y) & (y <= 100)):
            raise ValueError("Expected fault location in percent of line length")
        if protocol == "isgt":
            # Match the original storage precision before computing metrics.
            y = y.astype(np.float32).astype(np.float64)
        return rows[onset], y
    if task == "FLI":
        col = "y_fault_line" if "y_fault_line" in labels else "fault_target"
        lines = selected[col]
        if not lines.isin(LINES).all():
            raise ValueError("Unknown faulted line")
        return rows[onset], lines.map(dict(zip(LINES, range(4)))).to_numpy(dtype=int)

    y = np.zeros(len(labels), dtype=int)
    flags = ["y_phase_A", "y_phase_B", "y_phase_C", "y_is_grounded"]
    if not selected[flags].isin([0, 1]).all().all():
        raise ValueError("Invalid phase or ground flags")
    values = selected[["event_type", *flags]].itertuples(index=False, name=None)
    for row, (event, a, b, c, ground) in zip(rows[onset], values):
        phases = "".join(p for p, bit in zip("ABC", (a, b, c)) if bit)
        key = f"{event}_{phases}" + ("G" if ground else "")
        y[row] = FAULTS.index(key)
    return rows, y


def features(windows, rows, minmax, chunk=256):
    """Flatten in (time, channel) order. Never write into a source memmap."""
    out = np.empty((len(rows), *windows.shape[1:]), dtype=np.float32)
    for start in range(0, len(rows), chunk):
        batch = out[start:start + chunk]
        batch[:] = windows[rows[start:start + chunk]]
        if not np.isfinite(batch).all():
            raise ValueError("Non-finite measurement")
        if minmax:
            lo = batch.min(axis=(1, 2), keepdims=True)
            span = batch.max(axis=(1, 2), keepdims=True) - lo
            batch -= lo
            batch /= np.where(span < 1e-12, 1, span)
            batch *= 2
            batch -= 1
            batch[(span < 1e-12).ravel()] = 0
    return out.reshape(len(rows), -1)


@dataclass(frozen=True)
class FoldData:
    """Absolute cache rows and aligned targets, preserving the original row order."""
    train_rows: np.ndarray
    validation_rows: np.ndarray
    test_rows: np.ndarray
    train_y: np.ndarray
    test_y: np.ndarray
    provenance: dict


def _check_targets(task, width, rows, y):
    """Compare ordered row indices and labels to the independent archive."""
    path = files("ml_fault_analysis").joinpath("config", "paper", "splits", "paper_targets.json")
    expected = json.loads(path.read_bytes())[f"{task}{width}"]
    actual = [sha256(np.asarray(x, dtype=dtype).tobytes()).hexdigest()
              for x, dtype in ((rows, "<i8"), (y, "<f8" if task == "FL" else "<i8"))]
    if actual != expected:
        raise ValueError(f"{task} {width} ms: archived row or target mismatch")


def _paper_estimator(protocol, task, family, groups, jobs):
    # Both papers apply a single external scaler to the outer training pool.
    model = build_model(task, family, standardize=False, train_groups=groups, jobs=jobs, seed=42)
    if protocol == "isgt" and family in ("stacking", "voting"):
        model.set_params(n_jobs=None)
        if family == "stacking":
            model.set_params(cv=None)
    if protocol == "icassp":
        if family == "linear":
            model.set_params(n_jobs=jobs)
        if family in ("stacking", "voting"):
            dc, lr, rf = (member for _, member in model.estimators)
            model.set_params(estimators=[("dc", dc), ("lr", lr), ("rf", rf.set_params(n_jobs=None))])
    return model


def prepare_fold(labels, fold, task, window_ms, *, detection=None, dl_model=None,
                 protocol="archived"):
    """Resolve labels and roles without constructing or fitting an estimator."""
    if protocol in ("icassp", "isgt"):
        from .data.windows import validate_window_order
        validate_window_order(labels, window_ms)
    if "row" in labels and not np.array_equal(labels.row.to_numpy(), np.arange(len(labels))):
        raise ValueError("Window row order mismatch")
    if labels.sample_id.isna().any():
        raise ValueError("Missing episode ID")
    provenance = {}
    if isinstance(fold, (int, np.integer)):
        provenance = dict(fold=int(fold), dl_model=dl_model,
                          split_profile=profile_for(task, window_ms, dl_model=dl_model, protocol=protocol))
        fold = load_fold(task, window_ms, fold, dl_model=dl_model, protocol=protocol)
    elif protocol != "archived":
        raise ValueError("Reference splits require a numeric fold")
    elif dl_model is not None:
        raise ValueError("A custom fold cannot claim an archived DL reference")
    ids = labels.sample_id.to_numpy()
    train, val, test = (list(fold[k + "_groups"]) for k in ("train", "val", "test"))
    combined = train + val + test
    if len(set(combined)) != len(combined) or set(combined) != set(ids):
        raise ValueError("Fold groups must be disjoint and cover the data exactly")
    rows, y = targets(labels, task, detection=detection, protocol=protocol)
    if protocol in ("icassp", "isgt"):
        _check_targets(task, window_ms, rows, y)
    groups = ids[rows]
    if protocol != "archived" and (groups.dtype.kind not in "iu" or set(groups) != set(combined)):
        raise ValueError("Expected complete integer episode IDs after task filtering")
    tr, te = np.isin(groups, train), np.isin(groups, test)
    if not tr.any() or not te.any():
        raise ValueError("No eligible training or test rows")
    if protocol in ("icassp", "isgt"):
        provenance.update(protocol=protocol, train_episodes=len(train),
                          validation_episodes=len(val), test_episodes=len(test))
    return FoldData(rows[tr], rows[~(tr | te)], rows[te], y[tr], y[te], provenance)


def evaluate_fold(windows, labels, fold, task, family, *, minmax, standardize,
                  detection=None, seed=42, jobs=1, dl_model=None, artifacts=None, protocol="archived",
                  stacking_diagnostics=False):
    """Fit once, excluding validation episodes. Return aggregate test metrics."""
    if stacking_diagnostics and ((protocol, task, family) != ("isgt", "FL", "stacking")
                                 or artifacts is None):
        raise ValueError("Diagnostics require ISGT FL stacking and an artifact sink")
    if family not in model_names(task):
        raise ValueError(f"Unknown model: {family}")
    if not isinstance(minmax, bool) or not isinstance(standardize, bool):
        raise TypeError("Both scaling choices must be explicit booleans")
    if (windows.ndim != 3 or windows.shape[0] != len(labels)
            or windows.shape[1] not in (64, 128, 192, 256, 320) or windows.shape[2] != 48):
        raise ValueError("Expected aligned PROTECT-90 windows (N, T, 48) at 6.4 kHz")
    paper = protocol in ("icassp", "isgt")
    if paper and (minmax != (protocol == "icassp") or not standardize or seed != 42
                  or family not in model_names(task, reported_only=True)):
        raise ValueError("Model, scaling or seed conflicts with paper protocol")
    window_ms = windows.shape[1] * 10 // 64
    data = prepare_fold(labels, fold, task, window_ms, detection=detection,
                        dl_model=dl_model, protocol=protocol)
    expected = {"icassp": "1.9.1", "isgt": "1.7.2"}.get(protocol)
    if expected and sklearn_version != expected:
        raise RuntimeError(f"{protocol} training requires scikit-learn=={expected}")
    ids = labels.sample_id.to_numpy()
    train, test = data.train_rows, data.test_rows
    if paper:
        estimator = _paper_estimator(protocol, task, family, ids[train], jobs)
    else:
        estimator = build_model(task, family, standardize=standardize, seed=seed,
                                jobs=jobs, train_groups=ids[train])
    # Both original protocols standardize once before any inner splits.
    scaler = StandardScaler(copy=False) if paper else None
    start = perf_counter()
    x_train = features(windows, train, minmax)
    if paper:
        x_train = scaler.fit_transform(x_train)
    prepared = perf_counter()
    if stacking_diagnostics:
        from .stacking_diagnostics import enable, collect
        enable(estimator)
    estimator.fit(x_train, data.train_y)
    fitted = perf_counter()
    del x_train
    x_test = features(windows, test, minmax)
    if paper:
        x_test = scaler.transform(x_test)
    ready = perf_counter()
    pred = estimator.predict(x_test)
    done = perf_counter()
    if stacking_diagnostics:
        artifacts["stacking"] = collect(estimator, train, test, x_test, pred, scaler)
    if artifacts is not None:
        import pandas as pd
        result = pd.DataFrame(dict(row=test, sample_id=ids[test], y_true=data.test_y, y_pred=pred))
        if "window_idx" in labels:
            result["window_idx"] = labels.window_idx.to_numpy()[test]
        artifacts["predictions"] = result
        artifacts["parameters"] = {k: v for k, v in estimator.get_params().items()
                                   if v is None or isinstance(v, (int, float, str, bool))}
        artifacts["timing"] = dict(train_features_s=prepared-start, fit_s=fitted-prepared,
                                   test_features_s=ready-fitted, predict_s=done-ready)
    if task == "FL":
        scores = {"mae_pct": float(mean_absolute_error(data.test_y, pred))}
    else:
        scores = {"macro_f1": float(f1_score(data.test_y, pred, average="macro", zero_division=0))}
        if task == "FD":
            scores["positive_f1"] = float(f1_score(data.test_y, pred, zero_division=0))
    return dict(task=task, detection=detection, family=family, window_ms=window_ms,
                train_rows=len(train), test_rows=len(test), seed=seed,
                minmax=minmax, standardize=standardize, **data.provenance, **scores)
