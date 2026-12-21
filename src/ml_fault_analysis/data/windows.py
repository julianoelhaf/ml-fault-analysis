"""Build, verify and read versioned GridWaveforms partitions for PROTECT-90."""

from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import json
import os
import platform

import gridwaveforms as gw
from gridwaveforms.create_windows import FEATURE_GROUP_PATTERNS
from gridwaveforms.io.feature_meta import save_feature_metadata
from gridwaveforms.timing import resolve_timing
from gridwaveforms.windows.manifest import build_windows_manifest, build_config_fingerprint
from gridwaveforms.windows_helper import build_feature_groups
import numpy as np
import pandas as pd
import pyarrow

from .extraction import (ARCHIVE, CHANNELS, EPISODES, LABELS, RAW, REVISION, SOURCE,
                         LEGACY_REVISION, LEGACY_SOURCE,
                         check_version, config, digest, extract, raw_path, shape)

INDEX = {
    10: "82eacdd9224590a7bbfa2b42899dc217ec2626695a6caccd9628c51019afbc22",
    20: "540161beb65e4fb2762246240340df6fd28fb7c0ff1ae7b2fa09f22a1f051914",
    30: "6fc045544e180a019728edb5c1da571bc0d4476bd24d8ed8b643b113212f4479",
    40: "8b8474b57372146671c4daa9001f38ae64d1579c2614c8a7fdf0d6433a5bcc0a",
    50: "ca6dfa7c7ded2ce2ed942014449eb16176d8f4277602ce593a0b0dbd8686434c",
}


def validate_window_order(labels, width):
    """Check the complete recorded-timestamp grid before any task filtering."""
    if width not in (10, 20, 30, 40, 50):
        raise ValueError("Unsupported window duration")
    count = (160 - width) // 5 + 1
    ids = labels.sample_id.to_numpy()
    idx = labels.window_idx.to_numpy()
    if not len(ids) or len(ids) % count or ids.dtype.kind not in "iu" or idx.dtype.kind not in "iu":
        raise ValueError("Incomplete window grid or non-integer keys")
    episodes = ids.reshape(-1, count)
    if (len(np.unique(episodes[:, 0])) != len(episodes)
            or not np.all(episodes == episodes[:, :1])
            or not np.all(idx.reshape(-1, count) == np.arange(count))):
        raise ValueError("Duplicate or unordered (sample_id, window_idx) keys")
    times = labels.window_start_time.to_numpy(dtype=np.float64).reshape(-1, count)
    if (not np.isfinite(times).all()
            or not np.allclose(np.diff(times, axis=1), .005, atol=1e-10, rtol=0)
            or not np.all(labels.window_duration.to_numpy() == width / 1000)):
        raise ValueError("Invalid recorded timestamps or window duration")
    onset = labels.status.eq("fault_start").to_numpy().reshape(-1, count)
    if not np.all(onset.sum(axis=1) == width // 5 - 1):
        raise ValueError("Unexpected onset count within an episode")


def index_frame(y):
    start = y.window_start_time
    end = start + y.window_duration
    return pd.DataFrame(dict(
        row=np.arange(len(y)), sample_id=y.sample_id, window_idx=y.window_idx,
        start_time_s=start, dt_start_s=y.dt_start, status=y.status,
        y_fault_present=y.y_fault_present, t_clearing_s=y.t_clearing_s,
        window_after_clearing=start >= y.t_clearing_s,
        window_contains_clearing=(start < y.t_clearing_s) & (y.t_clearing_s < end),
        fault_target=y.y_fault_line, sc_type=y.sc_type, phase_select=y.phase_select,
        fli_eligible=y.status.eq("fault_start")))


def index_digest(table):
    """Stable across Parquet versions, compression and dictionary order."""
    h = hashlib.sha256()
    for key in ("row", "sample_id", "window_idx", "start_time_s", "dt_start_s",
                "status", "y_fault_present", "t_clearing_s", "window_after_clearing",
                "window_contains_clearing", "fault_target", "sc_type", "phase_select",
                "fli_eligible"):
        col = table[key]
        if col.isna().any():
            raise ValueError(f"Missing values in {key}")
        if key in ("status", "fault_target"):
            h.update(("\n".join(col) + "\n").encode())
        else:
            dtype = "<f8" if key.endswith("_s") else "<i8"
            h.update(col.to_numpy(dtype=dtype).tobytes())
    return h.hexdigest()


def _receipt(raw):
    return raw.with_suffix(".raw.ml.json")


def _inspect(raw, width, cfg):
    files = gw.sidecars_for(raw)
    problems = gw.validate_window_set(raw)
    if problems:
        raise ValueError(f"{raw}: {problems}")
    manifest = json.loads(files["manifest"].read_text(encoding="utf-8"))
    if manifest["config_fingerprint"] != build_config_fingerprint(cfg, input_fingerprint=ARCHIVE):
        raise ValueError("Mismatched extraction settings")
    dataset = gw.open_windows(raw)
    if dataset.x.shape != shape(width) or [c["name"] for c in dataset.channels] != CHANNELS:
        raise ValueError("Unexpected shape or channel order")
    y = dataset.labels
    validate_window_order(y, width)
    idx = index_digest(index_frame(y))
    if idx != INDEX[width]:
        raise ValueError(f"{width} ms: index mismatch ({idx})")
    if len(y) != shape(width)[0] or y.sample_id.nunique() != EPISODES:
        raise ValueError("Incomplete partition")
    from ..evaluation import targets
    _, fc = targets(y, "FC")
    _, fl = targets(y, "FL")
    if set(fc) != set(range(11)) or len(fl) != EPISODES * (width // 5 - 1):
        raise ValueError("Unexpected classification or location label coverage")
    hashes = {k: digest(v) for k, v in files.items()}
    if hashes["x"] != RAW[width]:
        raise ValueError(f"{width} ms: waveform mismatch ({hashes['x']})")
    return dataset, dict(revision=REVISION, source=SOURCE, archive=ARCHIVE, labels=LABELS,
                         width_ms=width, shape=list(dataset.x.shape), index_sha256=idx,
                         onset_rows=len(fl), positive_rows=int(y.y_fault_present.sum()),
                         files=hashes)


def verify(work_dir, width):
    """Check all sidecars and both reference hashes before exposing a memory map."""
    check_version()
    raw = raw_path(Path(work_dir), width)
    saved = json.loads(_receipt(raw).read_text(encoding="utf-8"))
    dataset, current = _inspect(raw, width, config(work_dir, width))
    # Preserve the producer identity. The current reader has already checked
    # every sidecar, waveform hash and ordered window index in _inspect.
    if saved["partition"].get("revision") == LEGACY_REVISION:
        current.update(revision=LEGACY_REVISION, source=LEGACY_SOURCE)
    if saved["partition"] != current:
        raise ValueError(f"{width} ms: build receipt mismatch")
    return dataset


def _finish(raw, width, work_dir):
    cfg = config(work_dir, width)
    dest = raw_path(work_dir, width)
    files = gw.sidecars_for(raw)
    parts = sorted(raw.parent.glob(f"part-{width}-*.parquet"))
    y = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    y.to_parquet(files["y"], index=False)
    del y
    save_feature_metadata(
        path=str(raw), shape=shape(width), dtype="float32", feature_names=CHANNELS,
        feature_groups=build_feature_groups(CHANNELS, FEATURE_GROUP_PATTERNS),
        timing=resolve_timing(cfg).metadata(),
        extra=dict(topology=cfg.dataset.topology, window_length=width/1000,
                   step_length_seconds=0.005))
    n, length, channels = shape(width)
    manifest = build_windows_manifest(
        config=cfg, x_path=str(raw), y_path=str(files["y"]), feature_names=CHANNELS,
        n=n, l=length, f=channels, input_fingerprint=ARCHIVE)
    manifest.update(x_path=str(dest), y_path=str(gw.sidecars_for(dest)["y"]))
    files["manifest"].write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    dataset, record = _inspect(raw, width, cfg)
    del dataset
    receipt = dict(partition=record, environment=dict(python=platform.python_version(),
                   numpy=np.__version__, pandas=pd.__version__, pyarrow=pyarrow.__version__))
    _receipt(raw).write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Publish only verified files, receipt last. Never replace an existing partition.
    publish = list(files.values()) + [_receipt(raw)]
    created = []
    try:
        for path in publish:
            target = dest.parent / path.name
            os.link(path, target)
            created.append(target)
    except BaseException:
        for target in reversed(created):
            target.unlink()
        raise
    print(f"Verified and stored {width} ms locally: {dest}", flush=True)


def prepare(data_dir, work_dir, widths=tuple(RAW), *, workers=1):
    """Reuse verified partitions and extract missing widths in a single archive pass."""
    check_version()
    widths = tuple(dict.fromkeys(widths))
    if not widths:
        raise ValueError("Select at least one width")
    if workers < 1:
        raise ValueError("Choose at least one worker")
    work = Path(work_dir).resolve()
    missing = []
    for width in widths:
        raw = raw_path(work, width)
        if _receipt(raw).exists():
            verify(work, width)
        elif any(p.exists() for p in gw.sidecars_for(raw).values()):
            raise FileExistsError(f"Incomplete or external partition: {raw}")
        else:
            missing.append(width)
    if missing:
        work.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=work, prefix=".extract-") as tmp:
            outputs = extract(Path(data_dir), Path(tmp), missing, workers)
            for width, raw in outputs.items():
                _finish(raw, width, work)
    return {w: raw_path(work, w) for w in widths}
