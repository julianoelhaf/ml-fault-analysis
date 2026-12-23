"""Streaming PROTECT-90 extraction using the public GridWaveforms label and window APIs."""

from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from pathlib import Path
import hashlib
import io
import json
import logging
import zipfile

import gridwaveforms as gw
from gridwaveforms import windows_helper as wh
from hydra import compose, initialize_config_module
from types import SimpleNamespace
import numpy as np
import pandas as pd

REVISION = "0.3.0rc9"
SOURCE = "4660c90983f5e1ce591c850d8b45f25f16ba03ff7c840c8e505eafff58d9de0a"
# Earlier producers of the same waveforms and labels. Their partitions stay valid.
PREVIOUS = {
    "0.3.0rc8": "1e42e601b20b255767491ac2cca04b845c5ac71428012c47e913bbf5719fab04",
    "c20d6a3b56666690f7880e6a5a3c3097bc0349e3":
        "b209e33f0f80e4a73a3c5f920285901dfb298717dc4b65bf72b22e92606b0f06",
}
ARCHIVE = "4ea9c23f7b9ca28a63e1d57b2a00686e811e0e02498dc0dbde4d57c78ab5bad5"
LABELS = "c1f35ae428894fea893514986d0e55685b66e96bec2d15299f1c7ba3ec93a402"
RAW = {
    10: "70e7600e996a24c8e146941d31f5b1862ea172763d292de3ebca8a72dde88dc1",
    20: "324cbf50077a18dfc6738375bf4c80fd424b4c872495957288e661bd8052c78e",
    30: "994806cc753a5100282b0670f9772f24635eda351c8c22c3de2fd1e9325f5cb7",
    40: "34d3764fbb2b26a619d12dc43bbf5e60a396c89eed75a13c85ab6ddc817000b9",
    50: "7720deb03e72da97a54947f7009a87998e2344452f8843d9005a2e4d52866136",
}
TERMINALS = ("Bus_1_Line_01_02A", "Bus_1_Line_01_02B", "Bus_2_Line_01_02A",
             "Bus_2_Line_01_02B", "Bus_2_Line_02_03A", "Bus_2_Line_02_03B",
             "Bus_3_Line_02_03A", "Bus_3_Line_02_03B")
CHANNELS = [f"{bus}_{q}_L{phase}_{unit}" for bus in TERMINALS
            for q, unit in (("cur", "A"), ("vol", "V")) for phase in (1, 2, 3)]
EPISODES = 9022
BLOCK = 64


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_hash():
    root = Path(gw.__file__).resolve().parent
    h = hashlib.sha256()
    for base, patterns in ((root, ("*.py", "*.yaml")), (gw.contract_check.contract_dir(), ("*.json",))):
        for pattern in patterns:
            for path in sorted(base.rglob(pattern), key=lambda p: p.relative_to(base).as_posix()):
                h.update(path.relative_to(base).as_posix().encode() + b"\0")
                h.update(hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).digest())
    return h.hexdigest()


def check_version():
    from importlib.metadata import version
    if version("gridwaveforms") != REVISION or source_hash() != SOURCE:
        raise ValueError(f"Expected GridWaveforms {REVISION} with verified source")


def config(root, width):
    if width not in RAW:
        raise ValueError(f"Unsupported duration: {width}")
    with initialize_config_module(config_module="gridwaveforms.conf", version_base=None):
        cfg = compose(config_name="main-config", overrides=[
            "dataset=protect90", "window_extraction.mode=sliding",
            "window_extraction.alignment=legacy", "window_extraction.period_of_interest=0.080",
            "window_extraction.step_length_seconds=0.005",
            "window_extraction.crop_boundary=recorded_timestamps",
            "window_extraction.fault_start_only=false",
            f"window_extraction.window_length={width / 1000}",
        ])
    cfg.paths.benchmark_root = str(root)
    return cfg


def raw_path(root, width):
    return Path(wh.generate_paths(config(root, width), create_directory=False)[0])


def shape(width):
    return EPISODES * (33 - width // 5), width * 64 // 10, 48


def inputs(data):
    def locate(primary, alias, expected):
        path = data / primary
        if not path.is_file():
            path = data / alias
        if digest(path) != expected:
            raise ValueError(f"PROTECT-90 v1.0.0 checksum mismatch: {path}")
        return path
    archive = locate("hv_double_line_90kv_preprocessed_data.zip", "waveforms.zip", ARCHIVE)
    labels = locate("hv_double_line_90kv_labels.csv", "labels.csv", LABELS)
    return archive, labels


def _plain_config(root, w):
    cfg = config(root, w)
    return SimpleNamespace(dataset=SimpleNamespace(**dict(cfg.dataset)),
                           window_extraction=SimpleNamespace(**dict(cfg.window_extraction)))


def _init(archive, labels, outputs):
    global _zip, _labels, _members, _outputs, _configs
    logging.getLogger("gridwaveforms").setLevel(logging.WARNING)
    _zip = zipfile.ZipFile(archive)
    suffix = "_sample_hv_double_line_90kv.pkl"
    members = [n for n in _zip.namelist() if n.endswith(suffix)]
    _members = {int(Path(n).name.removesuffix(suffix)): n for n in members}
    _labels = pd.read_csv(labels).set_index("sample_id", verify_integrity=True).sort_index()
    if len(members) != EPISODES or set(_members) != set(_labels.index):
        raise ValueError("Episode list differs from the release")
    _outputs = outputs
    _configs = {w: _plain_config(path.parent, w) for w, path in outputs.items()}


def _block(first):
    batch = _labels.iloc[first:first + BLOCK]
    with ExitStack() as stack:
        streams = {w: stack.enter_context(p.open("r+b")) for w, p in _outputs.items()}
        tables = {w: [] for w in streams}
        for w, file in streams.items():
            file.seek(first * (33 - w // 5) * shape(w)[1] * 48 * 4)
        for sid, lab in batch.iterrows():
            frame = pd.read_pickle(io.BytesIO(_zip.read(_members[sid])))
            if frame.shape != (6400, 49) or list(frame) != ["time_s", *CHANNELS]:
                raise ValueError(f"Unexpected channel layout in episode {sid}")
            for w, cfg in _configs.items():
                windows = wh.create_sliding_windows(frame, lab, cfg)
                if len(windows) != 33 - w // 5:
                    raise ValueError(f"Unexpected window count at {sid}, {w} ms")
                values = np.stack([r.to_numpy(copy=False) for r in windows])
                x = np.ascontiguousarray(values[:, :, 1:], dtype="<f4")
                streams[w].write(memoryview(x).cast("B"))
                ep = wh.create_episode_labels(lab, int(sid), cfg)
                y = wh.label_episode_windows_to_df(ep, values[:, 0, 0], w / 1000, cfg)
                y["t_clearing_s"] = float(lab.t_evnt_end)
                y["sc_type"] = int(lab.sc_type)
                y["phase_select"] = int(lab.phase_select)
                tables[w].append(y)
        for w, frames in tables.items():
            pd.concat(frames, ignore_index=True).to_parquet(
                _outputs[w].parent / f"part-{w}-{first:05}.parquet", index=False)
    return len(batch)


def extract(data, stage, widths, workers):
    check_version()
    archive, labels = inputs(data)
    outputs = {w: raw_path(stage, w) for w in widths}
    for w, path in outputs.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as file:
            file.truncate(int(np.prod(shape(w))) * 4)
    count = 0
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(archive, labels, outputs)) as pool:
        for size in pool.map(_block, range(0, EPISODES, BLOCK)):
            count += size
            if count % 512 == 0 or count == EPISODES:
                print(f"Extracted {count}/{EPISODES} episodes", flush=True)
    return outputs
