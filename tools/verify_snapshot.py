"""Check the frozen numeric snapshot locally, using only the standard library."""
import csv
import hashlib
import math
from pathlib import Path
import statistics
from collections import defaultdict

root = Path(__file__).resolve().parents[1] / "results"


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def read(path):
    with (root / path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def close(x, y, tol=1e-10):
    require(abs(float(x) - float(y)) <= tol, (x, y))


def index(rows, columns):
    out = {}
    for row in rows:
        key = tuple(row[c] for c in columns.split())
        require(key not in out, key)
        out[key] = row
    return out


def check(folds, summary, keys, partial=False):
    grouped = defaultdict(list)
    for row in folds:
        grouped[tuple(row[c] for c in keys.split())].append(row)
    expected = index(summary, keys)
    for key, group in grouped.items():
        ids = sorted(int(r["fold"]) for r in group)
        require(len(set(ids)) == len(ids) and set(ids) <= set(range(5)), key)
        if partial and len(ids) < 5:
            require(key not in expected, key)
            continue
        require(len(ids) == 5, key)
        aggregate = expected.pop(key)
        scores = [float(r["score"]) for r in group]
        sd = statistics.stdev if aggregate["ddof"] == "1" else statistics.pstdev
        close(statistics.mean(scores), aggregate["mean"])
        close(sd(scores), aggregate["sd"])
    require(not expected, list(expected))


for line in (root / "snapshot.sha256").read_text().splitlines():
    digest, path = line.split("  ", 1)
    data = (root / path).read_bytes().replace(b"\r\n", b"\n")
    require(hashlib.sha256(data).hexdigest() == digest, path)

keys = "task family window_ms"
folds = read("reproduction/folds.csv")
summary = read("reproduction/configurations.csv")
check(folds, summary, keys)
require(len(folds) == 1050 and len(summary) == 210, "ML grid")
hist = index(read("historical/reference.csv"), keys)
cli = index(read("historical/cli_reference.csv"), keys)
require(len(hist) == 210 and len(cli) == 206, "reference coverage")
for k, r in index(summary, keys).items():
    ref = hist[k]
    require(r["ddof"] == ref["ddof"], k)
    if ref["status"] == "unavailable":
        require(k not in cli and not r["delta_mean"], k)
        continue
    for name in ("mean", "sd"):
        close(cli[k][name], ref["reference_" + name])
        close(float(r[name]) - float(cli[k][name]), r["delta_" + name])
extension = read("extension/configurations.csv")
check(read("extension/folds.csv"), extension, keys)
require(len(extension) == 70 and not set(index(extension, keys)) & set(index(summary, keys))
        and {r["task"] for r in extension} == {"FC", "FL"}, "extension grid")
lookup = index(folds, keys + " fold")
for name, fields in [("rf", "ms minmax full"), ("n5", "task ms seed minmax"),
                     ("n4", "task family ms")]:
    records = read("supplementary/" + name + "_folds.csv")
    check(records, read("supplementary/" + name + "_summary.csv"), fields, name == "n4")
    if name == "n4":
        missing = read("supplementary/n4_missing.csv")
        all_keys = index(records + missing, fields + " fold")
        require(set(all_keys) == {k for k in lookup if k[0] in ("FD", "FLI")}, "N4 coverage")
        for key, r in index(records, fields + " fold").items():
            close(lookup[key]["score"], r["baseline"])
            close(float(r["score"]) - float(r["baseline"]), r["delta"])
print("Verified ML reference, reproduction, extension and control tables.")
