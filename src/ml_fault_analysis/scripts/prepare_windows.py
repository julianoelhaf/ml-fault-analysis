"""Prepare or verify PROTECT-90 inputs without invoking any estimator."""

import argparse
from pathlib import Path

from ml_fault_analysis.data.extraction import RAW
from ml_fault_analysis.data.windows import prepare, verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "verify"))
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument("--window-ms", action="append", type=int, choices=tuple(RAW))
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    widths = args.window_ms or list(RAW)
    if args.action == "build":
        if args.data_dir is None:
            parser.error("build requires --data-dir")
        prepare(args.data_dir, args.work_dir, widths, workers=args.workers)
    else:
        for w in widths:
            data = verify(args.work_dir, w)
            print(f"{w} ms: {len(data.x)} windows verified", flush=True)


if __name__ == "__main__":
    main()
