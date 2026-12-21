"""List available fits without executing them."""

import argparse
import csv
import sys

from .models import FAMILIES, REPORTED, TASKS, model_names


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper", choices=["icassp", "isgt"])
    parser.add_argument("--task", choices=TASKS)
    parser.add_argument("--model", choices=tuple(FAMILIES))
    parser.add_argument("--reported-only", action="store_true")
    args = parser.parse_args()
    tasks = {"icassp": ("FD", "FLI"), "isgt": ("FC", "FL")}.get(args.paper, TASKS)
    if args.task and args.task not in tasks:
        parser.error("Task does not belong to selected paper")
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["task", "family", "estimator", "scope"])
    for task in tasks:
        if args.task and task != args.task:
            continue
        for family in model_names(task, reported_only=args.reported_only):
            if args.model and family != args.model:
                continue
            cls = FAMILIES[family][int(task == "FL")]
            scope = "reported" if family in REPORTED[task] else "extension"
            out.writerow([task, family, cls.__name__, scope])


if __name__ == "__main__":
    main()
