"""Generate LaTeX tables and TikZ plots from audited paper-profile results."""
import argparse
import csv
from hashlib import sha256
import json
from math import ceil, floor, isclose, isfinite, log10
from pathlib import Path
from statistics import mean

from .results import grid, summarize, TIMES, WIDTHS
from .results_io import require

MODELS = dict(zip(
    "LG SGD Ridge DT Voting AdaBoost Bagging KNN SVC Stacking RF MLP GB ET".split(),
    ("linear sgd ridge decision_tree voting ada_boost bagging k_neighbors svm "
     "stacking random_forest mlp hist_gradient_boosting extra_trees").split()))
ORDER = {
    "FD": list(MODELS),
    "FLI": "SGD LG Ridge AdaBoost KNN DT Voting Bagging SVC RF Stacking GB MLP ET".split(),
    "FC": "MLP GB KNN RF ET Ridge LG".split(),
    "FL": "Stacking MLP Voting GB KNN DT ET".split(),
}
NAMES = dict(FD="Fault detection", FLI="Faulted-line identification",
             FC="Fault classification", FL="Fault localization")
COLORS = ("284B77", "147C81", "AC581D", "77479A", "A62C51")


def load_report(report):
    """Check all expected keys and reproduce the aggregates before typesetting."""
    groups = {k: [] for k in grid()}
    with (report / "folds.csv").open(encoding="utf-8-sig", newline="") as stream:
        for x in csv.DictReader(stream):
            key = x["task"], x["family"], int(x["window_ms"])
            require(key in groups, f"Unknown fold {key}")
            x["fold"] = int(x["fold"])
            if x["status"] == "verified":
                for field in ("score", "recorded", *TIMES):
                    x[field] = float(x[field])
                    require(isfinite(x[field]) and x[field] >= 0, f"Invalid {field}")
                require(abs(x["score"] - x["recorded"]) <= 1e-12, "Unverified score")
                require(key[0] == "FL" or x["score"] <= 1, "Invalid F1")
                require(isclose(1e6 * x["predict_s"] / float(x["test_rows"]),
                                x["predict_us_per_window"]), "Timing mismatch")
            groups[key].append(x)
    data = {}
    with (report / "configurations.csv").open(encoding="utf-8-sig", newline="") as stream:
        for x in csv.DictReader(stream):
            key = x["task"], x["family"], int(x["window_ms"])
            require(key in groups and key not in data, f"Unexpected configuration {key}")
            agg = summarize(key, groups[key])
            require(x["status"] == agg["status"] and int(x["verified"]) == agg["verified"]
                    and int(x["ddof"]) == agg["ddof"] and x["metric"] == agg["metric"],
                    f"Audit conflict {key}")
            if agg["status"] == "complete":
                for field in ("score", *TIMES):
                    for suffix in ("_mean", "_sd"):
                        name = field + suffix
                        require(isclose(float(x[name]), agg[name], rel_tol=1e-12, abs_tol=1e-12),
                                f"Altered aggregate {key} {name}")
            agg["comparison"] = x["comparison"]
            data[key] = agg
    require(set(data) == set(groups), "Incomplete audit grid")
    return data


def cell(data, task, model, width):
    x = data[task, MODELS[model], width]
    return x if x["status"] == "complete" else None


def winners(entries, task):
    values = [x["score_mean"] for x in entries if x]
    if len(values) != len(entries):
        return set()
    best = (min if task == "FL" else max)(values)
    return {i for i, v in enumerate(values) if v == best}


def heatmap(data, task):
    names = ORDER[task]
    s = [r"\begin{tikzpicture}[x=1pt,y=1pt,font=\scriptsize,inner sep=0pt]",
         r"\definecolor{low}{HTML}{FFF1CC}", r"\definecolor{high}{HTML}{084F60}"]
    for i, name in enumerate(names):
        s.append(rf"\node[rotate=42,anchor=west] at ({32*i},4) {{{name}}};")
    for j, width in enumerate(reversed(WIDTHS)):
        y = -14-29*j
        s.append(rf"\node[anchor=east] at (-20,{y}) {{{width} ms}};")
        row = [cell(data, task, model, width) for model in names]
        best = winners(row, task)
        for i, x in enumerate(row):
            a = i*32
            if not x:
                s.append(rf"\node at ({a},{y}) {{\textemdash}};")
                continue
            v, sd = x["score_mean"], x["score_sd"]
            color = "white" if v > .60 else "black"
            bold = r"\bfseries " if i in best else ""
            s += [rf"\fill[high!{100*v:.2f}!low] ({a-15.7},{y-14.2}) rectangle ({a+15.7},{y+14.2});",
                  rf"\node[{color}] at ({a},{y+4.5}) {{{bold}{v:.3f}}};",
                  rf"\node[{color},font=\fontsize{6}{7}\selectfont] at ({a},{y-5}) {{$\pm\,{sd:.3f}$}};"]
    for i in range(101):
        s.append(rf"\fill[high!{i}!low] ({i*2},-163) rectangle ({i*2+2.1},-158);")
    s.extend([r"\node[anchor=east] at (-4,-160.5) {0};",
              r"\node[anchor=west] at (206,-160.5) {1};",
              r"\node[anchor=west] at (233,-160.5) {Macro F1 $\pm$ sample SD};",
              r"\end{tikzpicture}"])
    return "\n".join(s)


def table(data, task):
    names = ORDER[task]
    s = [r"\begingroup\renewcommand{\arraystretch}{1.25}\footnotesize\setlength{\tabcolsep}{3pt}",
         r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lccccccc@{}}\toprule",
         "Window & " + " & ".join(rf"\textbf{{{m}}}" for m in names) + r" \\\midrule"]
    for width in reversed(WIDTHS):
        row = [cell(data, task, m, width) for m in names]
        best = winners(row, task)
        entries = [f"{width} ms"]
        for i, x in enumerate(row):
            if x:
                v = rf"{x['score_mean']:.3f} $\pm$ {x['score_sd']:.3f}"
                entries.append(rf"\textbf{{{v}}}" if i in best else v)
            else:
                entries.append(r"\textemdash")
        s.append(" & ".join(entries) + r" \\")
    return "\n".join(s + [r"\bottomrule\end{tabular*}\endgroup"])


def runtime(data, task, domain):
    """Horizontal mean +/- SD on one shared logarithmic scale."""
    lo, hi = domain
    def pos(t):
        return 380 * (log10(t) - lo) / (hi - lo)

    names = ORDER[task]
    bottom = -24*len(names)+10
    s = [r"\begin{tikzpicture}[x=1pt,y=1pt,font=\scriptsize,inner sep=0pt]"]
    s.append(rf"\path[use as bounding box] (-49,{bottom-30}) rectangle (391,34);")
    for k in range(lo, hi+1):
        a = pos(10**k)
        s.append(rf"\draw[black!14] ({a},12) -- ({a},{bottom});")
        s.append(rf"\node at ({a},{bottom-9}) {{$10^{{{k}}}$}};")
    for j, width in enumerate(WIDTHS):
        a = 38+j*72
        s.append(rf"\definecolor{{w{width}}}{{HTML}}{{{COLORS[j]}}}")
        s.append(rf"\fill[w{width}] ({a},27) circle (2pt);")
        s.append(rf"\node[anchor=west] at ({a+5},27) {{{width} ms}};")
    for i, name in enumerate(names):
        y = -24*i
        s.append(rf"\node[anchor=east] at (-9,{y}) {{{name}}};")
        s.append(rf"\draw[black!9] (0,{y-12}) -- (380,{y-12});")
        for j, width in enumerate(WIDTHS):
            x = cell(data, task, name, width)
            if not x:
                continue
            t, sd = x["predict_us_per_window_mean"], x["predict_us_per_window_sd"]
            b = y+8-j*4
            if t > sd:
                s.append(rf"\draw[w{width},line width=.7pt] ({pos(t-sd):.3f},{b}) -- ({pos(t+sd):.3f},{b});")
            s.append(rf"\fill[w{width}] ({pos(t):.3f},{b}) circle (1.45pt);")
    s.extend([rf"\node at (190,{bottom-23}) {{Batch prediction time per window ($\mu$s)}};",
              r"\end{tikzpicture}"])
    return "\n".join(s)


def segment_mae(report, results, work):
    """Revalidate the five MLP folds before pooling absolute errors by line."""
    from io import BytesIO

    import numpy as np
    import pandas as pd
    from .audit import score_predictions
    from .data.windows import verify
    from .evaluation import LINES, prepare_fold
    from .results_io import isgt_index

    y = verify(work, 50).labels
    totals = {line: [0., 0] for line in LINES}
    with (report / "folds.csv").open(newline="", encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if (r["task"], r["family"], r["window_ms"]) ==
                ("FL", "mlp", "50")]
    require(sorted(int(r["fold"]) for r in rows) == list(range(5)), "Expected five folds")
    for row in rows:
        j = int(row["fold"])
        require(row["status"] == "verified", "Unverified FL fold")
        if row["source"] == "isgt":
            i, _ = isgt_index(results / "isgt")["FL", "mlp", 50]
            path = results / "isgt/results" / str(i) / f"{j}.parquet"
        else:
            path = results / "native/FL/mlp/50" / f"fold-{j}/predictions.parquet"
        buf = path.read_bytes()
        require(sha256(buf).hexdigest() == row["sha256"], "FL checksum mismatch")
        predictions = pd.read_parquet(BytesIO(buf))
        fold = prepare_fold(y, j, "FL", 50, protocol="isgt")
        require(abs(score_predictions(predictions, y, fold, "FL") - float(row["score"])) <= 1e-12,
                "FL score mismatch")
        lines = y.iloc[fold.test_rows].y_fault_line
        require(lines.isin(LINES).all(), "Unknown segment")
        err = np.abs(predictions.y_pred.to_numpy() - fold.test_y)
        for line in LINES:
            part = err[lines.eq(line).to_numpy(dtype=bool)]
            totals[line][0] += float(part.sum())
            totals[line][1] += len(part)
    require(all(n for _, n in totals.values()), "Missing segment")
    return {line: value/n for line, (value, n) in totals.items()}


def lines_plot(values):
    top = max(values.values()) or 1
    s = [r"\begin{tikzpicture}[x=1pt,y=1pt,font=\small,inner sep=0pt]"]
    for i, (name, value) in enumerate(values.items()):
        label = "Line " + name[5:8].replace("_", "--") + " " + name[-1].upper()
        x = 285*value/top
        s += [rf"\node[anchor=east] at (-6,{i*24}) {{{label}}};",
              rf"\fill[teal!70!black] (0,{i*24-8}) rectangle ({x:.3f},{i*24+8});",
              rf"\node[anchor=west] at ({x+4:.3f},{i*24}) {{{value:.2f}}};"]
    a = 285*mean(values.values())/top
    s += [rf"\draw[dashed,thick] ({a:.3f},-12) -- ({a:.3f},85);",
          r"\node at (145,-23) {MAE (\% of line length)};", r"\end{tikzpicture}"]
    return "\n".join(s)


def generate(report, output, results=None, work=None):
    data = load_report(report)
    complete = [x for x in data.values() if x["status"] == "complete"]
    require(complete, "No verified five-fold results")
    files = {}
    lo, hi = [], []
    for x in complete:
        t, sd = x["predict_us_per_window_mean"], x["predict_us_per_window_sd"]
        require(t > 0, "Logarithmic timing plots require positive mean times")
        lo.append(t-sd if t > sd else t)
        hi.append(t+sd)
    lower = floor(log10(min(lo)))
    domain = lower, max(lower+1, ceil(log10(max(hi))))
    parts = [r"\documentclass[10pt,a4paper]{article}",
             r"\usepackage[margin=16mm]{geometry}\usepackage{booktabs,tikz,graphicx}",
             r"\usepackage[T1]{fontenc}\setlength{\parindent}{0pt}",
             r"\begin{document}"]
    for paper, tasks in (("ICASSP", ("FD", "FLI")), ("ISGT", ("FC", "FL"))):
        parts.append(rf"\section*{{PROTECT-90 \enspace / \enspace {paper} methods}}")
        for task in tasks:
            files[task] = heatmap(data, task) if paper == "ICASSP" else table(data, task)
            metric = r"MAE (\% of line length)" if task == "FL" else "macro F1"
            n = sum(x["task"] == task for x in complete)
            parts += [rf"\subsection*{{{NAMES[task]}}}",
                      rf"{n} of {len(ORDER[task])*5} configurations complete. Five-fold {metric}.\par\medskip",
                      rf"\begin{{center}}\input{{{task}.tex}}\end{{center}}"]
        sd = "sample" if paper == "ICASSP" else "population"
        parts.append(rf"\small Mean $\pm$ {sd} SD. A dash denotes an unavailable five-fold result. "
                     "Bold indicates the best unrounded mean within a fully observed row. "
                     "Values are rounded once from the fold scores.")
        if paper == "ISGT":
            if cell(data, "FL", "MLP", 50) and work and results:
                files["segments"] = lines_plot(segment_mae(report, results, work))
                parts += [r"\subsection*{Localization by line, MLP at 50 ms}",
                          r"\begin{center}\input{segments.tex}\end{center}",
                          "Bars pool test windows within each line. The dashed line marks the "
                          "unweighted mean of the four line MAEs."]
            else:
                parts.append(r"\par\medskip Line-level MAE requires five verified MLP folds at 50 ms "
                             "and their source predictions and labels.")
        flags = [x for x in complete if x["task"] in tasks
                 and x["comparison"] in ("different", "no_reference")]
        if flags:
            parts.append(r"\par\medskip\textbf{Reference checks.} "
                         "The results above use the verified predictions.")
            for status, label in (("different", "Reference differs"), ("no_reference", "No reference")):
                selected = [x for x in flags if x["comparison"] == status]
                if not selected:
                    continue
                labels = [f"{x['task']} {next(k for k, v in MODELS.items() if v == x['family'])} "
                          f"({x['window_ms']} ms)" for x in selected]
                detail = ", ".join(labels) if len(labels) <= 5 else f"{len(labels)} configurations"
                parts.append(rf"\par {label} for {detail}.")
        parts.append(r"\clearpage\normalsize")
    for task in ("FD", "FLI", "FC", "FL"):
        files["time-"+task] = runtime(data, task, domain)
        if task != "FL":
            parts.append(r"\section*{Batch prediction time}")
        parts += [rf"\subsection*{{{NAMES[task]}}}",
                  rf"\begin{{center}}\resizebox{{.96\linewidth}}{{!}}{{\input{{time-{task}.tex}}}}\end{{center}}"]
        if task != "FC":
            parts.append(r"\small Points show five-fold means on a shared logarithmic scale. "
                         r"Whiskers show $\pm$ one SD where the lower endpoint is positive. "
                         "Missing points indicate incomplete or invalid configurations. "
                         "The measurements reflect the recorded hardware and worker settings. "
                         r"They quantify batch throughput and do not measure single-window latency.\clearpage\normalsize")
    parts.append(r"\end{document}")
    files["results"] = "\n".join(parts)
    output.mkdir(parents=True, exist_ok=False)
    for name, content in files.items():
        (output / (name + ".tex")).write_bytes((content + "\n").encode())
    manifest = dict(complete=len(complete), total=len(data), line_plot="segments" in files,
                    inputs={f: sha256((report / f).read_bytes()).hexdigest()
                            for f in ("configurations.csv", "folds.csv")})
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("report", "output", "results", "work"):
        parser.add_argument("--"+name, type=Path, required=name in ("report", "output"))
    args = parser.parse_args()
    require(bool(args.results) == bool(args.work), "Supply results and work together")
    print(json.dumps(generate(**vars(args))))


if __name__ == "__main__":
    main()
