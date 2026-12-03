"""PaperClarify final figures and summary table (owner: A, TASK_A A-6).

Usage:
    python make_figures.py [--results results/test] [--out-fig results/figures]
                           [--out-summary results/final_summary.csv]

Reads evaluate.py output that already exists for the four test conditions
(metrics_summary.csv, metrics_by_type.csv). Nothing is recomputed: every number
in the figures and the summary CSV is copied from those files.

Writes (refuses to overwrite existing files):
  - <out-fig>/accuracy.png          overall accuracy per condition
  - <out-fig>/accuracy_by_type.png  accuracy per ambiguity type per condition
  - <out-fig>/uqr.png               unnecessary question rate per condition
  - <out-summary>                   one row per condition with the main metrics
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# (run directory name, display label). Order fixes the color slot of each condition.
CONDITIONS = [
    ("baseline", "Baseline (gpt-6-luna)"),
    ("baseline_local", "Baseline local (Qwen3-4B, aux.)"),
    ("improved", "Improved ig_base_v1"),
    ("improved_hybrid", "Improved hybrid ig_filter_llm_v1"),
]
# Validated categorical slots 1-4 (light mode). Contrast below 3:1 for slots 2-4,
# so every bar carries a visible value label.
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
TYPES = ["domain", "task", "method", "constraint", "multiple", "unambiguous"]
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e5e5e5"

SUMMARY_FIELDS = [
    "condition", "run_dir", "n_cases", "n_valid", "n_failure", "n_correct", "accuracy",
    "diff_accuracy_pp_vs_baseline", "n_unnecessary", "uqr", "avg_ig", "ig_denominator",
]


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def style_axes(ax, ylabel: str, ymax: float) -> None:
    ax.set_ylim(0, ymax)
    ax.set_ylabel(ylabel, color=TEXT_2)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(TEXT_2)
    ax.tick_params(colors=TEXT_2, length=0)


def bar_chart(values: list[float], labels: list[str], title: str, ylabel: str,
              ymax: float, fmt, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=200)
    xs = range(len(values))
    bars = ax.bar(xs, values, width=0.6, color=COLORS[: len(values)],
                  edgecolor="white", linewidth=2)
    for bar, v, lab in zip(bars, values, labels):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + ymax * 0.015,
                fmt(v, lab), ha="center", va="bottom", fontsize=10, color=TEXT)
    ax.set_xticks(list(xs))
    ax.set_xticklabels([c[1].replace(" (", "\n(").replace(" ig_", "\nig_") for c in CONDITIONS],
                       fontsize=9, color=TEXT)
    style_axes(ax, ylabel, ymax)
    ax.set_title(title, loc="left", color=TEXT, fontsize=12)
    fig.tight_layout()
    fig.savefig(out, facecolor="white")
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results/test")
    ap.add_argument("--out-fig", default="results/figures")
    ap.add_argument("--out-summary", default="results/final_summary.csv")
    args = ap.parse_args()

    root = Path(args.results)
    out_fig = Path(args.out_fig)
    out_summary = Path(args.out_summary)
    targets = [out_fig / "accuracy.png", out_fig / "accuracy_by_type.png", out_fig / "uqr.png", out_summary]
    existing = [str(p) for p in targets if p.exists()]
    if existing:
        print(f"error: refusing to overwrite: {', '.join(existing)}", file=sys.stderr)
        return 1

    summaries, by_type = [], []
    for run, _ in CONDITIONS:
        s = read_csv(root / run / "metrics_summary.csv")
        if len(s) != 1:
            print(f"error: {run}/metrics_summary.csv must have one row", file=sys.stderr)
            return 1
        summaries.append(s[0])
        rows = {r["ambiguity_type"]: r for r in read_csv(root / run / "metrics_by_type.csv")}
        missing = [t for t in TYPES if t not in rows]
        if missing:
            print(f"error: {run}/metrics_by_type.csv lacks {missing}", file=sys.stderr)
            return 1
        by_type.append(rows)
    n_cases = {s["n_cases"] for s in summaries}
    if len(n_cases) != 1:
        print(f"error: conditions have different n_cases: {n_cases}", file=sys.stderr)
        return 1
    n = int(n_cases.pop())

    out_fig.mkdir(parents=True, exist_ok=True)
    out_summary.parent.mkdir(parents=True, exist_ok=True)

    acc = [float(s["accuracy"]) for s in summaries]
    correct = [s["n_correct"] for s in summaries]
    bar_chart(acc, correct, f"Accuracy on Test set (n={n}, 1 run each)", "Accuracy", 1.1,
              lambda v, c: f"{v:.3f}\n({c}/{n})", targets[0])

    uqr = [float(s["uqr"]) for s in summaries]
    unn = [s["n_unnecessary"] for s in summaries]
    bar_chart(uqr, unn, f"Unnecessary question rate on Test set (n={n}, lower is better)", "UQR", 0.2,
              lambda v, c: f"{v:.3f}\n({c}/{n})", targets[2])

    fig, ax = plt.subplots(figsize=(11, 4.8), dpi=200)
    width = 0.2
    for i, ((_, label), rows) in enumerate(zip(CONDITIONS, by_type)):
        xs = [t + (i - 1.5) * width for t in range(len(TYPES))]
        vals = [float(rows[t]["accuracy"]) for t in TYPES]
        ax.bar(xs, vals, width=width, color=COLORS[i], edgecolor="white", linewidth=2, label=label)
        for x, t in zip(xs, TYPES):
            ax.text(x, float(rows[t]["accuracy"]) + 0.015, rows[t]["n_correct"],
                    ha="center", va="bottom", fontsize=8, color=TEXT)
    ax.set_xticks(range(len(TYPES)))
    ax.set_xticklabels([f"{t}\n(n={by_type[0][t]['n_cases']})" for t in TYPES], fontsize=9, color=TEXT)
    style_axes(ax, "Accuracy", 1.15)
    ax.set_title(f"Accuracy by ambiguity type (Test n={n}; number above bar = correct cases)",
                 loc="left", color=TEXT, fontsize=12)
    ax.legend(ncol=4, fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    fig.tight_layout()
    fig.savefig(targets[1], facecolor="white")
    plt.close(fig)

    base_acc = acc[0]
    with out_summary.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        w.writeheader()
        for (run, label), s, a in zip(CONDITIONS, summaries, acc):
            w.writerow({
                "condition": label, "run_dir": f"{root.as_posix()}/{run}",
                "n_cases": s["n_cases"], "n_valid": s["n_valid"], "n_failure": s["n_failure"],
                "n_correct": s["n_correct"], "accuracy": s["accuracy"],
                "diff_accuracy_pp_vs_baseline": round((a - base_acc) * 100, 1),
                "n_unnecessary": s["n_unnecessary"], "uqr": s["uqr"],
                "avg_ig": s["avg_ig"], "ig_denominator": s["ig_denominator"],
            })
    for p in targets:
        print(f"wrote {p.as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
