"""PaperClarify model comparison (owner: B, TASK_B B-5).

Usage:
    python compare_results.py --a NAME=DIR --b NAME=DIR --out DIR

DIR is a run directory that already holds evaluate.py output (metrics_summary.csv,
metrics_by_type.csv, case_level_results.csv) and run_experiment.py's experiment_config.json.
Metrics are taken from evaluate.py output as-is; nothing is recomputed except the per-case
four-way category, which comes from case_level_results.csv `is_correct`.

Writes to --out (refuses to overwrite):
  - model_comparison.csv       one row per metric: A, B, diff (B - A)
  - comparison_by_type.csv     one row per ambiguity type plus "all"
  - case_level_comparison.csv  one row per case with both selections and the category
  - comparison_config.json     compared directories, models, data hash, script hash, time

Category labels use the given names, e.g. --a Baseline=... --b Improved=... gives
Both Correct / Improved Only Correct / Baseline Only Correct / Both Incorrect.

Stops with an error if the two runs used different data (sha256) or different case IDs.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUTPUT_FILES = ("model_comparison.csv", "comparison_by_type.csv", "case_level_comparison.csv", "comparison_config.json")
SUMMARY_METRICS = ("accuracy", "uqr", "avg_ig", "ig_denominator", "n_cases", "n_correct", "n_unnecessary", "n_failure")
TYPE_METRICS = ("accuracy", "uqr", "avg_ig", "n_failure")
TYPE_ORDER = ("domain", "task", "method", "constraint", "multiple", "unambiguous")


class CompareError(Exception):
    pass


def category_keys(a: str, b: str) -> list[tuple[str, str]]:
    """(column key, label) for the four categories."""
    return [("both_correct", "Both Correct"),
            (f"{b.lower()}_only_correct", f"{b} Only Correct"),
            (f"{a.lower()}_only_correct", f"{a} Only Correct"),
            ("both_incorrect", "Both Incorrect")]


def categorize(a_correct: bool, b_correct: bool, a: str, b: str) -> str:
    keys = category_keys(a, b)
    if a_correct and b_correct:
        return keys[0][1]
    if b_correct:
        return keys[1][1]
    if a_correct:
        return keys[2][1]
    return keys[3][1]


def _bool(v: str) -> bool:
    return str(v).strip().lower() == "true"


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _diff(a, b):
    x, y = _num(a), _num(b)
    return "" if x is None or y is None else round(y - x, 4)


def check_same_cases(cases_a: list[dict], cases_b: list[dict], sha_a: str | None, sha_b: str | None) -> None:
    if sha_a != sha_b:
        raise CompareError(f"runs used different data: sha256 {sha_a} vs {sha_b}")
    ids_a = [r["id"] for r in cases_a]
    ids_b = [r["id"] for r in cases_b]
    if len(set(ids_a)) != len(ids_a) or len(set(ids_b)) != len(ids_b):
        raise CompareError("duplicate case id in case_level_results.csv")
    if set(ids_a) != set(ids_b):
        raise CompareError(f"case ids differ: only in A {sorted(set(ids_a) - set(ids_b))}, "
                           f"only in B {sorted(set(ids_b) - set(ids_a))}")


def compare(a: str, b: str, summary_a: dict, summary_b: dict, by_type_a: list[dict], by_type_b: list[dict],
            cases_a: list[dict], cases_b: list[dict]) -> tuple[list[dict], list[dict], list[dict]]:
    """Return (model_rows, type_rows, case_rows). Inputs are evaluate.py CSV rows as dicts."""
    keys = category_keys(a, b)
    b_by_id = {r["id"]: r for r in cases_b}

    case_rows = []
    for ra in cases_a:
        rb = b_by_id[ra["id"]]
        row = {"id": ra["id"], "ambiguity_type": ra["ambiguity_type"],
               "best_questions": ra["best_questions"], "unnecessary_questions": ra["unnecessary_questions"]}
        for name, r in ((a, ra), (b, rb)):
            row[f"{name}_selected"] = r["selected_question"]
            row[f"{name}_outcome"] = r["outcome"]
            row[f"{name}_correct"] = _bool(r["is_correct"])
            row[f"{name}_ig"] = r["ig"]
        row["category"] = categorize(row[f"{a}_correct"], row[f"{b}_correct"], a, b)
        case_rows.append(row)

    def counts(rows):
        return {k: sum(r["category"] == label for r in rows) for k, label in keys}

    model_rows = [{"metric": m, a: summary_a.get(m, ""), b: summary_b.get(m, ""),
                   f"diff({b}-{a})": _diff(summary_a.get(m), summary_b.get(m))} for m in SUMMARY_METRICS]
    for k, v in counts(case_rows).items():
        model_rows.append({"metric": k, a: "", b: "", f"diff({b}-{a})": v})

    ta = {r["ambiguity_type"]: r for r in by_type_a}
    tb = {r["ambiguity_type"]: r for r in by_type_b}
    types = [t for t in TYPE_ORDER if t in ta or t in tb] + sorted((set(ta) | set(tb)) - set(TYPE_ORDER))
    type_rows = []
    for t, ra, rb, rows in ([(t, ta.get(t, {}), tb.get(t, {}), [r for r in case_rows if r["ambiguity_type"] == t])
                             for t in types] + [("all", summary_a, summary_b, case_rows)]):
        row = {"ambiguity_type": t, "n_cases": len(rows)}
        for m in TYPE_METRICS:
            row[f"{a}_{m}"] = ra.get(m, "")
            row[f"{b}_{m}"] = rb.get(m, "")
            if m == "accuracy":
                row["diff_accuracy"] = _diff(ra.get(m), rb.get(m))
        row.update(counts(rows))
        type_rows.append(row)
    return model_rows, type_rows, case_rows


def _read_csv(path: Path) -> list[dict]:
    if not path.exists():
        raise CompareError(f"missing file: {path.as_posix()}")
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.name


def load_run(run_dir: Path) -> dict:
    cfg_path = run_dir / "experiment_config.json"
    if not cfg_path.exists():
        raise CompareError(f"missing file: {cfg_path.as_posix()}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    summary = _read_csv(run_dir / "metrics_summary.csv")
    if len(summary) != 1:
        raise CompareError(f"{run_dir.as_posix()}/metrics_summary.csv must have exactly one row")
    return {"config": cfg, "summary": summary[0], "by_type": _read_csv(run_dir / "metrics_by_type.csv"),
            "cases": _read_csv(run_dir / "case_level_results.csv")}


def _write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _parse_run(arg: str) -> tuple[str, Path]:
    name, sep, path = arg.partition("=")
    if not sep or not name or not path or not name.replace("_", "").isalnum():
        raise argparse.ArgumentTypeError(f"expected NAME=DIR with NAME in [A-Za-z0-9_], got {arg!r}")
    return name, Path(path)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True, type=_parse_run, help="reference run, NAME=DIR (e.g. Baseline=results/test/baseline)")
    ap.add_argument("--b", required=True, type=_parse_run, help="compared run, NAME=DIR (e.g. Improved=results/test/improved)")
    ap.add_argument("--out", required=True, help="output directory")
    args = ap.parse_args()
    (a, dir_a), (b, dir_b) = args.a, args.b
    if a == b:
        print("ERROR: --a and --b need different names", file=sys.stderr)
        return 1

    out_dir = Path(args.out)
    existing = [(out_dir / n).as_posix() for n in OUTPUT_FILES if (out_dir / n).exists()]
    if existing:
        print(f"ERROR: output already exists, not overwriting: {existing}", file=sys.stderr)
        return 1

    try:
        ra, rb = load_run(dir_a), load_run(dir_b)
        check_same_cases(ra["cases"], rb["cases"], ra["config"].get("data", {}).get("sha256"),
                         rb["config"].get("data", {}).get("sha256"))
        model_rows, type_rows, case_rows = compare(a, b, ra["summary"], rb["summary"], ra["by_type"], rb["by_type"],
                                                   ra["cases"], rb["cases"])
    except CompareError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1

    def run_info(name, d, r):
        cfg = r["config"]
        ac = cfg.get("agent_config") or {}
        return {"name": name, "dir": _display_path(d), "agent": cfg.get("agent"), "model": ac.get("model"),
                "served_models": cfg.get("served_models"), "run_started_at": cfg.get("run_started_at")}

    config = {
        "runs": [run_info(a, dir_a, ra), run_info(b, dir_b, rb)],
        "data": ra["config"].get("data"),
        "categories": [label for _, label in category_keys(a, b)],
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "created_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(out_dir / "model_comparison.csv", model_rows)
    _write_csv(out_dir / "comparison_by_type.csv", type_rows)
    _write_csv(out_dir / "case_level_comparison.csv", case_rows)
    (out_dir / "comparison_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n",
                                                    encoding="utf-8")

    cats = {r["metric"]: r[f"diff({b}-{a})"] for r in model_rows if r["metric"] in dict(category_keys(a, b))}
    print(f"{a} vs {b}: n={len(case_rows)} " + " ".join(f"{k}={v}" for k, v in cats.items()))
    print(f"wrote {', '.join((out_dir / n).as_posix() for n in OUTPUT_FILES)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
