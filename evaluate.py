"""PaperClarify common evaluation.

Usage:
    python evaluate.py --data PATH --predictions PATH --out-dir PATH

Metrics (PROJECT_SPEC §5):
  - Accuracy    = valid predictions in best_questions / all cases. Failures count as wrong.
  - UQR         = (unnecessary question chosen, or any question on an unambiguous case) / all cases.
                  Failure counts are reported alongside so a low UQR is not mistaken for success.
  - Average IG  = mean IG of selected questions over valid predictions (STOP = 0).
                  Failures are excluded (IG undefined) and the denominator is reported.
                  IG values come from information_gain.information_gain(intents, slot) (owned by C).
                  If that module is missing, IG is reported as NA.

Prediction failures: status=error (api_error), unknown selection with status=ok (invalid_response),
bad status/format (malformed), or no prediction row for a case (missing).
Duplicate or unregistered prediction IDs are errors: they are reported and nothing is written.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Callable, Optional

from validate_dataset import TYPE_ORDER, validate

try:  # IG module is delivered by C (information_gain.py); evaluation degrades to NA without it.
    from information_gain import information_gain as _information_gain
except ImportError:
    _information_gain = None

STOP = "STOP"
PRED_COLUMNS = ["id", "selected_question", "status", "latency_ms", "error"]
FAILURE_OUTCOMES = ("api_error", "invalid_response", "malformed", "missing")

IGFn = Optional[Callable[[list, str], float]]


class PredictionError(Exception):
    """Raised for prediction files that cannot be evaluated safely."""


def load_predictions(path: str) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        missing = [c for c in PRED_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise PredictionError(f"predictions file is missing column(s): {missing}")
        return [dict(row) for row in reader]


def check_prediction_ids(data: list[dict], rows: list[dict]) -> list[str]:
    """Return errors for duplicate or unregistered prediction IDs."""
    known = {c["id"] for c in data}
    seen, errors = {}, []
    for r in rows:
        seen[r["id"]] = seen.get(r["id"], 0) + 1
    for pid, n in seen.items():
        if n > 1:
            errors.append(f"{pid}: duplicate prediction ({n} rows)")
        if pid not in known:
            errors.append(f"{pid}: prediction id not in dataset")
    return errors


def evaluate_case(case: dict, row: Optional[dict], ig_fn: IGFn) -> dict:
    """Judge one case. `row` is the prediction row or None if missing."""
    qmap = {q["id"]: q for q in case["candidate_questions"]}
    result = {
        "id": case["id"],
        "ambiguity_type": case["ambiguity_type"],
        "selected_question": "",
        "status": "",
        "outcome": "",
        "is_correct": False,
        "is_unnecessary": "",
        "ig": "",
        "best_questions": "|".join(case["best_questions"]),
        "unnecessary_questions": "|".join(case["unnecessary_questions"]),
        "error": "",
    }
    if row is None:
        result.update(outcome="missing", error="no prediction for this case")
        return result

    selected = (row.get("selected_question") or "").strip()
    status = (row.get("status") or "").strip()
    result.update(selected_question=selected, status=status, error=row.get("error") or "")

    if status == "error":
        if selected:
            result.update(outcome="malformed", error=f"status=error but selected_question='{selected}'")
        else:
            result["outcome"] = "api_error"
        return result
    if status != "ok":
        result.update(outcome="malformed", error=f"unknown status '{status}'")
        return result
    if selected != STOP and selected not in qmap:
        result.update(outcome="invalid_response", error=f"selected '{selected}' is not a question id or STOP")
        return result

    correct = selected in case["best_questions"]
    if case["ambiguity_type"] == "unambiguous":
        unnecessary = selected != STOP
    else:
        unnecessary = selected in case["unnecessary_questions"]
    result.update(outcome="correct" if correct else "incorrect", is_correct=correct, is_unnecessary=unnecessary)

    if ig_fn is not None:
        result["ig"] = 0.0 if selected == STOP else float(ig_fn(case["candidate_intents"], qmap[selected]["slot"]))
    return result


def aggregate(results: list[dict], ig_available: bool) -> dict:
    n = len(results)
    valid = [r for r in results if r["outcome"] in ("correct", "incorrect")]
    counts = {o: sum(r["outcome"] == o for r in results) for o in FAILURE_OUTCOMES}
    n_correct = sum(r["is_correct"] for r in results)
    n_unnec = sum(r["is_unnecessary"] is True for r in results)
    if ig_available and valid:
        avg_ig = round(sum(r["ig"] for r in valid) / len(valid), 4)
    else:
        avg_ig = "NA"
    return {
        "n_cases": n,
        "n_valid": len(valid),
        "n_failure": sum(counts.values()),
        **{f"n_{o}": counts[o] for o in FAILURE_OUTCOMES},
        "n_correct": n_correct,
        "accuracy": round(n_correct / n, 4) if n else "NA",
        "n_unnecessary": n_unnec,
        "uqr": round(n_unnec / n, 4) if n else "NA",
        "avg_ig": avg_ig,
        "ig_denominator": len(valid),
        "ig_available": ig_available,
    }


def evaluate(data: list[dict], rows: list[dict], ig_fn: IGFn = None) -> tuple[list[dict], dict, list[dict]]:
    """Return (case_results, summary, by_type_rows). Raises PredictionError on id problems."""
    errors = check_prediction_ids(data, rows)
    if errors:
        raise PredictionError("; ".join(errors))
    by_id = {r["id"]: r for r in rows}
    results = [evaluate_case(c, by_id.get(c["id"]), ig_fn) for c in data]
    ig_ok = ig_fn is not None
    summary = aggregate(results, ig_ok)
    by_type = []
    for t in TYPE_ORDER:
        subset = [r for r in results if r["ambiguity_type"] == t]
        if subset:
            by_type.append({"ambiguity_type": t, **aggregate(subset, ig_ok)})
    return results, summary, by_type


def _write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    data = json.loads(Path(args.data).read_text(encoding="utf-8"))
    errors, _ = validate(data)
    if errors:
        print("ERROR: dataset validation failed:\n  " + "\n  ".join(errors), file=sys.stderr)
        return 1

    out_dir = Path(args.out_dir)
    outputs = [out_dir / n for n in ("metrics_summary.csv", "metrics_by_type.csv", "case_level_results.csv")]
    existing = [str(p) for p in outputs if p.exists()]
    if existing:
        print(f"ERROR: output already exists, not overwriting: {existing}", file=sys.stderr)
        return 1

    try:
        rows = load_predictions(args.predictions)
        results, summary, by_type = evaluate(data, rows, _information_gain)
    except PredictionError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1

    if _information_gain is None:
        print("WARNING: information_gain.py not found; avg_ig reported as NA", file=sys.stderr)

    out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(outputs[0], [summary])
    _write_csv(outputs[1], by_type)
    _write_csv(outputs[2], results)

    print("summary: " + ", ".join(f"{k}={v}" for k, v in summary.items()))
    for r in by_type:
        print(f"  {r['ambiguity_type']:<12} n={r['n_cases']:<3} acc={r['accuracy']} uqr={r['uqr']} "
              f"fail={r['n_failure']} avg_ig={r['avg_ig']}")
    print(f"wrote {', '.join(str(p) for p in outputs)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
