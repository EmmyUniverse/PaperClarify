"""PaperClarify dataset validator.

Usage:
    python validate_dataset.py --data data/evaluation_50.json [--expect-counts] [--report PATH]

Reads the dataset only (never modifies it). Exits with code 1 if any error is found.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

REQUIRED_FIELDS = [
    "id", "query", "ambiguity_type", "ground_truth_intent", "candidate_intents",
    "candidate_questions", "best_questions", "unnecessary_questions", "split",
]
TYPE_ORDER = ["domain", "task", "method", "constraint", "multiple", "unambiguous"]
EXPECTED_COUNTS = {"domain": 8, "task": 8, "method": 8, "constraint": 8, "multiple": 12, "unambiguous": 6}
STOP = "STOP"


def _key(intent: dict) -> str:
    return json.dumps(intent, sort_keys=True, ensure_ascii=False)


def validate_case(case: dict) -> list[str]:
    """Return a list of error messages for one case."""
    cid = case.get("id", "<no id>")
    errors = []
    missing = [f for f in REQUIRED_FIELDS if f not in case]
    if missing:
        return [f"{cid}: missing field(s) {missing}"]

    if case["ambiguity_type"] not in TYPE_ORDER:
        errors.append(f"{cid}: unknown ambiguity_type '{case['ambiguity_type']}'")
    if not isinstance(case["query"], str) or not case["query"].strip():
        errors.append(f"{cid}: empty query")

    intents = case["candidate_intents"]
    questions = case["candidate_questions"]
    if not isinstance(intents, list) or not intents:
        errors.append(f"{cid}: candidate_intents is empty")
        intents = []
    if not isinstance(questions, list):
        errors.append(f"{cid}: candidate_questions is not a list")
        questions = []

    intent_keys = [_key(i) for i in intents]
    dup_intents = [k for k, n in Counter(intent_keys).items() if n > 1]
    if dup_intents:
        errors.append(f"{cid}: duplicate candidate intents {dup_intents}")
    if _key(case["ground_truth_intent"]) not in intent_keys:
        errors.append(f"{cid}: ground_truth_intent is not among candidate_intents")

    qids = []
    for q in questions:
        if not all(k in q for k in ("id", "slot", "text")):
            errors.append(f"{cid}: question missing id/slot/text: {q}")
            continue
        qids.append(q["id"])
        for idx, intent in enumerate(intents):
            if q["slot"] not in intent:
                errors.append(f"{cid}: slot '{q['slot']}' ({q['id']}) missing in candidate_intents[{idx}]")
            elif not isinstance(intent[q["slot"]], str):
                errors.append(f"{cid}: slot '{q['slot']}' value in candidate_intents[{idx}] is not a string")
    dup_q = [k for k, n in Counter(qids).items() if n > 1]
    if dup_q:
        errors.append(f"{cid}: duplicate question ids {dup_q}")
    if STOP in qids:
        errors.append(f"{cid}: STOP is reserved and must not be a question id")

    valid_answers = set(qids) | {STOP}
    best = case["best_questions"]
    unnec = case["unnecessary_questions"]
    if not best:
        errors.append(f"{cid}: best_questions is empty")
    for name, ids in (("best_questions", best), ("unnecessary_questions", unnec)):
        for x in ids:
            if x not in valid_answers:
                errors.append(f"{cid}: {name} contains unknown id '{x}'")
    if STOP in unnec:
        errors.append(f"{cid}: STOP must not be in unnecessary_questions")
    overlap = set(best) & set(unnec)
    if overlap:
        errors.append(f"{cid}: best_questions and unnecessary_questions overlap {sorted(overlap)}")
    if case["ambiguity_type"] == "unambiguous" and best != [STOP]:
        errors.append(f"{cid}: unambiguous case must have best_questions == ['STOP']")
    if case["ambiguity_type"] != "unambiguous" and len(intents) < 2:
        errors.append(f"{cid}: ambiguous case needs at least 2 candidate intents")
    return errors


def validate(data: list, expect_counts: bool = False) -> tuple[list[str], list[str]]:
    """Return (errors, warnings) for the whole dataset."""
    errors, warnings = [], []
    if not isinstance(data, list):
        return ["dataset root must be a JSON array"], warnings
    ids = [c.get("id") for c in data]
    for k, n in Counter(ids).items():
        if n > 1:
            errors.append(f"{k}: duplicate case id ({n} times)")
    for case in data:
        errors.extend(validate_case(case))
        if case.get("ambiguity_type") not in (None, "unambiguous"):
            ni = len(case.get("candidate_intents", []))
            nq = len(case.get("candidate_questions", []))
            if not 3 <= ni <= 5:
                warnings.append(f"{case.get('id')}: {ni} candidate intents (recommended 3-5)")
            if not 2 <= nq <= 4:
                warnings.append(f"{case.get('id')}: {nq} candidate questions (recommended 2-4)")
    if expect_counts:
        counts = Counter(c.get("ambiguity_type") for c in data)
        for t in TYPE_ORDER:
            if counts.get(t, 0) != EXPECTED_COUNTS[t]:
                errors.append(f"type '{t}': {counts.get(t, 0)} cases (expected {EXPECTED_COUNTS[t]})")
    return errors, warnings


def format_result(path: str, data: list, errors: list[str], warnings: list[str]) -> str:
    counts = Counter(c.get("ambiguity_type") for c in data) if isinstance(data, list) else Counter()
    lines = [
        f"Validation of {path}",
        f"  cases: {len(data) if isinstance(data, list) else 'n/a'}",
        "  type counts: " + ", ".join(f"{t}={counts.get(t, 0)}" for t in TYPE_ORDER),
        f"  errors: {len(errors)}",
    ]
    lines += [f"    - {e}" for e in errors]
    lines.append(f"  warnings: {len(warnings)}")
    lines += [f"    - {w}" for w in warnings]
    lines.append("  result: " + ("PASS" if not errors else "FAIL"))
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--expect-counts", action="store_true", help="check the 8/8/8/8/12/6 type distribution")
    ap.add_argument("--report", help="write the result to this file (must not already exist)")
    args = ap.parse_args()

    try:
        data = json.loads(Path(args.data).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        print(f"ERROR: cannot read {args.data}: {e}", file=sys.stderr)
        return 1
    errors, warnings = validate(data, args.expect_counts)
    text = format_result(args.data, data, errors, warnings)
    print(text)
    if args.report:
        out = Path(args.report)
        if out.exists():
            print(f"ERROR: {out} already exists; not overwriting", file=sys.stderr)
            return 1
        out.write_text(text + "\n", encoding="utf-8")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
