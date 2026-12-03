"""PaperClarify stratified dev/test split.

Usage:
    python split_dataset.py --data data/evaluation_50.json --seed 42 --dev-size 20 \
        --out-dir data --report data/validation_report.txt

Validates the dataset first and refuses to split if any error is found.
The source file is never modified; existing output files are never overwritten.

Allocation: per-type dev quota = dev_size * n_type / N, rounded by the largest-remainder
method (ties broken by the spec type order). Within each type (processed in spec order),
IDs are sorted, shuffled with one random.Random(seed), and the first `quota` go to dev.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

from validate_dataset import TYPE_ORDER, format_result, validate


def allocate(counts: dict[str, int], dev_size: int) -> dict[str, int]:
    total = sum(counts.values())
    exact = {t: dev_size * counts[t] / total for t in TYPE_ORDER if counts.get(t)}
    alloc = {t: math.floor(v) for t, v in exact.items()}
    remaining = dev_size - sum(alloc.values())
    order = sorted(exact, key=lambda t: (-(exact[t] - alloc[t]), TYPE_ORDER.index(t)))
    for t in order[:remaining]:
        alloc[t] += 1
    return alloc


def split(data: list, seed: int, dev_size: int) -> tuple[list[str], list[str], dict[str, int]]:
    by_type: dict[str, list[str]] = {}
    for c in data:
        by_type.setdefault(c["ambiguity_type"], []).append(c["id"])
    alloc = allocate({t: len(v) for t, v in by_type.items()}, dev_size)
    rng = random.Random(seed)
    dev, test = [], []
    for t in TYPE_ORDER:
        ids = sorted(by_type.get(t, []))
        rng.shuffle(ids)
        dev += ids[: alloc.get(t, 0)]
        test += ids[alloc.get(t, 0):]
    return sorted(dev), sorted(test), alloc


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dev-size", type=int, default=20)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--report", required=True)
    args = ap.parse_args()

    src = Path(args.data)
    raw = src.read_bytes()
    data = json.loads(raw.decode("utf-8"))
    errors, warnings = validate(data, expect_counts=True)
    validation_text = format_result(args.data, data, errors, warnings)
    print(validation_text)
    if errors:
        print("Validation failed; split not performed.", file=sys.stderr)
        return 1

    out_dir = Path(args.out_dir)
    n_test = len(data) - args.dev_size
    dev_path = out_dir / f"development_{args.dev_size}.json"
    test_path = out_dir / f"test_{n_test}.json"
    report_path = Path(args.report)
    existing = [str(p) for p in (dev_path, test_path, report_path) if p.exists()]
    if existing:
        print(f"ERROR: output already exists, not overwriting: {existing}", file=sys.stderr)
        return 1

    dev_ids, test_ids, alloc = split(data, args.seed, args.dev_size)
    assert not set(dev_ids) & set(test_ids) and len(dev_ids) + len(test_ids) == len(data)

    def subset(ids: list[str], name: str) -> list[dict]:
        keep = set(ids)
        out = []
        for c in data:  # keep source order
            if c["id"] in keep:
                c2 = copy.deepcopy(c)
                c2["split"] = name
                out.append(c2)
        return out

    dev_data, test_data = subset(dev_ids, "development"), subset(test_ids, "test")
    for path, d in ((dev_path, dev_data), (test_path, test_data)):
        path.write_text(json.dumps(d, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    type_of = {c["id"]: c["ambiguity_type"] for c in data}
    dev_c, test_c = Counter(type_of[i] for i in dev_ids), Counter(type_of[i] for i in test_ids)
    total_c = Counter(type_of.values())
    rows = [f"  {'type':<12}{'total':>6}{'dev':>6}{'test':>6}{'dev_exact':>11}"]
    for t in TYPE_ORDER:
        rows.append(f"  {t:<12}{total_c[t]:>6}{dev_c[t]:>6}{test_c[t]:>6}"
                    f"{args.dev_size * total_c[t] / len(data):>11.2f}")
    rows.append(f"  {'all':<12}{len(data):>6}{len(dev_ids):>6}{len(test_ids):>6}")

    report = "\n".join([
        "PaperClarify — validation & split report",
        f"generated: {datetime.now().isoformat(timespec='seconds')}",
        f"source: {args.data}",
        f"source sha256: {hashlib.sha256(raw).hexdigest()}",
        "",
        validation_text,
        "",
        "Split",
        f"  seed: {args.seed}",
        f"  dev size: {args.dev_size}, test size: {n_test}",
        "  rounding: largest-remainder method on dev_size*n_type/N (ties by spec type order)",
        "  procedure: per type in spec order, sort IDs, shuffle with one random.Random(seed), first quota -> dev",
        "  distribution:",
        *rows,
        "",
        f"  development ids ({len(dev_ids)}): " + ", ".join(dev_ids),
        f"  test ids ({len(test_ids)}): " + ", ".join(test_ids),
        "",
        f"outputs: {dev_path}, {test_path}",
        "note: test set is held out until code/config are frozen (PROJECT_SPEC §3).",
    ])
    report_path.write_text(report + "\n", encoding="utf-8")
    print()
    print("\n".join(rows))
    print(f"wrote {dev_path} ({len(dev_data)}), {test_path} ({len(test_data)}), {report_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
