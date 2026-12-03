"""PaperClarify experiment runner (owner: B).

Usage:
    python run_experiment.py --agent baseline|improved|baseline_local|improved_hybrid --data PATH --out DIR

Writes to DIR (refuses to overwrite):
  - predictions.csv        id, selected_question, status, latency_ms, error   (PROJECT_SPEC §4)
  - experiment_config.json model/prompt/code/data versions and run metadata
  - raw_responses.jsonl    per-case raw agent output and token usage (if the agent provides it)

Each case is reduced to a NEW object with only query, candidate_intents and
candidate_questions before it reaches the agent. IDs, split, answers, the true intent and
unnecessary-question labels are never passed.
"""
from __future__ import annotations

import argparse
import copy
import csv
import datetime as dt
import hashlib
import importlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

from validate_dataset import validate

ROOT = Path(__file__).resolve().parent
AGENT_INPUT_KEYS = ("query", "candidate_intents", "candidate_questions")
PRED_COLUMNS = ["id", "selected_question", "status", "latency_ms", "error"]
OUTPUT_FILES = ("predictions.csv", "experiment_config.json", "raw_responses.jsonl")
DATASET_SPLIT_SEED = 42
STOP = "STOP"
AGENT_MODULES = {"baseline": "baseline", "improved": "improved_agent", "baseline_local": "baseline_local",
                 "improved_hybrid": "improved_hybrid"}
CODE_FILES = ["run_experiment.py", "llm_client.py", "baseline.py", "prompts/baseline_prompt.txt", "improved_agent.py",
              "baseline_local.py", "improved_hybrid.py"]


class AgentLoadError(Exception):
    pass


def agent_input(case: dict) -> dict:
    """New object with only the fields an agent may see."""
    return {k: copy.deepcopy(case[k]) for k in AGENT_INPUT_KEYS}


def load_agent(name: str):
    module_name = AGENT_MODULES[name]
    if not (ROOT / f"{module_name}.py").exists():
        owner = "C" if name.startswith("improved") else "B"
        raise AgentLoadError(f"{module_name}.py not found in project root. "
                             f"The '{name}' agent needs {owner}'s {module_name}.py.")
    module = importlib.import_module(module_name)
    if not callable(getattr(module, "select_question", None)):
        raise AgentLoadError(f"{module_name}.py does not define select_question(case) -> str")
    return module


def _one_line(text: str, limit: int = 300) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[:limit] + "..."


def run_case(agent, case: dict) -> tuple[dict, dict]:
    """Run one case. Returns (prediction_row, raw_log_row)."""
    inp = agent_input(case)
    valid = {q["id"] for q in case["candidate_questions"]} | {STOP}
    row = {"id": case["id"], "selected_question": "", "status": "error", "latency_ms": 0, "error": ""}
    raw = {"id": case["id"], "raw_text": None, "served_model": None, "attempts": None,
           "finish_reason": None, "usage": None, "error_kind": None}
    start = time.perf_counter()
    try:
        if hasattr(agent, "select_question_detailed"):
            res = agent.select_question_detailed(inp)
            selected = res.selected
            raw.update(raw_text=res.raw_text, served_model=res.served_model, attempts=res.attempts,
                       finish_reason=res.finish_reason, usage=res.usage)
        else:
            selected = agent.select_question(inp)
            raw["raw_text"] = selected
        if not isinstance(selected, str) or selected not in valid:
            row["error"] = f"invalid_response: {_one_line(selected)}"
            raw["error_kind"] = "invalid_response"
        else:
            row.update(selected_question=selected, status="ok")
    except Exception as e:  # every failure is recorded, never hidden
        kind = getattr(e, "kind", type(e).__name__)
        row["error"] = f"{kind}: {_one_line(e)}"
        raw["error_kind"] = kind
        resp = getattr(e, "response", None)
        if resp is not None:
            raw.update(raw_text=resp.text, served_model=resp.model, attempts=resp.attempts,
                       finish_reason=resp.finish_reason, usage=resp.usage)
    row["latency_ms"] = round((time.perf_counter() - start) * 1000)
    return row, raw


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _display_path(path: Path) -> str:
    """Project-relative path, so no internal absolute paths end up in configs."""
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.name


def _git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=10)
        return out.stdout.strip() if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def _usage_totals(raws: list[dict]) -> dict:
    tot = {"prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0}
    for r in raws:
        u = r.get("usage") or {}
        tot["prompt_tokens"] += u.get("prompt_tokens", 0)
        tot["completion_tokens"] += u.get("completion_tokens", 0)
        tot["reasoning_tokens"] += (u.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)
    return tot


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--agent", required=True, choices=sorted(AGENT_MODULES))
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True, help="output directory")
    args = ap.parse_args()

    try:
        agent = load_agent(args.agent)
    except AgentLoadError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2

    data_path = Path(args.data)
    data = json.loads(data_path.read_text(encoding="utf-8"))
    errors, _ = validate(data)
    if errors:
        print("ERROR: dataset validation failed:\n  " + "\n  ".join(errors), file=sys.stderr)
        return 1

    out_dir = Path(args.out)
    existing = [str(out_dir / n) for n in OUTPUT_FILES if (out_dir / n).exists()]
    if existing:
        print(f"ERROR: output already exists, not overwriting: {existing}", file=sys.stderr)
        return 1

    warmup = None
    if callable(getattr(agent, "warmup", None)):  # model load only; excluded from predictions and latency
        warmup = agent.warmup()
        print(f"warmup: {warmup}")

    started = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    rows, raws = [], []
    for i, case in enumerate(data, 1):
        row, raw = run_case(agent, case)
        rows.append(row)
        raws.append(raw)
        print(f"[{i}/{len(data)}] {row['id']}: status={row['status']} selected={row['selected_question'] or '-'} "
              f"{row['latency_ms']}ms {row['error']}")
    finished = dt.datetime.now().astimezone().isoformat(timespec="seconds")

    status_counts = {s: sum(r["status"] == s for r in rows) for s in ("ok", "error")}
    config = {
        "agent": args.agent,
        "agent_config": agent.config() if callable(getattr(agent, "config", None)) else None,
        "served_models": sorted({r["served_model"] for r in raws if r.get("served_model")}),
        "warmup": warmup,
        "data": {"path": _display_path(data_path), "sha256": _sha256(data_path), "n_cases": len(data)},
        "dataset_split_seed": DATASET_SPLIT_SEED,
        "run_started_at": started,
        "run_finished_at": finished,
        "status_counts": status_counts,
        "token_usage": _usage_totals(raws),
        "git_commit": _git_commit(),
        "code_sha256": {f: _sha256(ROOT / f) for f in CODE_FILES if (ROOT / f).exists()},
        "python": platform.python_version(),
    }
    try:
        import llm_client
        config["llm_retry_policy"] = {
            "max_retries": llm_client.MAX_RETRIES, "backoff_seconds": list(llm_client.BACKOFF_SECONDS),
            "retry_on": "HTTP 429 (rate limit), 5xx, timeout, connection error",
            "timeout_seconds": llm_client.TIMEOUT_SECONDS,
        }
    except ImportError:
        pass

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "predictions.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=PRED_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    (out_dir / "experiment_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with open(out_dir / "raw_responses.jsonl", "w", encoding="utf-8") as f:
        for r in raws:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"status: ok={status_counts['ok']} error={status_counts['error']}")
    print(f"wrote {', '.join(str(out_dir / n) for n in OUTPUT_FILES)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
