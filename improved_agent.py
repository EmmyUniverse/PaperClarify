"""PaperClarify Improved Agent (owner: C).

Base policy (PROJECT_SPEC §5, TASK_C C-4) - no Action Item improvements yet:
  - score every candidate question by IG over the candidate intents (information_gain.py)
  - pick the max-IG question; ties -> question ID order (Q1 < Q2 < ... < Q10)
  - STOP when there is one candidate intent, no question, or every IG is 0
No LLM is used. Per-question IG scores and the selection reason are returned as raw_text
(JSON), which run_experiment.py stores in raw_responses.jsonl.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Optional

from information_gain import information_gain

STOP = "STOP"
POLICY_VERSION = "ig_base_v1"
INPUT_KEYS = ("query", "candidate_intents", "candidate_questions")
EPS = 1e-9


class AgentError(Exception):
    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind


@dataclass
class AgentResult:
    selected: str
    raw_text: str
    served_model: Optional[str] = None
    attempts: Optional[int] = None
    finish_reason: Optional[str] = None
    usage: Optional[dict] = None


def _check_input(case: dict) -> None:
    keys = set(case)
    if keys != set(INPUT_KEYS):
        extra, missing = sorted(keys - set(INPUT_KEYS)), sorted(set(INPUT_KEYS) - keys)
        raise AgentError("bad_input", f"agent input keys must be {list(INPUT_KEYS)}; extra={extra} missing={missing}")


def _qid_order(qid: str):
    m = re.fullmatch(r"Q(\d+)", qid)
    return (0, int(m.group(1)), qid) if m else (1, 0, qid)


def score_questions(case: dict) -> list[tuple[str, str, float]]:
    """[(question_id, slot, ig_bits), ...] in the given question order."""
    _check_input(case)
    intents = case["candidate_intents"]
    return [(q["id"], q["slot"], information_gain(intents, q["slot"])) for q in case["candidate_questions"]]


def select_question_detailed(case: dict) -> AgentResult:
    scores = score_questions(case)
    if len(case["candidate_intents"]) <= 1:
        selected, reason = STOP, "single_candidate"
    elif not scores:
        selected, reason = STOP, "no_question"
    else:
        best = max(ig for _, _, ig in scores)
        if best <= EPS:
            selected, reason = STOP, "all_ig_zero"
        else:
            tied = [qid for qid, _, ig in scores if abs(ig - best) <= EPS]
            selected = min(tied, key=_qid_order)
            reason = "max_ig" if len(tied) == 1 else f"max_ig_tie_by_id_order({','.join(sorted(tied, key=_qid_order))})"
    log = {
        "policy": POLICY_VERSION,
        "scores": [{"id": qid, "slot": slot, "ig": round(ig, 6)} for qid, slot, ig in scores],
        "selected": selected,
        "reason": reason,
    }
    return AgentResult(selected, json.dumps(log, ensure_ascii=False))


def select_question(case: dict) -> str:
    """Common agent interface (PROJECT_SPEC §4): question ID or STOP."""
    return select_question_detailed(case).selected


def config() -> dict:
    return {
        "policy_version": POLICY_VERSION,
        "llm": None,
        "ig": "uniform prior over candidate intents, deterministic slot answers, log2 (bits)",
        "tie_policy": "question ID order (numeric: Q1 < Q2 < ... < Q10)",
        "stop_policy": "single candidate intent, no question, or all IG == 0",
        "eps": EPS,
        "action_items": "none (base policy)",
    }
