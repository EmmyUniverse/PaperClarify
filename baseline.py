"""PaperClarify LLM Baseline agent (owner: B).

The LLM sees only query, candidate_intents and candidate_questions and must answer with
one candidate question ID or STOP (PROJECT_SPEC §4).

Fixed settings (record them, do not tune on test data):
  - model gpt-6-luna, reasoning_effort "medium"
  - temperature omitted: gpt-6-luna supports only the default value (1)
  - prompt prompts/baseline_prompt.txt, version baseline_v1

Response rule (fixed in advance): strip surrounding whitespace, quotes/backticks and a
trailing period; the result must equal a candidate question ID or STOP exactly.
Anything else is an invalid response. Invalid responses are not re-asked; API errors
follow the retry policy in llm_client.py.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import llm_client

PROMPT_VERSION = "baseline_v1"
PROMPT_PATH = Path(__file__).resolve().parent / "prompts" / "baseline_prompt.txt"
MODEL = "gpt-6-luna"
REASONING_EFFORT = "medium"
TEMPERATURE = None  # not supported by gpt-6-luna (only the default 1)
STOP = "STOP"
INPUT_KEYS = ("query", "candidate_intents", "candidate_questions")


class AgentError(Exception):
    """Agent failure. `kind` is written to the predictions error column."""

    def __init__(self, kind: str, message: str, response: "llm_client.LLMResponse | None" = None):
        super().__init__(message)
        self.kind = kind
        self.response = response


@dataclass
class AgentResult:
    selected: str
    raw_text: str
    served_model: str = ""
    attempts: int = 0
    finish_reason: str = ""
    usage: dict = field(default_factory=dict)


def _load_prompt() -> tuple[str, str]:
    text = PROMPT_PATH.read_text(encoding="utf-8")
    if "[system]" not in text or "[user]" not in text:
        raise ValueError(f"{PROMPT_PATH.name}: missing [system] or [user] section")
    system_part, user_part = text.split("[user]", 1)
    system = system_part.replace("[system]", "", 1).strip()
    user = user_part.strip()
    if "{input_json}" not in user:
        raise ValueError(f"{PROMPT_PATH.name}: [user] section has no {{input_json}} placeholder")
    return system, user


def build_messages(case: dict) -> list[dict]:
    """Build chat messages from an agent input. Rejects any key besides INPUT_KEYS."""
    keys = set(case)
    if keys != set(INPUT_KEYS):
        extra, missing = sorted(keys - set(INPUT_KEYS)), sorted(set(INPUT_KEYS) - keys)
        raise AgentError("bad_input", f"agent input keys must be {list(INPUT_KEYS)}; extra={extra} missing={missing}")
    system, user_template = _load_prompt()
    input_json = json.dumps({k: case[k] for k in INPUT_KEYS}, ensure_ascii=False, indent=2)
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user_template.replace("{input_json}", input_json)},
    ]


def parse_response(text: str, case: dict) -> str:
    """Apply the fixed response rule. Raises AgentError(kind='invalid_response')."""
    cleaned = text.strip().strip("\"'`").strip()
    if cleaned.endswith("."):  # period inside or outside the quotes: "Q1." / "Q1".
        cleaned = cleaned[:-1].strip().strip("\"'`").strip()
    valid = {q["id"] for q in case["candidate_questions"]} | {STOP}
    if cleaned in valid:
        return cleaned
    raise AgentError("invalid_response", text)


def select_question_detailed(case: dict) -> AgentResult:
    messages = build_messages(case)
    try:
        resp = llm_client.chat(messages, model=MODEL, temperature=TEMPERATURE, reasoning_effort=REASONING_EFFORT)
    except llm_client.LLMError as e:
        # str(LLMError) is "kind: detail"; pass only the detail so the runner writes "kind: detail" once.
        detail = str(e)
        if detail.startswith(f"{e.kind}: "):
            detail = detail[len(e.kind) + 2:]
        raise AgentError(e.kind, detail) from e
    try:
        selected = parse_response(resp.text, case)
    except AgentError as e:
        e.response = resp
        raise
    return AgentResult(selected, resp.text, resp.model, resp.attempts, resp.finish_reason, resp.usage)


def select_question(case: dict) -> str:
    """Common agent interface (PROJECT_SPEC §4): question ID or STOP."""
    return select_question_detailed(case).selected


def config() -> dict:
    return {
        "model": MODEL,
        "reasoning_effort": REASONING_EFFORT,
        "temperature": "not set (gpt-6-luna supports only the default value 1)",
        "llm_seed": None,
        "prompt_version": PROMPT_VERSION,
        "prompt_file": "prompts/baseline_prompt.txt",
        "prompt_sha256": hashlib.sha256(PROMPT_PATH.read_bytes()).hexdigest(),
        "response_rule": "strip whitespace/quotes/backticks and one trailing period; must equal a candidate id or STOP",
        "invalid_response_retries": 0,
    }
