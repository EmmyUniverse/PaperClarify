"""PaperClarify local small-model Baseline agent (owner: B). Additional comparison condition (Report_B 0.6).

Same prompt (baseline_v1), same agent input (query, candidate_intents, candidate_questions) and the
same response rule as baseline.py: messages and parsing are reused from baseline.py. Only the model
and the call path differ.

- Model: qwen3:4b-instruct-2507-q4_K_M, served locally by Ollama (native /api/chat). No data leaves
  this PC and no API key is used.
- Fixed settings: temperature 0, seed 42, num_ctx 4096 (TASK_B B-2: low temperature if supported).
- Retry policy: the constants of llm_client.py (MAX_RETRIES, BACKOFF_SECONDS, TIMEOUT_SECONDS) on
  timeout, connection error and HTTP 5xx. HTTP 4xx fails immediately (http_error); a malformed body
  fails immediately (bad_response). Invalid responses are not re-asked.
- Warm-up: warmup() loads the model once before the run without any prompt or case data. It is
  recorded in experiment_config.json and excluded from predictions and latency.
"""
from __future__ import annotations

import hashlib
import time

import requests

import baseline
import llm_client

OLLAMA_URL = "http://localhost:11434"
MODEL = "qwen3:4b-instruct-2507-q4_K_M"
TEMPERATURE = 0
SEED = 42
NUM_CTX = 4096
OPTIONS = {"temperature": TEMPERATURE, "seed": SEED, "num_ctx": NUM_CTX}
WARMUP_TIMEOUT_SECONDS = 300

AgentError = baseline.AgentError
AgentResult = baseline.AgentResult


def _elapsed_ms(start: float) -> int:
    return round((time.perf_counter() - start) * 1000)


def _chat(messages: list[dict]) -> llm_client.LLMResponse:
    """One chat request to the local Ollama server. Raises llm_client.LLMError on failure."""
    payload = {"model": MODEL, "messages": messages, "stream": False, "options": dict(OPTIONS)}
    start = time.perf_counter()
    attempts = 0
    last_error = ""
    while True:
        attempts += 1
        try:
            resp = requests.post(f"{OLLAMA_URL}/api/chat", json=payload, timeout=llm_client.TIMEOUT_SECONDS)
            if resp.status_code == 200:
                body = resp.json()
                return llm_client.LLMResponse(
                    text=(body["message"].get("content") or "").strip(),
                    model=body.get("model", ""),
                    latency_ms=_elapsed_ms(start),
                    attempts=attempts,
                    finish_reason=body.get("done_reason") or "",
                    usage={"prompt_tokens": body.get("prompt_eval_count", 0),
                           "completion_tokens": body.get("eval_count", 0)},
                )
            last_error = f"HTTP {resp.status_code}: {resp.text[:300]}"
            if resp.status_code < 500:
                raise llm_client.LLMError("http_error", last_error, attempts, _elapsed_ms(start))
        except (requests.Timeout, requests.ConnectionError) as e:
            last_error = f"{type(e).__name__}: {e}"
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            raise llm_client.LLMError("bad_response", f"{type(e).__name__}: {e}", attempts, _elapsed_ms(start))

        if attempts <= llm_client.MAX_RETRIES:
            time.sleep(llm_client.BACKOFF_SECONDS[attempts - 1])
            continue
        raise llm_client.LLMError("retries_exhausted", last_error, attempts, _elapsed_ms(start))


def select_question_detailed(case: dict) -> AgentResult:
    messages = baseline.build_messages(case)  # rejects any key besides query/candidate_intents/candidate_questions
    try:
        resp = _chat(messages)
    except llm_client.LLMError as e:
        detail = str(e)
        if detail.startswith(f"{e.kind}: "):
            detail = detail[len(e.kind) + 2:]
        raise AgentError(e.kind, detail) from e
    try:
        selected = baseline.parse_response(resp.text, case)
    except AgentError as e:
        e.response = resp
        raise
    return AgentResult(selected, resp.text, resp.model, resp.attempts, resp.finish_reason, resp.usage)


def select_question(case: dict) -> str:
    """Common agent interface (PROJECT_SPEC §4): question ID or STOP."""
    return select_question_detailed(case).selected


def warmup() -> dict:
    """Load the model into memory once before the run (no prompt, no case data).

    Called by run_experiment.py before the first case; the result goes to experiment_config.json
    only, never to predictions or latency. A failed warm-up is recorded and the run continues.
    """
    start = time.perf_counter()
    try:
        resp = requests.post(f"{OLLAMA_URL}/api/generate", json={"model": MODEL}, timeout=WARMUP_TIMEOUT_SECONDS)
        if resp.status_code == 200:
            return {"done": True, "duration_ms": _elapsed_ms(start), "error": None}
        error = f"HTTP {resp.status_code}: {resp.text[:300]}"
    except requests.RequestException as e:
        error = f"{type(e).__name__}: {e}"
    return {"done": False, "duration_ms": _elapsed_ms(start), "error": error}


def _ollama_info() -> dict:
    """Model digest and server version from the local Ollama server (None if unavailable)."""
    info = {"model_digest": None, "ollama_version": None}
    try:
        tags = requests.get(f"{OLLAMA_URL}/api/tags", timeout=10).json()
        for m in tags.get("models", []):
            if m.get("name") == MODEL or m.get("model") == MODEL:
                info["model_digest"] = m.get("digest")
        info["ollama_version"] = requests.get(f"{OLLAMA_URL}/api/version", timeout=10).json().get("version")
    except (requests.RequestException, ValueError, AttributeError):
        pass
    return info


def config() -> dict:
    return {
        "model": MODEL,
        **_ollama_info(),
        "serving": "Ollama native /api/chat on localhost (no external transfer)",
        "options": dict(OPTIONS),
        "prompt_version": baseline.PROMPT_VERSION,
        "prompt_file": "prompts/baseline_prompt.txt",
        "prompt_sha256": hashlib.sha256(baseline.PROMPT_PATH.read_bytes()).hexdigest(),
        "response_rule": "same as baseline.py: strip whitespace/quotes/backticks and one trailing period; "
                         "must equal a candidate id or STOP",
        "invalid_response_retries": 0,
        "warmup": f"one /api/generate call with the model only (no prompt, no case data) before the first case; "
                  f"timeout {WARMUP_TIMEOUT_SECONDS}s; result in top-level 'warmup'",
        "retry_policy": {"max_retries": llm_client.MAX_RETRIES, "backoff_seconds": list(llm_client.BACKOFF_SECONDS),
                         "retry_on": "timeout, connection error, HTTP 5xx", "timeout_seconds": llm_client.TIMEOUT_SECONDS},
    }
