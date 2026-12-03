"""PaperClarify LLM client (owner: B).

Calls the OpenAI Chat Completions API with `requests` only (no SDK dependency).

- The API key is read from the OPENAI_API_KEY environment variable only. It is never
  logged, returned, or included in error messages.
- Retry policy (fixed in advance, TASK_B B-2): HTTP 429 (rate limit), HTTP 5xx, timeouts and
  connection errors are retried at most MAX_RETRIES times, waiting BACKOFF_SECONDS between
  attempts. Any other error (400/401/403/404, unsupported parameter, 429 insufficient_quota,
  ...) fails immediately.
- If the model rejects `temperature`, the call fails with kind="unsupported_parameter".
  There is no silent fallback: the caller decides the setting once and records it in the
  experiment config, so every case in a run uses the same parameters.
- The returned `model` is the version the API actually served, so runs that use an alias
  such as "gpt-6-luna" can be checked for version drift.
"""
from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, field
from typing import Optional

import requests

API_URL = "https://api.openai.com/v1/chat/completions"
API_KEY_ENV = "OPENAI_API_KEY"
DEFAULT_MODEL = "gpt-6-luna"
TIMEOUT_SECONDS = 60
MAX_RETRIES = 2
BACKOFF_SECONDS = (2, 4)
RETRY_STATUS = {429, 500, 502, 503, 504}

_KEY_PATTERN = re.compile(r"sk-[A-Za-z0-9_\-*]+")


def _scrub(text: str) -> str:
    """Remove anything that looks like an API key from a message."""
    return _KEY_PATTERN.sub("sk-***", text)


class LLMError(Exception):
    """A failed LLM call. `kind` is a short machine-readable category."""

    def __init__(self, kind: str, message: str, attempts: int = 0, latency_ms: int = 0):
        super().__init__(f"{kind}: {_scrub(message)}")
        self.kind = kind
        self.attempts = attempts
        self.latency_ms = latency_ms


@dataclass
class LLMResponse:
    text: str
    model: str                 # model version actually served by the API
    latency_ms: int            # wall time over all attempts
    attempts: int
    finish_reason: str = ""
    usage: dict = field(default_factory=dict)


def _api_key() -> str:
    key = os.environ.get(API_KEY_ENV, "").strip()
    if not key:
        raise LLMError("missing_api_key", f"environment variable {API_KEY_ENV} is not set")
    return key


def _error_detail(resp: requests.Response) -> str:
    try:
        err = resp.json().get("error", {}) or {}
        parts = [str(err.get(k)) for k in ("type", "code", "param", "message") if err.get(k)]
        return " | ".join(parts) or resp.text[:300]
    except ValueError:
        return resp.text[:300]


def chat(
    messages: list[dict],
    model: str = DEFAULT_MODEL,
    temperature: Optional[float] = 0.0,
    max_completion_tokens: Optional[int] = None,
    reasoning_effort: Optional[str] = None,
) -> LLMResponse:
    """Send one chat request and return the assistant text.

    temperature=None / reasoning_effort=None omit the parameter (server default).
    Raises LLMError on failure.
    """
    headers = {"Authorization": f"Bearer {_api_key()}", "Content-Type": "application/json"}
    payload: dict = {"model": model, "messages": messages}
    if temperature is not None:
        payload["temperature"] = temperature
    if reasoning_effort is not None:
        payload["reasoning_effort"] = reasoning_effort
    if max_completion_tokens is not None:
        payload["max_completion_tokens"] = max_completion_tokens

    start = time.perf_counter()
    attempts = 0
    last_error = ""
    while True:
        attempts += 1
        retryable = False
        try:
            resp = requests.post(API_URL, headers=headers, json=payload, timeout=TIMEOUT_SECONDS)
            if resp.status_code == 200:
                body = resp.json()
                choice = body["choices"][0]
                return LLMResponse(
                    text=(choice.get("message", {}).get("content") or "").strip(),
                    model=body.get("model", ""),
                    latency_ms=round((time.perf_counter() - start) * 1000),
                    attempts=attempts,
                    finish_reason=choice.get("finish_reason") or "",
                    usage=body.get("usage") or {},
                )
            detail = _error_detail(resp)
            last_error = f"HTTP {resp.status_code}: {detail}"
            if resp.status_code == 429 and "insufficient_quota" in detail:
                # Billing/credit problem: retrying cannot succeed.
                raise LLMError("quota_exhausted", last_error, attempts, _elapsed_ms(start))
            if resp.status_code in RETRY_STATUS:
                retryable = True
            elif resp.status_code == 400 and "temperature" in detail:
                raise LLMError("unsupported_parameter", last_error, attempts, _elapsed_ms(start))
            else:
                raise LLMError("http_error", last_error, attempts, _elapsed_ms(start))
        except (requests.Timeout, requests.ConnectionError) as e:
            last_error = f"{type(e).__name__}: {e}"
            retryable = True
        except (ValueError, KeyError, IndexError) as e:
            raise LLMError("bad_response", f"{type(e).__name__}: {e}", attempts, _elapsed_ms(start))

        if retryable and attempts <= MAX_RETRIES:
            time.sleep(BACKOFF_SECONDS[attempts - 1])
            continue
        raise LLMError("retries_exhausted", last_error, attempts, _elapsed_ms(start))


def _elapsed_ms(start: float) -> int:
    return round((time.perf_counter() - start) * 1000)
