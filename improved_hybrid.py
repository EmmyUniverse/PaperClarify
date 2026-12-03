"""PaperClarify Improved Agent, hybrid policy (owner: C). See ACTION_ITEMS.md.

Policy ig_filter_llm_v1 (fixed before the test set is used):
  AI-1 (IG filter + STOP rule, from Dev failures of the local 4B Baseline: EVAL_027, EVAL_047)
    - score every candidate question by IG (improved_agent.score_questions)
    - STOP when there is one candidate intent, no question, or every IG is 0   (no LLM call)
    - drop every question with IG == 0
    - if exactly one question is left, select it                              (no LLM call)
  AI-2 (semantic choice among informative questions, from the ig_base_v1 Dev failure EVAL_012, 5a)
    - otherwise ask the Baseline LLM (baseline.py: gpt-6-luna, prompt baseline_v1, same response
      rule) with the SAME agent input fields, but candidate_questions reduced to the IG > 0 ones
    - if the LLM answers STOP although informative questions remain, fall back to the
      ig_base_v1 choice (max IG, ties by question ID order) and record it in the log
LLM/API errors and invalid responses are failures (no re-asking), exactly as in baseline.py.
The agent never sees IDs, split, answers, the true intent or unnecessary-question labels.
"""
from __future__ import annotations

import json

import baseline
import improved_agent

STOP = "STOP"
POLICY_VERSION = "ig_filter_llm_v1"
EPS = improved_agent.EPS

AgentError = baseline.AgentError
AgentResult = baseline.AgentResult


def select_question_detailed(case: dict) -> AgentResult:
    scores = improved_agent.score_questions(case)  # also checks the input keys
    log = {"policy": POLICY_VERSION,
           "scores": [{"id": qid, "slot": slot, "ig": round(ig, 6)} for qid, slot, ig in scores]}

    def done(selected: str, reason: str, resp=None) -> AgentResult:
        log.update(selected=selected, reason=reason)
        if resp is None:
            return AgentResult(selected, json.dumps(log, ensure_ascii=False))
        log["llm_raw_text"] = resp.raw_text
        return AgentResult(selected, json.dumps(log, ensure_ascii=False), resp.served_model,
                           resp.attempts, resp.finish_reason, resp.usage)

    if len(case["candidate_intents"]) <= 1:
        return done(STOP, "single_candidate")
    if not scores:
        return done(STOP, "no_question")
    informative = {qid for qid, _, ig in scores if ig > EPS}
    if not informative:
        return done(STOP, "all_ig_zero")
    log["filtered_out"] = [qid for qid, _, _ in scores if qid not in informative]
    if len(informative) == 1:
        return done(next(iter(informative)), "single_informative_question")

    filtered = {
        "query": case["query"],
        "candidate_intents": case["candidate_intents"],
        "candidate_questions": [q for q in case["candidate_questions"] if q["id"] in informative],
    }
    try:
        resp = baseline.select_question_detailed(filtered)
    except AgentError as e:
        if e.response is not None:
            log["llm_raw_text"] = e.response.text
        raise
    if resp.selected == STOP:
        fallback = improved_agent.select_question(case)
        return done(fallback, "llm_stop_fallback_max_ig", resp)
    return done(resp.selected, "llm_choice_among_informative", resp)


def select_question(case: dict) -> str:
    """Common agent interface (PROJECT_SPEC §4): question ID or STOP."""
    return select_question_detailed(case).selected


def config() -> dict:
    return {
        "policy_version": POLICY_VERSION,
        "ig": improved_agent.config()["ig"],
        "stop_policy": "single candidate intent, no question, or all IG == 0 (no LLM call)",
        "filter": "drop questions with IG == 0; one informative question left -> select it (no LLM call)",
        "llm_choice": "baseline.py unchanged (model, prompt, response rule) on the IG > 0 questions only",
        "llm_stop_fallback": "ig_base_v1 choice (max IG, ties by question ID order)",
        "baseline_llm_config": baseline.config(),
        "eps": EPS,
        "action_items": "AI-1, AI-2 (ACTION_ITEMS.md)",
    }
