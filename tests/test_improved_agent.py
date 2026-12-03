import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import improved_agent as ia  # noqa: E402


def case(intents, questions, query="q"):
    return {"query": query, "candidate_intents": intents, "candidate_questions": questions}


def q(qid, slot):
    return {"id": qid, "slot": slot, "text": "?"}


INTENTS = [
    {"a": "x", "b": "1", "c": "same"},
    {"a": "y", "b": "1", "c": "same"},
    {"a": "z", "b": "2", "c": "same"},
    {"a": "w", "b": "2", "c": "same"},
]


class TestSelection(unittest.TestCase):
    def test_max_ig(self):
        self.assertEqual(ia.select_question(case(INTENTS, [q("Q1", "b"), q("Q2", "a"), q("Q3", "c")])), "Q2")

    def test_tie_by_id_order(self):
        intents = [{"a": "x", "b": "1"}, {"a": "y", "b": "2"}]
        self.assertEqual(ia.select_question(case(intents, [q("Q2", "a"), q("Q1", "b")])), "Q1")

    def test_tie_numeric_order(self):
        intents = [{"a": "x", "b": "1"}, {"a": "y", "b": "2"}]
        self.assertEqual(ia.select_question(case(intents, [q("Q10", "a"), q("Q2", "b")])), "Q2")

    def test_all_ig_zero_stop(self):
        self.assertEqual(ia.select_question(case(INTENTS, [q("Q1", "c")])), "STOP")

    def test_single_candidate_stop(self):
        self.assertEqual(ia.select_question(case(INTENTS[:1], [q("Q1", "a")])), "STOP")

    def test_no_question_stop(self):
        self.assertEqual(ia.select_question(case(INTENTS, [])), "STOP")

    def test_log_contains_scores_and_reason(self):
        log = json.loads(ia.select_question_detailed(case(INTENTS, [q("Q1", "b"), q("Q2", "a")])).raw_text)
        self.assertEqual(log["selected"], "Q2")
        self.assertEqual(log["reason"], "max_ig")
        self.assertEqual([s["ig"] for s in log["scores"]], [1.0, 2.0])


class TestInput(unittest.TestCase):
    def test_answer_fields_rejected(self):
        c = case(INTENTS, [q("Q1", "a")])
        c["best_questions"] = ["Q1"]
        with self.assertRaises(ia.AgentError):
            ia.select_question(c)

    def test_missing_slot_raises(self):
        with self.assertRaises(KeyError):
            ia.select_question(case(INTENTS, [q("Q1", "nope")]))


# ---- hybrid policy ig_filter_llm_v1 (improved_hybrid.py); the LLM is mocked, no network ----
from unittest import mock  # noqa: E402

import baseline  # noqa: E402
import improved_hybrid as ih  # noqa: E402
import llm_client  # noqa: E402


def fake_llm(text):
    return mock.patch.object(llm_client, "chat", return_value=llm_client.LLMResponse(
        text=text, model="gpt-6-luna", latency_ms=1, attempts=1, finish_reason="stop", usage={}))


class TestHybrid(unittest.TestCase):
    def test_stop_rules_without_llm(self):
        with mock.patch.object(llm_client, "chat", side_effect=AssertionError("LLM must not be called")):
            self.assertEqual(ih.select_question(case(INTENTS, [q("Q1", "c")])), "STOP")
            self.assertEqual(ih.select_question(case(INTENTS[:1], [q("Q1", "a")])), "STOP")
            self.assertEqual(ih.select_question(case(INTENTS, [])), "STOP")
            # one informative question left after the filter -> selected without the LLM
            self.assertEqual(ih.select_question(case(INTENTS, [q("Q1", "c"), q("Q2", "b")])), "Q2")

    def test_llm_sees_only_informative_questions(self):
        with fake_llm("Q1") as chat:
            res = ih.select_question_detailed(case(INTENTS, [q("Q1", "b"), q("Q2", "a"), q("Q3", "c")]))
        self.assertEqual(res.selected, "Q1")  # LLM may pick a lower-IG informative question
        sent = json.loads(chat.call_args[0][0][1]["content"])
        self.assertEqual(set(sent), set(ih.improved_agent.INPUT_KEYS))
        self.assertEqual([x["id"] for x in sent["candidate_questions"]], ["Q1", "Q2"])
        log = json.loads(res.raw_text)
        self.assertEqual((log["reason"], log["filtered_out"]), ("llm_choice_among_informative", ["Q3"]))

    def test_llm_stop_falls_back_to_max_ig(self):
        with fake_llm("STOP"):
            res = ih.select_question_detailed(case(INTENTS, [q("Q1", "b"), q("Q2", "a")]))
        self.assertEqual(res.selected, "Q2")
        self.assertEqual(json.loads(res.raw_text)["reason"], "llm_stop_fallback_max_ig")

    def test_filtered_out_id_is_invalid_response(self):
        with fake_llm("Q3"), self.assertRaises(baseline.AgentError) as ctx:
            ih.select_question(case(INTENTS, [q("Q1", "b"), q("Q2", "a"), q("Q3", "c")]))
        self.assertEqual(ctx.exception.kind, "invalid_response")

    def test_answer_fields_rejected(self):
        c = case(INTENTS, [q("Q1", "a")])
        c["best_questions"] = ["Q1"]
        with self.assertRaises(ia.AgentError):
            ih.select_question(c)


if __name__ == "__main__":
    unittest.main()
