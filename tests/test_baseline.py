"""Unit tests for baseline.py and run_experiment.py (no network, no files written).

Run from the project root:  python -B -m unittest discover -s tests -v
"""
import json
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import baseline  # noqa: E402
import llm_client  # noqa: E402
import run_experiment as rx  # noqa: E402

SAMPLE = json.loads((ROOT / "data" / "sample.json").read_text(encoding="utf-8"))
FORBIDDEN_KEYS = ["best_questions", "unnecessary_questions", "ground_truth_intent", "split", "ambiguity_type"]


def fake_response(text):
    return llm_client.LLMResponse(text=text, model="gpt-6-luna", latency_ms=5, attempts=1,
                                  finish_reason="stop", usage={"prompt_tokens": 10, "completion_tokens": 2})


class TestNoAnswerLeak(unittest.TestCase):
    def test_agent_input_has_only_allowed_keys(self):
        for case in SAMPLE:
            self.assertEqual(set(rx.agent_input(case)), set(rx.AGENT_INPUT_KEYS))

    def test_agent_input_is_a_copy(self):
        case = SAMPLE[0]
        inp = rx.agent_input(case)
        inp["candidate_questions"].append({"id": "QX"})
        self.assertNotIn({"id": "QX"}, case["candidate_questions"])

    def test_messages_contain_no_answer_fields(self):
        for case in SAMPLE:
            text = json.dumps(baseline.build_messages(rx.agent_input(case)), ensure_ascii=False)
            for key in FORBIDDEN_KEYS:
                self.assertNotIn(f'"{key}"', text, f"{case['id']}: {key} leaked")
            self.assertNotIn(case["id"], text)

    def test_full_case_is_rejected(self):
        with self.assertRaises(baseline.AgentError) as cm:
            baseline.build_messages(SAMPLE[0])
        self.assertEqual(cm.exception.kind, "bad_input")

    def test_chat_receives_only_built_messages(self):
        case = SAMPLE[1]
        with mock.patch.object(llm_client, "chat", return_value=fake_response("Q2")) as chat:
            baseline.select_question(rx.agent_input(case))
        sent = json.dumps(chat.call_args.args[0], ensure_ascii=False)
        for key in FORBIDDEN_KEYS:
            self.assertNotIn(f'"{key}"', sent)
        self.assertEqual(chat.call_args.kwargs["model"], "gpt-6-luna")
        self.assertEqual(chat.call_args.kwargs["reasoning_effort"], "medium")
        self.assertIsNone(chat.call_args.kwargs["temperature"])


class TestResponseRule(unittest.TestCase):
    case = rx.agent_input(SAMPLE[0])  # questions Q1, Q2

    def test_accepted(self):
        for text, want in [("Q1", "Q1"), (" Q2\n", "Q2"), ("'Q1'", "Q1"), ("`Q2`", "Q2"),
                           ("Q1.", "Q1"), ("STOP", "STOP"), ('"STOP".', "STOP")]:
            self.assertEqual(baseline.parse_response(text, self.case), want, text)

    def test_rejected(self):
        for text in ["Q9", "q1", "I choose Q1", "Q1, Q2", "", "**Q1**", "stop"]:
            with self.assertRaises(baseline.AgentError, msg=text) as cm:
                baseline.parse_response(text, self.case)
            self.assertEqual(cm.exception.kind, "invalid_response")


class TestRunCase(unittest.TestCase):
    def test_ok(self):
        agent = rx.load_agent("baseline")
        with mock.patch.object(llm_client, "chat", return_value=fake_response("Q1")):
            row, raw = rx.run_case(agent, SAMPLE[0])
        self.assertEqual((row["status"], row["selected_question"], row["error"]), ("ok", "Q1", ""))
        self.assertEqual(raw["served_model"], "gpt-6-luna")

    def test_stop(self):
        agent = rx.load_agent("baseline")
        with mock.patch.object(llm_client, "chat", return_value=fake_response("STOP")):
            row, _ = rx.run_case(agent, SAMPLE[2])
        self.assertEqual((row["status"], row["selected_question"]), ("ok", "STOP"))

    def test_invalid_response_is_error_with_raw_text(self):
        agent = rx.load_agent("baseline")
        with mock.patch.object(llm_client, "chat", return_value=fake_response("Q9")):
            row, raw = rx.run_case(agent, SAMPLE[0])
        self.assertEqual((row["status"], row["selected_question"]), ("error", ""))
        self.assertEqual(row["error"], "invalid_response: Q9")
        self.assertEqual(raw["raw_text"], "Q9")

    def test_api_error(self):
        agent = rx.load_agent("baseline")
        err = llm_client.LLMError("retries_exhausted", "HTTP 503: overloaded", attempts=3)
        with mock.patch.object(llm_client, "chat", side_effect=err):
            row, raw = rx.run_case(agent, SAMPLE[0])
        self.assertEqual((row["status"], row["selected_question"]), ("error", ""))
        self.assertEqual(row["error"], "retries_exhausted: HTTP 503: overloaded")  # kind written once
        self.assertEqual(raw["error_kind"], "retries_exhausted")


@unittest.skipIf((ROOT / "improved_agent.py").exists(), "improved_agent.py is present")
class TestImprovedMissing(unittest.TestCase):
    def test_clear_error(self):
        with self.assertRaises(rx.AgentLoadError) as cm:
            rx.load_agent("improved")
        self.assertIn("improved_agent.py", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
