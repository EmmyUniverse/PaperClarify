"""Unit tests for baseline_local.py (no network, no files written).

Run from the project root:  python -B -m unittest discover -s tests -v
"""
import json
import sys
import unittest
from pathlib import Path
from unittest import mock

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import baseline_local as bl  # noqa: E402
import run_experiment as rx  # noqa: E402

SAMPLE = json.loads((ROOT / "data" / "sample.json").read_text(encoding="utf-8"))


class FakeResp:
    def __init__(self, status_code=200, body=None, text=""):
        self.status_code = status_code
        self._body = body
        self.text = text

    def json(self):
        if self._body is None:
            raise ValueError("no json")
        return self._body


def ok(content):
    return FakeResp(200, {"model": bl.MODEL, "message": {"role": "assistant", "content": content},
                          "done_reason": "stop", "prompt_eval_count": 10, "eval_count": 2})


def inp(i=0):
    return rx.agent_input(SAMPLE[i])


class TestBaselineLocal(unittest.TestCase):
    def test_valid_response(self):
        with mock.patch.object(bl.requests, "post", return_value=ok("Q1")):
            res = bl.select_question_detailed(inp(0))
        self.assertEqual(res.selected, "Q1")
        self.assertEqual(res.served_model, bl.MODEL)
        self.assertEqual(res.usage, {"prompt_tokens": 10, "completion_tokens": 2})

    def test_think_tag_is_invalid_response(self):
        with mock.patch.object(bl.requests, "post", return_value=ok("<think>...</think>Q1")):
            with self.assertRaises(bl.AgentError) as cm:
                bl.select_question(inp(0))
        self.assertEqual(cm.exception.kind, "invalid_response")

    def test_connection_error_retried_then_exhausted(self):
        err = requests.ConnectionError("refused")
        with mock.patch.object(bl.requests, "post", side_effect=err) as post, \
                mock.patch.object(bl.time, "sleep") as sleep:
            with self.assertRaises(bl.AgentError) as cm:
                bl.select_question(inp(0))
        self.assertEqual(cm.exception.kind, "retries_exhausted")
        self.assertEqual(post.call_count, bl.llm_client.MAX_RETRIES + 1)
        self.assertEqual([c.args[0] for c in sleep.call_args_list], list(bl.llm_client.BACKOFF_SECONDS))

    def test_4xx_fails_immediately(self):
        with mock.patch.object(bl.requests, "post", return_value=FakeResp(404, None, "model not found")) as post:
            with self.assertRaises(bl.AgentError) as cm:
                bl.select_question(inp(0))
        self.assertEqual(cm.exception.kind, "http_error")
        self.assertEqual(post.call_count, 1)

    def test_full_case_is_rejected(self):
        with mock.patch.object(bl.requests, "post") as post:
            with self.assertRaises(bl.AgentError) as cm:
                bl.select_question(SAMPLE[0])
        self.assertEqual(cm.exception.kind, "bad_input")
        post.assert_not_called()

    def test_payload_settings_and_no_answer_fields(self):
        with mock.patch.object(bl.requests, "post", return_value=ok("Q1")) as post:
            bl.select_question(inp(0))
        payload = post.call_args.kwargs["json"]
        self.assertEqual(payload["model"], bl.MODEL)
        self.assertEqual(payload["options"]["temperature"], 0)
        self.assertEqual(payload["options"]["seed"], 42)
        self.assertFalse(payload["stream"])
        text = json.dumps(payload, ensure_ascii=False)
        for key in ["best_questions", "unnecessary_questions", "ground_truth_intent", "split", "ambiguity_type"]:
            self.assertNotIn(f'"{key}"', text)
        self.assertNotIn(SAMPLE[0]["id"], text)
        self.assertTrue(post.call_args.args[0].startswith("http://localhost:11434/"))


class TestWarmup(unittest.TestCase):
    def test_warmup_sends_model_only(self):
        with mock.patch.object(bl.requests, "post", return_value=FakeResp(200, {"done": True})) as post:
            info = bl.warmup()
        self.assertTrue(info["done"])
        self.assertTrue(post.call_args.args[0].endswith("/api/generate"))
        self.assertEqual(post.call_args.kwargs["json"], {"model": bl.MODEL})

    def test_warmup_failure_is_recorded_not_raised(self):
        with mock.patch.object(bl.requests, "post", side_effect=requests.ConnectionError("refused")):
            info = bl.warmup()
        self.assertFalse(info["done"])
        self.assertIn("ConnectionError", info["error"])


if __name__ == "__main__":
    unittest.main()
