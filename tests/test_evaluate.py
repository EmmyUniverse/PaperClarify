"""Unit tests for evaluate.py (in-memory only; no files are written).

Run from the project root:  python -m unittest discover -s tests -v
"""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import evaluate as ev  # noqa: E402

SAMPLE = json.loads((ROOT / "data" / "sample.json").read_text(encoding="utf-8"))
# SAMPLE_001 multiple: best Q1, no unnecessary
# SAMPLE_002 domain:   best Q2, unnecessary Q1
# SAMPLE_003 unambiguous: best STOP, unnecessary Q1


def pred(pid, sel, status="ok", err=""):
    return {"id": pid, "selected_question": sel, "status": status, "latency_ms": "10", "error": err}


def case(cid):
    return next(c for c in SAMPLE if c["id"] == cid)


def stub_ig(intents, slot):
    """Test double for aggregation only; real IG values come from C's information_gain.py."""
    return {"task": 1.5, "image": 1.0, "domain": 1.585, "language": 0.0}[slot]


class TestCaseJudgement(unittest.TestCase):
    def test_correct(self):
        r = ev.evaluate_case(case("SAMPLE_001"), pred("SAMPLE_001", "Q1"), None)
        self.assertEqual(r["outcome"], "correct")
        self.assertIs(r["is_unnecessary"], False)

    def test_incorrect_not_unnecessary(self):
        r = ev.evaluate_case(case("SAMPLE_001"), pred("SAMPLE_001", "Q2"), None)
        self.assertEqual(r["outcome"], "incorrect")
        self.assertIs(r["is_unnecessary"], False)

    def test_unnecessary_question(self):
        r = ev.evaluate_case(case("SAMPLE_002"), pred("SAMPLE_002", "Q1"), None)
        self.assertEqual(r["outcome"], "incorrect")
        self.assertIs(r["is_unnecessary"], True)

    def test_stop_correct_on_unambiguous(self):
        r = ev.evaluate_case(case("SAMPLE_003"), pred("SAMPLE_003", "STOP"), None)
        self.assertEqual(r["outcome"], "correct")
        self.assertIs(r["is_unnecessary"], False)

    def test_question_on_unambiguous_is_unnecessary(self):
        r = ev.evaluate_case(case("SAMPLE_003"), pred("SAMPLE_003", "Q1"), None)
        self.assertEqual(r["outcome"], "incorrect")
        self.assertIs(r["is_unnecessary"], True)

    def test_stop_on_ambiguous_is_wrong_not_unnecessary(self):
        r = ev.evaluate_case(case("SAMPLE_001"), pred("SAMPLE_001", "STOP"), None)
        self.assertEqual(r["outcome"], "incorrect")
        self.assertIs(r["is_unnecessary"], False)

    def test_multiple_answers(self):
        c = dict(case("SAMPLE_001"), best_questions=["Q1", "Q2"])
        for sel in ("Q1", "Q2"):
            self.assertEqual(ev.evaluate_case(c, pred(c["id"], sel), None)["outcome"], "correct")

    def test_api_error(self):
        r = ev.evaluate_case(case("SAMPLE_001"), pred("SAMPLE_001", "", "error", "timeout"), None)
        self.assertEqual(r["outcome"], "api_error")
        self.assertFalse(r["is_correct"])

    def test_error_with_selection_is_malformed(self):
        r = ev.evaluate_case(case("SAMPLE_001"), pred("SAMPLE_001", "Q1", "error"), None)
        self.assertEqual(r["outcome"], "malformed")
        self.assertFalse(r["is_correct"])

    def test_unknown_status_is_malformed(self):
        r = ev.evaluate_case(case("SAMPLE_001"), pred("SAMPLE_001", "Q1", "done"), None)
        self.assertEqual(r["outcome"], "malformed")

    def test_invalid_id(self):
        for sel in ("Q9", "", "stop"):
            r = ev.evaluate_case(case("SAMPLE_001"), pred("SAMPLE_001", sel), None)
            self.assertEqual(r["outcome"], "invalid_response", sel)

    def test_missing(self):
        r = ev.evaluate_case(case("SAMPLE_001"), None, None)
        self.assertEqual(r["outcome"], "missing")


class TestEvaluateAndAggregate(unittest.TestCase):
    def test_duplicate_id_rejected(self):
        rows = [pred("SAMPLE_001", "Q1"), pred("SAMPLE_001", "Q2")]
        with self.assertRaises(ev.PredictionError):
            ev.evaluate(SAMPLE, rows)

    def test_unregistered_id_rejected(self):
        rows = [pred("SAMPLE_001", "Q1"), pred("UNKNOWN_9", "Q1")]
        with self.assertRaises(ev.PredictionError):
            ev.evaluate(SAMPLE, rows)

    def test_metrics_with_failure_and_missing(self):
        # 001 correct, 002 api error, 003 missing -> acc 1/3, uqr 0/3, 2 failures
        rows = [pred("SAMPLE_001", "Q1"), pred("SAMPLE_002", "", "error", "rate limit")]
        _, s, by_type = ev.evaluate(SAMPLE, rows)
        self.assertEqual(s["n_cases"], 3)
        self.assertEqual(s["n_correct"], 1)
        self.assertAlmostEqual(s["accuracy"], round(1 / 3, 4))
        self.assertEqual(s["n_failure"], 2)
        self.assertEqual(s["n_api_error"], 1)
        self.assertEqual(s["n_missing"], 1)
        self.assertEqual(s["uqr"], 0.0)
        self.assertEqual(s["avg_ig"], "NA")
        self.assertEqual([r["ambiguity_type"] for r in by_type], ["domain", "multiple", "unambiguous"])

    def test_uqr_counts(self):
        rows = [pred("SAMPLE_001", "Q1"), pred("SAMPLE_002", "Q1"), pred("SAMPLE_003", "Q1")]
        _, s, _ = ev.evaluate(SAMPLE, rows)
        self.assertEqual(s["n_unnecessary"], 2)
        self.assertAlmostEqual(s["uqr"], round(2 / 3, 4))
        self.assertAlmostEqual(s["accuracy"], round(1 / 3, 4))

    def test_avg_ig_aggregation_with_stub(self):
        # valid: 001 Q1 (1.5), 003 STOP (0); 002 failure excluded -> avg 0.75 over 2
        rows = [pred("SAMPLE_001", "Q1"), pred("SAMPLE_002", "", "error"), pred("SAMPLE_003", "STOP")]
        results, s, _ = ev.evaluate(SAMPLE, rows, stub_ig)
        self.assertEqual(s["ig_denominator"], 2)
        self.assertAlmostEqual(s["avg_ig"], 0.75)
        self.assertEqual(next(r for r in results if r["id"] == "SAMPLE_003")["ig"], 0.0)
        self.assertEqual(next(r for r in results if r["id"] == "SAMPLE_002")["ig"], "")


@unittest.skipIf(ev._information_gain is None, "information_gain.py (owned by C) not available yet")
class TestWithRealIG(unittest.TestCase):
    def test_sample_ig_values(self):
        rows = [pred("SAMPLE_001", "Q1"), pred("SAMPLE_002", "Q2"), pred("SAMPLE_003", "STOP")]
        results, _, _ = ev.evaluate(SAMPLE, rows, ev._information_gain)
        ig = {r["id"]: r["ig"] for r in results}
        self.assertAlmostEqual(ig["SAMPLE_001"], 1.5, places=6)
        self.assertAlmostEqual(ig["SAMPLE_002"], 1.584963, places=5)
        self.assertEqual(ig["SAMPLE_003"], 0.0)


if __name__ == "__main__":
    unittest.main()
