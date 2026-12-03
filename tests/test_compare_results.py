"""Unit tests for compare_results.py (in-memory data, no files written).

Run from the project root:  python -B -m unittest discover -s tests -v
"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import compare_results as cr  # noqa: E402


def case(cid, typ, sel, correct, outcome=None, ig="1.0"):
    return {"id": cid, "ambiguity_type": typ, "selected_question": sel, "status": "ok" if sel else "error",
            "outcome": outcome or ("correct" if correct else "incorrect"), "is_correct": str(correct),
            "is_unnecessary": "False", "ig": ig, "best_questions": "Q1", "unnecessary_questions": "", "error": ""}


A_CASES = [case("E1", "domain", "Q1", True), case("E2", "domain", "Q1", True),
           case("E3", "task", "Q2", False), case("E4", "task", "Q2", False)]
B_CASES = [case("E1", "domain", "Q1", True), case("E2", "domain", "Q2", False),
           case("E3", "task", "Q1", True), case("E4", "task", "", False, outcome="api_error", ig="")]
SUM_A = {"n_cases": "4", "n_correct": "2", "accuracy": "0.5", "uqr": "0.0", "avg_ig": "1.0",
         "ig_denominator": "4", "n_unnecessary": "0", "n_failure": "0"}
SUM_B = {"n_cases": "4", "n_correct": "2", "accuracy": "0.5", "uqr": "0.25", "avg_ig": "1.5",
         "ig_denominator": "3", "n_unnecessary": "1", "n_failure": "1"}
TYPE_A = [{"ambiguity_type": "domain", "accuracy": "1.0", "uqr": "0.0", "avg_ig": "1.0", "n_failure": "0"},
          {"ambiguity_type": "task", "accuracy": "0.0", "uqr": "0.0", "avg_ig": "1.0", "n_failure": "0"}]
TYPE_B = [{"ambiguity_type": "domain", "accuracy": "0.5", "uqr": "0.5", "avg_ig": "1.5", "n_failure": "0"},
          {"ambiguity_type": "task", "accuracy": "0.5", "uqr": "0.0", "avg_ig": "1.5", "n_failure": "1"}]


def run():
    return cr.compare("Baseline", "Improved", SUM_A, SUM_B, TYPE_A, TYPE_B, A_CASES, B_CASES)


class TestCompare(unittest.TestCase):
    def test_categories(self):
        _, _, cases = run()
        got = {r["id"]: r["category"] for r in cases}
        self.assertEqual(got, {"E1": "Both Correct", "E2": "Baseline Only Correct",
                               "E3": "Improved Only Correct", "E4": "Both Incorrect"})

    def test_failure_counts_as_incorrect(self):
        _, _, cases = run()
        e4 = next(r for r in cases if r["id"] == "E4")
        self.assertFalse(e4["Improved_correct"])
        self.assertEqual(e4["Improved_outcome"], "api_error")

    def test_model_comparison_diff_and_counts(self):
        rows, _, _ = run()
        by = {r["metric"]: r for r in rows}
        self.assertEqual(by["accuracy"]["diff(Improved-Baseline)"], 0.0)
        self.assertEqual(by["uqr"]["diff(Improved-Baseline)"], 0.25)
        self.assertEqual(by["avg_ig"]["Improved"], "1.5")
        for k in ("both_correct", "improved_only_correct", "baseline_only_correct", "both_incorrect"):
            self.assertEqual(by[k]["diff(Improved-Baseline)"], 1)

    def test_by_type(self):
        _, types, _ = run()
        by = {r["ambiguity_type"]: r for r in types}
        self.assertEqual([r["ambiguity_type"] for r in types], ["domain", "task", "all"])
        self.assertEqual(by["domain"]["diff_accuracy"], -0.5)
        self.assertEqual(by["domain"]["both_correct"], 1)
        self.assertEqual(by["domain"]["baseline_only_correct"], 1)
        self.assertEqual(by["task"]["improved_only_correct"], 1)
        self.assertEqual(by["task"]["Improved_n_failure"], "1")
        self.assertEqual(by["all"]["n_cases"], 4)

    def test_rejects_different_data(self):
        with self.assertRaises(cr.CompareError):
            cr.check_same_cases(A_CASES, B_CASES, "aaa", "bbb")

    def test_rejects_different_ids(self):
        with self.assertRaises(cr.CompareError):
            cr.check_same_cases(A_CASES, B_CASES[:3], "x", "x")

    def test_rejects_duplicate_ids(self):
        with self.assertRaises(cr.CompareError):
            cr.check_same_cases(A_CASES + A_CASES[:1], B_CASES + B_CASES[:1], "x", "x")


if __name__ == "__main__":
    unittest.main()
