import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from information_gain import entropy, information_gain  # noqa: E402


def intents(values, slot="s"):
    return [{slot: v, "other": "x"} for v in values]


class TestTaskCReferenceValues(unittest.TestCase):
    """TASK_C C-1: with 4 candidates, 2/1/1 -> 1.5, 2/2 -> 1.0, 4 -> 0."""

    def test_2_1_1(self):
        self.assertAlmostEqual(information_gain(intents(["a", "a", "b", "c"]), "s"), 1.5)

    def test_2_2(self):
        self.assertAlmostEqual(information_gain(intents(["a", "a", "b", "b"]), "s"), 1.0)

    def test_4(self):
        self.assertEqual(information_gain(intents(["a", "a", "a", "a"]), "s"), 0.0)

    def test_all_distinct_is_log2_n(self):
        self.assertAlmostEqual(information_gain(intents(["a", "b", "c"]), "s"), math.log2(3))

    def test_single_candidate_is_zero(self):
        self.assertEqual(information_gain(intents(["a"]), "s"), 0.0)

    def test_equals_slot_value_entropy(self):
        vals = ["a", "a", "b", "b", "c"]
        self.assertAlmostEqual(information_gain(intents(vals), "s"), entropy([2, 2, 1]))


class TestErrors(unittest.TestCase):
    def test_empty_intents(self):
        with self.assertRaises(ValueError):
            information_gain([], "s")

    def test_missing_slot(self):
        with self.assertRaises(KeyError):
            information_gain([{"s": "a"}, {"other": "b"}], "s")


if __name__ == "__main__":
    unittest.main()
