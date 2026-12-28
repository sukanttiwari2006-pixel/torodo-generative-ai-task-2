"""Tests for tinygen/metrics.py."""
import unittest

from tinygen.metrics import copy_rate, distinct_n


class MetricTests(unittest.TestCase):
    def test_distinct_2(self):
        self.assertAlmostEqual(distinct_n(["a b c .", "a b d ."], 2), 5 / 6)

    def test_distinct_n_does_not_join_lines(self):
        self.assertAlmostEqual(distinct_n(["a", "b"], 2), 0.0)
        self.assertAlmostEqual(distinct_n(["a b", "a b"], 1), 2 / 4)

    def test_copy_rate(self):
        self.assertAlmostEqual(copy_rate(["x.", "y.", "x."], ["x.", "z."]), 2 / 3)
        self.assertEqual(copy_rate([], ["x."]), 0.0)


if __name__ == "__main__":
    unittest.main()
