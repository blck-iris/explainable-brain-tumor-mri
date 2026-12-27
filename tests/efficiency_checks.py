"""Run with the experiment dependencies from content/ via python ../tests/efficiency_checks.py."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "content"))
from src.efficiency import SEEDS, families, folds, fit_head, paired_delta, temperature


class EfficiencyTests(unittest.TestCase):
    def test_connected_components(self):
        labels = families([0, 3, 15, 255], radius=2)
        self.assertEqual(len(set(labels[:3])), 1)
        self.assertNotEqual(labels[0], labels[3])

    def test_no_group_crossing_or_repeated_test(self):
        groups = np.repeat(np.arange(50), 2)
        for seed in SEEDS:
            seen = []
            for train, valid, test in folds(groups % 2, groups, seed):
                self.assertTrue(set(groups[train]).isdisjoint(groups[valid]))
                self.assertTrue(set(groups[train]).isdisjoint(groups[test]))
                self.assertTrue(set(groups[valid]).isdisjoint(groups[test]))
                seen.extend(test)
            self.assertEqual(sorted(seen), list(range(len(groups))))

    def test_head_and_calibration(self):
        x = np.array([[-1., 3.], [-2., 3.], [1., 3.], [2., 3.]])
        y = np.array([0, 0, 1, 1])
        w, b = fit_head(x, y)
        np.testing.assert_array_equal(x @ w + b > 0, y)
        w2, b2 = fit_head(np.vstack([x, x]), np.tile(y, 2), 2)
        np.testing.assert_allclose(x @ w + b, x @ w2 + b2)
        self.assertEqual(temperature(x @ w + b, y), .5)

    def test_paired_bootstrap(self):
        y = np.array([0, 0, 1, 1])
        wrong = {s: {"clean": 1-y} for s in SEEDS}
        right = {s: {"clean": y} for s in SEEDS}
        self.assertEqual(paired_delta(wrong, right, y, y)["clean"]["interval"], [1., 1.])


if __name__ == "__main__":
    unittest.main()
