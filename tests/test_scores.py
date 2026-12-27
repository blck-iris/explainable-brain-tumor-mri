import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from content.src.splits import save_scores
from tools.analyze_scores import analyze


def rows(*scores):
    return [dict(index=i, label=label, score=score)
            for i, (label, score) in enumerate(scores)]


class ScoreTests(unittest.TestCase):
    def test_evaluation_format_and_tied_scores(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "scores.json"
            save_scores(path, [1, 0, 0, 1], [0.5, 0.5, 0.1, 0.4])
            report = analyze(json.loads(path.read_text(encoding="utf-8")))
        for key in ("tp", "fn", "tn", "fp"):
            self.assertEqual(report[key], 1)
        self.assertEqual(report["accuracy"], 0.5)
        self.assertEqual(report["roc_auc"], 0.625)
        self.assertAlmostEqual(report["brier_score"], 0.2175)
        low, high = report["accuracy_wilson_95"]
        self.assertAlmostEqual(low, 0.150039, places=6)
        self.assertAlmostEqual(high, 0.849961, places=6)

    def test_extremes(self):
        for value in (0, 1):
            report = analyze(rows((1, value), (0, 1 - value)))
            for key in ("roc_auc", "sensitivity", "specificity", "accuracy"):
                self.assertEqual(report[key], value)
            self.assertEqual(report["brier_score"], 1 - value)
            self.assertAlmostEqual(report["accuracy_wilson_95"][value], value)

    def test_all_positive_predictions(self):
        report = analyze(rows((0, 0.5), (1, 0.5), (1, 0.5)))
        self.assertEqual(report["roc_auc"], 0.5)
        self.assertEqual(report["accuracy"], 2 / 3)
        self.assertEqual(report["specificity"], 0)

    def test_invalid_records(self):
        valid = rows((1, 1), (0, 0))
        for bad in (None, {}, [], [None], rows((1, 0.2)), valid[::-1], valid + valid):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                analyze(bad)
        for field, invalid in {
            "label": [2, True, 0.5, "1", None],
            "index": [False, -1, 0.0, None],
            "score": [None, True, -0.1, 1.1, float("nan"), float("inf"), "0"],
        }.items():
            for value in invalid:
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    analyze([{**valid[0], field: value}, valid[1]])
