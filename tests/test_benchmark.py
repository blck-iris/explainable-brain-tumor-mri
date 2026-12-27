import json
import unittest

from benchmark import ROOT, check, results


class ReportTests(unittest.TestCase):
    def test_saved_counts(self):
        self.assertEqual([(r[3], r[5], r[6]) for r in results()],
                         [(34, 1, 3), (34, 2, 2), (32, 5, 1), (23, 15, 0), (23, 15, 0)])

    def test_inconsistent_data(self):
        data = json.loads((ROOT / "content/outputs/mobilenetv2/metrics.json").read_text())
        for field, value in [("support", 22), ("recall", 0.87), ("precision", 1)]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                row = data["report"]["tumor"]
                old = row[field]
                try:
                    row[field] = value
                    check(data)
                finally:
                    row[field] = old
        with self.assertRaises(ValueError):
            check(dict(data, accuracy=1))
