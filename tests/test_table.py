import unittest

from content.paper.generate_results_table import build_table


class TableTests(unittest.TestCase):
    def test_percentages_are_formatted_after_comparison(self):
        table = build_table([{"model": "cnn", "accuracy": 0, "roc_auc": .2},
                             {"model": "xception", "accuracy": .75, "roc_auc": .8}])
        self.assertIn(r"\textbf{75.00}", table)
        self.assertIn(" & 0.00 & ", table)
        self.assertIn(r"Acc. (\%)", table)
        self.assertNotIn("trainable parameters", table)
